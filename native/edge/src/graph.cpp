#include "model.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace edge {

Graph::Graph(const Weights &w, ggml_backend_t gpu, int length, int batch) : length(length), batch(batch) {
    const int layers = int(w.layers.size());
    const int p = w.ple, h = w.hidden, total = length * batch;
    const size_t nodes = 128 + layers * 80;
    ctx.reset(ggml_init({ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead(), nullptr, true}));
    auto c = ctx.get();
    if (!c) throw std::bad_alloc();
    graph = ggml_new_graph_custom(c, nodes, false);
    auto input = [&](ggml_type type, int cols, int rows = 1) {
        auto t = ggml_new_tensor_2d(c, type, cols, rows);
        ggml_set_input(t);
        return t;
    };
    read = input(GGML_TYPE_I32, batch);
    for (int cut : {0, 1}) {
        int n = cut ? batch : total;
        pos[cut] = input(GGML_TYPE_I32, n);
        for (auto &m : mask[cut]) m = nullptr;
    }
    auto mm = [&](Tensor a, Tensor x) {
        // Select the kernel by per-prompt length, even when many short
        // prompts occupy the same graph.
        if (w.avx2 && length >= 32) {
            if (auto z = w.avx2->mul(c, a, x)) return z;
        }
        if (w.bf16) {
            if (auto z = w.bf16->mul(c, a, x)) return z;
        }
        // Preserve the GEMV path after the cut even for multiple readouts.
        // Every stream retains its own row count and quantization grouping.
        if (batch == 1) return ggml_mul_mat(c, a, x);
        auto planes = ggml_reshape_3d(c, x, x->ne[0], x->ne[1] / batch, batch);
        return ggml_reshape_2d(c, ggml_mul_mat(c, a, planes), a->ne[1], x->ne[1]);
    };
    auto norm = [&](Tensor x, Tensor gain) { return ggml_mul(c, ggml_rms_norm(c, x, w.eps), gain); };
    auto row = [&](Tensor x) { return ggml_get_rows(c, x, read); };
    auto heads_first = [&](Tensor x) {
        x = ggml_reshape_4d(c, x, x->ne[0], x->ne[1], x->ne[2] / batch, batch);
        return ggml_permute(c, x, 0, 2, 1, 3);
    };

    Tensor x, table;
    if (gpu) {
        embeddings = x = input(GGML_TYPE_F32, h, total);
        ple = table = input(GGML_TYPE_F32, layers * p, total);
    } else {
        ids = input(GGML_TYPE_I32, total);
        x = ggml_get_rows(c, w.tokens, ids);
        table = ggml_get_rows(c, w.per_layer, ids);
    }
    x = ggml_scale(c, x, std::sqrt(float(h)));
    auto projected = ggml_scale(c, mm(w.projection, x), 1 / std::sqrt(float(h)));
    projected = norm(ggml_reshape_3d(c, projected, p, layers, total), w.proj_norm);
    auto inp = ggml_add(c, ggml_reshape_2d(c, projected, p * layers, total), ggml_scale(c, table, std::sqrt(float(p))));
    Tensor tail = nullptr;
    if (gpu) {
        // Only layers before last_kv need every token. Gather the readout
        // now so scale can write a compact prefix in the freed table slot.
        tail = ggml_scale(c, row(inp), std::sqrt(0.5f));
        ggml_build_forward_expand(graph, tail);
        inp = ggml_view_2d(c, inp, w.last_kv * p, total, inp->nb[1], 0);
    }
    inp = ggml_scale(c, inp, std::sqrt(0.5f));
    ggml_build_forward_expand(graph, inp);

    Tensor keys[2]{}, values[2]{};
    for (int i = 0; i < layers; ++i) {
        const auto &l = w.layers[i];
        const int sw = l.sliding, d = l.width, cut = i >= w.last_kv;
        const int n = cut ? batch : total;
        auto rotate = [&](Tensor z, Tensor positions) {
            return ggml_rope_ext(c, z, positions, sw ? nullptr : w.freqs, d, GGML_ROPE_TYPE_NEOX,
                                 0, w.base[sw], 1, 0, 1, 0, 0);
        };
        auto a = norm(x, l.attn_norm);
        if (l.k) {
            auto k = ggml_reshape_3d(c, mm(l.k, a), d, w.kv_heads, total);
            auto v = ggml_reshape_3d(c, mm(l.v, a), d, w.kv_heads, total);
            k = rotate(norm(k, l.k_norm), pos[0]);
            v = ggml_rms_norm(c, v, w.eps);
            keys[sw] = heads_first(gpu ? ggml_cast(c, k, GGML_TYPE_F16) : k);
            values[sw] = heads_first(gpu ? ggml_cast(c, v, GGML_TYPE_F16) : v);
        }
        // last_kv contributes K/V for every token, even though its own Q,
        // residuals, MLP and all later layers only need the readouts.
        if (i == w.last_kv) {
            x = row(x);
            a = row(a);
            inp = tail ? tail : row(inp);
        }
        auto q = ggml_reshape_3d(c, mm(l.q, a), d, w.heads, n);
        q = heads_first(rotate(norm(q, l.q_norm), pos[cut]));
        auto &m = mask[cut][sw];
        if (!m) {
            m = ggml_new_tensor_4d(c, GGML_TYPE_F16, length, n / batch, 1, batch);
            ggml_set_input(m);
        }
        // Gemma 4 has unit attention scale, including the 512-wide global heads.
        auto o = ggml_flash_attn_ext(c, q, keys[sw], values[sw], m, 1, 0, 0);
        if (gpu && !ggml_backend_supports_op(gpu, o)) {
            // Some devices lack a 512-wide flash kernel. Keep the same GQA
            // broadcast and explicit mask with materialized attention scores.
            auto scores = ggml_mul_mat(c, keys[sw], q);
            auto probs = ggml_soft_max_ext(c, scores, m, 1, 0);
            auto vt = ggml_cont(c, ggml_transpose(c, values[sw]));
            o = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, vt, probs), 0, 2, 1, 3));
        }
        o = ggml_reshape_2d(c, o, d * w.heads, n);
        x = ggml_add(c, x, norm(mm(l.output, o), l.post_attn));
        auto y = norm(x, l.ffn_norm);
        y = ggml_mul(c, ggml_gelu(c, mm(l.gate, y)), mm(l.up, y));
        x = ggml_add(c, x, norm(mm(l.down, y), l.post_ffn));
        auto slice = ggml_view_2d(c, inp, p, n, inp->nb[1], i * p * sizeof(float));
        auto gate = ggml_mul(c, ggml_gelu(c, mm(l.inp_gate, x)), slice);
        x = ggml_add(c, x, norm(mm(l.proj, gate), l.post_norm));
        x = ggml_mul(c, x, l.scale);
    }
    result = norm(x, w.output_norm);
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    if (gpu) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(gpu, node))
                throw std::runtime_error(std::string("GPU does not support ") + ggml_op_desc(node));
        }
    }
}

static void upload(Tensor t, const void *data) {
    ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
}

void Graph::run(const Weights &w, ggml_backend_t backend, const int32_t *tokens, const int32_t *lens,
                const uint8_t *two_way, float *out) {
    std::vector<int32_t> positions(length * batch), last(batch), read_pos(batch);
    std::vector<int32_t> padded(length * batch);
    for (int b = 0; b < batch; ++b) {
        const int start = b * length;
        std::iota(positions.begin() + start, positions.begin() + start + lens[b], 0);
        std::copy_n(tokens, lens[b], padded.begin() + start);
        tokens += lens[b];
        last[b] = start + lens[b] - 1;
        read_pos[b] = lens[b] - 1;
    }
    upload(read, last.data());
    upload(pos[0], positions.data());
    upload(pos[1], read_pos.data());

    if (ids) {
        upload(ids, padded.data());
    } else {
        for (auto pair : {std::make_pair(w.tokens, embeddings), std::make_pair(w.per_layer, ple)}) {
            std::vector<float> rows(ggml_nelements(pair.second));
            gather(pair.first, padded.data(), lens[0], rows.data());
            upload(pair.second, rows.data());
        }
    }

    // One dense block per prompt. Unused rows in a length bucket see only
    // themselves, avoiding an all -inf softmax. No real query can see them.
    const auto blocked = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> full(size_t(length) * length * batch), ends(size_t(batch) * length);
    for (int sw : {0, 1}) {
        std::fill(full.begin(), full.end(), blocked);
        for (int b = 0; b < batch; ++b) {
            auto block = full.data() + size_t(b) * length * length;
            for (int j = 0; j < lens[b]; ++j) {
                auto r = block + size_t(j) * length;
                int first = sw ? std::max(0, j + 1 - w.window) : 0;
                int end = !sw && two_way[b] ? read_pos[b] : j;
                std::fill(r + first, r + end + 1, 0);
            }
            for (int j = lens[b]; j < length; ++j) block[size_t(j) * length + j] = 0;
            std::copy_n(full.data() + size_t(last[b]) * length, length, ends.data() + size_t(b) * length);
        }
        if (mask[0][sw]) upload(mask[0][sw], full.data());
        if (mask[1][sw]) upload(mask[1][sw], ends.data());
    }
    auto status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) throw std::runtime_error(ggml_status_to_string(status));
    ggml_backend_tensor_get(result, out, 0, ggml_nbytes(result));
}

} // namespace edge
