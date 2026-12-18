#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace edge {

Graph::Graph(const Weights &w, ggml_backend_t gpu, int length, int batch) : length(length), batch(batch) {
    const int layers = int(w.layers.size());
    // Attention always operates on a padded block per prompt. A CUDA
    // pack concatenates only live rows for the shared prefill matmuls.
    const int p = w.ple, h = w.hidden, padded = length * batch;
    compact_gpu = gpu && !w.strix;
    const int lanes = gpu ? batch : 1;
    const int total = compact_gpu ? length : padded;
    const size_t nodes = 128 + layers * (80 + 24 * (lanes - 1));
    ctx.reset(ggml_init({ggml_graph_overhead_custom(nodes, false) + nodes * ggml_tensor_overhead(), nullptr, true}));
    auto c = ctx.get();
    if (!c) throw std::bad_alloc();
    graph = ggml_new_graph_custom(c, nodes, false);
    auto input = [&](ggml_type type, int cols, int rows = 1) {
        auto t = ggml_new_tensor_2d(c, type, cols, rows);
        ggml_set_input(t);
        return t;
    };
    // A CUDA pack always has exactly one standalone GEMM's worth of columns.
    // Keep the row maps in one upload alongside the readout indices.
    const bool stage = w.upload_tokens || w.upload_ple;
    const int maps = batch + (compact_gpu && lanes > 1 ? padded + total : 0);
    read = input(GGML_TYPE_I32, maps + (stage ? total : 0));
    auto last = read->ne[0] == batch ? read : ggml_view_1d(c, read, batch, 0);
    if (stage) local_ids = ggml_view_1d(c, read, total, maps * sizeof(int32_t));
    Tensor expand = nullptr, compact = nullptr;
    if (compact_gpu && lanes > 1) {
        expand = ggml_view_1d(c, read, padded, batch * sizeof(int32_t));
        compact = ggml_view_1d(c, read, total, (batch + padded) * sizeof(int32_t));
        for (auto part : {last, expand, compact}) ggml_build_forward_expand(graph, part);
    }
    auto unpack = [&](Tensor t) { return expand ? ggml_get_rows(c, t, expand) : t; };
    for (int cut : {0, 1}) {
        int n = cut ? batch : padded;
        pos[cut] = input(GGML_TYPE_I32, n);
        for (auto &m : mask[cut]) m = nullptr;
    }
    auto mm = [&](Tensor a, Tensor x) {
        // Select the kernel by per-prompt length, even when many short
        // prompts occupy the same graph.
        if (w.avx2 && (length >= 32 || w.avx2->w8)) {
            if (auto z = w.avx2->mul(c, a, x)) return z;
            // ggml's Q8_0 fallback also quantizes the activations.
            if (w.avx2->w8 && a->type == GGML_TYPE_Q8_0)
                throw std::runtime_error(std::string("avx2-w8a16 unsupported Q8_0 input for ") + a->name);
        }
        if (w.bf16) {
            if (auto z = w.bf16->mul(c, a, x)) return z;
        }
        // Preserve the GEMV path after the cut even for multiple readouts.
        // Every stream retains its own row count and quantization grouping.
        if (batch == 1 || (compact_gpu && x->ne[1] == total) ||
            (w.strix && x->ne[1] == batch)) return ggml_mul_mat(c, a, x);
        auto planes = ggml_reshape_3d(c, x, x->ne[0], x->ne[1] / batch, batch);
        return ggml_reshape_2d(c, ggml_mul_mat(c, a, planes), a->ne[1], x->ne[1]);
    };
    auto norm = [&](Tensor x, Tensor gain) { return ggml_mul(c, ggml_rms_norm(c, x, w.eps), gain); };
    auto geglu = [&](Tensor gate, Tensor up) {
        // RADV can consume both FP32 projections directly in one dispatch.
        if (w.strix) return ggml_geglu_split(c, gate, up);
        return ggml_mul(c, ggml_gelu(c, gate), up);
    };
    auto row = [&](Tensor x) { return ggml_get_rows(c, x, last); };
    auto heads_first = [&](Tensor x, int streams) {
        x = ggml_reshape_4d(c, x, x->ne[0], x->ne[1], x->ne[2] / streams, streams);
        return ggml_permute(c, x, 0, 2, 1, 3);
    };
    auto plane = [&](Tensor t, int b) {
        if (lanes == 1) return t;
        return ggml_view_4d(c, t, t->ne[0], t->ne[1], t->ne[2], 1,
                            t->nb[1], t->nb[2], t->nb[3], b * t->nb[3]);
    };
    std::vector<std::array<Tensor, 2>> positions(lanes);
    for (int b = 0; b < lanes; ++b) {
        for (int cut : {0, 1}) {
            const auto count = pos[cut]->ne[0] / lanes;
            auto &t = positions[b][cut];
            t = lanes == 1 ? pos[cut] : ggml_view_1d(c, pos[cut], count, b * count * sizeof(int32_t));
            // Avoid inserting a view in the middle of RMS_NORM/MUL/ROPE.
            if (lanes > 1) ggml_build_forward_expand(graph, t);
        }
    }

    Tensor x, table;
    if (gpu) {
        // Local row indices select only the uploaded rows. GET_ROWS decodes
        // directly to F32, including formats unavailable through ggml_cast.
        auto rows = [&](Tensor src, Tensor &in, bool encoded) {
            if (encoded) {
                in = input(src->type, src->ne[0], w.vk_inputs.rows(total));
                auto decoded = ggml_get_rows(c, in, local_ids);
                if (ggml_backend_supports_op(gpu, decoded)) return decoded;
            }
            in = input(GGML_TYPE_F32, src->ne[0], total);
            return in;
        };
        x = rows(w.tokens, embeddings, w.upload_tokens);
        table = rows(w.per_layer, ple, w.upload_ple);
        if (local_ids) {
            // Decode both inputs before projection. Otherwise the compressed
            // PLE buffer stays live and fragments mini's 6 GiB memory plan.
            for (auto part : {last, x, table}) ggml_build_forward_expand(graph, part);
        }
    } else {
        ids = input(GGML_TYPE_I32, total);
        x = ggml_get_rows(c, w.tokens, ids);
        table = ggml_get_rows(c, w.per_layer, ids);
    }
    x = ggml_scale(c, x, std::sqrt(float(h)));
    Tensor projected = nullptr;
    if (expand) {
        // mini's 2560 x 10752 PLE projection changes the reduction for
        // columns 128..255. Preserve each prompt's standalone columns.
        auto expanded = unpack(x);
        for (int b = 0; b < lanes; ++b) {
            auto part = ggml_view_2d(c, expanded, h, length, expanded->nb[1], b * length * expanded->nb[1]);
            auto result = ggml_mul_mat(c, w.projection, part);
            projected = projected ? ggml_concat(c, projected, result, 1) : result;
        }
        projected = ggml_get_rows(c, projected, compact);
    } else {
        projected = mm(w.projection, x);
    }
    projected = ggml_scale(c, projected, 1 / std::sqrt(float(h)));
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
            auto k = ggml_reshape_3d(c, unpack(mm(l.k, a)), d, w.kv_heads, padded);
            auto v = ggml_reshape_3d(c, unpack(mm(l.v, a)), d, w.kv_heads, padded);
            k = rotate(norm(k, l.k_norm), pos[0]);
            v = ggml_rms_norm(c, v, w.eps);
            keys[sw] = heads_first(gpu ? ggml_cast(c, k, GGML_TYPE_F16) : k, batch);
            values[sw] = heads_first(gpu ? ggml_cast(c, v, GGML_TYPE_F16) : v, batch);
        }
        // last_kv contributes K/V for every token, even though its own Q,
        // residuals, MLP and all later layers only need the readouts.
        if (i == w.last_kv) {
            x = row(x);
            a = row(a);
            inp = tail ? tail : row(inp);
        }
        auto queries = mm(l.q, a);
        if (!cut) queries = unpack(queries);
        auto &m = mask[cut][sw];
        if (!m) {
            m = ggml_new_tensor_4d(c, GGML_TYPE_F16, length, cut ? 1 : length, 1, batch);
            ggml_set_input(m);
        }
        // Keep both query normalization and attention at standalone size.
        Tensor o = nullptr;
        for (int b = 0; b < lanes; ++b) {
            const int rows = (cut ? batch : padded) / lanes;
            auto part = lanes == 1 ? queries : ggml_view_2d(c, queries, queries->ne[0], rows,
                                                           queries->nb[1], b * rows * queries->nb[1]);
            auto q = ggml_reshape_3d(c, part, d, w.heads, rows);
            q = heads_first(rotate(norm(q, l.q_norm), positions[b][cut]), batch / lanes);
            auto k = plane(keys[sw], b), v = plane(values[sw], b), block = plane(m, b);
            // Gemma 4 has unit attention scale, including the 512-wide global heads.
            auto output = ggml_flash_attn_ext(c, q, k, v, block, 1, 0, 0);
            if (w.strix && sw) ggml_flash_attn_ext_set_n_kv_max(output, w.window);
            if (gpu && !ggml_backend_supports_op(gpu, output)) {
                auto scores = ggml_mul_mat(c, k, q);
                auto probs = ggml_soft_max_ext(c, scores, block, 1, 0);
                auto vt = ggml_cont(c, ggml_transpose(c, v));
                output = ggml_cont(c, ggml_permute(c, ggml_mul_mat(c, vt, probs), 0, 2, 1, 3));
            }
            output = ggml_reshape_2d(c, output, d * w.heads, rows);
            o = o ? ggml_concat(c, o, output, 1) : output;
        }
        if (!cut && compact) o = ggml_get_rows(c, o, compact);
        x = ggml_add(c, x, norm(mm(l.output, o), l.post_attn));
        auto y = norm(x, l.ffn_norm);
        y = geglu(mm(l.gate, y), mm(l.up, y));
        x = ggml_add(c, x, norm(mm(l.down, y), l.post_ffn));
        auto slice = ggml_view_2d(c, inp, p, n, inp->nb[1], i * p * sizeof(float));
        auto gate = geglu(mm(l.inp_gate, x), slice);
        x = ggml_add(c, x, norm(mm(l.proj, gate), l.post_norm));
        x = ggml_mul(c, x, l.scale);
    }
    result = norm(x, w.output_norm);
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    if (gpu) {
        const bool vulkan = std::string_view(ggml_backend_name(gpu)).find("Vulkan") == 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            // Vulkan can accumulate in FP16 even with floating-point activations.
            if (vulkan && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT) &&
                !ggml_prec_set_acc(node, GGML_PREC_F32))
                throw std::runtime_error("cannot set Vulkan accumulation precision");
            // Vulkan KHR cooperative matrices can still pick Q8_1 inputs
            // independently of the integer dot product extension. Require
            // at least FP16 for the activation operand of quantized weights.
            if (w.vk_float_activations && node->op == GGML_OP_MUL_MAT &&
                ggml_is_quantized(node->src[0]->type) && !ggml_prec_set_src(node, GGML_PREC_F16, 1))
                throw std::runtime_error("cannot set Vulkan activation precision");
            if (!ggml_backend_supports_op(gpu, node))
                throw std::runtime_error(std::string("GPU does not support ") + ggml_op_desc(node));
        }
    }
}

static void upload(Tensor t, const void *data) {
    ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
}

int Graph::run(const Weights &w, ggml_backend_t backend, const int32_t *tokens, const int32_t *lens,
               const uint8_t *two_way, float *out, int prepared, bool prefetch) {
    const auto first_token = tokens;
    const bool mapped = w.vk_inputs.size() != 0;
    const int offset_rows = std::max(prepared, 0);
    std::vector<int32_t> positions(length * batch), last(read->ne[0]), read_pos(batch);
    std::vector<int32_t> padded(mapped ? 0 : (compact_gpu ? length : length * batch));
    int used = 0;
    for (int b = 0; b < batch; ++b) {
        if (compact_gpu && used + lens[b] > length) throw std::invalid_argument("GPU pack exceeds prefill width");
        const int start = b * length;
        std::iota(positions.begin() + start, positions.begin() + start + lens[b], 0);
        const int offset = compact_gpu ? used : start;
        if (!mapped) std::copy_n(tokens, lens[b], padded.begin() + offset);
        tokens += lens[b];
        last[b] = offset + lens[b] - 1;
        read_pos[b] = lens[b] - 1;
        if (compact_gpu && batch > 1) {
            // Padded queries can see only themselves. Duplicate the prompt's
            // first row there, so they never read another prompt's values.
            auto expand = last.data() + batch + start;
            std::fill_n(expand, length, offset);
            std::iota(expand, expand + lens[b], offset);
            auto compact = last.data() + batch + length * batch + offset;
            std::iota(compact, compact + lens[b], start);
        }
        used += lens[b];
    }
    if (mapped) used = length * batch;
    if (local_ids) {
        // Staged uploads share a zero row. Mapped packs pad each lane.
        auto indices = last.end() - local_ids->ne[0];
        std::iota(indices, indices + used, offset_rows);
        std::fill(indices + used, last.end(), used);
    }
    upload(read, last.data());
    upload(pos[0], positions.data());
    upload(pos[1], read_pos.data());

    if (ids) {
        upload(ids, padded.data());
    } else if (mapped) {
        if (prepared < 0) w.vk_inputs.gather(w, *this, first_token, lens, 0);
    } else {
        for (auto [src, dst] : {std::make_pair(w.tokens, embeddings), std::make_pair(w.per_layer, ple)}) {
            if (dst->type == GGML_TYPE_F32) {
                const auto count = ggml_nelements(dst);
                std::unique_ptr<float[]> rows(new float[count]);
                w.host_gather->run(src, padded.data(), used, rows.get(), false);
                std::fill(rows.get() + used * src->ne[0], rows.get() + count, 0.0f);
                upload(dst, rows.get());
                continue;
            }
            const size_t stride = dst->nb[1];
            const bool pad = used < dst->ne[1];
            const size_t size = stride * (used + pad);
            std::unique_ptr<uint8_t[]> rows(new uint8_t[size]);
            w.host_gather->run(src, padded.data(), used, rows.get(), true);
            if (pad) std::memset(rows.get() + used * stride, 0, stride);
            if (pad && dst->type == GGML_TYPE_Q6_K) {
                // In Q6_K a zero-filled block decodes as -0. Set the high
                // two bits to 10 so every signed code is zero, preserving +0.
                const size_t block = ggml_blck_size(dst->type);
                for (size_t i = used * stride; i < size; i += ggml_type_size(dst->type))
                    std::memset(rows.get() + i + block / 2, 0xaa, block / 4);
            }
            ggml_backend_tensor_set(dst, rows.get(), 0, size);
        }
    }

    // One dense block per prompt. Unused rows in a length bucket see only
    // themselves, avoiding an all -inf softmax. No real query can see them.
    const auto blocked = ggml_fp32_to_fp16(-INFINITY);
    const size_t count = size_t(length) * length * batch;
    std::vector<ggml_fp16_t> staging(mapped ? 0 : count), ends(size_t(batch) * length);
    for (int sw : {0, 1}) {
        auto full = staging.data();
        if (mapped) {
            if (!mask[0][sw]) staging.resize(count);
            full = mask[0][sw] ? static_cast<ggml_fp16_t *>(w.vk_inputs.host(mask[0][sw])) : staging.data();
        }
        std::fill_n(full, count, blocked);
        for (int b = 0; b < batch; ++b) {
            auto block = full + size_t(b) * length * length;
            for (int j = 0; j < lens[b]; ++j) {
                auto r = block + size_t(j) * length;
                int first = sw ? std::max(0, j + 1 - w.window) : 0;
                int end = !sw && two_way[b] ? read_pos[b] : j;
                std::fill(r + first, r + end + 1, 0);
            }
            for (int j = lens[b]; j < length; ++j) block[size_t(j) * length + j] = 0;
            std::copy_n(block + size_t(read_pos[b]) * length, length, ends.data() + size_t(b) * length);
        }
        if (mask[0][sw] && !mapped) upload(mask[0][sw], full);
        if (mask[1][sw]) upload(mask[1][sw], ends.data());
    }
    const int next = prefetch ? length * batch - offset_rows : -1;
    auto status = prefetch ? w.vk_inputs.compute(backend, w, *this, tokens, lens + batch, next)
                           : ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) throw std::runtime_error(ggml_status_to_string(status));
    ggml_backend_tensor_get(result, out, 0, ggml_nbytes(result));
    return next;
}

} // namespace edge
