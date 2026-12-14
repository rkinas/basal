#include "model.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
constexpr size_t mib = 1024 * 1024;
constexpr size_t cuda_floor = 896 * mib;
constexpr size_t gpu_reserve = 384 * mib;

// ggml's CUDA pool lives outside the graph allocator. The pinned cuBLAS
// prefill converts a matrix, its activations and its output to half. These
// temporaries overlap within a matmul and are reused by the next one.
size_t cuda_reserve(ggml_cgraph *graph) {
    size_t peak = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_MUL_MAT || node->src[1]->ne[1] == 1) continue;
        auto a = node->src[0];
        if (a->op != GGML_OP_NONE) continue; // attention scores, not a weight
        size_t weights = size_t(ggml_nelements(a));
        size_t x = size_t(ggml_nelements(node->src[1]));
        size_t y = size_t(ggml_nelements(node));
        size_t half = 2 * (x + y + (a->type == GGML_TYPE_F16 ? 0 : weights));
        peak = std::max({peak, half, 4 * weights});
    }
    // Include the CUDA context and handle. Round up for allocator alignment.
    constexpr size_t step = 16 * mib;
    return std::max(cuda_floor, 768 * mib + ((peak + step - 1) / step) * step);
}

void message(char *buf, size_t len, const char *text) {
    if (buf && len) std::snprintf(buf, len, "%s", text);
}

ggml_backend_ptr select_gpu(const std::string &name) {
    if (name == "cpu") return {};
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        std::string provider = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        for (auto &ch : provider) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (provider == "mtl") provider = "metal";
        if (name != "auto" && name != provider) continue;
        if (auto backend = ggml_backend_dev_init(dev, nullptr)) return ggml_backend_ptr(backend);
    }
    if (name == "auto") return {};
    throw std::runtime_error("unavailable edge device: " + name);
}

} // namespace

struct basal_edge_model {
    ggml_backend_ptr cpu, gpu;
    edge::CpuPool pool;
    edge::Weights w;
    ggml_gallocr_ptr alloc;
    std::unique_ptr<edge::Graph> current;
    std::string description;
    int capacity;
    bool cuda = false;

    int bucket(int used) const {
        // On CUDA the global 512-wide flash kernel requires a multiple
        // of 256 keys. Use the same rule for sizing and actual requests.
        if (cuda) return (used + 255) / 256 * 256;
        if (used < 32) return used;
        return std::min(capacity, (used + 31) / 32 * 32);
    }

    basal_edge_model(const char *path, const basal_edge_params &p) : w(path) {
        if (p.max_batch_tokens < 0 || p.n_threads < 0 || p.gpu_budget_mb < 0 ||
            uint64_t(p.gpu_budget_mb) > std::numeric_limits<size_t>::max() / mib ||
            p.host_tables < 0 || p.host_tables > 1)
            throw std::invalid_argument("invalid edge parameters");
        capacity = p.max_batch_tokens ? p.max_batch_tokens : edge::max_prompt;
        edge::load_backends();
        gpu = select_gpu(p.device ? p.device : "auto");
        if (!gpu) {
            cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
            pool.attach(cpu.get(), p.n_threads);
        }
        auto backend = gpu ? gpu.get() : cpu.get();
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        if (!alloc) throw std::bad_alloc();

        size_t limit = std::numeric_limits<size_t>::max();
        if (gpu) {
            size_t available, total;
            ggml_backend_dev_memory(ggml_backend_get_device(backend), &available, &total);
            if (available) limit = available;
            if (p.gpu_budget_mb) limit = std::min(limit, size_t(p.gpu_budget_mb) * mib);
        }
        cuda = gpu && std::string(ggml_backend_name(backend)).find("CUDA") == 0;
        size_t margin = cuda ? cuda_floor : gpu_reserve;
        if (gpu && limit <= margin)
            throw std::runtime_error("GPU budget too small for device overhead (largest context is 0 tokens)");
        w.place(gpu.get(), pool, limit - margin);
        std::ostringstream s;
        s << ggml_backend_name(backend);
        if (gpu) {
            // Reserve enough arena space for a full pack before accepting work.
            // Account for allocator-independent driver and kernel workspace too.
            int t = bucket(std::min(capacity, edge::max_causal));
            edge::Graph worst(w, gpu.get(), t, 1);
            size_t scratch = 0;
            ggml_gallocr_reserve_n_size(alloc.get(), worst.graph, nullptr, nullptr, &scratch);
            if (cuda) margin = cuda_reserve(worst.graph);
            size_t required = w.device_bytes + scratch + margin;
            if (required > limit) {
                // CUDA flash dispatch can change at bucket boundaries.
                // Check smaller buckets from the top. On backends with
                // unpadded capacity, bisect the token range instead.
                int fit = 0, upper = t;
                while (upper - fit > (cuda ? 256 : 1)) {
                    int n = cuda ? upper - 256 : (upper + fit) / 2;
                    edge::Graph probe(w, gpu.get(), n, 1);
                    size_t bytes = 0;
                    ggml_gallocr_reserve_n_size(alloc.get(), probe.graph, nullptr, nullptr, &bytes);
                    if (w.device_bytes + bytes + (cuda ? cuda_reserve(probe.graph) : gpu_reserve) <= limit) {
                        fit = n;
                        if (cuda) break;
                    } else {
                        upper = n;
                    }
                }
                std::ostringstream error;
                error << "GPU plan needs " << (required + mib - 1) / mib << " MiB, available budget "
                      << limit / mib << " MiB. The largest context is " << fit << " tokens. ";
                if (fit) error << "Lower --edge-batch-tokens to " << fit << " or use ";
                else error << "Use ";
                error << (w.hidden == 2560 ? "a smaller GGUF such as mini-tier2" : "a smaller GGUF");
                throw std::runtime_error(error.str());
            }
            if (!ggml_gallocr_reserve(alloc.get(), worst.graph))
                throw std::runtime_error("cannot reserve edge GPU compute buffer");
            s << " weights=" << w.device_bytes / mib << "MiB arena=" << scratch / mib
              << "MiB reserve=" << margin / mib << "MiB";
        } else {
            s << " " << pool.isa << " threads=" << pool.threads << w.packed;
        }
        s << " blocks=" << ggml_type_name(w.layers.front().q->type)
          << " mmap token=" << ggml_type_name(w.tokens->type) << " ple=" << ggml_type_name(w.per_layer->type);
        description = s.str();
    }

    void forward(const int32_t *tokens, const int32_t *lens, const uint8_t *two_way, int n, float *out) {
        if (!tokens || !lens || !two_way || !out || n < 1 || n > capacity)
            throw std::invalid_argument("invalid edge batch");
        int total = 0;
        for (int i = 0; i < n; ++i) {
            if (two_way[i] && lens[i] > edge::max_prompt)
                throw std::invalid_argument("two-way prompts are limited to 4096 tokens");
            if (lens[i] < 1 || lens[i] > edge::max_causal || lens[i] > capacity - total || two_way[i] > 1)
                throw std::invalid_argument("invalid prompt length, direction or batch token count");
            total += lens[i];
        }
        for (int i = 0; i < total; ++i)
            if (tokens[i] < 0 || tokens[i] >= w.vocab) throw std::invalid_argument("token id outside vocabulary");

        edge::CpuAffinity guard(pool);
        // A prompt keeps its standalone attention geometry. Changing a
        // reduction boundary can change the next Q8 activation scale. GPU
        // kernel selection is shape-dependent. CPU flash also splits long
        // single queries over workers only for a single stream.
        for (int b = 0; b < n;) {
            int rows = 1, used = lens[b], length = bucket(used);
            // ggml's AMX buffers index a distinct weight plane per stream.
            // Our BF16 panels instead multiply all input rows together.
            // Mapped F16 readouts can still use one GEMV per stream.
            const bool packed_bf16 = w.bf16 && w.buffers.empty() && length % 32 == 0;
            while (!gpu && (pool.isa != "AMX_INT8" || packed_bf16) &&
                   length < 512 && rows < edge::max_readouts && b + rows < n &&
                   (rows + 1) * length <= std::min(capacity, edge::max_causal) &&
                   bucket(lens[b + rows]) == length)
                used += lens[b + rows++];
            if (!current || current->length != length || current->batch != rows) {
                current.reset();
                auto next = std::make_unique<edge::Graph>(w, gpu.get(), length, rows);
                if (!ggml_gallocr_alloc_graph(alloc.get(), next->graph))
                    throw std::runtime_error("cannot allocate edge graph");
                current = std::move(next);
            }
            current->run(w, gpu ? gpu.get() : cpu.get(), tokens, lens + b, two_way + b, out);
            tokens += used;
            out += rows * w.hidden;
            b += rows;
        }
    }
};

int basal_edge_abi_version() { return BASAL_EDGE_ABI; }

basal_edge_model *basal_edge_load(const char *path, const basal_edge_params *p, char *err, size_t len) {
    message(err, len, "");
    try {
        if (!path || !*path) throw std::invalid_argument("missing GGUF path");
        return new basal_edge_model(path, p ? *p : basal_edge_params{});
    } catch (const std::exception &e) {
        message(err, len, e.what());
        return nullptr;
    }
}

int basal_edge_info(const basal_edge_model *m, int *hidden, int *layers, int *vocab, char *desc, size_t len) {
    if (!m) return -1;
    if (hidden) *hidden = m->w.hidden;
    if (layers) *layers = int(m->w.layers.size());
    if (vocab) *vocab = m->w.vocab;
    message(desc, len, m->description.c_str());
    return 0;
}

int basal_edge_forward(basal_edge_model *m, const int32_t *tokens, const int32_t *lens, const uint8_t *two_way,
                       int n, float *out, char *err, size_t len) {
    message(err, len, "");
    try {
        if (!m) throw std::invalid_argument("missing edge model");
        m->forward(tokens, lens, two_way, n, out);
        return 0;
    } catch (const std::exception &e) {
        message(err, len, e.what());
        return -1;
    }
}

int basal_edge_head_rows(basal_edge_model *m, const int32_t *ids, int n, float *out) {
    if (!m || !ids || !out || n <= 0) return -1;
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= m->w.vocab) return -1;
    edge::gather(m->w.head, ids, n, out);
    return 0;
}

void basal_edge_free(basal_edge_model *m) { delete m; }
