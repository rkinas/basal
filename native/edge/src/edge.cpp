#include "model.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
constexpr size_t mib = 1024 * 1024;
constexpr size_t cuda_floor = 896 * mib;
constexpr size_t gpu_reserve = 384 * mib;
constexpr int cuda_tile = 256;

// ggml probes Vulkan during backend registration, even on a CPU-first load.
// The disable switch is presence-based. An existing "0" also disables it.
const char *configure_vulkan_integer_dot() {
#if defined(GGML_USE_VULKAN) || defined(GGML_BACKEND_DL)
    constexpr auto key = "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT";
    if (std::getenv(key)) return "off";
    const char *opt = std::getenv("BASAL_EDGE_VULKAN_INTEGER_DOT");
    if (opt && std::string_view(opt) == "1") return "allowed";
#ifdef _WIN32
    const int status = _putenv_s(key, "1");
#else
    const int status = setenv(key, "1", 0);
#endif
    if (status != 0) throw std::runtime_error("cannot set GGML_VK_DISABLE_INTEGER_DOT_PRODUCT");
    return "off";
#else
    return nullptr;
#endif
}

int cuda_batch_limit() {
    const char *env = std::getenv("BASAL_EDGE_CUDA_BATCH");
    const std::string_view value = env ? env : "";
    if (value.empty() || value == "auto" || value == "4") return 4;
    if (value == "2") return 2;
    if (value == "1") return 1;
    throw std::invalid_argument("BASAL_EDGE_CUDA_BATCH must be auto, 1, 2 or 4");
}

bool cuda_uses_cublas(ggml_backend_t backend) {
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto features = reinterpret_cast<ggml_backend_get_features_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
    if (!features) return false;
    for (auto f = features(reg); f && f->name; ++f)
        if (std::string_view(f->name) == "FORCE_CUBLAS") return true;
    return false;
}

// ggml's CUDA pool lives outside the graph allocator. The pinned cuBLAS
// prefill converts a matrix, its activations and its output to half. Include
// materialized attention if flash is unavailable. Operations reuse the pool.
size_t cuda_reserve(ggml_cgraph *graph) {
    size_t peak = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_MUL_MAT || node->src[1]->ne[1] == 1) continue;
        auto a = node->src[0];
        size_t weights = size_t(ggml_nelements(a));
        size_t x = size_t(ggml_nelements(node->src[1]));
        size_t y = size_t(ggml_nelements(node));
        size_t half = 2 * (x + y + (a->type == GGML_TYPE_F16 ? 0 : weights));
        // BF16 uses a direct F32 output. F32 can require a full weight cast.
        peak = std::max({peak, half, 2 * (weights + x), 4 * weights});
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
    int cuda_rows = 1, vk_rows = 1;

    int bucket(int used) const {
        // On CUDA the global 512-wide flash kernel requires a multiple
        // of 256 keys. Use the same rule for sizing and actual requests.
        if (cuda) return (used + cuda_tile - 1) / cuda_tile * cuda_tile;
        if (used < 32) return used;
        return std::min(capacity, (used + 31) / 32 * 32);
    }

    basal_edge_model(const char *path, const basal_edge_params &p) : w(path) {
        if (p.max_batch_tokens < 0 || p.n_threads < 0 || p.gpu_budget_mb < 0 ||
            uint64_t(p.gpu_budget_mb) > std::numeric_limits<size_t>::max() / mib ||
            p.host_tables < 0 || p.host_tables > 1)
            throw std::invalid_argument("invalid edge parameters");
        capacity = p.max_batch_tokens ? p.max_batch_tokens : edge::max_prompt;
        // C++ serializes first use. Freeze the policy before loading any plugins.
        static const char *const vk_dot = configure_vulkan_integer_dot();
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
        const bool vulkan = gpu && std::string_view(ggml_backend_name(backend)).find("Vulkan") == 0;
        w.vk_float_activations = vulkan && vk_dot && std::string_view(vk_dot) == "off";
        w.strix = w.vk_float_activations && edge::VulkanInputs::strix(backend);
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
            const auto tokens = w.upload_tokens, ple = w.upload_ple;
            struct Plan {
                edge::Graph graph;
                size_t scratch = 0, reserve = gpu_reserve;
                size_t bytes() const { return scratch + reserve; }
            };
            auto size_plan = [&](int length, bool encoded) {
                w.upload_tokens = encoded && tokens;
                w.upload_ple = encoded && ple;
                Plan plan{edge::Graph(w, gpu.get(), length, 1)};
                auto g = plan.graph.graph;
                ggml_gallocr_reserve_n_size(alloc.get(), g, nullptr, nullptr, &plan.scratch);
                if (cuda) plan.reserve = cuda_reserve(g);
                return plan;
            };
            auto choose_plan = [&](int length) {
                auto plan = size_plan(length, true);
                // Some shapes need extra arena space to decode on device.
                // Retry the original FP32 inputs before reducing capacity.
                if ((tokens || ple) && w.device_bytes + plan.bytes() > limit) {
                    auto host = size_plan(length, false);
                    if (host.bytes() < plan.bytes()) return host;
                    w.upload_tokens = tokens;
                    w.upload_ple = ple;
                }
                return plan;
            };
            auto plan = choose_plan(t);
            size_t required = w.device_bytes + plan.bytes();
            if (required > limit) {
                // CUDA flash dispatch can change at bucket boundaries.
                // Check smaller buckets from the top. On backends with
                // unpadded capacity, bisect the token range instead.
                int fit = 0, upper = t;
                while (upper - fit > (cuda ? cuda_tile : 1)) {
                    int n = cuda ? upper - cuda_tile : (upper + fit) / 2;
                    if (w.device_bytes + choose_plan(n).bytes() <= limit) {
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
            margin = plan.reserve;
            if (w.strix) {
                edge::VulkanInputs inputs;
                if (inputs.reserve(backend, plan.graph, limit - w.device_bytes - margin)) {
                    // External inputs change in-place reuse. Size the actual
                    // arena again and retain the original plan on a tight cap.
                    inputs.bind(plan.graph);
                    ggml_gallocr_reserve_n_size(alloc.get(), plan.graph.graph, nullptr, nullptr, &plan.scratch);
                    if (w.device_bytes + inputs.size() + plan.bytes() <= limit) {
                        w.vk_inputs = std::move(inputs);
                        size_t budget = limit - w.device_bytes - w.vk_inputs.size() - margin;
                        vk_rows = w.vk_inputs.plan_batches(backend, w, alloc.get(), budget, plan.graph, plan.scratch);
                    } else {
                        plan = choose_plan(t);
                    }
                }
            }
            auto &worst = plan.graph;
            size_t scratch = plan.scratch;
            if (!ggml_gallocr_reserve(alloc.get(), worst.graph))
                throw std::runtime_error("cannot reserve edge GPU compute buffer");
            s << " weights=" << w.device_bytes / mib << "MiB arena=" << scratch / mib
              << "MiB reserve=" << margin / mib << "MiB";
            if (vulkan && vk_dot)
                s << " vk_integer_dot_policy=" << vk_dot
                  << " vk_activations=" << (w.vk_float_activations ? "f16-or-f32" : "backend");
            if (vulkan) s << " vk_acc=f32";
            if (w.strix) {
                s << " strix=1 vk_inputs=" << (w.vk_inputs.size() + mib - 1) / mib << "MiB";
            }
            w.host_gather = std::make_unique<edge::HostGather>(p.n_threads);
            s << " gather_threads=" << w.host_gather->threads()
              << " upload=" << ggml_type_name(worst.embeddings->type) << "/" << ggml_type_name(worst.ple->type);
            if (w.strix) {
                auto reason = verify_vk_batch();
                s << " vk_rows=" << vk_rows << " vk_pack=" << reason;
            }
            if (cuda) {
                auto start = std::chrono::steady_clock::now();
                auto reason = configure_cuda_batch(scratch, margin);
                auto elapsed = std::chrono::steady_clock::now() - start;
                s << " cuda_rows=" << cuda_rows << " cuda_pack=" << reason
                  << " cuda_check_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
            }
        } else {
            s << " " << pool.isa << " threads=" << pool.threads << w.packed;
        }
        s << " blocks=" << ggml_type_name(w.layers.front().q->type)
          << " mmap token=" << ggml_type_name(w.tokens->type) << " ple=" << ggml_type_name(w.per_layer->type);
        description = s.str();
    }

    const char *verify_vk_batch() {
        if (!w.vk_inputs.size()) return "upload";
        if (vk_rows == 1) return "budget";
        const char *reason = "verified";
        try {
            // Exercise the flipped attention path and a padded row in
            // every lane, with the actual decoder and readout weights.
            if (!check_batch(vk_rows, {33, 40, 53, 61})) {
                vk_rows = 1;
                reason = "mismatch";
            }
        } catch (const std::runtime_error &) {
            vk_rows = 1;
            reason = "probe-error";
        }
        current.reset();
        return reason;
    }

    const char *configure_cuda_batch(size_t scratch, size_t margin) {
        int limit = cuda_batch_limit();
        if (limit == 1) return "disabled";
        if (!cuda_uses_cublas(gpu.get())) return "mmq";
        if (capacity < cuda_tile) return "capacity";

        // A backend may lack a packed operation even when it supports
        // the complete single-prompt graph. Preserve the latter on failure.
        const char *reason;
        try {
            reason = probe_cuda_batch(limit, scratch, margin);
        } catch (const std::runtime_error &) {
            reason = "probe-error";
            cuda_rows = 1;
        }
        current.reset();
        return reason;
    }

    const char *probe_cuda_batch(int limit, size_t scratch, size_t margin) {
        // A pack cannot increase the advertised single-prompt memory plan.
        // Use a separate sizing allocator to leave the reserved arena intact.
        ggml_gallocr_ptr probe(ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu.get())));
        if (!probe) throw std::bad_alloc();
        for (int rows = 2; rows <= limit; ++rows) {
            edge::Graph pack(w, gpu.get(), cuda_tile, rows);
            size_t bytes = 0;
            ggml_gallocr_reserve_n_size(probe.get(), pack.graph, nullptr, nullptr, &bytes);
            if (bytes > scratch || cuda_reserve(pack.graph) > margin) break;
            cuda_rows = rows;
        }
        if (cuda_rows == 1) return "budget";
        // Check across column 128, including a full 256-token pack.
        std::array<int32_t, 4> lengths = {165, 56, 21, 14};
        if (cuda_rows == 2) lengths[1] = 91;
        if (cuda_rows == 3) lengths[2] = 35;
        if (!check_batch(cuda_rows, lengths)) {
            cuda_rows = 1;
            return "mismatch";
        }
        return "verified";
    }

    bool check_batch(int rows, const std::array<int32_t, 4> &lengths) {
        // The driver can change reductions for packed columns. Exercise
        // every enabled readout count and both orders on the actual weights.
        constexpr uint8_t directions[] = {1, 0, 1, 0};
        std::vector<std::vector<int32_t>> prompts(rows);
        std::vector<float> solo(rows * w.hidden), packed(solo.size());
        uint32_t seed = 307;
        for (int i = 0; i < rows; ++i) {
            prompts[i].resize(lengths[i]);
            for (auto &id : prompts[i]) {
                seed = seed * 1664525u + 1013904223u;
                id = int32_t(seed % w.vocab);
            }
            forward(prompts[i].data(), lengths.data() + i, directions + i, 1, solo.data() + i * w.hidden);
        }
        for (float v : solo) if (!std::isfinite(v)) return false;
        for (int n = 2; n <= rows; ++n) {
            for (bool reverse : {false, true}) {
                std::vector<int32_t> tokens, lens;
                std::vector<uint8_t> flags;
                for (int i = 0; i < n; ++i) {
                    int j = reverse ? n - 1 - i : i;
                    tokens.insert(tokens.end(), prompts[j].begin(), prompts[j].end());
                    lens.push_back(lengths[j]);
                    flags.push_back(directions[j]);
                }
                forward(tokens.data(), lens.data(), flags.data(), n, packed.data());
                for (int i = 0; i < n; ++i) {
                    int j = reverse ? n - 1 - i : i;
                    if (std::memcmp(packed.data() + i * w.hidden, solo.data() + j * w.hidden,
                                    w.hidden * sizeof(float))) return false;
                }
            }
        }
        return true;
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
        int prepared = -1;
        // GPU kernel selection is shape-dependent. Keep each prompt's
        // standalone attention geometry and the same prefill column count.
        for (int b = 0; b < n;) {
            int rows = 1, used = lens[b], length = bucket(used);
            while (rows < cuda_rows && b + rows < n && used + lens[b + rows] <= cuda_tile)
                used += lens[b + rows++];
            while (rows < vk_rows && length >= 64 && length % 32 == 0 && b + rows < n &&
                   (rows + 1) * length <= std::min(capacity, edge::max_prompt) &&
                   bucket(lens[b + rows]) == length)
                used += lens[b + rows++];
            // ggml's AMX buffers index a distinct weight plane per stream.
            // Both AMX prefill paths multiply all input rows together.
            // Mapped readout weights still use one GEMV per stream.
            const bool packed_bf16 = w.bf16 && w.buffers.empty() && length % 32 == 0;
            while (!gpu && (pool.isa != "AMX_INT8" || packed_bf16) &&
                   length < 512 && rows < edge::max_readouts && b + rows < n &&
                   (rows + 1) * length <= std::min(capacity, edge::max_causal) &&
                   bucket(lens[b + rows]) == length)
                used += lens[b + rows++];
            if (!current || current->length != length || current->batch != rows) {
                current.reset();
                auto next = std::make_unique<edge::Graph>(w, gpu.get(), length, rows);
                if (w.vk_inputs.size()) w.vk_inputs.bind(*next);
                if (!ggml_gallocr_alloc_graph(alloc.get(), next->graph))
                    throw std::runtime_error("cannot allocate edge graph");
                current = std::move(next);
            }
            // Only a second full group is guaranteed to have this same shape.
            const bool prefetch = w.vk_inputs.size() && rows == 4 && b + 2 * rows <= n &&
                current->embeddings->ne[1] == 2 * rows * length && current->ple->ne[1] == 2 * rows * length &&
                std::all_of(lens + b + rows, lens + b + 2 * rows, [&](int len) { return bucket(len) == length; });
            prepared = current->run(w, gpu ? gpu.get() : cpu.get(), tokens, lens + b, two_way + b, out,
                                    prepared, prefetch);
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
