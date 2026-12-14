#include "model.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <unordered_set>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace edge {

Mapping::Mapping(const char *path) {
#ifdef _WIN32
    const auto name = std::filesystem::u8path(path);
    auto file = CreateFileW(name.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error(std::string("cannot open GGUF: ") + path);
    LARGE_INTEGER bytes{};
    if (GetFileType(file) != FILE_TYPE_DISK || !GetFileSizeEx(file, &bytes) || bytes.QuadPart < 24 ||
        uint64_t(bytes.QuadPart) > SIZE_MAX) {
        CloseHandle(file);
        throw std::runtime_error("expected a nonempty GGUF file");
    }
    size = size_t(bytes.QuadPart);
    auto mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (!mapping) throw std::runtime_error("cannot create GGUF mapping");
    data = static_cast<char *>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(mapping);
    if (!data) throw std::runtime_error("cannot map GGUF");
#else
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(std::string("cannot open GGUF: ") + path);
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 24) {
        close(fd);
        throw std::runtime_error("expected a nonempty GGUF file");
    }
    size = st.st_size;
    data = static_cast<char *>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (data == MAP_FAILED) throw std::runtime_error("cannot map GGUF");
#endif
}

Mapping::~Mapping() {
#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    munmap(data, size);
#endif
}

Weights::Weights(const char *path) : file(path) {
    ggml_context *ctx = nullptr;
    gguf_context_ptr meta(gguf_init_from_file(path, {true, &ctx}));
    tensors.reset(ctx);
    auto g = meta.get();
    if (!g || !ctx) throw std::runtime_error("cannot parse GGUF metadata");
    auto key = [&](const std::string &name, gguf_type type) {
        auto id = gguf_find_key(g, name.c_str());
        if (id < 0 || gguf_get_kv_type(g, id) != type)
            throw std::runtime_error("missing or invalid GGUF field: " + name);
        return id;
    };
    if (std::strcmp(gguf_get_val_str(g, key("general.architecture", GGUF_TYPE_STRING)), "gemma4"))
        throw std::runtime_error("expected a gemma4 GGUF");
    auto number = [&](std::string name, int maximum) {
        auto x = gguf_get_val_u32(g, key("gemma4." + name, GGUF_TYPE_UINT32));
        if (!x || x > uint32_t(maximum)) throw std::runtime_error("invalid gemma4." + name);
        return int(x);
    };
    auto scalar = [&](std::string name) {
        float x = gguf_get_val_f32(g, key("gemma4." + name, GGUF_TYPE_FLOAT32));
        if (!(x > 0) || !std::isfinite(x)) throw std::runtime_error("invalid gemma4." + name);
        return x;
    };
    int count = number("block_count", 128);
    if (count < 3) throw std::runtime_error("expected Gemma 4 with shared KV layers");
    last_kv = count - 1 - number("attention.shared_kv_layers", count - 2);
    hidden = number("embedding_length", 8192);
    ple = number("embedding_length_per_layer_input", 1024);
    heads = number("attention.head_count", 128);
    kv_heads = number("attention.head_count_kv", heads);
    if (heads % kv_heads) throw std::runtime_error("invalid grouped query head count");
    window = number("attention.sliding_window", 131072);
    eps = scalar("attention.layer_norm_rms_epsilon");
    base[0] = scalar("rope.freq_base");
    base[1] = scalar("rope.freq_base_swa");
    int width[] = {number("attention.key_length", 512), number("attention.key_length_swa", 512)};
    if (width[0] % 32 || width[1] % 32 ||
        width[0] != number("attention.value_length", 512) || width[1] != number("attention.value_length_swa", 512))
        throw std::runtime_error("unsupported attention dimensions");
    auto pattern = key("gemma4.attention.sliding_window_pattern", GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(g, pattern) != GGUF_TYPE_BOOL || gguf_get_arr_n(g, pattern) != size_t(count))
        throw std::runtime_error("invalid sliding window pattern");
    auto sliding = static_cast<const uint8_t *>(gguf_get_arr_data(g, pattern));

    host.reset(ggml_backend_cpu_buffer_from_ptr(file.data, file.size));
    if (!host) throw std::bad_alloc();
    ggml_backend_buffer_set_usage(host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto tensor = [&](const std::string &name, int cols, int64_t rows = 1) {
        std::string full = name + ".weight";
        auto t = ggml_get_tensor(ctx, full.c_str());
        if (!t || t->ne[0] != cols || t->ne[1] <= 0 || t->ne[1] > 1048576 ||
            (rows && t->ne[1] != rows) || t->ne[2] != 1 || t->ne[3] != 1 ||
            (rows == 1 && t->type != GGML_TYPE_F32) ||
            (t->type != GGML_TYPE_F32 && !ggml_get_type_traits(t->type)->to_float))
            throw std::runtime_error("missing or incompatible tensor: " + full);
        auto start = gguf_get_data_offset(g);
        auto offset = gguf_get_tensor_offset(g, gguf_find_tensor(g, full.c_str()));
        if (start > file.size || offset > file.size - start || ggml_nbytes(t) > file.size - start - offset)
            throw std::runtime_error("truncated GGUF tensor: " + full);
        t->data = file.data + start + offset;
        t->buffer = host.get();
        return t;
    };

    tokens = tensor("token_embd", hidden, 0);
    vocab = int(tokens->ne[1]);
    head = ggml_get_tensor(ctx, "output.weight") ? tensor("output", hidden, vocab) : tokens;
    per_layer = tensor("per_layer_token_embd", ple * count, vocab);
    projection = tensor("per_layer_model_proj", hidden, ple * count);
    proj_norm = tensor("per_layer_proj_norm", ple);
    output_norm = tensor("output_norm", hidden);
    freqs = tensor("rope_freqs", width[0] / 2);
    bool have_kv[2]{};
    for (int i = 0; i < count; ++i) {
        Layer l{};
        l.sliding = sliding[i];
        l.width = width[l.sliding];
        auto prefix = "blk." + std::to_string(i) + ".";
        l.attn_norm = tensor(prefix + "attn_norm", hidden);
        l.q = tensor(prefix + "attn_q", hidden, heads * l.width);
        l.q_norm = tensor(prefix + "attn_q_norm", l.width);
        if (i <= last_kv) {
            l.k = tensor(prefix + "attn_k", hidden, kv_heads * l.width);
            l.k_norm = tensor(prefix + "attn_k_norm", l.width);
            l.v = tensor(prefix + "attn_v", hidden, kv_heads * l.width);
            have_kv[l.sliding] = true;
        } else if (!have_kv[l.sliding]) {
            throw std::runtime_error("shared layer has no matching keys and values");
        }
        l.output = tensor(prefix + "attn_output", heads * l.width, hidden);
        l.post_attn = tensor(prefix + "post_attention_norm", hidden);
        l.ffn_norm = tensor(prefix + "ffn_norm", hidden);
        l.gate = tensor(prefix + "ffn_gate", hidden, 0);
        l.up = tensor(prefix + "ffn_up", hidden, l.gate->ne[1]);
        l.down = tensor(prefix + "ffn_down", int(l.gate->ne[1]), hidden);
        l.post_ffn = tensor(prefix + "post_ffw_norm", hidden);
        l.inp_gate = tensor(prefix + "inp_gate", hidden, ple);
        l.proj = tensor(prefix + "proj", ple, hidden);
        l.post_norm = tensor(prefix + "post_norm", hidden);
        l.scale = tensor(prefix + "layer_output_scale", 1);
        layers.push_back(l);
    }
}

// One allocation per buffer type, with the original GGUF tensors retained as
// the graph's weight handles. The vocab tables never enter a device buffer.
void Weights::place(ggml_backend_t gpu, const CpuPool &pool, size_t limit) {
    std::unordered_set<Tensor> prefill;
    auto transformer = [&](Tensor t) { return t->data && t != tokens && t != per_layer && t != head; };
    if (!gpu) {
        const char *env = std::getenv("BASAL_EDGE_PREFILL");
        std::string opt = env && *env ? env : "auto";
        const bool automatic = opt == "auto";
        const bool amx = (automatic || opt == "amx-bf16" || opt == "amx-w8a16") &&
                         pool.isa == "AMX_INT8" && Bf16::available();
        std::string reason = "amx-unavailable";
        if (automatic || opt == "amx-w8a16") {
            bool q8 = false;
            if (amx) {
                reason.clear();
                // Inspect every matrix, including the readout layers. A late
                // K-quant disqualifies a file even if prefill is entirely Q8.
                for (auto t = ggml_get_first_tensor(tensors.get()); t; t = ggml_get_next_tensor(tensors.get(), t)) {
                    if (!transformer(t) || t->ne[1] <= 1) continue;
                    if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) continue;
                    if (t->type != GGML_TYPE_Q8_0) {
                        reason = "other-matrix-type";
                        break;
                    }
                    if (!ggml_is_matrix(t) || !ggml_is_contiguous(t) || t->ne[0] % 32 || t->ne[1] % 32) {
                        reason = "unaligned-q8";
                        break;
                    }
                    q8 = true;
                }
                if (q8 && reason.empty() && !Bf16::w8_available()) reason = "avx512-bf16-unavailable";
            }
            if (!automatic && (!reason.empty() || !q8))
                throw std::runtime_error("amx-w8a16 requires usable AMX, AVX512-BF16 and aligned Q8_0 "
                                         "transformer matrices with only F16 or BF16 alongside them");
            if (reason.empty()) {
                opt = q8 ? "amx-w8a16" : "amx-bf16";
                reason = q8 ? "amx+q8_0" : "amx+f16/bf16";
            } else {
                opt = "ggml";
            }
        }
        if (opt == "avx2-f16") {
            if (!Avx2F16::available())
                throw std::runtime_error("avx2-f16 requires AVX2, FMA and F16C");
            avx2 = std::make_unique<Avx2F16>();
            packed += " AVX2_F16";
        } else if (opt == "amx-bf16" || opt == "amx-w8a16") {
            if (!amx)
                throw std::runtime_error("amx-bf16 requires a usable AMX-BF16 CPU backend");
            bf16 = std::make_unique<Bf16>(opt == "amx-w8a16");
            packed += bf16->w8 ? " AMX_BF16 W8A16" : " AMX_BF16";
        } else if (opt != "ggml") {
            throw std::invalid_argument("unknown BASAL_EDGE_PREFILL: " + opt);
        }
        packed += " prefill=" + opt + (automatic ? "(auto)" : "(explicit)");
        if (automatic) packed += " reason=" + reason;
    }
    if (avx2 || bf16) {
        prefill.insert(projection);
        for (int i = 0; i <= last_kv; ++i) {
            auto &l = layers[i];
            prefill.insert({l.k, l.v});
            if (i < last_kv)
                prefill.insert({l.q, l.output, l.gate, l.up, l.down, l.inp_gate, l.proj});
        }
        if (avx2) {
            for (auto t : prefill) {
                if (t->type != GGML_TYPE_F16)
                    throw std::runtime_error("avx2-f16 requires F16 prefill weights");
            }
        }
    }
    std::map<ggml_backend_buffer_type_t, std::vector<Tensor>> groups;
    for (auto t = ggml_get_first_tensor(tensors.get()); t; t = ggml_get_next_tensor(tensors.get(), t)) {
        if (!transformer(t)) continue;
        if (prefill.count(t)) {
            if (avx2) avx2->prepare(t);
            else bf16->prepare(t);
            continue;
        }
        // W8A16 uses the mapped rows directly for FP32 readout GEMVs.
        if (bf16 && bf16->w8) continue;
        auto type = gpu ? ggml_backend_get_default_buffer_type(gpu) : pool.packed_type(t);
        if (type) groups[type].push_back(t);
    }
    for (auto &[type, group] : groups) {
        // The ggml context allocator also supports splitting a large allocation
        // over several buffers when a Vulkan adapter limits their size.
        ggml_context_ptr temp(ggml_init({group.size() * ggml_tensor_overhead(), nullptr, true}));
        if (!temp) throw std::bad_alloc();
        for (auto t : group) ggml_dup_tensor(temp.get(), t);
        auto bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(temp.get(), type);
        if (gpu && bytes > limit)
            throw std::runtime_error("GPU budget too small for transformer weights (largest context is 0 tokens). "
                                     "Use a smaller GGUF");
        auto buf = ggml_backend_alloc_ctx_tensors_from_buft(temp.get(), type);
        if (!buf) throw std::runtime_error("cannot allocate transformer weights");
        buffers.emplace_back(buf);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
#ifdef __linux__
        // Request transparent huge pages for the page-aligned interior of
        // large packed CPU tensors before first touch. Never advise GPU VA.
        const auto page = uintptr_t(sysconf(_SC_PAGESIZE));
        auto advise = [page](void *ptr, size_t size, int hint) {
            auto start = reinterpret_cast<uintptr_t>(ptr);
            auto end = (start + size) / page * page;
            start = (start + page - 1) / page * page;
            if (start < end) madvise(reinterpret_cast<void *>(start), end - start, hint);
        };
        if (!gpu) advise(ggml_backend_buffer_get_base(buf), ggml_backend_buffer_get_size(buf), MADV_HUGEPAGE);
#endif
        if (gpu) device_bytes += ggml_backend_buffer_get_size(buf);
        else packed += std::string(" ") + ggml_backend_buft_name(type);
        auto dest = ggml_get_first_tensor(temp.get());
        for (auto t : group) {
            auto src = t->data;
            t->data = dest->data;
            t->buffer = dest->buffer;
            t->extra = dest->extra;
            ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t));
#ifdef __linux__
            // Drop this mapping's duplicate pages after repacking/upload.
            if (ggml_nbytes(t) >= 1024 * 1024) advise(src, ggml_nbytes(t), MADV_DONTNEED);
#endif
            dest = ggml_get_next_tensor(temp.get(), dest);
        }
    }
}

void gather(Tensor table, const int32_t *ids, int n, float *out) {
    auto decode = ggml_get_type_traits(table->type)->to_float;
    for (int i = 0; i < n; ++i) {
        auto row = static_cast<const char *>(table->data) + size_t(ids[i]) * table->nb[1];
        if (decode) decode(row, out, table->ne[0]);
        else std::memcpy(out, row, table->ne[0] * sizeof(float));
        out += table->ne[0];
    }
}

} // namespace edge
