#pragma once
#include "basal_edge.h"
#include "avx2.h"
#include "bf16.h"
#include "cpu.h"
#include "ggml-cpp.h"

#include <array>
#include <string>
#include <vector>

namespace edge {

using Tensor = ggml_tensor *;
constexpr int max_prompt = 4096;
constexpr int max_causal = 8192;
constexpr int max_readouts = 64;

struct Mapping {
    explicit Mapping(const char *path);
    ~Mapping();
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    char *data;
    size_t size;
};

struct Layer {
    bool sliding;
    int width;
    Tensor attn_norm, q, q_norm, k, k_norm, v, output, post_attn;
    Tensor ffn_norm, gate, up, down, post_ffn;
    Tensor inp_gate, proj, post_norm, scale;
};

struct Weights {
    explicit Weights(const char *path);
    void place(ggml_backend_t gpu, const CpuPool &pool, size_t limit);

    Mapping file;
    ggml_context_ptr tensors;
    ggml_backend_buffer_ptr host;
    std::vector<ggml_backend_buffer_ptr> buffers;
    int hidden, vocab, heads, kv_heads, ple, window, last_kv;
    float eps, base[2];
    Tensor tokens, per_layer, head, projection, proj_norm, output_norm, freqs;
    std::vector<Layer> layers;
    std::unique_ptr<Bf16> bf16;
    std::unique_ptr<Avx2F16> avx2;
    size_t device_bytes = 0;
    bool vk_float_activations = false;
    std::string packed;
};

void gather(Tensor table, const int32_t *ids, int n, float *out);

// All operands except weights belong to a single reusable graph. Rows after
// the last KV projection have a second, smaller set of positions and masks.
struct Graph {
    Graph(const Weights &w, ggml_backend_t gpu, int length, int batch);
    void run(const Weights &w, ggml_backend_t backend, const int32_t *tokens, const int32_t *lens,
             const uint8_t *two_way, float *out);

    int length, batch;
    ggml_context_ptr ctx;
    ggml_cgraph *graph;
    Tensor ids = nullptr, embeddings = nullptr, ple = nullptr;
    Tensor read, pos[2], mask[2][2], result;
};

} // namespace edge
