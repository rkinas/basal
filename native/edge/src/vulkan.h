#pragma once

#include "ggml-cpp.h"

#include <memory>

namespace edge {

struct Graph;
struct Weights;

// Keep the imported host allocation alive until the last Vulkan use finishes.
// The backend uses synthetic device addresses, even for coherent memory.
struct VulkanInputs {
    static bool strix(ggml_backend_t gpu);
    bool reserve(ggml_backend_t gpu, const Graph &worst, size_t available);
    int plan_batches(ggml_backend_t gpu, const Weights &w, ggml_gallocr_t alloc,
                     size_t budget, Graph &worst, size_t &scratch) const;
    void bind(Graph &graph) const;
    void *host(const ggml_tensor *tensor) const;
    void gather(const Weights &w, const Graph &g, const int32_t *tokens, const int32_t *lens, int offset) const;
    ggml_status compute(ggml_backend_t gpu, const Weights &w, const Graph &g,
                        const int32_t *tokens, const int32_t *lens, int next) const;
    int rows(int padded) const { return padded <= capacity / 2 ? 2 * padded : padded; }
    size_t size() const { return buffer ? ggml_backend_buffer_get_size(buffer.get()) : 0; }

private:
    struct Release {
        void operator()(char *ptr) const;
    };
    std::unique_ptr<char, Release> memory;
    ggml_backend_buffer_ptr buffer;
    int capacity = 0;
};

} // namespace edge
