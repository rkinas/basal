#pragma once

#include "ggml.h"

#include <cstdlib>
#include <memory>
#include <unordered_map>

namespace edge {

// CPU prefill only. prepare() takes a tensor from the read-only GGUF mapping.
// Keep that mapping for the small or unaligned batches handled by ggml.
class Bf16 {
public:
    static bool available();
    void prepare(ggml_tensor *weight);
    ggml_tensor *mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const;

private:
    using Panel = std::unique_ptr<ggml_bf16_t[], decltype(&std::free)>;
    std::unordered_map<ggml_tensor *, Panel> panels;
};

} // namespace edge
