#pragma once

#include "ggml.h"

#include <cstdlib>
#include <memory>
#include <unordered_map>

namespace edge {

// Only prefill matrices are repacked. Readouts use the GGUF mapping.
class Bf16 {
public:
    explicit Bf16(bool w8 = false) : w8(w8) {}
    static bool available();
    static bool w8_available();
    const bool w8;
    void prepare(ggml_tensor *weight);
    ggml_tensor *mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const;

private:
    using Panel = std::unique_ptr<void, decltype(&std::free)>;
    std::unordered_map<ggml_tensor *, Panel> panels;
};

} // namespace edge
