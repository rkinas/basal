#pragma once

#include "ggml.h"
#include <memory>
#include <unordered_map>

namespace edge {

// The panel is an exact permutation of the mapped F16 weights. Activations
// stay in fp32. Unpacked matrices and single rows keep ggml's normal path.
class Avx2F16 {
public:
    static bool available();
    void prepare(ggml_tensor *weight);
    ggml_tensor *mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const;

private:
    std::unordered_map<ggml_tensor *, std::unique_ptr<ggml_fp16_t[]>> panels;
};

} // namespace edge
