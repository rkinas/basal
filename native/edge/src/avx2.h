#pragma once

#include "ggml.h"
#include <memory>
#include <unordered_map>

namespace edge {

// One panel holds exactly 16 Q8_0 blocks. Each K step reads the signed
// weights for 16 adjacent output channels, sharing the same scale vectors.
struct alignas(32) Avx2Q8Panel {
    ggml_fp16_t d[16];
    int8_t qs[32][16];
};
static_assert(sizeof(Avx2Q8Panel) == 16 * 34);

// Both panel layouts permute the mapped data without rounding. W8 mode
// accepts F16 and BF16 alongside Q8_0 and keeps activations in FP32.
class Avx2F16 {
public:
    explicit Avx2F16(bool w8 = false) : w8(w8) {}
    static bool available();
    // Only the prefill panels group outputs in 16s. Mapped readout GEMVs
    // can start and end at any output channel.
    static bool valid_layout(const ggml_tensor *weight, bool prefill) {
        const auto k = weight->ne[0], n = weight->ne[1];
        if (k <= 0 || n <= 0 || (prefill && n % 16) || !ggml_is_matrix(weight) ||
            !ggml_is_contiguous(weight)) return false;
        if (weight->type == GGML_TYPE_Q8_0)
            return k % 32 == 0 && weight->nb[0] == 34 && weight->nb[1] == size_t(k / 32) * 34;
        return weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_BF16;
    }
    const bool w8;
    void prepare(ggml_tensor *weight);
    ggml_tensor *mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const;

private:
    std::unordered_map<ggml_tensor *, std::unique_ptr<uint16_t[]>> panels;
    std::unordered_map<ggml_tensor *, std::unique_ptr<Avx2Q8Panel[]>> compressed;
};

} // namespace edge
