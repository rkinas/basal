#pragma once

#include "ggml.h"

#include <memory>
#include <string_view>
#include <unordered_map>

namespace edge {

// Only prefill matrices are repacked. Readouts use the GGUF mapping.
class Bf16 {
public:
    enum class Isa { amx, avx512 };
    Bf16(Isa isa, bool w8) : isa(isa), w8(w8) {}
    static bool available();
    static bool w8_available();
    static bool avx512_available(bool automatic);
    static constexpr bool allow_avx512(bool automatic, std::string_view vendor) {
        return !automatic || vendor == "AuthenticAMD";
    }
    static bool valid_panel(const ggml_tensor *w) {
        return ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] % 32 == 0 && w->ne[1] % 32 == 0;
    }
    const Isa isa;
    const bool w8;
    void prepare(ggml_tensor *weight);
    ggml_tensor *mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const;

private:
    using Panel = std::unique_ptr<void, void (*)(void *)>;
    std::unordered_map<ggml_tensor *, Panel> panels;
};

// Both kernels consume the same panels as AMX.
void avx512_bf16(ggml_tensor *dst, int ith, int nth, void *userdata);
void avx512_w8a16(ggml_tensor *dst, int ith, int nth, void *userdata);

} // namespace edge
