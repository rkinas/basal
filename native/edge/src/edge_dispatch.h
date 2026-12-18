#pragma once

#include <string_view>

namespace edge {

constexpr bool radeon_8060s(bool amd, bool integrated, unsigned compute_units, std::string_view name) {
    return amd && integrated && compute_units == 40 && name.find("RADV STRIX_HALO") != std::string_view::npos;
}

constexpr bool avx512_allowed(bool automatic, std::string_view vendor, bool bf16) {
    return bf16 && (!automatic || vendor == "AuthenticAMD");
}

struct PrefillLayout {
    bool q8 = false;
    bool panels32 = true;
    bool f16 = true;
};

struct PrefillChoice {
    std::string_view kernel;
    std::string_view reason;
};

// Called only after checking matrix types, Q8 block alignment and the common
// vector layout. A 16-output panel can still fit when a 32-output panel cannot.
constexpr PrefillChoice automatic_prefill(bool amx, bool avx512, bool avx2, PrefillLayout layout) {
    if (amx) {
        return layout.q8 ? PrefillChoice{"amx-w8a16", "amx+q8_0"} : PrefillChoice{"amx-bf16", "amx+f16/bf16"};
    }
    if (avx512 && layout.panels32) {
        return layout.q8 ? PrefillChoice{"avx512-w8a16", "avx512+q8_0"}
                         : PrefillChoice{"avx512-bf16", "avx512+f16/bf16"};
    }
    if (avx2 && layout.q8) return {"avx2-w8a16", "avx2+q8_0"};
    // Keep ordinary AVX2 auto dispatch on ggml for F16. Only an otherwise
    // eligible AVX-512 pack may fall back to the narrower F16 panels.
    if (avx512 && avx2 && layout.f16) return {"avx2-f16", "avx2+f16"};
    return {"ggml", avx512 ? "unsupported-layout" : "no-q8"};
}

} // namespace edge
