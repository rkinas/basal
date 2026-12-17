#include "edge_dispatch.h"

using namespace edge;

constexpr auto halo = "AMD Radeon Graphics (RADV STRIX_HALO)";
static_assert(radeon_8060s(true, true, 40, halo));
static_assert(!radeon_8060s(false, true, 40, halo));
static_assert(!radeon_8060s(true, false, 40, halo));
static_assert(!radeon_8060s(true, true, 32, halo));
static_assert(!radeon_8060s(true, true, 16, halo));
static_assert(!radeon_8060s(true, true, 0, halo));
static_assert(!radeon_8060s(true, true, 40, "RADV STRIX_POINT"));

constexpr bool intel = avx512_allowed(true, "GenuineIntel", true);
constexpr bool zen5 = avx512_allowed(true, "AuthenticAMD", true);
constexpr bool no_bf16 = avx512_allowed(true, "AuthenticAMD", false);
static_assert(!intel && zen5 && !no_bf16);
static_assert(!avx512_allowed(true, "", true));
static_assert(avx512_allowed(false, "GenuineIntel", true));
static_assert(!avx512_allowed(false, "AuthenticAMD", false));

constexpr PrefillLayout f16{false, true, true}, q8{true, true, false};
static_assert(automatic_prefill(true, intel, true, f16).kernel == "amx-bf16");
static_assert(automatic_prefill(true, intel, true, q8).kernel == "amx-w8a16");
static_assert(automatic_prefill(false, intel, true, f16).kernel == "ggml");
static_assert(automatic_prefill(false, intel, true, q8).kernel == "avx2-w8a16");
static_assert(automatic_prefill(false, no_bf16, true, f16).kernel == "ggml");
static_assert(automatic_prefill(false, no_bf16, true, q8).kernel == "avx2-w8a16");
static_assert(automatic_prefill(false, zen5, true, f16).kernel == "avx512-bf16");
static_assert(automatic_prefill(false, zen5, true, q8).kernel == "avx512-w8a16");
static_assert(automatic_prefill(false, zen5, true, {true, false, false}).kernel == "avx2-w8a16");
static_assert(automatic_prefill(false, zen5, true, {false, false, true}).kernel == "avx2-f16");
static_assert(automatic_prefill(false, zen5, true, {false, false, false}).kernel == "ggml");
static_assert(automatic_prefill(false, zen5, false, {true, false, false}).kernel == "ggml");

int main() {}
