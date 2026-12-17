#pragma once

#include "ggml.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

#if (defined(__x86_64__) && !defined(_MSC_VER) && (__GNUC__ >= 11 || __clang_major__ >= 14)) || defined(EDGE_MSVC_BF16)
#include <immintrin.h>
#define EDGE_Q8_512 1
#ifdef _MSC_VER
#include <intrin.h>
#define EDGE_TARGET(features)
#else
#include <cpuid.h>
#define EDGE_TARGET(features) __attribute__((target(features)))
#endif
#endif

namespace edge::q8 {

// [N/16, K/32]. Exactly the size of 16 GGML Q8_0 blocks. One panel
// becomes one 16-row, 64-byte-per-row AMX or AVX-512 BF16 tile.
struct alignas(32) Panel {
    ggml_fp16_t d[16];
    int8_t qs[16][32]; // [K pair, N*2 + K parity]
};
static_assert(sizeof(Panel) == 16 * 34);

struct alignas(64) Tile {
    ggml_bf16_t rows[16][32];
};
static_assert(sizeof(Tile) == 1024);

// src starts on the first of 16 Q8_0 rows at the desired K block.
inline void pack(Panel &dst, const void *src, size_t row_stride) {
    for (int n = 0; n < 16; ++n) {
        auto b = static_cast<const char *>(src) + n * row_stride;
        std::memcpy(&dst.d[n], b, 2);
        for (int p = 0; p < 16; ++p)
            std::memcpy(&dst.qs[p][2 * n], b + 2 + 2 * p, 2);
    }
}

inline void reference(Tile &dst, const Panel &src) {
    float d[16], row[32];
    ggml_fp16_to_fp32_row(src.d, d, 16);
    for (int p = 0; p < 16; ++p) {
        for (int i = 0; i < 32; ++i) row[i] = src.qs[p][i] * d[i / 2];
        ggml_fp32_to_bf16_row(row, dst.rows[p], 32);
    }
}

#if EDGE_Q8_512
EDGE_TARGET("xsave")
inline bool available(bool vector_gemm = false) {
    // Both need OSXSAVE, AVX and XCR0 bits for XMM, YMM, opmask and ZMM.
    // Retain the AMX decoder's F16C and FMA checks. Vector prefill requires F, BW and VL.
    constexpr unsigned os = (1u << 27) | (1u << 28);
    const unsigned mask = os | (vector_gemm ? 0 : (1u << 29) | (1u << 12));
    const unsigned features = (1u << 16) | (vector_gemm ? (1u << 30) | (1u << 31) : 0);
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    if ((regs[2] & mask) != mask || (_xgetbv(0) & 0xe6) != 0xe6) return false;
    __cpuidex(regs, 7, 0);
    if (regs[0] < 1 || (regs[1] & features) != features) return false;
    __cpuidex(regs, 7, 1);
    return (regs[0] & (1u << 5)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & mask) == mask && (_xgetbv(0) & 0xe6) == 0xe6 &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & features) == features && a >= 1 &&
           __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 5));
#endif
}

// All finite half scales times int8 are exactly representable in FP32.
// The smallest nonzero result is 2^-24, so BF16 conversion never flushes
// a finite nonzero product to zero. Do not round the scale to BF16 first.
EDGE_TARGET("avx512f,avx512bf16")
inline void decode512(Tile *__restrict dst, const Panel *__restrict src, size_t count) {
    const auto lo = _mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
    const auto hi = _mm512_setr_epi32(8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15);
    const auto exp = _mm512_set1_epi32(0x7f800000);
    for (size_t t = 0; t < count; ++t) {
        auto d = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(src[t].d)));
        if (_mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(d), exp), exp)) {
            reference(dst[t], src[t]);
            continue;
        }
        auto dl = _mm512_permutexvar_ps(lo, d);
        auto dh = _mm512_permutexvar_ps(hi, d);
#ifndef _MSC_VER
#pragma GCC unroll 4
#endif
        for (int p = 0; p < 16; ++p) {
            const auto *q = reinterpret_cast<const __m128i *>(src[t].qs[p]);
            auto a = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(q)));
            auto b = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(q + 1)));
            auto y = _mm512_cvtne2ps_pbh(_mm512_mul_ps(b, dh), _mm512_mul_ps(a, dl));
            _mm512_store_si512(dst[t].rows[p], (__m512i) y);
        }
    }
}
#else
inline bool available() { return false; }
#endif

inline void decode(Tile *dst, const Panel *src, size_t count) {
#if EDGE_Q8_512
    static const bool avx512 = available();
    if (avx512) return decode512(dst, src, count);
#endif
    for (size_t i = 0; i < count; ++i) reference(dst[i], src[i]);
}

} // namespace edge::q8
