#include "avx2.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace edge {

#ifndef _MSC_VER
__attribute__((target("xsave"))) static bool ymm_enabled() {
    return (_xgetbv(0) & 6) == 6;
}
#endif

bool Avx2F16::available() {
    // FMA, OSXSAVE, AVX and F16C. The OS must preserve both XMM and YMM.
    constexpr unsigned mask = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    if ((regs[2] & mask) != mask || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & mask) == mask && ymm_enabled() &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 5));
#endif
}

void Avx2F16::prepare(ggml_tensor *weight) {
    const auto k = weight->ne[0], n = weight->ne[1];
    if (!valid_layout(weight, true)) return;
    if (w8 && weight->type == GGML_TYPE_Q8_0) {
        if (compressed.count(weight)) return;
        auto src = static_cast<const int8_t *>(weight->data);
        std::unique_ptr<Avx2Q8Panel[]> panel(new Avx2Q8Panel[(n / 16) * (k / 32)]);
        auto next = panel.get();
        for (int64_t j = 0; j < n; j += 16) {
            for (int64_t b = 0; b < k / 32; ++b, ++next) {
                for (int r = 0; r < 16; ++r) {
                    auto q = src + (j + r) * weight->nb[1] + b * 34;
                    std::memcpy(next->d + r, q, 2);
                    for (int p = 0; p < 32; ++p) next->qs[p][r] = q[p + 2];
                }
            }
        }
        compressed.emplace(weight, std::move(panel));
    } else {
        if ((!w8 && weight->type != GGML_TYPE_F16) || panels.count(weight)) return;
        auto src = static_cast<const char *>(weight->data);
        std::unique_ptr<uint16_t[]> panel(new uint16_t[k * n]);
        // Keep the original F16 or BF16 bits. Transpose 16 channels at a
        // time so each inner iteration consumes two adjacent vectors.
        for (int64_t j = 0; j < n; j += 16) {
            for (int64_t p = 0; p < k; ++p) {
                for (int r = 0; r < 16; ++r)
                    std::memcpy(&panel[j * k + 16 * p + r], src + 2 * ((j + r) * k + p), 2);
            }
        }
        panels.emplace(weight, std::move(panel));
    }
#ifdef __linux__
    const auto page = uintptr_t(sysconf(_SC_PAGESIZE));
    const auto start = reinterpret_cast<uintptr_t>(weight->data);
    const auto first = (start + page - 1) / page * page;
    const auto end = (start + ggml_nbytes(weight)) / page * page;
    if (end > first) madvise(reinterpret_cast<void *>(first), end - first, MADV_DONTNEED);
#endif
}

#if defined(__GNUC__) || defined(__clang__)
#define EDGE_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define EDGE_AVX2
#endif

template<bool bf16>
EDGE_AVX2 static inline __m256 widen(const uint16_t *w) {
    auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w));
    if constexpr (bf16)
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    return _mm256_cvtph_ps(bits);
}

// Twelve independent accumulators fit alongside two weight vectors and one
// activation broadcast in the sixteen YMM registers available with AVX2.
template<int rows, bool bf16>
EDGE_AVX2 static inline void tile(const uint16_t *w, const float *x, float *out, int64_t k, int64_t n) {
    // Explicitly unroll initialization and stores too. Otherwise GCC 11
    // writes all accumulators to the stack on every inner iteration.
    __m256 acc[rows][2];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 6
#endif
    for (int r = 0; r < rows; ++r) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
    for (int64_t p = 0; p < k; ++p) {
        auto a = widen<bf16>(w + 16 * p);
        auto b = widen<bf16>(w + 16 * p + 8);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 6
#endif
        for (int r = 0; r < rows; ++r) {
            auto v = _mm256_broadcast_ss(x + r * k + p);
            acc[r][0] = _mm256_fmadd_ps(v, a, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(v, b, acc[r][1]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 6
#endif
    for (int r = 0; r < rows; ++r) {
        _mm256_storeu_ps(out + r * n, acc[r][0]);
        _mm256_storeu_ps(out + r * n + 8, acc[r][1]);
    }
}

template<bool bf16>
EDGE_AVX2 static void matmul(ggml_tensor *dst, int ith, int nth, void *userdata) {
    auto src = dst->src[0];
    const auto k = src->ne[0], n = dst->ne[0], m = dst->ne[1];
    const auto first = n / 16 * ith / nth * 16;
    const auto last = n / 16 * (ith + 1) / nth * 16;
    auto x = static_cast<const float *>(src->data);
    auto weights = static_cast<const uint16_t *>(userdata);
    auto out = static_cast<float *>(dst->data);
    for (int64_t start = 0; start < m; start += 48) {
        const auto end = std::min(start + 48, m);
        for (auto j = first; j < last; j += 16) {
            auto w = weights + j * k;
            auto i = start;
            for (; i + 6 <= end; i += 6) tile<6, bf16>(w, x + i * k, out + i * n + j, k, n);
            for (; i + 2 <= end; i += 2) tile<2, bf16>(w, x + i * k, out + i * n + j, k, n);
            if (i < end) tile<1, bf16>(w, x + i * k, out + i * n + j, k, n);
        }
    }
}

EDGE_AVX2 static inline __m256 dequant8(const int8_t *q, __m256 d) {
    auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), d);
}

// Each signed byte times its original binary16 scale fits exactly in FP32.
EDGE_AVX2 static inline void decode(float *__restrict dst, const Avx2Q8Panel *__restrict w, int count) {
    for (int b = 0; b < count / 32; ++b) {
        auto d = reinterpret_cast<const __m128i *>(w[b].d);
        auto lo = _mm256_cvtph_ps(_mm_load_si128(d));
        auto hi = _mm256_cvtph_ps(_mm_load_si128(d + 1));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (int p = 0; p < 32; ++p) {
            auto q = w[b].qs[p];
            _mm256_store_ps(dst + p * 16, dequant8(q, lo));
            _mm256_store_ps(dst + p * 16 + 8, dequant8(q + 8, hi));
        }
        dst += 32 * 16;
    }
}

// Carry sums as FP32 across strips. Each output sees the same sequence of
// FMAs regardless of alignment, thread count or the number of prompt rows.
template<int rows>
EDGE_AVX2 static inline void w8_tile(const float *w, const float *x, float *out, int64_t ldx, int64_t n,
                                     int count, bool first) {
    __m256 acc[rows][2];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 6
#endif
    for (int r = 0; r < rows; ++r) {
        acc[r][0] = first ? _mm256_setzero_ps() : _mm256_loadu_ps(out + r * n);
        acc[r][1] = first ? _mm256_setzero_ps() : _mm256_loadu_ps(out + r * n + 8);
    }
    for (int p = 0; p < count; ++p) {
        auto a = _mm256_load_ps(w + 16 * p);
        auto b = _mm256_load_ps(w + 16 * p + 8);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 6
#endif
        for (int r = 0; r < rows; ++r) {
            auto v = _mm256_broadcast_ss(x + r * ldx + p);
            acc[r][0] = _mm256_fmadd_ps(v, a, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(v, b, acc[r][1]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 6
#endif
    for (int r = 0; r < rows; ++r) {
        _mm256_storeu_ps(out + r * n, acc[r][0]);
        _mm256_storeu_ps(out + r * n + 8, acc[r][1]);
    }
}

EDGE_AVX2 static void w8_matmul(ggml_tensor *dst, int ith, int nth, void *userdata) {
    auto x = dst->src[0];
    const auto k = x->ne[0], n = dst->ne[0], m = dst->ne[1];
    const auto ldx = int64_t(x->nb[1] / sizeof(float));
    const auto first = n / 16 * ith / nth, last = n / 16 * (ith + 1) / nth;
    if (first == last) return;
    auto weights = static_cast<const Avx2Q8Panel *>(userdata);
    // 16 KiB per worker, leaving room in L1 for the six active input rows.
    // Each 16-column strip is decoded once, then reused across 48-row groups.
    constexpr int strip = 256;
    alignas(64) float decoded[strip * 16];
    for (int64_t p = 0; p < k; p += strip) {
        const int count = int(std::min<int64_t>(k - p, strip));
        auto a = static_cast<const float *>(x->data) + p;
        for (auto block = first; block < last; ++block) {
            decode(decoded, weights + block * (k / 32) + p / 32, count);
            auto c = static_cast<float *>(dst->data) + block * 16;
            for (int64_t start = 0; start < m; start += 48) {
                const auto end = std::min(start + 48, m);
                auto i = start;
                for (; i + 6 <= end; i += 6)
                    w8_tile<6>(decoded, a + i * ldx, c + i * n, ldx, n, count, p == 0);
                for (; i + 2 <= end; i += 2)
                    w8_tile<2>(decoded, a + i * ldx, c + i * n, ldx, n, count, p == 0);
                if (i < end)
                    w8_tile<1>(decoded, a + i * ldx, c + i * n, ldx, n, count, p == 0);
            }
        }
    }
}

EDGE_AVX2 static inline float reduce8(__m256 sum) {
    auto half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    auto pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, _MM_SHUFFLE(1,1,1,1))));
}

// Readouts keep GGUF row order and never allocate a panel. Share each
// dequantized vector between two prompts without changing the reduction.
template<int rows>
EDGE_AVX2 static inline void readout(const int8_t *w, const float *x, float *out, int64_t ldx, int64_t n, int64_t k) {
    __m256 acc[rows][4]{};
    for (int64_t p = 0; p < k; p += 32, w += 34) {
        uint16_t scale;
        std::memcpy(&scale, w, 2);
        auto d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(scale)));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (int v = 0; v < 4; ++v) {
            auto q = dequant8(w + 2 + 8 * v, d);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
            for (int r = 0; r < rows; ++r) {
                auto a = _mm256_loadu_ps(x + r * ldx + p + 8 * v);
                acc[r][v] = _mm256_fmadd_ps(q, a, acc[r][v]);
            }
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
    for (int r = 0; r < rows; ++r) {
        auto lo = _mm256_add_ps(acc[r][0], acc[r][2]);
        auto hi = _mm256_add_ps(acc[r][1], acc[r][3]);
        out[r * n] = reduce8(_mm256_add_ps(lo, hi));
    }
}

EDGE_AVX2 static void w8_gemv(ggml_tensor *dst, int ith, int nth, void *userdata) {
    auto x = dst->src[0];
    const auto k = x->ne[0], n = dst->ne[0], m = dst->ne[1];
    const auto ldx = int64_t(x->nb[1] / sizeof(float));
    auto weight = static_cast<const ggml_tensor *>(userdata);
    auto a = static_cast<const float *>(x->data);
    for (auto j = n * ith / nth; j < n * (ith + 1) / nth; ++j) {
        auto w = static_cast<const int8_t *>(weight->data) + j * weight->nb[1];
        auto c = static_cast<float *>(dst->data) + j;
        int64_t i = 0;
        for (; i + 2 <= m; i += 2) readout<2>(w, a + i * ldx, c + i * n, ldx, n, k);
        if (i < m) readout<1>(w, a + i * ldx, c + i * n, ldx, n, k);
    }
}

ggml_tensor *Avx2F16::mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const {
    if (w8 && weight->type == GGML_TYPE_Q8_0) {
        const auto k = x->ne[0], m = x->ne[1], n = weight->ne[1];
        if (k <= 0 || m <= 0 || n <= 0 || k % 32 || k != weight->ne[0] || x->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(x) || !ggml_is_matrix(weight) || weight->nb[0] != 34 ||
            weight->nb[1] < size_t(k / 32) * 34 || x->nb[0] != sizeof(float) ||
            x->nb[1] % sizeof(float) || x->nb[1] / sizeof(float) < size_t(k)) return nullptr;
        auto it = compressed.find(weight);
        if (it == compressed.end())
            return ggml_custom_4d(c, GGML_TYPE_F32, n, m, 1, 1, &x, 1, w8_gemv, GGML_N_TASKS_MAX, weight);
        return ggml_custom_4d(c, GGML_TYPE_F32, n, m, 1, 1, &x, 1, w8_matmul, GGML_N_TASKS_MAX, it->second.get());
    }
    auto it = panels.find(weight);
    if (it == panels.end() || x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(x) || x->ne[0] != weight->ne[0] || x->ne[1] < (w8 ? 1 : 32)) return nullptr;
    auto kernel = weight->type == GGML_TYPE_BF16 ? matmul<true> : matmul<false>;
    return ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, &x, 1,
                          kernel, GGML_N_TASKS_MAX, it->second.get());
}

} // namespace edge
#else
namespace edge {
bool Avx2F16::available() { return false; }
void Avx2F16::prepare(ggml_tensor *) {}
ggml_tensor *Avx2F16::mul(ggml_context *, ggml_tensor *, ggml_tensor *) const { return nullptr; }
} // namespace edge
#endif
