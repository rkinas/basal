#include "avx2.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <algorithm>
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
    if (weight->type != GGML_TYPE_F16 || !ggml_is_matrix(weight) || !ggml_is_contiguous(weight) ||
        n % 16 || panels.count(weight)) return;
    auto src = static_cast<const ggml_fp16_t *>(weight->data);
    std::unique_ptr<ggml_fp16_t[]> panel(new ggml_fp16_t[k * n]);
    // Transpose groups of 16 output channels, so each inner iteration
    // consumes two adjacent vectors without any gathers.
    for (int64_t j = 0; j < n; j += 16) {
        for (int64_t p = 0; p < k; ++p) {
            for (int r = 0; r < 16; ++r) panel[j * k + 16 * p + r] = src[(j + r) * k + p];
        }
    }
    panels.emplace(weight, std::move(panel));
#ifdef __linux__
    const auto page = uintptr_t(sysconf(_SC_PAGESIZE));
    const auto start = reinterpret_cast<uintptr_t>(src);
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

// Twelve independent accumulators fit alongside two F16C loads and one
// activation broadcast in the sixteen YMM registers available with AVX2.
template<int rows>
EDGE_AVX2 static inline void tile(const ggml_fp16_t *w, const float *x, float *out, int64_t k, int64_t n) {
    // Explicitly unroll initialization and stores too. Otherwise GCC 11
    // writes all accumulators to the stack on every inner iteration.
    __m256 acc[rows][2];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 6
#endif
    for (int r = 0; r < rows; ++r) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
    for (int64_t p = 0; p < k; ++p) {
        auto a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + 16 * p)));
        auto b = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + 16 * p + 8)));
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

EDGE_AVX2 static void matmul(ggml_tensor *dst, int ith, int nth, void *userdata) {
    auto src = dst->src[0];
    const auto k = src->ne[0], n = dst->ne[0], m = dst->ne[1];
    const auto first = n / 16 * ith / nth * 16;
    const auto last = n / 16 * (ith + 1) / nth * 16;
    auto x = static_cast<const float *>(src->data);
    auto weights = static_cast<const ggml_fp16_t *>(userdata);
    auto out = static_cast<float *>(dst->data);
    for (int64_t start = 0; start < m; start += 48) {
        const auto end = std::min(start + 48, m);
        for (auto j = first; j < last; j += 16) {
            auto w = weights + j * k;
            auto i = start;
            for (; i + 6 <= end; i += 6) tile<6>(w, x + i * k, out + i * n + j, k, n);
            for (; i + 2 <= end; i += 2) tile<2>(w, x + i * k, out + i * n + j, k, n);
            if (i < end) tile<1>(w, x + i * k, out + i * n + j, k, n);
        }
    }
}

ggml_tensor *Avx2F16::mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const {
    auto it = panels.find(weight);
    if (it == panels.end() || x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(x) || x->ne[0] != weight->ne[0] || x->ne[1] < 32) return nullptr;
    return ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, &x, 1,
                          matmul, GGML_N_TASKS_MAX, it->second.get());
}

} // namespace edge
#else
namespace edge {
bool Avx2F16::available() { return false; }
void Avx2F16::prepare(ggml_tensor *) {}
ggml_tensor *Avx2F16::mul(ggml_context *, ggml_tensor *, ggml_tensor *) const { return nullptr; }
} // namespace edge
#endif
