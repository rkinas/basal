#include "bf16.h"
#include "q8_panel.h"

#if EDGE_Q8_512
#include <algorithm>
#include <cstring>

namespace edge {

#define EDGE_BF16 EDGE_TARGET("avx512f,avx512bw,avx512vl,avx512bf16")

// Each 64-byte load holds a pair of K values for 16 adjacent outputs.
// Share the activation broadcast across both halves of a 32-column tile.
// Keep the K order identical on partial rows and across prompt boundaries.
template<int rows>
EDGE_BF16 static inline void tile(const ggml_bf16_t *x, const void *left, const void *right,
                                  float *out, int64_t k, int64_t n, int count, bool first) {
    __m512 acc[rows][2];
#ifndef _MSC_VER
#pragma GCC unroll 8
#endif
    for (int r = 0; r < rows; ++r) {
        acc[r][0] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(out + r * n);
        acc[r][1] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(out + r * n + 16);
    }
    for (int p = 0; p < count; p += 2) {
        auto a = (__m512bh)_mm512_load_si512(static_cast<const char *>(left) + 32 * p);
        auto b = (__m512bh)_mm512_load_si512(static_cast<const char *>(right) + 32 * p);
#ifndef _MSC_VER
#pragma GCC unroll 8
#endif
        for (int r = 0; r < rows; ++r) {
            int pair;
            std::memcpy(&pair, x + r * k + p, sizeof(pair));
            auto v = (__m512bh)_mm512_set1_epi32(pair);
            acc[r][0] = _mm512_dpbf16_ps(acc[r][0], v, a);
            acc[r][1] = _mm512_dpbf16_ps(acc[r][1], v, b);
        }
    }
#ifndef _MSC_VER
#pragma GCC unroll 8
#endif
    for (int r = 0; r < rows; ++r) {
        _mm512_storeu_ps(out + r * n, acc[r][0]);
        _mm512_storeu_ps(out + r * n + 16, acc[r][1]);
    }
}

template<bool compressed>
EDGE_BF16 static void matmul(ggml_tensor *dst, int ith, int nth, void *userdata) {
    auto src = dst->src[0];
    auto x = static_cast<const ggml_bf16_t *>(src->data);
    auto y = static_cast<float *>(dst->data);
    const auto k = src->ne[0], n = dst->ne[0], m = dst->ne[1];
    // Keep a 32 KiB weight strip in L1 and a 256 KiB activation block
    // in L2. Split wide GEMMs by columns, sharing each activation block
    // across the cores of a CCD. Split rows too for narrow projections.
    constexpr int strip = 512, chunk = 256;
    const auto columns = n / 32;
    // The pinned ggml pool assigns the last CPU to thread zero. Restore
    // CPU order so each group of eight physical cores on Strix Halo stays
    // on one 32 MiB L3. Tiny jobs only use the first cores in the cpuset.
    ith = ith == 0 ? nth - 1 : ith - 1;
    const auto tiles = (m + 7) / 8;
    nth = int(std::min<int64_t>(nth, columns * tiles));
    if (ith >= nth) return;
    const auto groups = (nth + columns - 1) / columns;
    const auto group = ith * groups / nth;
    const auto begin = (group * nth + groups - 1) / groups;
    const auto end = ((group + 1) * nth + groups - 1) / groups;
    const auto first = columns * (ith - begin) / (end - begin);
    const auto last = columns * (ith - begin + 1) / (end - begin);
    const auto row = tiles * group / groups * 8;
    const auto limit = std::min(m, tiles * (group + 1) / groups * 8);
    q8::Tile decoded[compressed ? 2 * strip / 32 : 1];
    for (int64_t start = row; start < limit; start += chunk) {
        const auto stop = std::min(limit, start + chunk);
        for (int64_t p = 0; p < k; p += strip) {
            const int count = int(std::min<int64_t>(k - p, strip));
            for (auto block = first; block < last; ++block) {
                const void *left, *right;
                if constexpr (compressed) {
                    // Expand the two panels in vector registers once per
                    // row block. Only the original Q8 panels persist.
                    auto w = static_cast<const q8::Panel *>(userdata) + 2 * block * (k / 32) + p / 32;
                    q8::decode512(decoded, w, count / 32);
                    q8::decode512(decoded + strip / 32, w + k / 32, count / 32);
                    left = decoded;
                    right = decoded + strip / 32;
                } else {
                    auto w = static_cast<const ggml_bf16_t *>(userdata) + 32 * block * k + 16 * p;
                    left = w;
                    right = w + 16 * k;
                }
                auto a = x + p;
                auto c = y + block * 32;
                auto i = start;
                for (; i + 8 <= stop; i += 8)
                    tile<8>(a + i * k, left, right, c + i * n, k, n, count, p == 0);
                for (; i < stop; ++i)
                    tile<1>(a + i * k, left, right, c + i * n, k, n, count, p == 0);
            }
        }
    }
}

void avx512_bf16(ggml_tensor *dst, int ith, int nth, void *userdata) {
    matmul<false>(dst, ith, nth, userdata);
}

void avx512_w8a16(ggml_tensor *dst, int ith, int nth, void *userdata) {
    matmul<true>(dst, ith, nth, userdata);
}

} // namespace edge
#endif
