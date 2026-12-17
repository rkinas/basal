#include "bf16.h"

#include "q8_panel.h"

#if EDGE_Q8_512
#include <algorithm>
#include <new>
#include <stdexcept>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace edge {

bool Bf16::available() {
#ifdef __linux__
    unsigned a, b, c, d;
    constexpr unsigned features = (1u << 24) | (1u << 22); // AMX_TILE and AMX_BF16
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_OSXSAVE) ||
        !__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & features) != features) return false;
    // Older Linux headers may not define ARCH_REQ_XCOMP_PERM or XTILEDATA.
    return syscall(SYS_arch_prctl, 0x1023, 18UL) == 0;
#else
    return false;
#endif
}

bool Bf16::w8_available() { return q8::available(); }
bool Bf16::avx512_available(bool automatic) {
    if (!q8::available(true)) return false;
    // CPUID leaf 0 returns the vendor in EBX, EDX, ECX order.
    unsigned vendor[3];
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    vendor[0] = regs[1];
    vendor[1] = regs[3];
    vendor[2] = regs[2];
#else
    unsigned max_leaf;
    __cpuid(0, max_leaf, vendor[0], vendor[2], vendor[1]);
#endif
    return allow_avx512(automatic, {reinterpret_cast<const char *>(vendor), sizeof(vendor)});
}

void Bf16::prepare(ggml_tensor *weight) {
    const auto k = weight->ne[0], n = weight->ne[1];
    if (!valid_panel(weight) ||
        (weight->type != GGML_TYPE_F16 && weight->type != GGML_TYPE_BF16 && weight->type != GGML_TYPE_Q8_0) ||
        panels.count(weight)) return;

    const bool compressed = w8 && weight->type == GGML_TYPE_Q8_0;
    const auto bytes = compressed ? ggml_nbytes(weight) : ggml_nelements(weight) * sizeof(ggml_bf16_t);
    Panel data(::operator new(bytes, std::align_val_t{64}),
               [](void *p) { ::operator delete(p, std::align_val_t{64}); });
    if (compressed) {
        auto dst = static_cast<q8::Panel *>(data.get());
        auto src = static_cast<const char *>(weight->data);
        for (int64_t j = 0; j < n; j += 16) {
            for (int64_t p = 0; p < k / 32; ++p)
                q8::pack(*dst++, src + j * weight->nb[1] + p * 34, weight->nb[1]);
        }
    } else {
        auto decode = ggml_get_type_traits(weight->type)->to_float;
        std::vector<float> fp32(k);
        std::vector<ggml_bf16_t> row(k);
        // [N/16, K/2, 16, 2]. One 64-byte row holds two K values for 16 outputs.
        for (int64_t j = 0; j < n; ++j) {
            decode(static_cast<const char *>(weight->data) + j * weight->nb[1], fp32.data(), k);
            ggml_fp32_to_bf16_row(fp32.data(), row.data(), k);
            auto out = static_cast<ggml_bf16_t *>(data.get()) + (j / 16) * 16 * k + (j % 16) * 2;
            for (int64_t i = 0; i < k; i += 2) {
                out[16 * i]     = row[i];
                out[16 * i + 1] = row[i + 1];
            }
        }
    }
    panels.emplace(weight, std::move(data));
#ifdef __linux__
    // Release complete pages of the original read-only GGUF mapping.
    const auto page = uintptr_t(sysconf(_SC_PAGESIZE));
    const auto src = reinterpret_cast<uintptr_t>(weight->data);
    const auto first = (src + page - 1) / page * page;
    const auto end = (src + ggml_nbytes(weight)) / page * page;
    if (end > first) madvise(reinterpret_cast<void *>(first), end - first, MADV_DONTNEED);
#endif
}

#ifdef __linux__
// All eight registers use 16 rows of 64 bytes. Four hold FP32 accumulators,
// two hold BF16 activation tiles, and two hold the interleaved weight pairs.
struct alignas(64) TileConfig {
    uint8_t palette = 1;
    uint8_t reserved[15]{};
    uint16_t bytes[16]{64, 64, 64, 64, 64, 64, 64, 64};
    uint8_t rows[16]{16, 16, 16, 16, 16, 16, 16, 16};
};

__attribute__((target("amx-tile,amx-bf16")))
static void matmul(ggml_tensor *dst, int ith, int nth, void *userdata) {
    auto x = dst->src[0];
    const auto k = x->ne[0], n = dst->ne[0], m = dst->ne[1];
    const auto blocks = (n / 32) * (m / 32);
    const auto begin = blocks * ith / nth, end = blocks * (ith + 1) / nth;
    if (begin == end) return;

    // ggml's AMX int8 kernel sets up its own tile shapes once per thread.
    // Preserve them across this op, including when both use the same pool.
    static constexpr TileConfig config{};
    alignas(64) uint8_t previous[64];
    _tile_storeconfig(previous);
    _tile_loadconfig(&config);
    for (auto block = begin; block < end; ++block) {
        // Reuse a pair of weight panels across consecutive token blocks.
        const auto i = block % (m / 32) * 32, j = block / (m / 32) * 32;
        const auto a = static_cast<const ggml_bf16_t *>(x->data) + i * k;
        const auto b = static_cast<const ggml_bf16_t *>(userdata) + j * k;
        auto c = static_cast<float *>(dst->data) + i * n + j;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (int64_t p = 0; p < k; p += 32) {
            _tile_loadd(4, a + p, 2 * k);
            _tile_loadd(6, b + 16 * p, 64);
            _tile_loadd(5, a + 16 * k + p, 2 * k);
            _tile_loadd(7, b + 16 * (k + p), 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        _tile_stored(0, c, 4 * n);
        _tile_stored(1, c + 16, 4 * n);
        _tile_stored(2, c + 16 * n, 4 * n);
        _tile_stored(3, c + 16 * n + 16, 4 * n);
    }
    _tile_loadconfig(previous);
}

__attribute__((target("amx-tile,amx-bf16,avx512f,avx512bf16")))
static void w8_matmul(ggml_tensor *dst, int ith, int nth, void *userdata) {
    const auto x = dst->src[0];
    const int64_t k = x->ne[0], n = dst->ne[0], m = dst->ne[1];
    const int64_t begin = n / 32 * ith / nth, end = n / 32 * (ith + 1) / nth;
    if (begin == end) return;
    // Decode 32 output columns by 512 weights (32 KiB) per worker.
    // Reuse across token rows before continuing the same FP32 sums.
    constexpr int strip = 512;
    static constexpr TileConfig config{};
    alignas(64) uint8_t previous[64];
    _tile_storeconfig(previous);
    _tile_loadconfig(&config);
    q8::Tile left[strip / 32], right[strip / 32];
    for (auto block = begin; block < end; ++block) {
        const auto weights = static_cast<const q8::Panel *>(userdata) + 2 * block * (k / 32);
        for (int64_t p = 0; p < k; p += strip) {
            const int count = int(std::min<int64_t>(k - p, strip) / 32);
            q8::decode512(left, weights + p / 32, count);
            q8::decode512(right, weights + k / 32 + p / 32, count);
            for (int64_t i = 0; i < m; i += 32) {
                auto a = static_cast<const ggml_bf16_t *>(x->data) + i * k + p;
                auto c = static_cast<float *>(dst->data) + i * n + 32 * block;
                if (p) {
                    _tile_loadd(0, c, 4 * n);
                    _tile_loadd(1, c + 16, 4 * n);
                    _tile_loadd(2, c + 16 * n, 4 * n);
                    _tile_loadd(3, c + 16 * n + 16, 4 * n);
                } else {
                    _tile_zero(0);
                    _tile_zero(1);
                    _tile_zero(2);
                    _tile_zero(3);
                }
                for (int t = 0; t < count; ++t) {
                    _tile_loadd(4, a + t * 32, 2 * k);
                    _tile_loadd(6, left[t].rows, 64);
                    _tile_loadd(5, a + 16 * k + t * 32, 2 * k);
                    _tile_loadd(7, right[t].rows, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
                _tile_stored(0, c, 4 * n);
                _tile_stored(1, c + 16, 4 * n);
                _tile_stored(2, c + 16 * n, 4 * n);
                _tile_stored(3, c + 16 * n + 16, 4 * n);
            }
        }
    }
    _tile_loadconfig(previous);
}

#endif
// Post-cut matrices retain GGUF row order. A dot touches only one 34-byte
// block at a time, keeping FP32 input and accumulation for every readout.
EDGE_TARGET("avx512f")
static void w8_gemv(ggml_tensor *dst, int ith, int nth, void *userdata) {
    auto x = dst->src[0];
    const auto k = x->ne[0], n = dst->ne[0], m = dst->ne[1];
    auto w = static_cast<const ggml_tensor *>(userdata);
    for (int64_t j = n * ith / nth; j < n * (ith + 1) / nth; ++j) {
        auto row = static_cast<const char *>(w->data) + j * w->nb[1];
        for (int64_t i = 0; i < m; ++i) {
            auto a = reinterpret_cast<const float *>(static_cast<const char *>(x->data) + i * x->nb[1]);
            auto lo = _mm512_setzero_ps(), hi = _mm512_setzero_ps();
            auto b = row;
            for (int64_t p = 0; p < k; p += 32, b += 34) {
                uint16_t scale;
                std::memcpy(&scale, b, 2);
                auto d = _mm512_cvtph_ps(_mm256_set1_epi16(short(scale)));
                auto q = reinterpret_cast<const __m128i *>(b + 2);
                auto q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q)));
                auto q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q + 1)));
                lo = _mm512_fmadd_ps(_mm512_mul_ps(q0, d), _mm512_loadu_ps(a + p), lo);
                hi = _mm512_fmadd_ps(_mm512_mul_ps(q1, d), _mm512_loadu_ps(a + p + 16), hi);
            }
            static_cast<float *>(dst->data)[i * n + j] = _mm512_reduce_add_ps(_mm512_add_ps(lo, hi));
        }
    }
}

ggml_tensor *Bf16::mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const {
    const bool compressed = w8 && weight->type == GGML_TYPE_Q8_0;
    if (x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || x->ne[0] != weight->ne[0] || x->nb[0] != sizeof(float)) {
        if (compressed) throw std::runtime_error("unsupported W8A16 activation layout");
        return nullptr;
    }
    auto it = panels.find(weight);
    const auto n = weight->ne[1], m = x->ne[1];
    if (it == panels.end()) {
        if (!compressed) return nullptr;
        return ggml_custom_4d(c, GGML_TYPE_F32, n, m, 1, 1, &x, 1,
                              w8_gemv, GGML_N_TASKS_MAX, weight);
    }
    if (isa == Isa::avx512) {
        auto a = ggml_cast(c, x, GGML_TYPE_BF16);
        return ggml_custom_4d(c, GGML_TYPE_F32, n, m, 1, 1, &a, 1,
                              compressed ? avx512_w8a16 : avx512_bf16, GGML_N_TASKS_MAX, it->second.get());
    }
#ifdef __linux__
    // A tiny prompt or a non-aligned capacity must not switch Q8 weights
    // back to a kernel that also quantizes the activations.
    const int extra = int((32 - m % 32) % 32);
    if (extra && !compressed) return nullptr;
    if (extra) x = ggml_pad(c, x, 0, extra, 0, 0);
    auto a = ggml_cast(c, x, GGML_TYPE_BF16);
    auto y = ggml_custom_4d(c, GGML_TYPE_F32, n, m + extra, 1, 1, &a, 1,
                            compressed ? w8_matmul : matmul, GGML_N_TASKS_MAX, it->second.get());
    return extra ? ggml_view_2d(c, y, n, m, y->nb[1], 0) : y;
#else
    return nullptr;
#endif
}

} // namespace edge
#else
namespace edge {

bool Bf16::available() { return false; }
bool Bf16::w8_available() { return false; }
bool Bf16::avx512_available(bool) { return false; }
void Bf16::prepare(ggml_tensor *) {}
ggml_tensor *Bf16::mul(ggml_context *, ggml_tensor *, ggml_tensor *) const { return nullptr; }

} // namespace edge
#endif
