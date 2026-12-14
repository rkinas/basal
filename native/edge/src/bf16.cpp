#include "bf16.h"

#if defined(__linux__) && defined(__x86_64__) && (__GNUC__ >= 11 || __clang_major__ >= 14)

#include <cpuid.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace edge {

bool Bf16::available() {
    unsigned a, b, c, d;
    constexpr unsigned features = (1u << 24) | (1u << 22); // AMX_TILE and AMX_BF16
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_OSXSAVE) ||
        !__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & features) != features) return false;
    // Older Linux headers may not define ARCH_REQ_XCOMP_PERM or XTILEDATA.
    return syscall(SYS_arch_prctl, 0x1023, 18UL) == 0;
}

void Bf16::prepare(ggml_tensor *weight) {
    const auto k = weight->ne[0], n = weight->ne[1];
    if (!ggml_is_matrix(weight) || !ggml_is_contiguous(weight) || k % 32 || n % 32 ||
        (weight->type != GGML_TYPE_F16 && weight->type != GGML_TYPE_BF16 && weight->type != GGML_TYPE_Q8_0) ||
        panels.count(weight)) return;

    Panel data(static_cast<ggml_bf16_t *>(std::aligned_alloc(64, ggml_nelements(weight) * sizeof(ggml_bf16_t))),
               &std::free);
    if (!data) throw std::bad_alloc();
    auto decode = ggml_get_type_traits(weight->type)->to_float;
    std::vector<float> fp32(k);
    std::vector<ggml_bf16_t> row(k);
    // [N/16, K/2, 16, 2]. One 64-byte row holds two K values for 16 outputs.
    for (int64_t j = 0; j < n; ++j) {
        decode(static_cast<const char *>(weight->data) + j * weight->nb[1], fp32.data(), k);
        ggml_fp32_to_bf16_row(fp32.data(), row.data(), k);
        auto out = data.get() + (j / 16) * 16 * k + (j % 16) * 2;
        for (int64_t i = 0; i < k; i += 2) {
            out[16 * i]     = row[i];
            out[16 * i + 1] = row[i + 1];
        }
    }
    panels.emplace(weight, std::move(data));
    // Release complete pages of the original read-only GGUF mapping.
    const auto page = uintptr_t(sysconf(_SC_PAGESIZE));
    const auto src = reinterpret_cast<uintptr_t>(weight->data);
    const auto first = (src + page - 1) / page * page;
    const auto end = (src + ggml_nbytes(weight)) / page * page;
    if (end > first) madvise(reinterpret_cast<void *>(first), end - first, MADV_DONTNEED);
}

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

ggml_tensor *Bf16::mul(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) const {
    auto it = panels.find(weight);
    if (it == panels.end() || x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) ||
        x->ne[0] != weight->ne[0] || x->ne[1] < 32 || x->ne[1] % 32) return nullptr;
    auto a = ggml_cast(c, x, GGML_TYPE_BF16);
    return ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, &a, 1,
                          matmul, GGML_N_TASKS_MAX, it->second.get());
}

} // namespace edge
#else
namespace edge {

bool Bf16::available() { return false; }
void Bf16::prepare(ggml_tensor *) {}
ggml_tensor *Bf16::mul(ggml_context *, ggml_tensor *, ggml_tensor *) const { return nullptr; }

} // namespace edge
#endif
