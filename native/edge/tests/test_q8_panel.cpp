#include "bf16.h"
#include "q8_panel.h"
#include <cstdio>

namespace q8 = edge::q8;

// Keep Intel's existing auto path even on machines with AVX-512 BF16.
static_assert(edge::Bf16::allow_avx512(true, "AuthenticAMD"));
static_assert(!edge::Bf16::allow_avx512(true, "GenuineIntel"));
static_assert(!edge::Bf16::allow_avx512(true, ""));
static_assert(edge::Bf16::allow_avx512(false, "GenuineIntel"));
static_assert(edge::Bf16::allow_avx512(false, "AuthenticAMD"));

struct Block {
    uint16_t scale;
    int8_t qs[32];
};
static_assert(sizeof(Block) == 34);

int main() {
    // Each of the 16 rows has eight blocks. Rotate all 256 signed bytes
    // to check lane indexing, all half scales and all rounding boundaries.
    constexpr int count = 8;
    Block input[16][count];
    q8::Panel panel[count];
    q8::Tile tile[count];
    auto fp32 = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    uint64_t checked = 0;
    for (int base = 0; base < 65536; base += 16) {
        for (int j = 0; j < 16; ++j) {
            for (int b = 0; b < count; ++b) {
                input[j][b].scale = uint16_t(base + j);
                for (int i = 0; i < 32; ++i) input[j][b].qs[i] = int8_t(((b * 32 + i + 13 * j) & 255) - 128);
            }
        }
        for (int b = 0; b < count; ++b) {
            q8::pack(panel[b], &input[0][b], sizeof(input[0]));
        }
        q8::decode(tile, panel, count);
        for (int j = 0; j < 16; ++j) {
            float row[32 * count];
            ggml_bf16_t ref[32 * count];
            fp32(input[j], row, 32 * count);
            ggml_fp32_to_bf16_row(row, ref, 32 * count);
            for (int i = 0; i < 32 * count; ++i) {
                int b = i / 32, p = (i % 32) / 2, col = 2 * j + i % 2;
                auto got = tile[b].rows[p][col].bits;
                if (got != ref[i].bits) {
                    std::printf("scale=%04x index=%d ref=%04x decoded=%04x\n",
                                base + j, i, ref[i].bits, got);
                    return 1;
                }
                ++checked;
            }
        }
    }
    std::printf("%llu pairs exact, AVX512BF16=%d, panel=%zu bytes, tile=%zu bytes\n",
                (unsigned long long)checked, int(q8::available()), sizeof(q8::Panel), sizeof(q8::Tile));
}
