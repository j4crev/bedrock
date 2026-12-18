// C bfloat16 (bf16) Embedding MatVec baseline (16384 x 1024 x 20 iters) compiled with `clang -O3 -ffast-math`.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return (uint16_t)((bits >> 16) | 0x0040U);
    }
    uint32_t lsb = (bits >> 16) & 1U;
    return (uint16_t)((bits + 0x7fffU + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void bf16_matvec(const uint16_t *restrict w, const float *restrict q, float *restrict y, size_t rows, size_t dim) {
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *restrict row = w + r * dim;
        float acc = 0.0f;
        for (size_t c = 0; c < dim; c++) {
            acc += bf16_to_f32(row[c]) * q[c];
        }
        y[r] = acc;
    }
}

int main(void) {
    const size_t rows = 16384;
    const size_t dim = 1024;

    uint16_t *w = (uint16_t *)aligned_alloc(64, rows * dim * sizeof(uint16_t));
    float *q = (float *)aligned_alloc(64, dim * sizeof(float));
    float *y = (float *)aligned_alloc(64, rows * sizeof(float));
    if (!w || !q || !y) return 1;

    // Periodic 64-entry bf16 LUT matching `bedrock_bf16_matvec.brir`
    uint16_t lut[64] __attribute__((aligned(64)));
    for (size_t i = 0; i < 64; i++) {
        lut[i] = f32_to_bf16((float)(i & 31) * 0.03125f);
    }
    for (size_t r = 0; r < rows; r++) {
        uint16_t *row = w + r * dim;
        const uint16_t *pat = lut + (r & 31);
        for (size_t c = 0; c < dim; c += 32) {
            memcpy(row + c, pat, 32 * sizeof(uint16_t));
        }
    }
    for (size_t c = 0; c < dim; c++) {
        q[c] = (float)((c & 15) + 1) * 0.0625f;
    }

    for (int it = 0; it < 20; it++) {
        bf16_matvec(w, q, y, rows, dim);
        __asm__ volatile("" : : "r"(y) : "memory");
    }

    float sum = 0.0f;
    for (size_t r = 0; r < rows; r++) {
        sum += y[r];
    }
    printf("%.6f\n", (double)(uint64_t)sum);

    free(w);
    free(q);
    free(y);
    return 0;
}
