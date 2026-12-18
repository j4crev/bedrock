// C f32 MatVec baseline (16384 x 1024 x 20 iters) compiled with `clang -O3 -ffast-math`.
// Algorithmically identical to `bedrock_matvec.brir`: 4-row register blocking + 64-float periodic LUT init.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void matvec(const float *restrict w, const float *restrict q, float *restrict y, size_t rows, size_t dim) {
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float *restrict r0 = w + (r + 0) * dim;
        const float *restrict r1 = w + (r + 1) * dim;
        const float *restrict r2 = w + (r + 2) * dim;
        const float *restrict r3 = w + (r + 3) * dim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (size_t c = 0; c < dim; c++) {
            float qc = q[c];
            a0 += r0[c] * qc;
            a1 += r1[c] * qc;
            a2 += r2[c] * qc;
            a3 += r3[c] * qc;
        }
        y[r + 0] = a0;
        y[r + 1] = a1;
        y[r + 2] = a2;
        y[r + 3] = a3;
    }
    for (; r < rows; r++) {
        const float *restrict row = w + r * dim;
        float acc = 0.0f;
        for (size_t c = 0; c < dim; c++) {
            acc += row[c] * q[c];
        }
        y[r] = acc;
    }
}

int main(void) {
    const size_t rows = 16384;
    const size_t dim = 1024;

    float *w = (float *)aligned_alloc(64, rows * dim * sizeof(float));
    float *q = (float *)aligned_alloc(64, dim * sizeof(float));
    float *y = (float *)aligned_alloc(64, rows * sizeof(float));
    if (!w || !q || !y) return 1;

    // Periodic 64-float LUT matching `bedrock_matvec.brir`
    float lut[64] __attribute__((aligned(64)));
    for (size_t i = 0; i < 64; i++) {
        lut[i] = (float)(i & 31) * 0.03125f;
    }
    for (size_t r = 0; r < rows; r++) {
        float *row = w + r * dim;
        const float *pat = lut + (r & 31);
        for (size_t c = 0; c < dim; c += 32) {
            memcpy(row + c, pat, 32 * sizeof(float));
        }
    }
    for (size_t c = 0; c < dim; c++) {
        q[c] = (float)((c & 15) + 1) * 0.0625f;
    }

    for (int it = 0; it < 20; it++) {
        matvec(w, q, y, rows, dim);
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
