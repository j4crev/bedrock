// C f32 MatVec baseline (16384 x 1024 x 20 iters) compiled with `clang -O3 -ffast-math`.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void matvec(const float *restrict w, const float *restrict q, float *restrict y, size_t rows, size_t dim) {
    for (size_t r = 0; r < rows; r++) {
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

    for (size_t r = 0; r < rows; r++) {
        float *row = w + r * dim;
        for (size_t c = 0; c < dim; c++) {
            row[c] = (float)((r + c) & 31) * 0.03125f;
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
