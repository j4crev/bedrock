// Compute-bound bf16 GEMM baseline (`C = A @ B^T`, M=512, N=512, K=1024, 10 iters = 5.37 GFLOPs)
// Compiled with `clang -O3 -ffast-math -march=native` for head-to-head comparison against
// Bedrock's `bf16_dot` (`vdpbf16ps` / `bfdot`) kernel.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

__attribute__((noinline))
static void bf16_gemm(
    const uint16_t *__restrict__ a,
    const uint16_t *__restrict__ b,
    float *__restrict__ c,
    size_t m,
    size_t n,
    size_t k
) {
    for (size_t i = 0; i < m; i++) {
        const uint16_t *ar = a + i * k;
        float *cr = c + i * n;
        for (size_t j = 0; j < n; j++) {
            const uint16_t *br = b + j * k;
            float acc = 0.0f;
            for (size_t t = 0; t < k; t++) {
                acc += bf16_to_f32(ar[t]) * bf16_to_f32(br[t]);
            }
            cr[j] = acc;
        }
    }
}

int main(void) {
    const size_t M = 512, N = 512, K = 1024;
    uint16_t *a = aligned_alloc(64, M * K * sizeof(uint16_t));
    uint16_t *b = aligned_alloc(64, N * K * sizeof(uint16_t));
    float *c = aligned_alloc(64, M * N * sizeof(float));

    for (size_t idx = 0; idx < M * K; idx++) {
        a[idx] = ((idx & 3) == 0) ? 0x3f80u : 0x3f00u;
        b[idx] = ((idx & 3) == 1) ? 0x3f80u : 0x3f00u;
    }

    for (int it = 0; it < 10; it++) {
        bf16_gemm(a, b, c, M, N, K);
    }

    double sum = 0.0;
    for (size_t i = 0; i < M * N; i++) {
        sum += (double)c[i];
    }
    printf("%llu\n", (unsigned long long)sum);
    free(a);
    free(b);
    free(c);
    return 0;
}
