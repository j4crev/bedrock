// Hand-written C Struct-of-Arrays (SoA) baseline allocating only the 2 live columns
// (equivalent to what `bedrock-opt` derives automatically from `soa @Users`).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 10000000;
    uint64_t *restrict age = (uint64_t *)aligned_alloc(64, n * sizeof(uint64_t));
    uint64_t *restrict score = (uint64_t *)aligned_alloc(64, n * sizeof(uint64_t));
    if (!age || !score) return 1;

    for (size_t i = 0; i < n; i++) {
        uint64_t u = (uint64_t)i;
        age[i] = u & 63;
        score[i] = u + 1;
    }

    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        sum += (age[i] >= 21) ? score[i] : 0;
    }

    printf("%llu\n", (unsigned long long)sum);
    free(age);
    free(score);
    return 0;
}
