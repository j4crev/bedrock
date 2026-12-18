// C Array-of-Structs (AoS) baseline for the 10,000,000-row 6-field analytics benchmark.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint64_t age;
    uint64_t score;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
} User;

int main(void) {
    const size_t n = 10000000;
    User *users = (User *)malloc(n * sizeof(User));
    if (!users) return 1;

    for (size_t i = 0; i < n; i++) {
        uint64_t u = (uint64_t)i;
        uint64_t v0 = u * 3;
        uint64_t v1 = u * 7;
        users[i].age = u & 63;
        users[i].score = u + 1;
        users[i].p0 = v0;
        users[i].p1 = v1;
        users[i].p2 = u * 11;
        users[i].p3 = v0 ^ v1;
    }

    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        if (users[i].age >= 21) {
            sum += users[i].score;
        }
    }

    printf("%llu\n", (unsigned long long)sum);
    free(users);
    return 0;
}
