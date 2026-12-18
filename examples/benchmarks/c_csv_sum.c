// C baseline: mmap byte-scanning CSV column aggregation (sum col 4 where col 3 >= 21).
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 1;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return 1;
    }
    size_t len = (size_t)st.st_size;
    uint64_t sum = 0;
    if (len > 0) {
        const uint8_t *p = (const uint8_t *)mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            close(fd);
            return 1;
        }
        const uint8_t *end = p + len;
        const uint8_t *cur = p;
        while (cur < end) {
            // Skip col 0 (id) and col 1 (region)
            while (cur < end && *cur != ',') cur++;
            if (cur < end) cur++;
            while (cur < end && *cur != ',') cur++;
            if (cur < end) cur++;

            uint64_t age = 0;
            while (cur < end && *cur >= '0' && *cur <= '9') {
                age = age * 10 + (uint64_t)(*cur - '0');
                cur++;
            }
            if (cur < end && *cur == ',') cur++;

            if (age >= 21) {
                uint64_t amt = 0;
                while (cur < end && *cur >= '0' && *cur <= '9') {
                    amt = amt * 10 + (uint64_t)(*cur - '0');
                    cur++;
                }
                sum += amt;
            }
            while (cur < end && *cur != '\n') cur++;
            if (cur < end) cur++;
        }
        munmap((void *)p, len);
    }
    close(fd);
    printf("%llu\n", (unsigned long long)sum);
    return 0;
}
