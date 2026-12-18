// C baseline: mmap + byte scan counting newline bytes (0x0A).
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: c_scan <file>\n");
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("fstat");
        close(fd);
        return 1;
    }
    size_t len = (size_t)st.st_size;
    uint64_t count = 0;
    if (len > 0) {
        const uint8_t *buf = (const uint8_t *)mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (buf == MAP_FAILED) {
            perror("mmap");
            close(fd);
            return 1;
        }
        for (size_t i = 0; i < len; i++) {
            count += (buf[i] == '\n');
        }
        munmap((void *)buf, len);
    }
    close(fd);
    printf("%llu\n", (unsigned long long)count);
    return 0;
}
