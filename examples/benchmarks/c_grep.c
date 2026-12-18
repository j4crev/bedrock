// C baseline: mmap + memchr/memcmp literal line grep matching `fast_grep.brir`.
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    const char *pat = argv[1];
    size_t pat_len = strlen(pat);
    if (pat_len == 0) return 1;

    int fd = open(argv[2], O_RDONLY);
    if (fd < 0) return 1;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return 1;
    }
    size_t len = (size_t)st.st_size;
    if (len == 0) {
        close(fd);
        return 0;
    }
    const char *buf = (const char *)mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (buf == MAP_FAILED) {
        close(fd);
        return 1;
    }

    char out_buf[65536];
    size_t out_used = 0;
    const char *p = buf;
    const char *end = buf + len;
    const char first = pat[0];

    while (p < end) {
        const char *hit = (const char *)memchr(p, first, (size_t)(end - p));
        if (!hit) break;
        if ((size_t)(end - hit) >= pat_len && memcmp(hit, pat, pat_len) == 0) {
            const char *ls = hit;
            while (ls > buf && ls[-1] != '\n') ls--;
            const char *le = (const char *)memchr(hit + pat_len, '\n', (size_t)(end - (hit + pat_len)));
            le = le ? (le + 1) : end;
            size_t line_len = (size_t)(le - ls);
            if (line_len > sizeof(out_buf)) {
                if (out_used > 0) {
                    (void)!write(STDOUT_FILENO, out_buf, out_used);
                    out_used = 0;
                }
                (void)!write(STDOUT_FILENO, ls, line_len);
            } else {
                if (out_used + line_len > sizeof(out_buf)) {
                    (void)!write(STDOUT_FILENO, out_buf, out_used);
                    out_used = 0;
                }
                memcpy(out_buf + out_used, ls, line_len);
                out_used += line_len;
            }
            p = le;
        } else {
            p = hit + 1;
        }
    }
    if (out_used > 0) {
        (void)!write(STDOUT_FILENO, out_buf, out_used);
    }

    munmap((void *)buf, len);
    close(fd);
    return 0;
}
