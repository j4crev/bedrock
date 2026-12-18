// C bytecode VM dispatch baseline (50,000,000 opcodes):
// Supports both standard `switch` dispatch (default) and computed-goto threaded dispatch (`--threaded`).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    OP_HALT = 0,
    OP_ADD_IMM = 1,
    OP_SUB_IMM = 2,
    OP_MUL_STEP = 3,
    OP_XOR_REG = 4,
    OP_SHIFT_MIX = 5,
    OP_DEC_LOOP = 6
};

__attribute__((noinline))
static uint64_t run_vm_switch(const uint8_t *code, uint64_t cnt) {
    size_t pc = 0;
    uint64_t acc = 1;
    uint64_t reg = 0x9e3779b97f4a7c15ULL;
    for (;;) {
        switch (code[pc]) {
            case OP_HALT:
                return acc;
            case OP_ADD_IMM:
                acc += code[pc + 1];
                pc += 2;
                break;
            case OP_SUB_IMM:
                acc -= code[pc + 1];
                pc += 2;
                break;
            case OP_MUL_STEP:
                acc = acc * 3 + reg;
                pc += 1;
                break;
            case OP_XOR_REG:
                acc ^= reg;
                pc += 1;
                break;
            case OP_SHIFT_MIX:
                reg ^= acc >> 7;
                acc += reg << 3;
                pc += 1;
                break;
            case OP_DEC_LOOP: {
                size_t target = code[pc + 1];
                cnt -= 1;
                pc = (cnt != 0) ? target : (pc + 2);
                break;
            }
            default:
                return acc;
        }
    }
}

__attribute__((noinline))
static uint64_t run_vm_threaded(const uint8_t *code, uint64_t cnt) {
    static const void *dispatch[] = {
        &&L_HALT, &&L_ADD_IMM, &&L_SUB_IMM, &&L_MUL_STEP,
        &&L_XOR_REG, &&L_SHIFT_MIX, &&L_DEC_LOOP
    };
    size_t pc = 0;
    uint64_t acc = 1;
    uint64_t reg = 0x9e3779b97f4a7c15ULL;
    goto *dispatch[code[pc]];

L_HALT:
    return acc;
L_ADD_IMM:
    acc += code[pc + 1];
    pc += 2;
    goto *dispatch[code[pc]];
L_SUB_IMM:
    acc -= code[pc + 1];
    pc += 2;
    goto *dispatch[code[pc]];
L_MUL_STEP:
    acc = acc * 3 + reg;
    pc += 1;
    goto *dispatch[code[pc]];
L_XOR_REG:
    acc ^= reg;
    pc += 1;
    goto *dispatch[code[pc]];
L_SHIFT_MIX:
    reg ^= acc >> 7;
    acc += reg << 3;
    pc += 1;
    goto *dispatch[code[pc]];
L_DEC_LOOP: {
    size_t target = code[pc + 1];
    cnt -= 1;
    pc = (cnt != 0) ? target : (pc + 2);
    goto *dispatch[code[pc]];
}
}

int main(int argc, char **argv) {
    uint8_t code[] = {
        OP_ADD_IMM, 13,
        OP_XOR_REG,
        OP_MUL_STEP,
        OP_SHIFT_MIX,
        OP_SUB_IMM, 7,
        OP_XOR_REG,
        OP_ADD_IMM, 29,
        OP_SHIFT_MIX,
        OP_MUL_STEP,
        OP_DEC_LOOP, 0,
        OP_HALT
    };
    volatile uint64_t iters = 5000000ULL;
    __asm__ volatile("" : : "r"(code) : "memory");
    int threaded = (argc > 1 && strcmp(argv[1], "--threaded") == 0);
    uint64_t res = threaded ? run_vm_threaded(code, iters) : run_vm_switch(code, iters);
    printf("%llu\n", (unsigned long long)res);
    return 0;
}
