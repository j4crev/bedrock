# Zig Reference Frontend (`zlangc`)

A minimal, self-contained non-Rust language frontend written in **Zig 0.17+** targeting Bedrock. It demonstrates both recommended non-Rust integration paths:

1. **CLI-backed (`zlangc`):** pipes generated `.brir` over stdin `-` into `bedrock check - --diagnostics=json`, `bedrock build -`, and `bedrock run -` (no temp files).
2. **In-process `libbedrock` (`zlangc-embed`):** imports `bedrock.h` via `b.addTranslateC` and links `libbedrock.a` directly to call `bedrock_check` and `bedrock_build` with zero `bedrock` CLI subprocess.

## Language Features

- Functions (`fn name(a: i64, b: i64) -> i64 { ... }`) with recursion and forward calls
- Lexically scoped mutable locals (`let x = ...;`, `x = ...;`) lowered to `stack_alloc 8, align 8` + `[align=8]` loads/stores (promoted by LLVM `mem2reg`)
- Control flow (`if`/`else`, `while`, `return`) and comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`)
- Safe checked integer division and remainder (`/` and `%`) guarding both `/ 0` and `i64::MIN / -1` with `trap_if` + `@loc("file.zl":line:col)`
- Zero-shim C interop (`print(expr);` calling libc `printf` via `data unnamed_addr`)

## Quick Start

Requires **Zig 0.17+** and `bedrock` + `clang` 17+ on your `PATH` (or set `BEDROCK_BIN=/path/to/bedrock`).

### 1. CLI-backed compiler (`zlangc`)

```sh
cd examples/zig-frontend

# Run unit tests on the lexer, parser, and .brir emitter
zig build test

# Inspect generated Bedrock IR
zig build run -- emit programs/fib.zl

# Verify generated IR with structured JSON diagnostics
zig build run -- check programs/fib.zl

# Compile and run immediately
zig build run -- run programs/fib.zl

# Build a standalone native executable
zig build run -- build programs/fib.zl -o /tmp/fib
/tmp/fib
```

### 2. In-process `libbedrock` compiler (`zlangc-embed`)

First build `libbedrock.a` from the repo root (or install it into `~/.local` with `install.sh`):

```sh
# From repo root:
cargo build --release -p bedrock-capi --lib

# From examples/zig-frontend:
zig build embed
./zig-out/bin/zlangc-embed programs/fib.zl -o /tmp/fib_embed
/tmp/fib_embed
```

To link against a prebuilt `install.sh` installation instead of the repo build:

```sh
zig build embed \
  -Dbedrock_header="$HOME/.local/include/bedrock.h" \
  -Dbedrock_lib="$HOME/.local/lib/libbedrock.a"
```

## Architecture

| File | Responsibility |
| :--- | :--- |
| `src/compiler.zig` | Lexer, recursive-descent parser, `.brir` emitter (locals, checked div/rem, `@loc`), and unit tests |
| `src/main.zig` | `zlangc` CLI driver piping `.brir` to `bedrock check`/`build`/`run` over stdin `-` |
| `src/embed_main.zig` | `zlangc-embed` in-process driver calling `bedrock_check` and `bedrock_build` via `bedrock.h` |
| `build.zig` | Zig build script defining `zlangc`, `test`, and optional `embed` (`addTranslateC` + `libbedrock.a`) |
| `programs/fib.zl` | Sample program computing Fibonacci sums and Euclidean GCD |
