# bedrock

A toolkit for building and maintaining compiled native languages. Bedrock provides the compiler infrastructure you'd otherwise have to write yourself—whether you're starting a new language, taking an existing one native, or offloading backend plumbing so you can focus on your frontend.

- **Focus only on your frontend:** Bedrock handles SSA construction, struct/enum layout, DWARF debug info, and incremental builds in one Rust crate so you can ship your language much faster.
- **Get LLVM performance without the LLVM headache:** Compile to fast, standalone native binaries on Linux and macOS (with Thin/Full LTO, PGO, TBAA, loop hints, scalable SIMD, and inline asm) with zero C++ `libLLVM` build dependencies and zero hidden runtime overhead.
- **Go beyond what LLVM can infer:** Built-in IR primitives give your language high-level speed and safety without writing custom optimization passes yourself.
- **Interop with C out of the box:** Call and export real C libraries—including structs, unions, and variadics—without writing C wrapper shims.
- **Debug and iterate faster:** A compact, readable IR with strict verification and actionable JSON diagnostics catches lowering mistakes immediately instead of failing deep in native codegen.

## Benchmarks

Head-to-head against algorithmically identical C baselines compiled with the **same `clang` backend** (`-O3 -march=native`; Linux `x86_64`, AMD EPYC 9354P, `clang 19.1.7`, Bedrock `0.3.2`, best of 5):

| Benchmark | Bedrock (`-O3 --cpu=native`) | C Baseline (`clang -O3`) | Speedup vs C |
| :--- | ---: | ---: | ---: |
| **128 MB newline scan** (wide-SIMD / auto-SIMD) | 20.27 ms / 21.99 ms | 20.39 ms (`mmap` loop) | **1.01×** / 0.93× |
| **10M-row 6-field analytics** (auto SoA + dead-col elim) | 17.95 ms | 19.03 ms (manual SoA) / 63.50 ms (AoS) | **1.06×** / **3.54×** |
| **128 MB literal grep** (`stream_find_eq` + `ctz`) | 20.77 ms | 18.94 ms (`memchr`/`memcmp`) | 0.91× (**1.22×** vs `rg`) |
| **16384×1024 `f32` MatVec** (×20, 671M FLOPs) | 59.25 ms | 62.60 ms (4-row `-ffast-math`) | **1.06×** |
| **2.5M-row CSV column sum** (54.7 MB, 64B SIMD / scalar) | 21.56 ms / 36.46 ms | 41.83 ms (`mmap` scanner) | **1.94×** / **1.15×** (**19.3×** vs `awk`) |
| **50M-opcode bytecode VM** (`musttail` `tailcc`) | 25.94 ms | 28.22 ms (computed-goto) / 47.63 ms (`switch`) | **1.09×** / **1.84×** |
| **16384×1024 `bf16` MatVec** (×20, 671M FLOPs) | 21.69 ms | 22.17 ms (`-ffast-math`) | **1.02×** |
| **512×512×1024 `bf16` GEMM** (×10, 5.37 GFLOPs, `bf16_dot`) | 30.51 ms (176.0 GFLOP/s) | 152.65 ms (`-ffast-math`, 35.2 GFLOP/s) | **5.00×** |

See [examples/benchmarks/README.md](examples/benchmarks/README.md) for the full methodology, all baselines (`wc`, `grep`, `rg`, `awk`), portable vs. native breakdowns, and reproduce locally with `python3 examples/benchmarks/run.py`.

### Third-Party Suite ([`bddicken/languages`](https://github.com/bddicken/languages))

1:1 ports of the C reference benchmarks linked against the suite's shared `lib/c/benchmark.o` harness (portable `-O3`, same machine, `gcc 14.2.0` / `clang 19.1.7`, 2 s warmup + 10 s timed run; `hello-world`: 5 warmup + 50 runs):

| Benchmark | Bedrock (`-O3`) | C (`clang -O3`) | C (`gcc -O3`, official) | vs Clang / GCC |
| :--- | ---: | ---: | ---: | ---: |
| **hello-world** *(startup, mean)* | 0.77 ms | 0.75 ms | 0.79 ms | 0.97× / **1.03×** |
| **loops** *(input `40`, mean)* | 37.85 ms *(11.62 ms native)* | 160.98 ms | 160.95 ms | **4.25×** / **4.25×** |
| **fibonacci** *(input `37`, mean)* | 0.24 ms | 75.10 ms | 42.91 ms | **309×** / **176×** |
| **levenshtein** *(72 words, mean)* | 49.71 ms | 100.02 ms | 64.08 ms | **2.01×** / **1.29×** |

See [examples/benchmarks/README.md](examples/benchmarks/README.md#third-party-suite-bddickenlanguages) and [docs/optimizations.md](docs/optimizations.md) for the full breakdown of the Bedrock optimization passes behind these results (loop-invariant division strength reduction, bounded self-recursive inlining, and `--as-needed` link hygiene).

## Installation

Bedrock targets **Linux and macOS** (`x86_64` and `aarch64`) and requires `clang` 17+ on your `PATH`.

### CLI & `libbedrock` (C static/shared library + header)

```sh
curl -fsSL https://raw.githubusercontent.com/j4crev/bedrock/main/install.sh | sh
```

This downloads the prebuilt release archive for your platform (`bedrock` CLI, `libbedrock.a`/`.so`/`.dylib`, and `bedrock.h`) into `~/.local` by default. If you already have Cargo, you can also install just the CLI with `cargo install bedrock-cli`.

Verify your native toolchain (`clang`, linker, archiver, and optional `llvm-profdata`) with:

```sh
bedrock doctor
```

### Rust library

For Rust-hosted language frontends, add the single `bedrock-sdk` crate:

```sh
cargo add bedrock-sdk
```

## Getting Started

Pick the integration that matches the language your compiler frontend is written in:

### 1. Rust frontend

Walk your typed AST and build IR directly in Rust with `ModuleBuilder` / `IrBuilder` (using `IrBuilder`'s integrated SSA for locals via `declare_named_var`/`def_var`/`use_var`, plus `LayoutEngine` and `c_abi` when you need structs/enums or C FFI), then compile and link in-process:

```rust
use std::path::Path;
use bedrock_sdk::ir::{ModuleBuilder, Type};
use bedrock_sdk::{compile_and_link, compile_and_run_inherit, BuildConfig};

fn main() {
    let mut mb = ModuleBuilder::new();
    let msg = mb.intern_cstr("msg", "Hello from Bedrock!");
    let puts = mb.declare_extern("puts", vec![Type::Ptr], Type::I32);

    {
        let mut b = mb.begin_ir_builder("main", Type::I32);
        b.create_and_switch("entry");
        let p = b.data_addr(msg);
        b.call(puts, vec![p]);
        let zero = b.iconst(Type::I32, 0);
        b.ret(zero);
        b.finish().unwrap();
    }

    let module = mb.finish();
    let cfg = BuildConfig::default();

    // Optional: verify or inspect the generated .brir text in-process:
    module.verify().unwrap();
    let _ir_text = module.to_string();

    // Compile and run directly (or `compile_and_run_captured` for tests):
    compile_and_run_inherit(&module, &cfg, &[]).unwrap();

    // Or emit a standalone native executable:
    compile_and_link(&module, Path::new("hello"), &cfg).unwrap();
}
```

> `bedrock_sdk::ir` re-exports the entire `bedrock-ir` API (`ModuleBuilder`, `IrBuilder`, `Type`, `ValueId`, `FuncId`, `ExternId`, `Callee`, etc.), so Rust frontends only need the single `bedrock-sdk` dependency.

### 2. Non-Rust frontend

If your compiler is written in C, C++, Go, Zig, Python, Swift, or another language, lower your AST into Bedrock IR (`.brir`) text—for example:

```brir
data @msg = "Hello from Bedrock!\0"
extern fn @puts(ptr) -> i32

fn @main() -> i32 {
  entry:
    %p = data_addr @msg
    _ = call @puts(%p)
    %zero = iconst i32 0
    ret %zero
}
```

Then compile it either **in-process via `libbedrock`** (linking `libbedrock.a`/`.so`/`.dylib` with [crates/bedrock-capi/include/bedrock.h](crates/bedrock-capi/include/bedrock.h) so your users never need a separate `bedrock` binary):

```c
#include <stdio.h>
#include "bedrock.h"

int main(void) {
    /* In practice, your AST-lowering pass builds this .brir string buffer: */
    const char *ir_string =
        "data @msg = \"Hello from Bedrock!\\0\"\n"
        "extern fn @puts(ptr) -> i32\n"
        "fn @main() -> i32 {\n"
        "  entry:\n"
        "    %p = data_addr @msg\n"
        "    _ = call @puts(%p)\n"
        "    %zero = iconst i32 0\n"
        "    ret %zero\n"
        "}\n";

    BedrockModuleInput mod = { "hello.brir", ir_string, 0 };
    BedrockBuildOptions opts = bedrock_build_options_default();
    char *diag = NULL;

    if (bedrock_build(&mod, 1, "hello", &opts, NULL, &diag) != BEDROCK_OK) {
        fprintf(stderr, "%s\n", diag ? diag : "build failed");
        bedrock_string_free(diag);
        return 1;
    }
    return 0;
}
```

Compile and link `host.c` against `libbedrock.a` (or link dynamically with `-L"$HOME/.local/lib" -lbedrock`):

```sh
# Linux (omit -ldl on macOS)
clang -std=c99 host.c -I"$HOME/.local/include" "$HOME/.local/lib/libbedrock.a" -lpthread -ldl -lm -o my_compiler
./my_compiler && ./hello
```

> `bedrock.h` also exposes `bedrock_c_layout`, `bedrock_c_lower_sig`, `bedrock_c_emit_extern_wrapper`, and `bedrock_c_emit_export_wrapper` so non-Rust frontends get target-accurate struct/enum layouts and zero-shim C FFI wrappers without hand-coding SysV64/AAPCS64 ABI rules.

Or invoke the **`bedrock` CLI** directly (from a file or stdin `-`):

```sh
bedrock run hello.brir                  # compile & run immediately
bedrock build hello.brir -o hello       # build a standalone native executable
./hello
```

### 3. Debugging & inspecting IR (`bedrock` CLI)

Useful for any frontend when developing or debugging lowering:

```sh
bedrock doctor                                # verify clang, linker, archiver, and llvm-profdata
bedrock check hello.brir --diagnostics=json   # verify IR with structured diagnostics
bedrock opt hello.brir --dump-passes          # inspect IR after every optimization pass
bedrock emit-llvm hello.brir                  # inspect generated LLVM IR
bedrock spec                                  # print the full .brir specification
```

### Next Steps

- Explore the standalone [MiniLang compiler](examples/minilang/README.md) (`examples/minilang/`) — a complete native compiler built on `bedrock-sdk` with structs, composite DWARF debug info (`-g`), tagged enums/`match`, `linkonce` monomorphized generics, multi-file incremental builds, and C FFI:
  ```sh
  cargo run --manifest-path examples/minilang/Cargo.toml -- run examples/minilang/programs/geometry.ml
  ```
- Follow the lowering recipes in [docs/lowering-guide.md](docs/lowering-guide.md) (loops, structs, tagged enums, closures/vtables, slices, multi-module builds, optimization hints, Full LTO/PGO, scalable SIMD, and inline assembly).
- Read the full IR reference in [docs/brir-spec.md](docs/brir-spec.md) (or run `bedrock spec`).
- Explore the `.brir` programs in [examples/](examples/) for Struct-of-Arrays, fused streams, and SIMD pipelines.
