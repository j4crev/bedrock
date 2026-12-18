# bedrock

A toolkit for building and maintaining compiled native languages. Bedrock provides the compiler infrastructure you'd otherwise have to write yourself—whether you're starting a new language, taking an existing one native, or offloading backend plumbing so you can focus on your frontend.

- **Focus only on your frontend:** Bedrock handles SSA construction, struct/enum layout, DWARF debug info, and incremental builds in one Rust crate so you can ship your language much faster.
- **Get LLVM performance without the LLVM headache:** Compile to fast, standalone native binaries on Linux and macOS (with Thin/Full LTO, PGO, TBAA, loop hints, scalable SIMD, and inline asm) with zero C++ `libLLVM` build dependencies and zero hidden runtime overhead.
- **Go beyond what LLVM can infer:** Built-in IR primitives give your language high-level speed and safety without writing custom optimization passes yourself.
- **Interop with C out of the box:** Call and export real C libraries—including structs, unions, and variadics—without writing C wrapper shims.
- **Debug and iterate faster:** A compact, readable IR with strict verification and actionable JSON diagnostics catches lowering mistakes immediately instead of failing deep in native codegen.

## Installation

Bedrock targets **Linux and macOS** (`x86_64` and `aarch64`) and requires `clang` on your `PATH`.

### CLI & `libbedrock` (C static/shared library + header)

```sh
curl -fsSL https://raw.githubusercontent.com/j4crev/bedrock/main/install.sh | sh
```

This downloads the prebuilt release archive for your platform (`bedrock` CLI, `libbedrock.a`/`.so`/`.dylib`, and `bedrock.h`). If you already have Cargo, you can also install just the CLI with `cargo install bedrock-cli`.

### Rust library

For Rust-hosted language frontends, add the single `bedrock-sdk` crate:

```sh
cargo add bedrock-sdk
```

## Getting Started

Pick the integration that matches the language your compiler frontend is written in:

### 1. Rust frontend

Walk your typed AST and build IR directly in Rust with `ModuleBuilder` / `IrBuilder` (plus `SsaBuilder`, `LayoutEngine`, and `c_abi` when you need locals, structs/enums, or C FFI), then compile and link in-process:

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

Or invoke the **`bedrock` CLI** directly (from a file or stdin `-`):

```sh
bedrock run hello.brir                  # compile & run immediately
bedrock build hello.brir -o hello       # build a standalone native executable
./hello
```

### 3. Debugging & inspecting IR (`bedrock` CLI)

Useful for any frontend when developing or debugging lowering:

```sh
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
