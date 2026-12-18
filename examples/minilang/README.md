# MiniLang (`minilangc`) — Standalone Language Built on Bedrock

A complete, standalone native compiler built on the single `bedrock-sdk` crate (zero `libLLVM` dependency).

## Language Features

- **Static types:** `i64`, `f64`, `bool`, user-defined `struct`s, and tagged `enum`s with payload fields
- **Control flow & locals:** mutable `let` bindings, `if`/`else`, `while`, `match` on tagged enums, and safe checked integer division (guarding both `/ 0` and `i64::MIN / -1`)
- **Generics:** monomorphized `fn name<T>(...)` lowered with `linkonce` linkage so multi-file builds deduplicate instantiations cleanly
- **Composite DWARF debugging (`-g`):** structs are registered via `LayoutEngine::declare_struct_debug_type` and bound with `add_debug_var_typed`, so `gdb`/`lldb` inspect struct fields directly alongside source line numbers
- **Multi-file incremental builds:** parallel compilation + content-hashed `.o` caching (`--cache-dir`) + ThinLTO (`--lto=thin`)
- **Zero-shim C FFI:** calls libc `printf` directly via `CExternFn::declare_variadic`

## Quick Start

```sh
cd examples/minilang

# Compile & run the geometry showcase (structs, tagged enums, match, generics, loops)
cargo run -- run programs/geometry.ml

# Inspect generated Bedrock IR or LLVM IR
cargo run -- build programs/geometry.ml --emit-ir
cargo run -- build programs/geometry.ml --emit-llvm -g -O0

# Build a native binary with composite DWARF debug info (-g)
cargo run -- build programs/geometry.ml -g -O0 -o /tmp/geometry
/tmp/geometry

# Multi-file build with incremental `.o` cache and linkonce generic deduplication
cargo run -- build programs/math_lib.ml programs/multi_main.ml --cache-dir /tmp/ml_cache -o /tmp/multi_demo
/tmp/multi_demo
```

## Architecture

| File | Responsibility |
|---|---|
| `src/lexer.rs` | Byte-spanned tokenizer integrated with `bedrock_sdk::SourceMap` |
| `src/ast.rs` | Compact AST for structs, enums, generics, statements, and expressions |
| `src/parser.rs` | Recursive-descent parser emitting spanned `bedrock_sdk::Diagnostic`s |
| `src/lower.rs` | Type-checking, generic monomorphization (`linkonce`), `LayoutEngine` + DWARF type registration, and `IrBuilder` lowering |
| `src/main.rs` | CLI driver (`run` / `build`, `-O0`/`-O2`/`-O3`, `-g`, `--lto=thin`, `--cache-dir`, `--emit-ir`, `--emit-llvm`) |
