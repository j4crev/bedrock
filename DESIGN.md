# `bedrock` — Pure-AOT Toolkit for Compiled Native Languages

`bedrock` is a zero-C++-dependency, LLVM-powered **toolkit for compiled native languages**: a tiny, strictly verified SSA IR + language-author SDK (SSA builder, C-ABI struct/enum layout, incremental build/DWARF driver, JSON diagnostics) with opt-in data-oriented optimizations (SoA, fused streams, tail calls, regions). Developers and AI agents write only the frontend (lexer, parser, typechecker, lowering) and get peak LLVM native codegen via pure-Rust `.ll` text emission without linking C++ `libLLVM` or baking in a hidden runtime.

---

## 1. Design Goals & Scope Boundaries

### Goals
- **General-Purpose Compiled Native Languages:** Provide the full semantic foundation needed by modern compiled native languages (ownership/RAII, arenas/regions, manual memory, or deterministic atomic RC)—structs, tagged enums, pattern matching, generics (monomorphized by frontends), closures, static vtables, concurrency, and C FFI.
- **100% Pure AOT Native Binaries, Zero Hidden Runtime:** Instant startup (<1ms), tiny static executables or native libraries, deterministic performance, and no mandatory Bedrock runtime library (languages bring their own stdlib or call libc/OS APIs directly via `extern fn`).
- **Peak LLVM Codegen Without C++ Build Tax:** Standardize on a single **LLVM `.ll` text emitter** compiled and linked via `clang`—getting world-class `-O3` optimizations, ThinLTO, native AVX2/AVX-512/NEON SIMD, atomics, cross-compilation, and DWARF debug info while keeping `cargo build` 100% free of C++ `libLLVM` bindings. Fast dev iteration comes from `-O0` compilation paired with per-module incremental `.o` caching.
- **High-Level Data-Oriented Primitives (Opt-In):** Frontends can emit plain low-level SSA or opt into first-class Struct-of-Arrays (`soa`) tables, zero-buffer `stream` pipelines, portable wide SIMD, and guaranteed tail calls (`tail fn` / `tail_call_indirect`)—letting `bedrock-opt` stay focused on **high-level transforms LLVM cannot infer from raw pointers**.
- **Developer- & AI-Agent-Friendly:** Compact, canonical human-readable IR text format (`.brir`), a strict structural/type/dominance verifier run after every pass, structured machine-readable JSON diagnostics, and snapshot-testable transforms.

### Explicit Non-Goals
- **No Built-In Garbage Collector Machinery:** No GC safepoints, stack maps, write/read barriers, shadow stacks, or managed tracing heap in the IR or backend. (Nothing prevents a language from linking an external collector or building a VM via `extern fn` and `tail_call_indirect`, but Bedrock will not add complexity to support tracing GC.)
- **No Embedded Runtime JIT:** Pure AOT compilation first; REPL/JIT execution is out of scope for the core foundation.
- **No Multi-Backend Maintenance Tax:** One battle-tested backend (LLVM `.ll` → `clang`) avoids cross-backend ABI/tail-call drift and lets us avoid reinventing scalar optimizations LLVM already excels at. The `Backend` trait stays clean if a specialized backend is ever needed later.
- **No Prescribed Syntax or Type System:** Frontends own syntax, macros, type inference, trait/interface resolution, borrow checking, and monomorphization.
- **No Zero-Cost Exception Unwinding Runtime:** Error handling uses explicit multi-value returns (`(val, err)`) or trap-on-panic rather than DWARF unwinding tables.
- **No Bare-Metal / Kernel-Mode Codegen:** Bedrock targets hosted 64-bit little-endian user-space executables and libraries on Linux and macOS. Kernel/driver-specific machinery—such as freestanding/red-zone/soft-float code models, custom linker sections, `naked`/interrupt calling conventions, `asm goto`, relative relocations, kernel hardening/sanitizers, and 32-bit embedded targets—is intentionally out of scope to keep the IR and spec compact.
- **No C++ `libLLVM` Build Dependency:** LLVM integration stays pure-Rust `.ll` text emission paired with an external `clang` toolchain (LLVM 17+ opaque pointers), targeting **Linux and macOS** (`x86_64` and `aarch64`; Windows is out of scope).

---

## 2. Workspace Layout

```text
bedrock/
├── Cargo.toml
├── crates/
│   ├── bedrock-ir/        # Arena-indexed SSA IR, builder API, .brir parser/printer, strict verifier
│   ├── bedrock-opt/       # High-to-low lowering (SoA, stream fusion, regions, BCE, self-TCE) & cleanup passes
│   ├── bedrock-backend/   # Pure-Rust LLVM .ll emitter + clang compilation driver
│   ├── bedrock-sdk/       # Single-dependency Rust Language Author SDK (spans, diagnostics, interner, layout, C ABI, build driver)
│   ├── bedrock-capi/      # Embeddable C ABI static/shared library (`libbedrock` + `include/bedrock.h`) for non-Rust frontends
│   └── bedrock-cli/       # CLI tool (`check`, `opt`, `emit-ir`, `emit-llvm`, `build`, `run`, `spec`)
├── docs/
│   ├── brir-spec.md       # Canonical Bedrock IR (`.brir`) specification
│   └── lowering-guide.md  # Practical lowering cookbook for frontend authors & AI agents
└── examples/              # Standalone MiniLang compiler (`examples/minilang/`), .brir examples, and benchmarks (`examples/benchmarks/`)
```
