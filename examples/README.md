# Bedrock Examples

This directory contains three sets of examples covering the Rust SDK, raw `.brir` IR, and performance benchmarks:

## 1. Standalone Compiled Languages (`minilang/` & `zig-frontend/`)

- [`minilang/`](minilang/README.md) — A complete standalone Rust compiler (`minilangc`) built on `bedrock-sdk` with structs, composite DWARF debug info (`-g`), tagged enums and `match`, `linkonce` monomorphized generics, checked integer division, multi-file incremental `.o` builds, ThinLTO, and C FFI:
  ```sh
  cargo run --manifest-path examples/minilang/Cargo.toml -- run examples/minilang/programs/geometry.ml
  ```
- [`zig-frontend/`](zig-frontend/README.md) — A minimal non-Rust reference compiler (`zlangc` / `zlangc-embed`) written in Zig showing `.brir` emission, stdin `bedrock check`/`build`/`run`, and in-process `libbedrock.a` embedding via `bedrock.h`:
  ```sh
  cd examples/zig-frontend && zig build run -- run programs/fib.zl
  ```

## 2. Standalone `.brir` IR Programs

Run any of these directly with `bedrock run <file>` or inspect their optimization passes with `bedrock opt <file> --dump-passes`:

- **Newline-counting progression** (same `mmap` task written three ways to show scalar IR vs. High-IR auto-SIMD vs. manual wide SIMD):
  - [`count_newlines.brir`](count_newlines.brir) — Plain scalar loop over `mmap` bytes.
  - [`count_newlines_pipeline.brir`](count_newlines_pipeline.brir) — Declarative `stream_slice` + `stream_count_eq` automatically lowered to widened SIMD by `bedrock-opt`.
  - [`count_newlines_simd.brir`](count_newlines_simd.brir) — Hand-written portable wide-SIMD (`v64u8` / `v16u8`) scan.
- **High-IR data-oriented transforms:**
  - [`soa_analytics.brir`](soa_analytics.brir) — `soa` table with automatic dead-column elimination and disjoint alias-region annotations.
  - [`fused_pipeline.brir`](fused_pipeline.brir) — Multi-stage `stream_soa` → `stream_filter` → `stream_map` → `stream_reduce` fused into a single zero-allocation loop.
  - [`fast_grep.brir`](fast_grep.brir) — Literal line matcher using `mmap` and `stream_find_eq` (auto-SIMD + `ctz`).

## 3. Benchmarks (`benchmarks/`)

- [`benchmarks/`](benchmarks/README.md) — Full benchmark documentation and reproducible 8-workload performance suite (`python3 examples/benchmarks/run.py`) comparing Bedrock (`-O3 --cpu=native`) against equivalent C baselines compiled with the same `clang` (`-O3 -march=native` / `-mcpu=native`) and system CLI tools (`wc`, `grep`, `rg`, `awk`) — covering 256B/iter auto-SIMD byte scanning, SoA dead-column elimination, 64B SIMD delimiter-bitmask CSV parsing, `musttail` bytecode VM dispatch, and hardware-accelerated `bf16_dot` GEMM — plus full results and methodology for the third-party `bddicken/languages` suite.
