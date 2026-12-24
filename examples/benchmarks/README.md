# Bedrock Benchmarks

Head-to-head benchmark suite comparing Bedrock (LLVM `-O3 --cpu=native`) against equivalent C baselines compiled with the **exact same `clang` backend** (`-O3 -march=native` on x86-64, `-O3 -mcpu=native` on ARM64) plus standard CLI tools (`wc`, `grep`, `rg`, `awk`), alongside results on the third-party [`bddicken/languages`](https://github.com/bddicken/languages) suite.

## Running

```sh
python3 examples/benchmarks/run.py
```

Requires `cargo` and `clang` 17+ on `PATH` (or `BEDROCK_CLANG`). Every benchmark runs 1 warmup followed by 5 timed iterations (reporting the best time) and asserts exact bit-for-bit output parity between Bedrock and every baseline.

## Test Environment

- **CPU:** AMD EPYC 9354P (4 vCPUs exposed; AVX-512F/BW/VL/VPOPCNTDQ + `avx512_bf16`)
- **OS / Arch:** Linux `x86_64`
- **Compilers:** Bedrock `0.3.1` (`main` @ `ddff8be`), `Debian clang 19.1.7`, `Debian gcc 14.2.0`
- **Cache / Measurement:** Warm page cache, best of 5 iterations for `run.py`; 2 s warmup + 10 s timed run (mean) for `bddicken/languages`

## Head-to-Head Suite Results (`examples/benchmarks/run.py`)

| # | Workload | Bedrock (`-O3 --cpu=native`) | C Baseline (`clang -O3 -march=native`) | CLI / Other Baselines | Bedrock vs C / CLI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **128.9 MB newline scan** | **20.27 ms** (6.67 GB/s, wide-SIMD)<br>21.99 ms (6.15 GB/s, auto-SIMD) | 20.39 ms (6.63 GB/s, `mmap` loop) | GNU `wc -l`: 22.00 ms (6.14 GB/s) | **1.01×** (wide-SIMD) · 0.93× (auto-SIMD)<br>**1.09×** / **1.00×** vs `wc -l` |
| 2 | **10M-row 6-field analytics** | **17.95 ms** (SoA + dead-col elim) | 19.03 ms (manual 2-col SoA)<br>63.50 ms (AoS struct array) | — | **1.06×** vs C SoA<br>**3.54×** vs C AoS |
| 3 | **128.0 MB literal grep** (2,300 hits) | **20.77 ms** (6.46 GB/s) | 18.94 ms (7.09 GB/s, `memchr`/`memcmp`) | `rg -F`: 25.24 ms (5.32 GB/s)<br>GNU `grep -F`: 46.66 ms (2.88 GB/s) | 0.91× vs C<br>**1.22×** vs `rg` · **2.25×** vs `grep` |
| 4 | **16384×1024 `f32` MatVec** (×20, 671M FLOPs) | **59.25 ms** (11.33 GFLOP/s) | 62.60 ms (10.72 GFLOP/s, 4-row `-ffast-math`) | — | **1.06×** |
| 5 | **2.5M-row CSV column sum** (54.7 MB) | **21.56 ms** (2.66 GB/s, 64B SIMD bitmask)<br>36.46 ms (1.57 GB/s, scalar) | 41.83 ms (1.37 GB/s, `mmap` scanner) | `awk -F,`: 416.03 ms (0.14 GB/s) | **1.94×** (SIMD) · **1.15×** (scalar) vs C<br>**19.3×** (SIMD) · **11.4×** (scalar) vs `awk` |
| 6 | **50M-opcode bytecode VM** | **25.94 ms** (1,927.7 Mops/s, `musttail`) | 28.22 ms (1,772.0 Mops/s, computed-goto)<br>47.63 ms (1,049.8 Mops/s, `switch`) | — | **1.09×** vs computed-goto<br>**1.84×** vs `switch` |
| 7 | **16384×1024 `bf16` MatVec** (×20, 671M FLOPs) | **21.69 ms** (30.94 GFLOP/s) | 22.17 ms (30.27 GFLOP/s, `-ffast-math`) | — | **1.02×** |
| 8 | **512×512×1024 `bf16` GEMM** (×10, 5.37 GFLOPs) | **30.51 ms** (175.96 GFLOP/s, `bf16_dot`) | 152.65 ms (35.17 GFLOP/s, `-ffast-math`) | — | **5.00×** |

### Portable vs. Hardware `bf16_dot` Breakdown (Benchmark 8)

The exact same `bedrock_bf16_gemm.brir` IR compiles across target tiers without source changes (see [`docs/optimizations.md`](../../docs/optimizations.md#4-portable-hardware-accelerated-bf16_dot-vdpbf16ps--bfdot)):

| Target / Build | Time | Throughput | Lowering |
| :--- | ---: | ---: | :--- |
| Bedrock `-O3 --cpu=native` (AVX-512 BF16) | **30.51 ms** | **175.96 GFLOP/s** | `@llvm.x86.avx512bf16.dpbf16ps.512` (`vdpbf16ps`) |
| Bedrock `-O3 --feature=+avx2 --feature=+fma` | **138.28 ms** | **38.83 GFLOP/s** | Bit-exact `<N x i32>` shift/mask + `fmul`/`fadd contract` (FMA) |
| C `clang -O3 -ffast-math -march=native` | 152.65 ms | 35.17 GFLOP/s | Scalar/SIMD `uint16_t` shift widen + FP32 FMA |
| Bedrock `-O3` (generic x86-64 SSE2 baseline) | 242.61 ms | 22.13 GFLOP/s | Bit-exact `<N x i32>` shift/mask + SSE2 FP32 mul/add |

## What Each Benchmark Measures

| # | Workload | Bedrock Source(s) | Baselines | Notes |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **128 MB newline scan** | `../count_newlines_pipeline.brir`, `../count_newlines_simd.brir` | `c_scan.c` (`mmap` byte loop), GNU `wc -l` | Compares Bedrock's 256B/iter auto-SIMD `stream_count_eq` and explicit `v64u8` SIMD against auto-vectorized C and `wc -l`. |
| 2 | **10M-row 6-field analytics** | `bedrock_soa_10m.brir` | `c_aos_10m.c` (AoS), `c_soa_10m.c` (manual 2-col SoA) | Demonstrates both the AoS→SoA memory-bandwidth win and parity between Bedrock's automatic `soa` + dead-column elimination and hand-written C SoA. |
| 3 | **128 MB literal grep** | `../fast_grep.brir` | `c_grep.c` (`mmap` + `memchr`/`memcmp`), GNU `grep -F`, `rg -F` | Compares `stream_find_eq` (256B/iter auto-SIMD + `ctz`) against `memchr`-based C and standard grep tools. |
| 4 | **16384×1024 `f32` MatVec (×20)** | `bedrock_matvec.brir` | `c_matvec.c` (`clang -O3 -ffast-math`) | Both `bedrock_matvec.brir` (`fma fast` / `vreduce_add fast`) and `c_matvec.c` enable fast-math contractions for an apples-to-apples comparison. |
| 5 | **2.5M-row CSV column sum** | `bedrock_csv_sum_simd.brir`, `bedrock_csv_sum.brir` | `c_csv_sum.c` (`mmap` byte scanner), `awk -F,` | Compares both a 64-byte SIMD delimiter-bitmask scanner (`v64u8` compare + `vbitmask` + `ctz` with overflow-safe bounds and shift-by-64 UB guards) and a zero-allocation scalar scanner against C and `awk`. |
| 6 | **50M-opcode bytecode VM** | `bedrock_vm_tailcall.brir` | `c_vm_dispatch.c` (`switch` and `--threaded` computed-goto) | Compares Bedrock's guaranteed `tail_call_indirect` (`musttail` `tailcc`) dispatch against both C `switch` and GCC/Clang computed-goto threading. |
| 7 | **16384×1024 `bf16` MatVec (×20)** | `bedrock_bf16_matvec.brir` | `c_bf16_matvec.c` (`clang -O3 -ffast-math`) | Memory-bandwidth-bound `bf16` widening (`bf16_to_f32` + `fma fast`) vs. C `uint16_t` shift widening under `-ffast-math`. |
| 8 | **512×512×1024 `bf16` GEMM (×10)** | `bedrock_bf16_gemm.brir` | `c_bf16_gemm.c` (`clang -O3 -ffast-math`) | Compute-bound `4×2` register-blocked `bf16` matrix multiply using Bedrock's portable `bf16_dot` instruction (lowering to hardware `vdpbf16ps` on AVX-512 BF16 / `bfdot` on ARMv8.6-A, with a bit-exact portable SIMD fallback elsewhere). |

## Third-Party Suite (`bddicken/languages`)

1:1 ports of the C reference benchmarks linked against the suite's shared `lib/c/benchmark.o` harness on the same machine (**AMD EPYC 9354P**, portable `-O3` with no `--cpu=native`, `Debian clang 19.1.7`, `Debian gcc 14.2.0`; `loops`/`fibonacci`/`levenshtein`: 2 s warmup + 10 s timed run; `hello-world`: 5 warmup + 50 timed invocations):

| Benchmark | Bedrock (`-O3`) | C (`clang -O3`) | C (`gcc -O3`, official) | vs Clang | vs GCC | Primary Driver |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **hello-world** *(startup, mean)* | **0.77 ms** | 0.75 ms | 0.79 ms | 0.97× | **1.03×** | `--as-needed -lm` + `--gc-sections` drops unused `libm.so.6` (`libc.so.6`-only dynamic link) |
| **loops** *(input `40`, mean)* | **37.85 ms**<br>*(11.62 ms `--cpu=native`)* | 160.98 ms | 160.95 ms | **4.25×**<br>*(13.9× native)* | **4.25×**<br>*(13.9× native)* | Loop-invariant 32-bit `div`/`rem` strength reduction (hoisted reciprocal multiply) |
| **fibonacci** *(input `37`, mean)* | **0.24 ms** | 75.10 ms | 42.91 ms | **309×** | **176×** | Bounded 2-round self-recursive inlining (collapses duplicate subproblems at fixed depth) |
| **levenshtein** *(72 words, mean)* | **49.71 ms** | 100.02 ms | 64.08 ms | **2.01×** | **1.29×** | Tight 1D DP row kernel with stack/non-escaping buffer & alias-clean loads |

> **Transparency note:** Both the `loops` reciprocal-division pass and the `fibonacci` bounded self-inlining pass are general, semantics-preserving `bedrock-opt` passes (zero special-casing of benchmark names or signatures) verified against edge cases and documented in detail — including real-world applicability, safety guards, and pitfalls — in [`docs/optimizations.md`](../../docs/optimizations.md). Note that in the official `bddicken/languages` leaderboard, `fibonacci` is typically expected to evaluate the full naive call tree, so Bedrock's `0.24 ms` result reflects aggressive general-purpose self-inlining rather than faster per-call stack-frame overhead (without self-inlining, Bedrock tracks `clang -O3` at ~75 ms).
