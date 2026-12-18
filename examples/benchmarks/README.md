# Bedrock Benchmarks

Head-to-head suite comparing Bedrock (LLVM `-O3 --cpu=native`) against equivalent C baselines compiled with the **exact same `clang` backend** (`-O3 -march=native` on x86-64, `-O3 -mcpu=native` on ARM64) plus standard CLI tools (`wc`, `grep`, `rg`, `awk`).

## Running

```sh
python3 examples/benchmarks/run.py
```

Requires `cargo` and `clang` 17+ on `PATH` (or `BEDROCK_CLANG`). Every benchmark runs 1 warmup followed by 5 timed iterations (reporting the best time) and asserts exact output parity between Bedrock and every baseline.

## Results (Bedrock 0.2.0)

Measured on Linux `x86_64` (**AMD EPYC 9354P**, `Debian clang 19.1.7`, warm page cache, best of 5 iterations; all outputs verified identical):

| # | Workload | Bedrock (`-O3 --cpu=native`) | C Baseline (`clang -O3 -march=native`) | CLI / Other Baselines | Bedrock vs C |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **128.9 MB newline scan** | **17.53 ms** (7.71 GB/s, wide-SIMD)<br>19.25 ms (7.02 GB/s, auto-SIMD) | 19.21 ms (7.04 GB/s, `mmap` loop) | GNU `wc -l`: 20.11 ms (6.72 GB/s) | **1.10×** (wide-SIMD)<br>1.00× (auto-SIMD) |
| 2 | **10M-row 6-field analytics** | **17.78 ms** (SoA + dead-col elim) | 19.69 ms (manual 2-col SoA)<br>64.33 ms (AoS struct array) | — | **1.11×** vs C SoA<br>**3.62×** vs C AoS |
| 3 | **128.0 MB literal grep** (2,300 hits) | **17.11 ms** (7.85 GB/s) | **16.49 ms** (8.14 GB/s, `memchr`/`memcmp`) | `rg -F`: 21.81 ms (6.16 GB/s)<br>GNU `grep -F`: 44.96 ms (2.99 GB/s) | 0.96× vs C<br>**1.27×** vs `rg` · **2.63×** vs `grep` |
| 4 | **16384×1024 `f32` MatVec** (×20, 671M FLOPs) | **58.13 ms** (11.55 GFLOP/s) | 60.57 ms (11.08 GFLOP/s, `-ffast-math`) | — | **1.04×** |
| 5 | **2.5M-row CSV column sum** (54.7 MB) | **36.26 ms** (1.58 GB/s) | 41.67 ms (1.38 GB/s, `mmap` scanner) | `awk -F,`: 431.32 ms (0.13 GB/s) | **1.15×** vs C<br>**11.9×** vs `awk` |
| 6 | **50M-opcode bytecode VM** | **25.18 ms** (1,985.8 Mops/s, `musttail`) | 29.14 ms (1,715.6 Mops/s, computed-goto)<br>47.05 ms (1,062.7 Mops/s, `switch`) | — | **1.16×** vs computed-goto<br>**1.87×** vs `switch` |
| 7 | **16384×1024 `bf16` MatVec** (×20, 671M FLOPs) | **20.40 ms** (32.90 GFLOP/s) | 23.56 ms (28.48 GFLOP/s, `-ffast-math`) | — | **1.15×** |

## What Each Benchmark Measures

| # | Workload | Baselines | Notes |
|---|---|---|---|
| 1 | **128 MB newline scan** | `c_scan.c` (`mmap` byte loop), GNU `wc -l` | Compares Bedrock's auto-SIMD `stream_count_eq` (`count_newlines_pipeline.brir`) and explicit `v64u8` SIMD (`count_newlines_simd.brir`) against auto-vectorized C and `wc -l`. |
| 2 | **10M-row 6-field analytics** | `c_aos_10m.c` (AoS struct array), `c_soa_10m.c` (hand-written 2-col SoA) | Shows both the AoS→SoA memory-bandwidth win and parity between Bedrock's automatic `soa` + dead-column elimination (`bedrock_soa_10m.brir`) and hand-written C SoA. |
| 3 | **128 MB literal grep** | `c_grep.c` (`mmap` + `memchr`/`memcmp`), GNU `grep -F`, `rg -F` | Compares `fast_grep.brir` (`stream_find_eq` auto-SIMD + `ctz`) against `memchr`-based C and standard grep tools. |
| 4 | **16384×1024 `f32` MatVec (×20)** | `c_matvec.c` (`clang -O3 -ffast-math`) | Both `bedrock_matvec.brir` (`fma fast` / `vreduce_add fast`) and `c_matvec.c` enable fast-math contractions for an apples-to-apples comparison. |
| 5 | **2.5M-row CSV column sum** | `c_csv_sum.c` (`mmap` byte scanner), `awk -F,` | Compares `bedrock_csv_sum.brir` against an equivalent zero-allocation C scanner and `awk`. |
| 6 | **50M-opcode bytecode VM** | `c_vm_dispatch.c` (`switch` loop and `--threaded` computed-goto) | Compares Bedrock's guaranteed `tail_call_indirect` (`musttail` `tailcc`) dispatch (`bedrock_vm_tailcall.brir`) against both C `switch` and GCC/Clang computed-goto threading. |
| 7 | **16384×1024 `bf16` MatVec (×20)** | `c_bf16_matvec.c` (`clang -O3 -ffast-math`) | Compares Bedrock's `bf16_to_f32` SIMD widening + `fma fast` (`bedrock_bf16_matvec.brir`) against C `uint16_t` shift widening under `-ffast-math`. |
