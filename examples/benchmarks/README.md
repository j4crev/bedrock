# Bedrock Benchmarks

Head-to-head suite comparing Bedrock (LLVM `-O3 --cpu=native`) against equivalent C baselines compiled with the **exact same `clang` backend** (`-O3 -march=native` on x86-64, `-O3 -mcpu=native` on ARM64) plus standard CLI tools (`wc`, `grep`, `rg`, `awk`).

## Running

```sh
python3 examples/benchmarks/run.py
```

Requires `cargo` and `clang` 17+ on `PATH` (or `BEDROCK_CLANG`). Every benchmark runs 1 warmup followed by 5 timed iterations (reporting the best time) and asserts exact output parity between Bedrock and every baseline.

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
