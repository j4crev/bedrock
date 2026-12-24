#!/usr/bin/env python3
"""Head-to-head benchmark suite: Bedrock (LLVM -O3 native) vs C (clang -O3 native) & CLI tools."""

import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BENCH = ROOT / "examples" / "benchmarks"


def find_clang() -> str:
    env_clang = os.environ.get("BEDROCK_CLANG")
    if env_clang:
        return env_clang
    for cand in ("clang", "clang-20", "clang-19", "clang-18", "clang-17"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("clang not found on PATH (or set BEDROCK_CLANG)")


def native_cpu_flag() -> str:
    arch = platform.machine().lower()
    if arch in ("arm64", "aarch64"):
        return "-mcpu=native"
    return "-march=native"


def run_cmd(cmd, **kwargs):
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, **kwargs)
    return res.stdout


def time_runs(cmd, runs=5, **kwargs):
    # Warmup
    out = run_cmd(cmd, **kwargs)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = run_cmd(cmd, **kwargs)
        times.append(time.perf_counter() - t0)
    return min(times), out


def main():
    clang = find_clang()
    cpu_flag = native_cpu_flag()
    print(f"Building bedrock CLI (release) and C baselines with `{clang} -O3 {cpu_flag}`...")
    run_cmd(["cargo", "build", "--release", "--bin", "bedrock"], cwd=ROOT)
    bedrock = ROOT / "target" / "release" / "bedrock"

    tmp = Path(tempfile.mkdtemp(prefix="bedrock-bench-"))
    try:
        # Benchmark 1: 128 MB newline scan
        b_scan = tmp / "br_scan_simd"
        b_pipe = tmp / "br_pipe_llvm"
        c_scan = tmp / "c_scan"

        run_cmd([str(bedrock), "build", "--cpu=native", str(ROOT / "examples/count_newlines_simd.brir"), "-o", str(b_scan)])
        run_cmd([str(bedrock), "build", "--cpu=native", str(ROOT / "examples/count_newlines_pipeline.brir"), "-o", str(b_pipe)])
        run_cmd([clang, "-O3", cpu_flag, str(BENCH / "c_scan.c"), "-o", str(c_scan)])

        data_file = tmp / "bench_128mb.txt"
        chunk = (b"the quick brown fox jumps over the lazy dog 0123456789\n") * 1024
        with open(data_file, "wb") as f:
            for _ in range(2400):
                f.write(chunk)
        size_bytes = data_file.stat().st_size

        print(f"\n=== Benchmark 1: Byte / Line Scan ({size_bytes / (1024*1024):.1f} MB, warm cache, best of 5) ===")
        scan_cases = [
            ("C mmap byte loop (clang -O3 native)", [str(c_scan), str(data_file)]),
            ("System GNU wc -l", ["wc", "-l", str(data_file)]),
            ("Bedrock hand wide-SIMD (LLVM -O3 native)", [str(b_scan), str(data_file)]),
            ("Bedrock auto-SIMD pipeline (LLVM -O3 native)", [str(b_pipe), str(data_file)]),
        ]
        expected_lines = None
        for label, cmd in scan_cases:
            best_s, out = time_runs(cmd, runs=5)
            lines = out.strip().split()[0]
            if expected_lines is None:
                expected_lines = lines
            else:
                assert lines == expected_lines, f"Line count mismatch for {label}: {lines} != {expected_lines}"
            gb_s = (size_bytes / 1e9) / best_s
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  ({gb_s:5.2f} GB/s)  lines={lines}")

        # Benchmark 2: 10M row SoA vs C AoS and manual C SoA
        b_soa = tmp / "br_soa_llvm"
        c_aos = tmp / "c_aos_10m"
        c_soa = tmp / "c_soa_10m"
        run_cmd([str(bedrock), "build", "--cpu=native", str(BENCH / "bedrock_soa_10m.brir"), "-o", str(b_soa)])
        run_cmd([clang, "-O3", cpu_flag, str(BENCH / "c_aos_10m.c"), "-o", str(c_aos)])
        run_cmd([clang, "-O3", cpu_flag, str(BENCH / "c_soa_10m.c"), "-o", str(c_soa)])

        print("\n=== Benchmark 2: 10M-Row Analytics (6-field record, 2 queried; best of 5) ===")
        expected_soa = None
        for label, cmd in [
            ("C AoS struct array (clang -O3 native)", [str(c_aos)]),
            ("C manual 2-col SoA (clang -O3 native)", [str(c_soa)]),
            ("Bedrock SoA + dead-col elim (LLVM -O3 native)", [str(b_soa)]),
        ]:
            best_s, out = time_runs(cmd, runs=5)
            ans = out.strip()
            if expected_soa is None:
                expected_soa = ans
            else:
                assert ans == expected_soa, f"SoA sum mismatch for {label}: {ans} != {expected_soa}"
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  sum={ans}")

        # Benchmark 3: 128.9 MB literal grep
        b_grep = tmp / "br_grep_llvm"
        c_grep = tmp / "c_grep"
        run_cmd([str(bedrock), "build", "--cpu=native", str(ROOT / "examples/fast_grep.brir"), "-o", str(b_grep)])
        run_cmd([clang, "-O3", cpu_flag, str(BENCH / "c_grep.c"), "-o", str(c_grep)])

        grep_file = tmp / "bench_grep_128mb.log"
        normal_block = (b"2026-12-16T04:00:00Z info worker ok req=0123456789abcdef\n") * 1023
        hit_line = b"2026-12-16T04:00:01Z warn worker ERR_TIMEOUT_99 req=deadbeef\n"
        with open(grep_file, "wb") as f:
            for _ in range(2300):
                f.write(normal_block)
                f.write(hit_line)
        grep_bytes = grep_file.stat().st_size
        pattern = "ERR_TIMEOUT_99"

        c_env = dict(os.environ)
        c_env["LC_ALL"] = "C"

        print(f"\n=== Benchmark 3: Literal Grep ({grep_bytes / (1024*1024):.1f} MB, 2300 matches, warm cache, best of 5) ===")
        grep_cases = [
            ("C mmap memchr/memcmp (clang -O3 native)", [str(c_grep), pattern, str(grep_file)], None),
            ("System GNU grep -F (LC_ALL=C)", ["grep", "-F", pattern, str(grep_file)], c_env),
        ]
        if shutil.which("rg"):
            grep_cases.append(
                ("ripgrep (rg -F --no-line-number)", ["rg", "-F", "--no-line-number", "--color=never", pattern, str(grep_file)], None)
            )
        grep_cases.append(("Bedrock fast_grep (LLVM -O3 native)", [str(b_grep), pattern, str(grep_file)], None))

        expected_out = None
        for label, cmd, env in grep_cases:
            best_s, out = time_runs(cmd, runs=5, env=env)
            if expected_out is None:
                expected_out = out
            else:
                assert out == expected_out, f"Output mismatch for {label}!"
            hits = out.count("\n")
            gb_s = (grep_bytes / 1e9) / best_s
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  ({gb_s:5.2f} GB/s)  hits={hits}")

        # Benchmark 4: 16384x1024 f32 MatVec x 20 iters
        b_mv = tmp / "br_mv_llvm"
        c_mv = tmp / "c_matvec"
        run_cmd([str(bedrock), "build", "--cpu=native", str(BENCH / "bedrock_matvec.brir"), "-o", str(b_mv)])
        run_cmd([clang, "-O3", "-ffast-math", cpu_flag, str(BENCH / "c_matvec.c"), "-o", str(c_mv)])

        print("\n=== Benchmark 4: f32 Embedding MatVec (16384x1024 x 20 iters, 671M FLOPs; best of 5) ===")
        expected_mv = None
        for label, cmd in [
            ("C f32 MatVec (clang -O3 -ffast-math native)", [str(c_mv)]),
            ("Bedrock v16f32 FMA fast (LLVM -O3 native)", [str(b_mv)]),
        ]:
            best_s, out = time_runs(cmd, runs=5)
            ans_int = int(float(out.strip()))
            if expected_mv is None:
                expected_mv = ans_int
            else:
                assert ans_int == expected_mv, f"MatVec sum mismatch for {label}: {ans_int} != {expected_mv}"
            gflops = (2.0 * 16384 * 1024 * 20 / 1e9) / best_s
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  ({gflops:6.2f} GFLOP/s)  sum={ans_int}")

        # Benchmark 5: CSV Column Aggregation
        b_csv = tmp / "br_csv_llvm"
        b_csv_simd = tmp / "br_csv_simd_llvm"
        c_csv = tmp / "c_csv_sum"
        run_cmd([str(bedrock), "build", "--cpu=native", str(BENCH / "bedrock_csv_sum.brir"), "-o", str(b_csv)])
        run_cmd([str(bedrock), "build", "--cpu=native", str(BENCH / "bedrock_csv_sum_simd.brir"), "-o", str(b_csv_simd)])
        run_cmd([clang, "-O3", cpu_flag, str(BENCH / "c_csv_sum.c"), "-o", str(c_csv)])

        csv_file = tmp / "bench_2.5m.csv"
        regions = ["us-east", "us-west", "eu-west", "ap-south"]
        block_lines = []
        for k in range(1000):
            age = (k * 7 + 13) % 70
            amt = (k * 37 + 101) % 9973
            block_lines.append(f"{k},{regions[k & 3]},{age},{amt},ok\n".encode())
        csv_block = b"".join(block_lines)
        with open(csv_file, "wb") as f:
            for _ in range(2500):
                f.write(csv_block)
        csv_bytes = csv_file.stat().st_size

        print(f"\n=== Benchmark 5: CSV Column Aggregation ({csv_bytes / (1024*1024):.1f} MB, 2.5M rows, warm cache, best of 5) ===")
        csv_cases = [("C mmap CSV scanner (clang -O3 native)", [str(c_csv), str(csv_file)], None)]
        if shutil.which("awk"):
            csv_cases.append(("System awk -F, (LC_ALL=C)", ["awk", "-F,", "$3>=21{s+=$4}END{printf \"%.0f\\n\",s}", str(csv_file)], c_env))
        csv_cases.append(("Bedrock scalar CSV sum (LLVM -O3 native)", [str(b_csv), str(csv_file)], None))
        csv_cases.append(("Bedrock 64B SIMD bitmask CSV (LLVM -O3 native)", [str(b_csv_simd), str(csv_file)], None))

        expected_csv = None
        for label, cmd, env in csv_cases:
            best_s, out = time_runs(cmd, runs=5, env=env)
            ans = out.strip()
            if expected_csv is None:
                expected_csv = ans
            else:
                assert ans == expected_csv, f"CSV mismatch for {label}: {ans} != {expected_csv}"
            gb_s = (csv_bytes / 1e9) / best_s
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  ({gb_s:5.2f} GB/s)  sum={ans}")

        # Benchmark 6: Bytecode VM Dispatch (50M opcodes)
        b_vm = tmp / "br_vm_llvm"
        c_vm = tmp / "c_vm_dispatch"
        run_cmd([str(bedrock), "build", "--cpu=native", str(BENCH / "bedrock_vm_tailcall.brir"), "-o", str(b_vm)])
        run_cmd([clang, "-O3", cpu_flag, str(BENCH / "c_vm_dispatch.c"), "-o", str(c_vm)])

        print("\n=== Benchmark 6: Bytecode VM Dispatch (50M opcodes; best of 5) ===")
        expected_vm = None
        for label, cmd in [
            ("C switch loop (clang -O3 native)", [str(c_vm)]),
            ("C computed-goto threaded (clang -O3 native)", [str(c_vm), "--threaded"]),
            ("Bedrock tail_call VM (LLVM -O3 native)", [str(b_vm)]),
        ]:
            best_s, out = time_runs(cmd, runs=5)
            ans = out.strip()
            if expected_vm is None:
                expected_vm = ans
            else:
                assert ans == expected_vm, f"VM mismatch for {label}: {ans} != {expected_vm}"
            mops = 50.0 / best_s
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  ({mops:7.1f} Mops/s)  acc={ans}")

        # Benchmark 7: Half-Precision bf16 Embedding MatVec
        b_bf = tmp / "br_bf16_llvm"
        c_bf = tmp / "c_bf16_matvec"
        run_cmd([str(bedrock), "build", "--cpu=native", str(BENCH / "bedrock_bf16_matvec.brir"), "-o", str(b_bf)])
        run_cmd([clang, "-O3", "-ffast-math", cpu_flag, str(BENCH / "c_bf16_matvec.c"), "-o", str(c_bf)])

        print("\n=== Benchmark 7: bf16 Embedding MatVec (16384x1024 bf16 [32 MiB] x 20 iters, 671M FLOPs; best of 5) ===")
        expected_bf = None
        for label, cmd in [
            ("C bf16 MatVec (clang -O3 -ffast-math native)", [str(c_bf)]),
            ("Bedrock bf16 v16f32 fast (LLVM -O3 native)", [str(b_bf)]),
        ]:
            best_s, out = time_runs(cmd, runs=5)
            ans_int = int(float(out.strip()))
            if expected_bf is None:
                expected_bf = ans_int
            else:
                assert ans_int == expected_bf, f"bf16 MatVec sum mismatch for {label}: {ans_int} != {expected_bf}"
            gflops = (2.0 * 16384 * 1024 * 20 / 1e9) / best_s
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  ({gflops:6.2f} GFLOP/s)  sum={ans_int}")

        # Benchmark 8: Compute-Bound bf16 GEMM (`bf16_dot` hardware vdpbf16ps / bfdot)
        b_gemm = tmp / "br_bf16_gemm"
        c_gemm = tmp / "c_bf16_gemm"
        run_cmd([str(bedrock), "build", "--cpu=native", str(BENCH / "bedrock_bf16_gemm.brir"), "-o", str(b_gemm)])
        run_cmd([clang, "-O3", "-ffast-math", cpu_flag, str(BENCH / "c_bf16_gemm.c"), "-o", str(c_gemm)])

        print("\n=== Benchmark 8: bf16 GEMM (512x512x1024 x 10 iters, 5.37 GFLOPs; best of 5) ===")
        expected_gemm = None
        for label, cmd in [
            ("C bf16 GEMM (clang -O3 -ffast-math native)", [str(c_gemm)]),
            ("Bedrock bf16_dot GEMM (LLVM -O3 native)", [str(b_gemm)]),
        ]:
            best_s, out = time_runs(cmd, runs=5)
            ans_int = int(out.strip())
            if expected_gemm is None:
                expected_gemm = ans_int
            else:
                assert ans_int == expected_gemm, f"bf16 GEMM sum mismatch for {label}: {ans_int} != {expected_gemm}"
            gflops = (2.0 * 512 * 512 * 1024 * 10 / 1e9) / best_s
            print(f"  {label:46s}: {best_s*1000:7.2f} ms  ({gflops:6.2f} GFLOP/s)  sum={ans_int}")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
