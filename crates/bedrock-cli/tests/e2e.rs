use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bedrock_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_bedrock"))
}

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Reusable pure-Bedrock + POSIX `write` helper for printing a `u64` decimal line in tests.
const PRINT_U64_IR: &str = r#"
extern fn @write(i32, ptr, u64) -> i64

fn @print_u64(%val: u64) -> void {
  entry:
    %buf = stack_alloc 32, align 1
    %c31 = iconst u64 31
    %c32 = iconst u64 32
    %one = iconst u64 1
    %ten = iconst u64 10
    %zero = iconst u64 0
    %nl = iconst u8 10
    %asc0 = iconst u8 48
    %end_p = ptr_add %buf, %c31
    store u8 %end_p, %nl
    %is_z = icmp eq %val, %zero
    br_if %is_z, emit_zero(), digit_loop(%val, %c31)

  emit_zero:
    %p0 = sub %c31, %one
    %zp = ptr_add %buf, %p0
    store u8 %zp, %asc0
    br flush(%p0)

  digit_loop(%cur: u64, %pos: u64):
    %done = icmp eq %cur, %zero
    br_if %done, flush(%pos), next_digit()

  next_digit:
    %rem = urem %cur, %ten
    %q = udiv %cur, %ten
    %d8 = trunc u8 %rem
    %ch = add %d8, %asc0
    %npos = sub %pos, %one
    %dp = ptr_add %buf, %npos
    store u8 %dp, %ch
    br digit_loop(%q, %npos)

  flush(%start: u64):
    %fd = iconst i32 1
    %ptr = ptr_add %buf, %start
    %len = sub %c32, %start
    %ignored = call @write(%fd, %ptr, %len)
    ret
}
"#;

#[test]
fn compiles_and_runs_count_newlines_example() {
    let root = workspace_root();
    let example = root.join("examples/count_newlines.brir");
    let target_file = root.join("DESIGN.md");

    let expected_lines = fs::read(&target_file)
        .unwrap()
        .iter()
        .filter(|&&b| b == b'\n')
        .count();

    let out_dir = std::env::temp_dir().join(format!("bedrock-e2e-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let exe_path = out_dir.join("count_newlines");

    let build = Command::new(bedrock_bin())
        .args([
            "build",
            example.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run bedrock build");
    assert!(
        build.status.success(),
        "bedrock build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&exe_path)
        .arg(&target_file)
        .output()
        .expect("failed to run compiled binary");
    assert!(run.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        expected_lines.to_string()
    );

    let empty_file = out_dir.join("empty.txt");
    fs::write(&empty_file, b"").unwrap();
    let run_empty = Command::new(&exe_path)
        .arg(&empty_file)
        .output()
        .expect("failed to run on empty file");
    assert!(run_empty.status.success());
    assert_eq!(String::from_utf8_lossy(&run_empty.stdout).trim(), "0");

    let run_missing = Command::new(&exe_path)
        .output()
        .expect("failed to run with no args");
    assert!(!run_missing.status.success());

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn compiles_and_runs_simd_count_newlines_example() {
    let root = workspace_root();
    let example = root.join("examples/count_newlines_simd.brir");
    let target_file = root.join("DESIGN.md");

    let expected_lines = fs::read(&target_file)
        .unwrap()
        .iter()
        .filter(|&&b| b == b'\n')
        .count();

    let out_dir = std::env::temp_dir().join(format!("bedrock-e2e-simd-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let exe_path = out_dir.join("count_newlines_simd");

    let build = Command::new(bedrock_bin())
        .args([
            "build",
            example.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run bedrock build");
    assert!(
        build.status.success(),
        "bedrock build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&exe_path).arg(&target_file).output().unwrap();
    assert!(run.status.success());
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        expected_lines.to_string()
    );

    let exact16 = out_dir.join("exact16.txt");
    fs::write(&exact16, vec![b'\n'; 16]).unwrap();
    let run16 = Command::new(&exe_path).arg(&exact16).output().unwrap();
    assert!(run16.status.success());
    assert_eq!(String::from_utf8_lossy(&run16.stdout).trim(), "16");

    let small = out_dir.join("small.txt");
    fs::write(&small, b"a\nb\nc\n").unwrap();
    let run_small = Command::new(&exe_path).arg(&small).output().unwrap();
    assert!(run_small.status.success());
    assert_eq!(String::from_utf8_lossy(&run_small.stdout).trim(), "3");

    let empty = out_dir.join("empty.txt");
    fs::write(&empty, b"").unwrap();
    let run_empty = Command::new(&exe_path).arg(&empty).output().unwrap();
    assert!(run_empty.status.success());
    assert_eq!(String::from_utf8_lossy(&run_empty.stdout).trim(), "0");

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn compiles_and_runs_soa_analytics_and_fused_pipeline_examples() {
    let root = workspace_root();
    let soa_ex = root.join("examples/soa_analytics.brir");
    let fused_ex = root.join("examples/fused_pipeline.brir");
    let pipe_ex = root.join("examples/count_newlines_pipeline.brir");
    let target_file = root.join("DESIGN.md");

    let expected_soa: u64 = (0u64..100_000)
        .filter(|i| (i % 40) >= 21)
        .map(|i| i + 1)
        .sum();
    let expected_fused: u64 = (0u64..100_000)
        .map(|i| i % 100)
        .filter(|&x| x >= 50)
        .map(|x| x * 2 + 1)
        .sum();
    let expected_lines = fs::read(&target_file)
        .unwrap()
        .iter()
        .filter(|&&b| b == b'\n')
        .count();

    for opt_flag in [None, Some("--no-opt")] {
        let mut soa_cmd = Command::new(bedrock_bin());
        soa_cmd.args(["run", soa_ex.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            soa_cmd.arg(f);
        }
        let run_soa = soa_cmd.output().unwrap();
        assert!(
            run_soa.status.success(),
            "soa_analytics ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run_soa.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run_soa.stdout).trim(),
            expected_soa.to_string()
        );

        let mut fused_cmd = Command::new(bedrock_bin());
        fused_cmd.args(["run", fused_ex.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            fused_cmd.arg(f);
        }
        let run_fused = fused_cmd.output().unwrap();
        assert!(
            run_fused.status.success(),
            "fused_pipeline ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run_fused.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run_fused.stdout).trim(),
            expected_fused.to_string()
        );

        let mut pipe_cmd = Command::new(bedrock_bin());
        pipe_cmd.args(["run", pipe_ex.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            pipe_cmd.arg(f);
        }
        pipe_cmd.args(["--", target_file.to_str().unwrap()]);
        let run_pipe = pipe_cmd.output().unwrap();
        assert!(
            run_pipe.status.success(),
            "count_newlines_pipeline ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run_pipe.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run_pipe.stdout).trim(),
            expected_lines.to_string()
        );
    }
}

#[test]
fn guaranteed_tail_call_handles_5_million_recursive_calls() {
    let src = format!(
        r#"{PRINT_U64_IR}
tail fn @sum_tail(%n: u64, %acc: u64) -> u64 {{
  entry:
    %zero = iconst u64 0
    %done = icmp eq %n, %zero
    br_if %done, finish(), step()

  finish:
    ret %acc

  step:
    %one = iconst u64 1
    %next_n = sub %n, %one
    %next_acc = add %acc, %n
    tail_call @sum_tail(%next_n, %next_acc)
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    %n = iconst u64 5000000
    %z = iconst u64 0
    %res = call @sum_tail(%n, %z)
    call @print_u64(%res)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );
    let out_dir = std::env::temp_dir().join(format!("bedrock-e2e-tail-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let brir_path = out_dir.join("tail_5m.brir");
    fs::write(&brir_path, src).unwrap();

    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", brir_path.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().expect("failed to run tail_5m");
        assert!(
            run.status.success(),
            "tail_5m ({opt_flag:?}) failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "12500002500000",
            "tail_5m mismatch ({opt_flag:?})"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn core_ir_and_ffi_features_work_dev_and_release() {
    let src = format!(
        r#"
data @banner = "ok:"
data @haystack = "0123456789abcdef0123456789abcdefXYZ_end"

extern fn @c_sqrt = "sqrt"(f64) -> f64
{PRINT_U64_IR}
fn @divmod(%a: u64, %b: u64) -> (u64, u64) {{
  entry:
    %q = udiv %a, %b
    %r = urem %a, %b
    ret %q, %r
}}

fn @apply_mul(%x: u64, %y: u64) -> u64 {{
  entry:
    %p = mul %x, %y
    ret %p
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    ; 1. Static .rodata + POSIX write
    %stdout = iconst i32 1
    %bptr = data_addr @banner
    %blen = iconst u64 3
    %w_ign = call @write(%stdout, %bptr, %blen)

    ; 2. Multi-value return + stack_alloc
    %slot = stack_alloc 16, align 8
    %a = iconst u64 47
    %b = iconst u64 5
    %q, %r = call @divmod(%a, %b)
    store u64 %slot, %q
    %loaded_q = load u64 %slot

    ; 3. Indirect function call
    %fp = func_addr @apply_mul
    %prod = call_indirect %fp(%loaded_q, %r) : (u64, u64) -> u64

    ; 4. Floating-point math + C libm FFI (`sqrt(81.0) == 9.0`)
    %f81 = fconst f64 81.0
    %f9 = call @c_sqrt(%f81)
    %f2 = fconst f64 2.5
    %fsum = fadd %f9, %f2
    %fi = fptoui u64 %fsum

    ; 5. Auto-SIMD `stream_find_eq` + `ctz` (`'X'` is at index 32 in @haystack!)
    %hptr = data_addr @haystack
    %hlen = iconst u64 39
    %hs = stream_slice u8 %hptr, %hlen
    %needle = iconst u8 88
    %found = stream_find_eq %hs, %needle

    ; 6. Direct ctz check: ctz(16u64) == 4
    %sixteen = iconst u64 16
    %tz = ctz %sixteen

    ; Expected total: prod (9*2=18) + fi (11) + found (32) + tz (4) = 65
    %t1 = add %prod, %fi
    %t2 = add %t1, %found
    %total = add %t2, %tz
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );
    let out_dir = std::env::temp_dir().join(format!("bedrock-core-ir-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let brir_path = out_dir.join("core_ir.brir");
    fs::write(&brir_path, src).unwrap();

    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", brir_path.to_str().unwrap(), "-lm"]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "core_ir ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            "ok:65\n",
            "core_ir mismatch ({opt_flag:?})"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn multi_module_export_and_link_works() {
    let lib_src = r#"
export fn @math_combo(%x: u64, %y: u64) -> u64 {
  entry:
    %p = mul %x, %y
    %ten = iconst u64 10
    %res = add %p, %ten
    ret %res
}
"#;
    let main_src = format!(
        r#"
extern fn @math_combo(u64, u64) -> u64
{PRINT_U64_IR}
fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    %a = iconst u64 6
    %b = iconst u64 7
    %ans = call @math_combo(%a, %b)
    call @print_u64(%ans)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );
    let out_dir = std::env::temp_dir().join(format!("bedrock-multimod-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let lib_path = out_dir.join("lib.brir");
    let main_path = out_dir.join("main.brir");
    fs::write(&lib_path, lib_src).unwrap();
    fs::write(&main_path, main_src).unwrap();

    for (tag, opt_flag) in [("rel", None), ("dev", Some("--no-opt"))] {
        let exe_path = out_dir.join(format!("app_{tag}"));
        let mut cmd = Command::new(bedrock_bin());
        cmd.args([
            "build",
            lib_path.to_str().unwrap(),
            main_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let build = cmd.output().unwrap();
        assert!(
            build.status.success(),
            "multi-module build ({tag}) failed:\n{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let run = Command::new(&exe_path).output().unwrap();
        assert!(run.status.success());
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "52");
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn fast_grep_matches_expected_lines_and_handles_edge_cases() {
    let root = workspace_root();
    let grep_ir = root.join("examples/fast_grep.brir");
    let target_file = root.join("DESIGN.md");
    let needle = "LLVM";

    let content = fs::read_to_string(&target_file).unwrap();
    let mut expected = String::new();
    for line in content.lines() {
        if line.contains(needle) {
            expected.push_str(line);
            expected.push('\n');
        }
    }
    assert!(
        !expected.is_empty(),
        "expected at least one matching line in DESIGN.md"
    );

    let run = Command::new(bedrock_bin())
        .args([
            "run",
            grep_ir.to_str().unwrap(),
            "--",
            needle,
            target_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "fast_grep failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), expected);

    // Edge cases: long line (> 70 KiB) + EOF without trailing newline.
    let out_dir = std::env::temp_dir().join(format!("bedrock-grep-edge-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let edge_file = out_dir.join("edge.log");
    let long_line = format!("prefix_{}_NEEDLE_END", "x".repeat(70_000));
    let payload = format!("miss1\n{long_line}\nmiss2\nlast_NEEDLE_no_nl");
    fs::write(&edge_file, &payload).unwrap();

    let run_edge = Command::new(bedrock_bin())
        .args([
            "run",
            grep_ir.to_str().unwrap(),
            "--",
            "NEEDLE",
            edge_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run_edge.status.success(),
        "fast_grep edge failed:\n{}",
        String::from_utf8_lossy(&run_edge.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run_edge.stdout),
        format!("{long_line}\nlast_NEEDLE_no_nl\n")
    );

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn trap_with_source_loc_and_json_diagnostics_work() {
    let trap_src = r#"
fn @main(%argc: i32, %argv: ptr) -> i32 @loc("agent.pbl":40:1) {
  entry:
    %oob = iconst bool 1
    trap_if %oob, "index out of bounds" @loc("agent.pbl":42:9)
    %ok = iconst i32 0
    ret %ok
}
"#;
    let bad_src = "fn @broken() -> i32 {\n  entry:\n    %x = unknown_op %y\n    ret %x\n}\n";

    let out_dir = std::env::temp_dir().join(format!("bedrock-trap-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let trap_path = out_dir.join("trap.brir");
    let bad_path = out_dir.join("bad.brir");
    fs::write(&trap_path, trap_src).unwrap();
    fs::write(&bad_path, bad_src).unwrap();

    // 1. JSON check on valid IR
    let check_ok = Command::new(bedrock_bin())
        .args(["check", trap_path.to_str().unwrap(), "--diagnostics=json"])
        .output()
        .unwrap();
    assert!(check_ok.status.success());
    let ok_json = String::from_utf8_lossy(&check_ok.stdout);
    assert!(ok_json.contains("\"ok\":true"), "{ok_json}");
    assert!(ok_json.contains("\"functions\":1"), "{ok_json}");

    // 2. JSON check on invalid IR -> structured diagnostic with line/col/code
    let check_err = Command::new(bedrock_bin())
        .args(["check", bad_path.to_str().unwrap(), "--diagnostics=json"])
        .output()
        .unwrap();
    assert!(!check_err.status.success());
    let err_json = String::from_utf8_lossy(&check_err.stderr);
    assert!(err_json.contains("\"ok\":false"), "{err_json}");
    assert!(err_json.contains("\"code\":\"E_PARSE\""), "{err_json}");
    assert!(err_json.contains("\"line\":3"), "{err_json}");

    // 3. Runtime trap_if prints exact frontend source location and exits 101 (both -O3 and -O0)
    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", trap_path.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert_eq!(
            run.status.code(),
            Some(101),
            "expected trap exit code 101 ({opt_flag:?}), stderr: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            stderr.contains("[bedrock trap] agent.pbl:42:9: index out of bounds"),
            "unexpected trap stderr ({opt_flag:?}): {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn csv_sum_and_vm_tailcall_benchmarks_match_exact_results() {
    let root = workspace_root();
    let csv_ir = root.join("examples/benchmarks/bedrock_csv_sum.brir");
    let vm_ir = root.join("examples/benchmarks/bedrock_vm_tailcall.brir");
    let out_dir = std::env::temp_dir().join(format!("bedrock-newbench-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();

    let mut csv = String::new();
    let mut expected_sum: u64 = 0;
    for i in 0u64..12_000 {
        let age = (i * 7 + 13) % 70;
        let amt = (i * 37 + 101) % 9973;
        if age >= 21 {
            expected_sum += amt;
        }
        csv.push_str(&format!("{i},us-east,{age},{amt},ok\n"));
    }
    csv.push_str("99999,eu-west,42,777,end");
    expected_sum += 777;
    let csv_path = out_dir.join("test.csv");
    fs::write(&csv_path, &csv).unwrap();

    let run_csv = Command::new(bedrock_bin())
        .args([
            "run",
            csv_ir.to_str().unwrap(),
            "--",
            csv_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run_csv.status.success(),
        "csv_sum failed:\n{}",
        String::from_utf8_lossy(&run_csv.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run_csv.stdout).trim(),
        expected_sum.to_string()
    );

    let run_vm = Command::new(bedrock_bin())
        .args(["run", vm_ir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        run_vm.status.success(),
        "vm_tailcall failed:\n{}",
        String::from_utf8_lossy(&run_vm.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run_vm.stdout).trim(),
        "1911482149199375678",
        "unexpected VM result"
    );

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn half_precision_wide_simd_and_bf16_matvec_work() {
    let root = workspace_root();
    let bf16_bench = root.join("examples/benchmarks/bedrock_bf16_matvec.brir");
    let out_dir = std::env::temp_dir().join(format!("bedrock-vbf16-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();

    // Test scalar f16/bf16 round-trips, v16u8 -> v8f32 and v32u8 -> v16f32 lane ordering,
    // FMA, vreduce_add, and 64-byte stack alignment.
    // Dot product lanes 0..8 = 14.25, lanes 0..16 = 258.0; (14.25 + 258.0) * 4 = 1089.
    let src = format!(
        r#"{PRINT_U64_IR}
fn @store_bf(%buf: ptr, %idx: u64, %val: f32) -> void {{
  entry:
    %two = iconst u64 2
    %off = mul %idx, %two
    %p = ptr_add %buf, %off
    %b = f32_to_bf16 %val
    store u16 %p, %b
    ret
}}

fn @store_f(%buf: ptr, %idx: u64, %val: f32) -> void {{
  entry:
    %four = iconst u64 4
    %off = mul %idx, %four
    %p = ptr_add %buf, %off
    store f32 %p, %val
    ret
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    %bf = stack_alloc 32, align 32
    %wt = stack_alloc 64, align 64

    %i0 = iconst u64 0
    %i1 = iconst u64 1
    %i2 = iconst u64 2
    %i3 = iconst u64 3
    %i4 = iconst u64 4
    %i5 = iconst u64 5
    %i6 = iconst u64 6
    %i7 = iconst u64 7
    %i8 = iconst u64 8
    %i9 = iconst u64 9
    %i10 = iconst u64 10
    %i11 = iconst u64 11
    %i12 = iconst u64 12
    %i13 = iconst u64 13
    %i14 = iconst u64 14
    %i15 = iconst u64 15

    %v0 = fconst f32 -3.5
    %v1 = fconst f32 -2.0
    %v2 = fconst f32 -0.5
    %v3 = fconst f32 0.0
    %v4 = fconst f32 0.25
    %v5 = fconst f32 0.5
    %v6 = fconst f32 1.0
    %v7 = fconst f32 1.5
    %v8 = fconst f32 2.0
    %v9 = fconst f32 2.5
    %v10 = fconst f32 3.0
    %v11 = fconst f32 3.5
    %v12 = fconst f32 4.0
    %v13 = fconst f32 -1.25
    %v14 = fconst f32 0.75
    %v15 = fconst f32 5.0

    call @store_bf(%bf, %i0, %v0)
    call @store_bf(%bf, %i1, %v1)
    call @store_bf(%bf, %i2, %v2)
    call @store_bf(%bf, %i3, %v3)
    call @store_bf(%bf, %i4, %v4)
    call @store_bf(%bf, %i5, %v5)
    call @store_bf(%bf, %i6, %v6)
    call @store_bf(%bf, %i7, %v7)
    call @store_bf(%bf, %i8, %v8)
    call @store_bf(%bf, %i9, %v9)
    call @store_bf(%bf, %i10, %v10)
    call @store_bf(%bf, %i11, %v11)
    call @store_bf(%bf, %i12, %v12)
    call @store_bf(%bf, %i13, %v13)
    call @store_bf(%bf, %i14, %v14)
    call @store_bf(%bf, %i15, %v15)

    %w0 = fconst f32 1.0
    %w1 = fconst f32 2.0
    %w2 = fconst f32 3.0
    %w3 = fconst f32 4.0
    %w4 = fconst f32 5.0
    %w5 = fconst f32 6.0
    %w6 = fconst f32 7.0
    %w7 = fconst f32 8.0
    %w8 = fconst f32 9.0
    %w9 = fconst f32 10.0
    %w10 = fconst f32 11.0
    %w11 = fconst f32 12.0
    %w12 = fconst f32 13.0
    %w13 = fconst f32 14.0
    %w14 = fconst f32 15.0
    %w15 = fconst f32 16.0

    call @store_f(%wt, %i0, %w0)
    call @store_f(%wt, %i1, %w1)
    call @store_f(%wt, %i2, %w2)
    call @store_f(%wt, %i3, %w3)
    call @store_f(%wt, %i4, %w4)
    call @store_f(%wt, %i5, %w5)
    call @store_f(%wt, %i6, %w6)
    call @store_f(%wt, %i7, %w7)
    call @store_f(%wt, %i8, %w8)
    call @store_f(%wt, %i9, %w9)
    call @store_f(%wt, %i10, %w10)
    call @store_f(%wt, %i11, %w11)
    call @store_f(%wt, %i12, %w12)
    call @store_f(%wt, %i13, %w13)
    call @store_f(%wt, %i14, %w14)
    call @store_f(%wt, %i15, %w15)

    ; Test f16 round-trip: 2.5 -> f16 -> f32 -> * 2 = 5
    %h_in = fconst f32 2.5
    %h_bits = f32_to_f16 %h_in
    %h_out = f16_to_f32 %h_bits
    %f2 = fconst f32 2.0
    %h_scaled = fmul %h_out, %f2
    %h_u64 = fptoui u64 %h_scaled

    %fz = fconst f32 0.0
    %z8 = vsplat v8f32 %fz
    %z16 = vsplat v16f32 %fz

    %b16 = load v16u8 %bf
    %f8 = bf16_to_f32 %b16
    %f8_rt_u16 = f32_to_bf16 %f8
    %f8_rt = bf16_to_f32 %f8_rt_u16
    %wt8 = load v8f32 %wt
    %p8 = fma fast %f8_rt, %wt8, %z8
    %s8 = vreduce_add fast %p8

    %b32 = load v32u8 %bf
    %f16v = bf16_to_f32 %b32
    %f16_rt_u8 = f32_to_bf16 %f16v
    %f16v_rt = bf16_to_f32 %f16_rt_u8
    %wt16 = load v16f32 %wt
    %p16 = fma fast %f16v_rt, %wt16, %z16
    %s16 = vreduce_add fast %p16

    ; Verify inline f32_to_bf16 tie-to-even, -0.0, +Inf, and NaN quietening
    %tie_even_bits = iconst u32 0x3f808000
    %tie_even_f = bitcast f32 %tie_even_bits
    %tie_even_bf = f32_to_bf16 %tie_even_f
    %tie_even_exp = iconst u16 0x3f80
    %tie_even_ok = icmp eq %tie_even_bf, %tie_even_exp
    %c_t1 = zext u64 %tie_even_ok

    %tie_odd_bits = iconst u32 0x3f818000
    %tie_odd_f = bitcast f32 %tie_odd_bits
    %tie_odd_bf = f32_to_bf16 %tie_odd_f
    %tie_odd_exp = iconst u16 0x3f82
    %tie_odd_ok = icmp eq %tie_odd_bf, %tie_odd_exp
    %c_t2 = zext u64 %tie_odd_ok

    %neg0_bits = iconst u32 0x80000000
    %neg0_f = bitcast f32 %neg0_bits
    %neg0_bf = f32_to_bf16 %neg0_f
    %neg0_exp = iconst u16 0x8000
    %neg0_ok = icmp eq %neg0_bf, %neg0_exp
    %c_t3 = zext u64 %neg0_ok

    %snan_bits = iconst u32 0x7f800001
    %snan_f = bitcast f32 %snan_bits
    %snan_bf = f32_to_bf16 %snan_f
    %snan_exp = iconst u16 0x7fc0
    %snan_ok = icmp eq %snan_bf, %snan_exp
    %c_t4 = zext u64 %snan_ok

    %ec1 = add %c_t1, %c_t2
    %ec2 = add %c_t3, %c_t4
    %edge_ok = add %ec1, %ec2

    %tot = fadd %s8, %s16
    %f4 = fconst f32 4.0
    %scaled = fmul %tot, %f4
    %ans0 = fptoui u64 %scaled
    %ans1 = add %ans0, %h_u64
    %ans = add %ans1, %edge_ok
    call @print_u64(%ans)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );

    let test_path = out_dir.join("vbf16_test.brir");
    fs::write(&test_path, src).unwrap();

    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", test_path.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "vbf16 ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        // 1089 + 5 + 4 (edge checks) = 1098
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "1098",
            "vbf16 mismatch ({opt_flag:?})"
        );
    }

    // Verify full bf16 MatVec benchmark runs cleanly and produces exact integer sum.
    let run_bench = Command::new(bedrock_bin())
        .args(["run", bf16_bench.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        run_bench.status.success(),
        "bf16 matvec failed:\n{}",
        String::from_utf8_lossy(&run_bench.stderr)
    );
    let sum: u64 = String::from_utf8_lossy(&run_bench.stdout)
        .trim()
        .parse()
        .expect("bf16 matvec should print integer sum");
    assert_eq!(sum, 4_317_184, "unexpected bf16 matvec sum: {sum}");

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase1_scalars_casts_bitops_and_float_math_work() {
    let src = format!(
        r#"{PRINT_U64_IR}
fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    ; 1. i8 signed arithmetic & comparison: (-5) + 12 = 7
    %m5 = iconst i8 -5
    %p12 = iconst i8 12
    %i8_sum = add %m5, %p12
    %z8 = iconst i8 0
    %is_neg = icmp slt %m5, %z8
    %is_pos = icmp sgt %i8_sum, %z8
    %both_ok = and %is_neg, %is_pos
    %one64 = iconst u64 1
    %zero64 = iconst u64 0
    %i8_chk = select %both_ok, %one64, %zero64
    %i8_val = sext i64 %i8_sum
    %i8_u64 = bitcast u64 %i8_val

    ; 2. u32 bitops: bswap(0x12345678) == 0x78563412, rotl/rotr roundtrip, popcnt/ctz/clz
    %hex = iconst u32 305419896
    %swapped = bswap %hex
    %expected_swap = iconst u32 2018915346
    %swap_ok = icmp eq %swapped, %expected_swap
    %swap_v = select %swap_ok, %one64, %zero64

    %rot_amt = iconst u32 13
    %rl = rotl %hex, %rot_amt
    %rr = rotr %rl, %rot_amt
    %rot_ok = icmp eq %rr, %hex
    %rot_v = select %rot_ok, %one64, %zero64

    %u32_16 = iconst u32 16
    %u32_tz = ctz %u32_16
    %u32_lz = clz %u32_16
    %u32_pc = popcnt %u32_16
    ; tz(16)=4, lz(16)=27, pc(16)=1 -> sum = 32
    %u32_t1 = add %u32_tz, %u32_lz
    %u32_t2 = add %u32_t1, %u32_pc
    %u32_bits = zext u64 %u32_t2

    ; 3. bitcast f32 <-> u32 (1.0f32 == 0x3f800000 == 1065353216) & f64 <-> u64 NaN-boxing
    %f1 = fconst f32 1.0
    %f1_bits = bitcast u32 %f1
    %exp_f1 = iconst u32 1065353216
    %f1_ok = icmp eq %f1_bits, %exp_f1
    %f1_v = select %f1_ok, %one64, %zero64

    %d_in = fconst f64 -42.5
    %d_bits = bitcast u64 %d_in
    %d_back = bitcast f64 %d_bits
    %d_abs = fabs %d_back
    %d_neg = fneg %d_abs
    %d_eq = fcmp eq %d_neg, %d_in
    %d_v = select %d_eq, %one64, %zero64

    ; 4. fsqrt / fmin / fmax: fmax(fmin(fsqrt(81.0), 12.0), 4.0) == 9.0
    %d81 = fconst f64 81.0
    %d9 = fsqrt %d81
    %d12 = fconst f64 12.0
    %d4 = fconst f64 4.0
    %mn = fmin %d9, %d12
    %mx = fmax %mn, %d4
    %fmath_u64 = fptoui u64 %mx

    ; 5. Tagged pointer via ptr_to_int / int_to_ptr (tag low 3 bits with 5, strip, dereference)
    %slot = stack_alloc 8, align 8
    %magic = iconst u64 100
    store u64 %slot, %magic
    %raw_addr = ptr_to_int u64 %slot
    %tag5 = iconst u64 5
    %tagged = or %raw_addr, %tag5
    %mask7 = iconst u64 7
    %extracted_tag = and %tagged, %mask7
    %clear_mask = iconst u64 -8
    %untagged_addr = and %tagged, %clear_mask
    %restored_ptr = int_to_ptr %untagged_addr
    %loaded_magic = load u64 %restored_ptr

    ; Total = i8_chk(1) + i8_u64(7) + swap_v(1) + rot_v(1) + u32_bits(32) + f1_v(1)
    ;       + d_v(1) + fmath_u64(9) + extracted_tag(5) + loaded_magic(100) = 158
    %s1 = add %i8_chk, %i8_u64
    %s2 = add %s1, %swap_v
    %s3 = add %s2, %rot_v
    %s4 = add %s3, %u32_bits
    %s5 = add %s4, %f1_v
    %s6 = add %s5, %d_v
    %s7 = add %s6, %fmath_u64
    %s8 = add %s7, %extracted_tag
    %total = add %s8, %loaded_magic
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );
    let out_dir = std::env::temp_dir().join(format!("bedrock-p1-scalars-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let path = out_dir.join("p1_scalars.brir");
    fs::write(&path, src).unwrap();

    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", path.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "p1_scalars ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "158");
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase1_switch_and_checked_overflow_work() {
    let src = format!(
        r#"{PRINT_U64_IR}
fn @classify(%tag: i8) -> u64 {{
  entry:
    %c10 = iconst u64 10
    %c20 = iconst u64 20
    %c30 = iconst u64 30
    %c99 = iconst u64 99
    ; Multiple cases target the same parameterized block `join` with distinct arguments!
    switch %tag, default join(%c99), [-1 => join(%c10), 0 => join(%c20), 1 => join(%c30), 2 => special()]

  special:
    %c42 = iconst u64 42
    br join(%c42)

  join(%out: u64):
    ret %out
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    %tm1 = iconst i8 -1
    %t0 = iconst i8 0
    %t1 = iconst i8 1
    %t2 = iconst i8 2
    %t7 = iconst i8 7
    %r0 = call @classify(%tm1)
    %r1 = call @classify(%t0)
    %r2 = call @classify(%t1)
    %r3 = call @classify(%t2)
    %r4 = call @classify(%t7)
    ; 10 + 20 + 30 + 42 + 99 = 201
    %a1 = add %r0, %r1
    %a2 = add %a1, %r2
    %a3 = add %a2, %r3
    %sw_sum = add %a3, %r4

    ; Overflow checks on u8 and i8:
    ; uadd_overflow(250u8, 10u8) -> (4u8, true)
    %u250 = iconst u8 250
    %u10 = iconst u8 10
    %u_res, %u_ovf = uadd_overflow %u250, %u10

    ; sadd_overflow(100i8, 20i8) -> (120i8, false)
    %s100 = iconst i8 100
    %s20 = iconst i8 20
    %s_res, %s_ovf = sadd_overflow %s100, %s20

    ; usub_overflow(3u32, 5u32) -> (wrap, true)
    %u3 = iconst u32 3
    %u5 = iconst u32 5
    %sub_res, %sub_ovf = usub_overflow %u3, %u5

    ; smul_overflow(20i8, 10i8) -> (wrap, true)
    %m_res, %m_ovf = smul_overflow %s20, %s100

    %one = iconst u64 1
    %zero = iconst u64 0
    %f1 = select %u_ovf, %one, %zero
    %f2 = select %s_ovf, %zero, %one
    %f3 = select %sub_ovf, %one, %zero
    %f4 = select %m_ovf, %one, %zero
    %u_res64 = zext u64 %u_res
    %s_res64 = zext u64 %s_res
    ; 201 + 1 + 1 + 1 + 1 + 4 + 120 = 329
    %t_1 = add %sw_sum, %f1
    %t_2 = add %t_1, %f2
    %t_3 = add %t_2, %f3
    %t_4 = add %t_3, %f4
    %t_5 = add %t_4, %u_res64
    %total = add %t_5, %s_res64
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );
    let out_dir = std::env::temp_dir().join(format!("bedrock-p1-sw-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let path = out_dir.join("p1_sw_ovf.brir");
    fs::write(&path, src).unwrap();

    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", path.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "p1_sw_ovf ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "329");
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase1_mem_intrinsics_and_static_vtables_cross_module_work() {
    let lib_src = r#"
data @msg = "___XYZ"
export data mut @shared_counter align 8 = zero 8
export data @shared_vtable align 8 = [ func @v_add, func @v_mul, data @msg + 3, u64 7 ]

fn @v_add(%x: u64, %y: u64) -> u64 {
  entry:
    %r = add %x, %y
    ret %r
}

fn @v_mul(%x: u64, %y: u64) -> u64 {
  entry:
    %r = mul %x, %y
    ret %r
}
"#;
    let main_src = format!(
        r#"
extern data mut @shared_counter
extern data @shared_vtable
data @tail_table align 8 = [ tail_func @t_done, tail_func @t_step ]
{PRINT_U64_IR}
tail fn @t_done(%n: u64, %acc: u64, %tbl: ptr) -> u64 {{
  entry:
    ret %acc
}}

tail fn @t_step(%n: u64, %acc: u64, %tbl: ptr) -> u64 {{
  entry:
    %one = iconst u64 1
    %zero = iconst u64 0
    %n1 = sub %n, %one
    %acc1 = add %acc, %n
    %is_z = icmp eq %n1, %zero
    %c8 = iconst u64 8
    %off = select %is_z, %zero, %c8
    %slot = ptr_add %tbl, %off
    %fn = load ptr %slot
    tail_call_indirect %fn(%n1, %acc1, %tbl) : (u64, u64, ptr) -> u64
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    ; 1. Verify exported zero-initialized BSS global starts at 0 and is mutable
    %ctr_p = data_addr @shared_counter
    %c0 = load u64 %ctr_p
    %k10 = iconst u64 10
    %c1 = add %c0, %k10
    store u64 %ctr_p, %c1
    %ctr_val = load u64 %ctr_p

    ; 2. Dispatch through exported static .rodata vtable (func relocs + data+addend + inline u64)
    %vt = data_addr @shared_vtable
    %o8 = iconst u64 8
    %o16 = iconst u64 16
    %o24 = iconst u64 24
    %f_add = load ptr %vt
    %p_mul = ptr_add %vt, %o8
    %f_mul = load ptr %p_mul
    %p_str = ptr_add %vt, %o16
    %str_ptr = load ptr %p_str
    %p_tag = ptr_add %vt, %o24
    %tag_val = load u64 %p_tag

    %a = iconst u64 6
    %b = iconst u64 4
    %sum = call_indirect %f_add(%a, %b) : (u64, u64) -> u64
    %prod = call_indirect %f_mul(%a, %b) : (u64, u64) -> u64
    ; str_ptr points to "XYZ" ('X' == 88)
    %ch_x = load u8 %str_ptr
    %ch_x64 = zext u64 %ch_x

    ; 3. memset + memcpy + overlapping memmove
    %buf_a = stack_alloc 16, align 8
    %buf_b = stack_alloc 16, align 8
    %fill_v = iconst u8 5
    %len8 = iconst u64 8
    memset %buf_a, %fill_v, %len8
    %b9 = iconst u8 9
    store u8 %buf_a, %b9
    memcpy %buf_b, %buf_a, %len8
    ; Shift buf_b[0..4] -> buf_b[2..6] (overlapping!) so buf_b[2] becomes 9 and buf_b[3] becomes 5
    %o2 = iconst u64 2
    %o3 = iconst u64 3
    %len4 = iconst u64 4
    %dst_ov = ptr_add %buf_b, %o2
    memmove %dst_ov, %buf_b, %len4
    %m2 = load u8 %dst_ov
    %p3 = ptr_add %buf_b, %o3
    %m3 = load u8 %p3
    %m2_64 = zext u64 %m2
    %m3_64 = zext u64 %m3

    ; 4. Static tail_func dispatch table (sum 1..=5 == 15)
    %tt = data_addr @tail_table
    %n5 = iconst u64 5
    %z0 = iconst u64 0
    %tsum = call @t_step(%n5, %z0, %tt)

    ; Total = ctr_val(10) + sum(10) + prod(24) + ch_x(88) + tag_val(7) + m2(9) + m3(5) + tsum(15) = 168
    %t1 = add %ctr_val, %sum
    %t2 = add %t1, %prod
    %t3 = add %t2, %ch_x64
    %t4 = add %t3, %tag_val
    %t5 = add %t4, %m2_64
    %t6 = add %t5, %m3_64
    %total = add %t6, %tsum
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );
    let out_dir = std::env::temp_dir().join(format!("bedrock-p1-vt-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let lib_path = out_dir.join("lib.brir");
    let main_path = out_dir.join("main.brir");
    fs::write(&lib_path, lib_src).unwrap();
    fs::write(&main_path, main_src).unwrap();

    for (tag, opt_flag) in [("rel", None), ("dev", Some("--no-opt"))] {
        let exe = out_dir.join(format!("app_{tag}"));
        let mut cmd = Command::new(bedrock_bin());
        cmd.args([
            "build",
            lib_path.to_str().unwrap(),
            main_path.to_str().unwrap(),
            "-o",
            exe.to_str().unwrap(),
        ]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let build = cmd.output().unwrap();
        assert!(
            build.status.success(),
            "p1_vt build ({tag}) failed:\n{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let run = Command::new(&exe).output().unwrap();
        assert!(run.status.success());
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "168",
            "p1_vt mismatch ({tag})"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase2_atomics_spinlock_tls_and_pthreads_work() {
    let src = format!(
        r#"
extern fn @pthread_create(ptr, ptr, ptr, ptr) -> i32
extern fn @pthread_join(u64, ptr) -> i32

data mut @spinlock align 8 = zero 8
data mut @locked_counter align 8 = zero 8
data mut @atomic_counter align 8 = zero 8
data mut @tls_total align 8 = zero 8
data mut @volatile_sink align 8 = zero 8
data tls mut @thread_acc align 8 = zero 8

{PRINT_U64_IR}

fn @lock_acquire() -> void {{
  entry:
    %lk = data_addr @spinlock
    %zero = iconst u64 0
    %one = iconst u64 1
    br spin()

  spin:
    %old, %ok = atomic_cmpxchg %lk, %zero, %one, acquire, relaxed
    br_if %ok, done(), spin()

  done:
    ret
}}

fn @lock_release() -> void {{
  entry:
    %lk = data_addr @spinlock
    %zero = iconst u64 0
    atomic_store u64 %lk, %zero, release
    ret
}}

fn @worker(%arg: ptr) -> ptr {{
  entry:
    %tls_p = data_addr @thread_acc
    %lk_ctr = data_addr @locked_counter
    %at_ctr = data_addr @atomic_counter
    %vsink = data_addr @volatile_sink
    %zero = iconst u64 0
    %one = iconst u64 1
    %iters = iconst u64 5000
    %tls_iters = iconst u64 1000
    br loop(%zero)

  loop(%i: u64):
    %done = icmp uge %i, %iters
    br_if %done, tls_loop(%zero), body(%i)

  body(%i2: u64):
    ; 1. Contended spinlock-protected non-atomic increment
    call @lock_acquire()
    %cur = load u64 %lk_ctr
    %nxt = add %cur, %one
    store u64 %lk_ctr, %nxt
    call @lock_release()

    ; 2. Lock-free atomic_rmw add
    %prev = atomic_rmw add %at_ctr, %one, acq_rel

    %i_next = add %i2, %one
    br loop(%i_next)

  tls_loop(%j: u64):
    %tdone = icmp uge %j, %tls_iters
    br_if %tdone, finish(), tls_body(%j)

  tls_body(%j2: u64):
    ; Each OS thread has an isolated @thread_acc starting at 0
    %tv = load u64 %tls_p
    %tv1 = add %tv, %one
    store u64 %tls_p, %tv1
    %j_next = add %j2, %one
    br tls_loop(%j_next)

  finish:
    ; Volatile store/load + fence + add thread-local total into shared atomic accumulator
    %mine = load u64 %tls_p
    store u64 %vsink, %mine [volatile]
    %vchk = load u64 %vsink [volatile]
    fence seq_cst
    %tot_p = data_addr @tls_total
    %old_tot = atomic_rmw add %tot_p, %mine, seq_cst
    %null = iconst ptr 0
    ret %null
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    ; Allocate space for 4 pthread_t handles (8 bytes each)
    %tids = stack_alloc 32, align 8
    %null = iconst ptr 0
    %wfn = func_addr @worker
    %zero = iconst u64 0
    %one = iconst u64 1
    %c8 = iconst u64 8
    %nthreads = iconst u64 4
    br spawn(%zero)

  spawn(%i: u64):
    %sdone = icmp uge %i, %nthreads
    br_if %sdone, join(%zero), spawn_body(%i)

  spawn_body(%i2: u64):
    %off = mul %i2, %c8
    %slot = ptr_add %tids, %off
    %rc = call @pthread_create(%slot, %null, %wfn, %null)
    %z32 = iconst i32 0
    %bad = icmp ne %rc, %z32
    trap_if %bad, "pthread_create failed"
    %inext = add %i2, %one
    br spawn(%inext)

  join(%j: u64):
    %jdone = icmp uge %j, %nthreads
    br_if %jdone, verify(), join_body(%j)

  join_body(%j2: u64):
    %joff = mul %j2, %c8
    %jslot = ptr_add %tids, %joff
    %tid = load u64 %jslot
    %jrc = call @pthread_join(%tid, %null)
    %jz32 = iconst i32 0
    %jbad = icmp ne %jrc, %jz32
    trap_if %jbad, "pthread_join failed"
    %jnext = add %j2, %one
    br join(%jnext)

  verify:
    ; Main thread's own TLS slot must remain untouched (0)
    %my_tls_p = data_addr @thread_acc
    %my_tls = load u64 %my_tls_p
    %tls_dirty = icmp ne %my_tls, %zero
    trap_if %tls_dirty, "main thread TLS was corrupted by worker threads"

    %lk_p = data_addr @locked_counter
    %at_p = data_addr @atomic_counter
    %tt_p = data_addr @tls_total
    %v_lk = atomic_load u64 %lk_p, acquire
    %v_at = atomic_load u64 %at_p, acquire
    %v_tt = atomic_load u64 %tt_p, acquire

    ; Expected: 20000 + 20000 + 4000 = 44000
    %s1 = add %v_lk, %v_at
    %total = add %s1, %v_tt
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );

    let out_dir = std::env::temp_dir().join(format!("bedrock-p2-conc-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let path = out_dir.join("p2_conc.brir");
    fs::write(&path, src).unwrap();

    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", path.to_str().unwrap(), "-lpthread"]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "p2_conc ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "44000",
            "p2_conc mismatch ({opt_flag:?})"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase2_real_c_ffi_variadic_byval_sret_and_direct_structs_work() {
    let c_helper = r#"
#include <stdint.h>

struct Big {
    int64_t a;
    int64_t b;
    int64_t c;
};

struct SmallPair {
    int64_t x;
    double y;
};

int64_t c_sum_big(struct Big s, int64_t k) {
    int64_t out = s.a + s.b + s.c + k;
    /* Mutate our by-value copy to prove caller's memory is untouched. */
    s.a = -999999;
    return out;
}

struct Big c_make_big(int64_t x, int64_t y, int64_t z) {
    struct Big r;
    r.a = x;
    r.b = y;
    r.c = z;
    return r;
}

int64_t c_invoke_big_cb(struct Big (*cb)(struct Big), struct Big input) {
    struct Big res = cb(input);
    return res.a * 100 + res.b * 10 + res.c;
}

struct SmallPair c_make_pair(int64_t x, double y) {
    struct SmallPair p;
    p.x = x + 1;
    p.y = y * 2.0;
    return p;
}
"#;

    // Use host-appropriate C ABI for 24-byte `struct Big` and 16-byte `struct SmallPair`.
    let big_param = if cfg!(target_arch = "aarch64") {
        "ptr"
    } else {
        "ptr byval(24, 8)"
    };
    let (pair_ret_sig, pair_unpack_ir) = if cfg!(target_arch = "aarch64") {
        (
            "(u64, u64)",
            r#"
    %px_u, %py_u = call @c_make_pair(%c10, %d45)
    %px = bitcast i64 %px_u
    %py = bitcast f64 %py_u
    %py_i = fptosi i64 %py"#,
        )
    } else {
        (
            "(i64, f64)",
            r#"
    %px, %py = call @c_make_pair(%c10, %d45)
    %py_i = fptosi i64 %py"#,
        )
    };
    let big_copy_for_call = if cfg!(target_arch = "aarch64") {
        r#"
    ; AAPCS64 Rule B.4: >16B non-HFA param is caller-copied before passing pointer.
    %big_copy = stack_alloc 24, align 8
    %c24 = iconst u64 24
    memcpy %big_copy, %big, %c24
    %sum_big = call @c_sum_big(%big_copy, %c5)"#
    } else {
        "    %sum_big = call @c_sum_big(%big, %c5)"
    };

    let brir_src = format!(
        r#"
data @fmt = "%s:%d:%.1f\0"
data @tag = "ok\0"
data @expected = "ok:42:3.5\0"

extern fn @snprintf(ptr, u64, ptr, ...) -> i32
extern fn @strcmp(ptr, ptr) -> i32
extern fn @c_sum_big({big_param}, i64) -> i64
extern fn @c_make_big(ptr sret(24, 8), i64, i64, i64) -> void
extern fn @c_invoke_big_cb(ptr, {big_param}) -> i64
extern fn @c_make_pair(i64, f64) -> {pair_ret_sig}

{PRINT_U64_IR}

; Bedrock callback invoked FROM C with C-ABI sret + struct param passing!
export fn @br_big_cb(%out: ptr sret(24, 8), %inp: {big_param}) -> void {{
  entry:
    %o8 = iconst u64 8
    %o16 = iconst u64 16
    %a = load i64 %inp
    %p_b = ptr_add %inp, %o8
    %b = load i64 %p_b
    %p_c = ptr_add %inp, %o16
    %c = load i64 %p_c

    %one = iconst i64 1
    %two = iconst i64 2
    %three = iconst i64 3
    %na = add %a, %one
    %nb = add %b, %two
    %nc = add %c, %three

    store i64 %out, %na
    %out_b = ptr_add %out, %o8
    store i64 %out_b, %nb
    %out_c = ptr_add %out, %o16
    store i64 %out_c, %nc
    ret
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    ; 1. Variadic libc snprintf("%s:%d:%.1f", "ok", 42, 3.5) -> "ok:42:3.5" (len 9)
    %buf = stack_alloc 64, align 8
    %cap = iconst u64 64
    %fmt = data_addr @fmt
    %tag = data_addr @tag
    %n42 = iconst i32 42
    %f35 = fconst f64 3.5
    %written = call @snprintf(%buf, %cap, %fmt, %tag, %n42, %f35)
    %exp = data_addr @expected
    %cmp = call @strcmp(%buf, %exp)
    %z32 = iconst i32 0
    %str_bad = icmp ne %cmp, %z32
    trap_if %str_bad, "snprintf variadic output mismatch"
    %w64 = sext i64 %written

    ; 2. Call C function returning 24-byte struct via sret(24, 8)
    %big = stack_alloc 24, align 8
    %c10 = iconst i64 10
    %c20 = iconst i64 20
    %c30 = iconst i64 30
    call @c_make_big(%big, %c10, %c20, %c30)

    ; 3. Call C function taking 24-byte struct by value -> 10+20+30+5 = 65
    %c5 = iconst i64 5
{big_copy_for_call}
    ; Verify C mutating its copy did NOT clobber our local `%big.a` (still 10)
    %still_10 = load i64 %big
    %clobbered = icmp ne %still_10, %c10
    trap_if %clobbered, "byval copy semantics violated"

    ; 4. C calls back into Bedrock `@br_big_cb` passing Big(1, 2, 3) -> returns Big(2, 4, 6) -> 246
    %in2 = stack_alloc 24, align 8
    %o8 = iconst u64 8
    %o16 = iconst u64 16
    %i1 = iconst i64 1
    %i2 = iconst i64 2
    %i3 = iconst i64 3
    store i64 %in2, %i1
    %in2_b = ptr_add %in2, %o8
    store i64 %in2_b, %i2
    %in2_c = ptr_add %in2, %o16
    store i64 %in2_c, %i3
    %cb_ptr = func_addr @br_big_cb
    %cb_res = call @c_invoke_big_cb(%cb_ptr, %in2)

    ; 5. Also call `@br_big_cb` indirectly via call_indirect with sret + struct param
    %out_ind = stack_alloc 24, align 8
    call_indirect %cb_ptr(%out_ind, %in2) : (ptr sret(24, 8), {big_param}) -> void
    %ind_b_p = ptr_add %out_ind, %o8
    %ind_b = load i64 %ind_b_p

    ; 6. Direct 16-byte mixed struct return `{{ int64_t, double }}` -> (10+1=11, 4.5*2.0=9.0)
    %d45 = fconst f64 4.5
{pair_unpack_ir}

    ; Total = w64(9) + sum_big(65) + cb_res(246) + ind_b(4) + px(11) + py_i(9) = 344
    %t1 = add %w64, %sum_big
    %t2 = add %t1, %cb_res
    %t3 = add %t2, %ind_b
    %t4 = add %t3, %px
    %total_i = add %t4, %py_i
    %total = bitcast u64 %total_i
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );

    let out_dir = std::env::temp_dir().join(format!("bedrock-p2-ffi-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let c_path = out_dir.join("helper.c");
    let c_obj = out_dir.join("helper.o");
    let brir_path = out_dir.join("ffi_main.brir");
    fs::write(&c_path, c_helper).unwrap();
    fs::write(&brir_path, brir_src).unwrap();

    // Compile C helper with host clang.
    let cc = Command::new("clang")
        .args([
            "-O2",
            "-fPIC",
            "-c",
            c_path.to_str().unwrap(),
            "-o",
            c_obj.to_str().unwrap(),
        ])
        .output()
        .expect("clang must be available to compile C FFI helper");
    assert!(
        cc.status.success(),
        "clang failed compiling helper.c:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );

    for (tag, opt_flag) in [("rel", None), ("dev", Some("--no-opt"))] {
        let br_obj = out_dir.join(format!("ffi_main_{tag}.o"));
        let exe = out_dir.join(format!("ffi_app_{tag}"));

        let mut build_cmd = Command::new(bedrock_bin());
        build_cmd.args([
            "build",
            "-c",
            brir_path.to_str().unwrap(),
            "-o",
            br_obj.to_str().unwrap(),
        ]);
        if let Some(f) = opt_flag {
            build_cmd.arg(f);
        }
        let build = build_cmd.output().unwrap();
        assert!(
            build.status.success(),
            "p2_ffi build ({tag}) failed:\n{}",
            String::from_utf8_lossy(&build.stderr)
        );

        let link = Command::new("clang")
            .args([
                br_obj.to_str().unwrap(),
                c_obj.to_str().unwrap(),
                "-o",
                exe.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            link.status.success(),
            "p2_ffi link ({tag}) failed:\n{}",
            String::from_utf8_lossy(&link.stderr)
        );

        let run = Command::new(&exe).output().unwrap();
        assert!(
            run.status.success(),
            "p2_ffi run ({tag}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "344",
            "p2_ffi mismatch ({tag})"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase3_closure_streams_opt_dump_and_structured_verify_json_work() {
    // Capture threshold=2 in filter, (scale=3, bias=1) in map, and ptr ctx (*ctx=2) in reduce
    // Range 0..6:
    //   filter x > 2 -> [3, 4, 5]
    //   map x*3 + 1  -> [10, 13, 16]
    //   reduce acc + x * (*ctx=2) -> (10+13+16)*2 = 78
    let pipe_src = format!(
        r#"{PRINT_U64_IR}
fn @gt_thresh(%x: u64, %thresh: u64) -> bool {{
  entry:
    %ok = icmp ugt %x, %thresh
    ret %ok
}}

fn @affine(%x: u64, %scale: u64, %bias: u64) -> u64 {{
  entry:
    %p = mul %x, %scale
    %r = add %p, %bias
    ret %r
}}

fn @weighted_acc(%acc: u64, %x: u64, %ctx: ptr) -> u64 {{
  entry:
    %w = load u64 %ctx
    %t = mul %x, %w
    %r = add %acc, %t
    ret %r
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    %z = iconst u64 0
    %n = iconst u64 6
    %thresh = iconst u64 2
    %scale = iconst u64 3
    %bias = iconst u64 1
    %ctx = stack_alloc 8, align 8
    %w = iconst u64 2
    store u64 %ctx, %w

    %s0 = stream_range %z, %n
    %s1 = stream_filter %s0, @gt_thresh(%thresh)
    %s2 = stream_map %s1, @affine(%scale, %bias)
    %total = stream_reduce %s2, %z, @weighted_acc(%ctx)
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );

    let out_dir = std::env::temp_dir().join(format!("bedrock-p3-{}", std::process::id()));
    fs::create_dir_all(&out_dir).unwrap();
    let pipe_path = out_dir.join("p3_pipe.brir");
    fs::write(&pipe_path, pipe_src).unwrap();

    // 1. Run capturing stream pipeline at both -O3 and --no-opt (-O0)
    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", pipe_path.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "p3_pipe ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "78",
            "p3_pipe mismatch ({opt_flag:?})"
        );
    }

    // 2. Inspect `bedrock opt --dump-passes`
    let dump = Command::new(bedrock_bin())
        .args(["opt", pipe_path.to_str().unwrap(), "--dump-passes"])
        .output()
        .unwrap();
    assert!(
        dump.status.success(),
        "bedrock opt --dump-passes failed:\n{}",
        String::from_utf8_lossy(&dump.stderr)
    );
    let dump_txt = String::from_utf8_lossy(&dump.stdout);
    for pass in [
        "; === pass: input ===",
        "; === pass: pipeline_fusion ===",
        "; === pass: soa_lowering ===",
        "; === pass: inline_and_tce ===",
        "; === pass: const_fold ===",
        "; === pass: dce ===",
    ] {
        assert!(
            dump_txt.contains(pass),
            "missing `{pass}` in dump:\n{dump_txt}"
        );
    }
    let after_dce = dump_txt.split("; === pass: dce ===").nth(1).unwrap();
    assert!(
        !after_dce.contains("stream_"),
        "streams should be fused away:\n{after_dce}"
    );

    // 3. Structured JSON diagnostics on verifier failures (codes, notes, fix_hints)
    let bad_dom_path = out_dir.join("bad_dom.brir");
    fs::write(
        &bad_dom_path,
        r#"
fn @bad_dom(%c: bool) -> i64 {
  entry:
    br_if %c, left(), right()
  left:
    %x = iconst i64 1
    br exit()
  right:
    br exit()
  exit:
    ret %x
}
"#,
    )
    .unwrap();
    let chk = Command::new(bedrock_bin())
        .args([
            "check",
            bad_dom_path.to_str().unwrap(),
            "--diagnostics=json",
        ])
        .output()
        .unwrap();
    assert!(!chk.status.success());
    let err_json = String::from_utf8_lossy(&chk.stderr);
    assert!(err_json.contains("\"ok\":false"), "{err_json}");
    assert!(err_json.contains("\"code\":\"E_VERIFY_DOM\""), "{err_json}");
    assert!(
        err_json.contains("\"note\":\"in fn `@bad_dom`, block `exit`\""),
        "{err_json}"
    );
    assert!(err_json.contains("\"fix_hint\":"), "{err_json}");

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase4_cross_compile_dwarf_libraries_and_incremental_cache_work() {
    let out_dir = std::env::temp_dir().join(format!("bedrock-p4-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();

    // 1. Cross-compilation to aarch64-unknown-linux-gnu object file via CLI
    let lib_src = r#"
export fn @mul_add(%a: i64, %b: i64, %c: i64) -> i64 @loc("math.lang":20:1) {
  entry:
    %p = mul %a, %b @loc("math.lang":21:5)
    %r = add %p, %c @loc("math.lang":22:5)
    ret %r
}
"#;
    let lib_path = out_dir.join("math.brir");
    fs::write(&lib_path, lib_src).unwrap();

    let arm_obj = out_dir.join("math_arm64.o");
    let cross = Command::new(bedrock_bin())
        .args([
            "build",
            "-c",
            "--target=aarch64-unknown-linux-gnu",
            "-g",
            lib_path.to_str().unwrap(),
            "-o",
            arm_obj.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cross.status.success(),
        "aarch64 cross build failed:\n{}",
        String::from_utf8_lossy(&cross.stderr)
    );
    let arm_bytes = fs::read(&arm_obj).unwrap();
    assert_eq!(&arm_bytes[0..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([arm_bytes[18], arm_bytes[19]]), 183);

    // 2. DWARF debug info (`-g`) emits valid .debug_line + .debug_info local/param variable metadata
    let dbg_exe_src = format!(
        r#"{PRINT_U64_IR}
export fn @step(%x: u64) -> u64 @loc("demo.lang":10:1) {{
  dbg_var "param_x" = %x arg 1 @loc("demo.lang":10:15)
  dbg_var "local_y" = %y @loc("demo.lang":12:5)
  entry:
    %k = iconst u64 7 @loc("demo.lang":11:5)
    %y = add %x, %k @loc("demo.lang":12:5)
    ret %y
}}
fn @main(%argc: i32, %argv: ptr) -> i32 @loc("demo.lang":15:1) {{
  entry:
    %v = iconst u64 35 @loc("demo.lang":16:5)
    %r = call @step(%v) @loc("demo.lang":17:5)
    call @print_u64(%r) @loc("demo.lang":18:5)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );
    let dbg_path = out_dir.join("dbg_demo.brir");
    let dbg_bin = out_dir.join("dbg_demo");
    fs::write(&dbg_path, dbg_exe_src).unwrap();
    let dbg_build = Command::new(bedrock_bin())
        .args([
            "build",
            "-g",
            "--no-opt",
            dbg_path.to_str().unwrap(),
            "-o",
            dbg_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        dbg_build.status.success(),
        "debug build failed:\n{}",
        String::from_utf8_lossy(&dbg_build.stderr)
    );
    let dbg_run = Command::new(&dbg_bin).output().unwrap();
    assert!(dbg_run.status.success());
    assert_eq!(String::from_utf8_lossy(&dbg_run.stdout).trim(), "42");

    // Portable DWARF inspection (Linux `readelf` / `llvm-dwarfdump`, macOS `dwarfdump`).
    if cfg!(target_os = "macos") {
        let dsym_dwarf = std::path::PathBuf::from(format!("{}.dSYM", dbg_bin.display()))
            .join("Contents/Resources/DWARF")
            .join(dbg_bin.file_name().unwrap());
        let target = if dsym_dwarf.exists() {
            &dsym_dwarf
        } else {
            &dbg_bin
        };
        let dd = Command::new("dwarfdump")
            .args(["--debug-line", "--debug-info", target.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            dd.status.success(),
            "dwarfdump failed:\n{}",
            String::from_utf8_lossy(&dd.stderr)
        );
        let txt = String::from_utf8_lossy(&dd.stdout);
        assert!(
            txt.contains("demo.lang"),
            "missing demo.lang in DWARF:\n{txt}"
        );
        assert!(
            txt.contains("param_x") && txt.contains("local_y"),
            "missing DWARF vars:\n{txt}"
        );
    } else {
        let dwarfdump = Command::new("readelf")
            .args(["--debug-dump=decodedline", dbg_bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(dwarfdump.status.success());
        let dl = String::from_utf8_lossy(&dwarfdump.stdout);
        assert!(
            dl.contains("demo.lang"),
            "missing demo.lang in .debug_line:\n{dl}"
        );
        assert!(
            dl.contains("12") && dl.contains("17"),
            "missing source lines in .debug_line:\n{dl}"
        );

        let info_dump = Command::new("readelf")
            .args(["--debug-dump=info", dbg_bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(info_dump.status.success());
        let info = String::from_utf8_lossy(&info_dump.stdout);
        assert!(
            info.contains("param_x") && info.contains("local_y"),
            "missing DWARF variable metadata in .debug_info:\n{info}"
        );
    }

    // 3. Static library (`.a`) and Shared library (`.so`) packaging linked against C caller
    let static_lib = out_dir.join("libbrmath.a");
    let shared_lib = out_dir.join("libbrmath.so");
    let st_build = Command::new(bedrock_bin())
        .args([
            "build",
            "--static-lib",
            lib_path.to_str().unwrap(),
            "-o",
            static_lib.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st_build.status.success(),
        "static-lib build failed:\n{}",
        String::from_utf8_lossy(&st_build.stderr)
    );
    let sh_build = Command::new(bedrock_bin())
        .args([
            "build",
            "--shared",
            lib_path.to_str().unwrap(),
            "-o",
            shared_lib.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        sh_build.status.success(),
        "shared build failed:\n{}",
        String::from_utf8_lossy(&sh_build.stderr)
    );

    let c_caller = out_dir.join("caller.c");
    fs::write(
        &c_caller,
        r#"
#include <stdint.h>
#include <stdio.h>
extern int64_t mul_add(int64_t a, int64_t b, int64_t c);
int main(void) {
    printf("%lld\n", (long long)mul_add(6, 7, 10));
    return 0;
}
"#,
    )
    .unwrap();

    let exe_static = out_dir.join("use_static");
    let cc_st = Command::new("clang")
        .args([
            c_caller.to_str().unwrap(),
            static_lib.to_str().unwrap(),
            "-o",
            exe_static.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cc_st.status.success(),
        "linking static lib failed:\n{}",
        String::from_utf8_lossy(&cc_st.stderr)
    );
    let run_st = Command::new(&exe_static).output().unwrap();
    assert!(run_st.status.success());
    assert_eq!(String::from_utf8_lossy(&run_st.stdout).trim(), "52");

    let exe_shared = out_dir.join("use_shared");
    let cc_sh = Command::new("clang")
        .args([
            c_caller.to_str().unwrap(),
            shared_lib.to_str().unwrap(),
            &format!("-Wl,-rpath,{}", out_dir.display()),
            "-o",
            exe_shared.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cc_sh.status.success(),
        "linking shared lib failed:\n{}",
        String::from_utf8_lossy(&cc_sh.stderr)
    );
    let run_sh = Command::new(&exe_shared).output().unwrap();
    assert!(run_sh.status.success());
    assert_eq!(String::from_utf8_lossy(&run_sh.stdout).trim(), "52");

    // 4. Incremental `.o` cache + parallel multi-module dev rebuilds
    let cache_dir = out_dir.join("obj_cache");
    let main_path = out_dir.join("app_main.brir");
    let inc_bin = out_dir.join("inc_app");
    let make_main = |k: i64| {
        format!(
            r#"
extern fn @mul_add(i64, i64, i64) -> i64
{PRINT_U64_IR}
fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    %a = iconst i64 6
    %b = iconst i64 7
    %c = iconst i64 {k}
    %r = call @mul_add(%a, %b, %c)
    %ru = bitcast u64 %r
    call @print_u64(%ru)
    %ok = iconst i32 0
    ret %ok
}}
"#
        )
    };
    fs::write(&main_path, make_main(1)).unwrap();

    // First build: 2 compiled, 0 cached
    let b1 = Command::new(bedrock_bin())
        .args([
            "build",
            "--no-opt",
            "--diagnostics=json",
            &format!("--cache-dir={}", cache_dir.display()),
            lib_path.to_str().unwrap(),
            main_path.to_str().unwrap(),
            "-o",
            inc_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b1.status.success(),
        "b1 failed:\n{}",
        String::from_utf8_lossy(&b1.stderr)
    );
    let b1_out = String::from_utf8_lossy(&b1.stdout);
    assert!(b1_out.contains("\"compiled\":2,\"cached\":0"), "{b1_out}");
    assert_eq!(
        String::from_utf8_lossy(&Command::new(&inc_bin).output().unwrap().stdout).trim(),
        "43"
    );

    // Second build (no changes): 0 compiled, 2 cached!
    let b2 = Command::new(bedrock_bin())
        .args([
            "build",
            "--no-opt",
            "--diagnostics=json",
            &format!("--cache-dir={}", cache_dir.display()),
            lib_path.to_str().unwrap(),
            main_path.to_str().unwrap(),
            "-o",
            inc_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b2.status.success());
    let b2_out = String::from_utf8_lossy(&b2.stdout);
    assert!(b2_out.contains("\"compiled\":0,\"cached\":2"), "{b2_out}");

    // Third build (only main changed): 1 compiled, 1 cached!
    fs::write(&main_path, make_main(8)).unwrap();
    let b3 = Command::new(bedrock_bin())
        .args([
            "build",
            "--no-opt",
            "--diagnostics=json",
            &format!("--cache-dir={}", cache_dir.display()),
            lib_path.to_str().unwrap(),
            main_path.to_str().unwrap(),
            "-o",
            inc_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b3.status.success());
    let b3_out = String::from_utf8_lossy(&b3.stdout);
    assert!(b3_out.contains("\"compiled\":1,\"cached\":1"), "{b3_out}");
    assert_eq!(
        String::from_utf8_lossy(&Command::new(&inc_bin).output().unwrap().stdout).trim(),
        "50"
    );

    // Fourth build (changing flags: release `-O3` + `-g` must miss the `-O0` cache!)
    let b4 = Command::new(bedrock_bin())
        .args([
            "build",
            "-g",
            "--diagnostics=json",
            &format!("--cache-dir={}", cache_dir.display()),
            lib_path.to_str().unwrap(),
            main_path.to_str().unwrap(),
            "-o",
            inc_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b4.status.success());
    let b4_out = String::from_utf8_lossy(&b4.stdout);
    assert!(
        b4_out.contains("\"compiled\":2,\"cached\":0"),
        "changing opt/debug flags must invalidate cache: {b4_out}"
    );

    // 5. ThinLTO bitcode emission via CLI (`--lto=thin -c`) + verify link when lld/macOS ld is available
    let lto_obj = out_dir.join("math_lto.o");
    let lto_cmd = Command::new(bedrock_bin())
        .args([
            "build",
            "-c",
            "--lto=thin",
            lib_path.to_str().unwrap(),
            "-o",
            lto_obj.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        lto_cmd.status.success(),
        "ThinLTO emit-obj failed:\n{}",
        String::from_utf8_lossy(&lto_cmd.stderr)
    );
    let lto_bytes = fs::read(&lto_obj).unwrap();
    let is_bc = lto_bytes.starts_with(b"BC\xc0\xde")
        || (lto_bytes.len() >= 20 && lto_bytes.starts_with(b"\xde\xc0\x17\x0b") && {
            let off = u32::from_le_bytes([lto_bytes[8], lto_bytes[9], lto_bytes[10], lto_bytes[11]])
                as usize;
            off.checked_add(4).and_then(|end| lto_bytes.get(off..end)) == Some(b"BC\xc0\xde")
        });
    assert!(
        is_bc,
        "ThinLTO object should start with LLVM bitcode or Darwin wrapper magic, got {:?}",
        &lto_bytes[..lto_bytes.len().min(24)]
    );

    let has_thinlto_linker = cfg!(target_os = "macos")
        || Command::new("ld.lld")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
    if has_thinlto_linker {
        let lto_exe = out_dir.join("inc_app_lto");
        let lto_link = Command::new(bedrock_bin())
            .args([
                "build",
                "--lto=thin",
                lib_path.to_str().unwrap(),
                main_path.to_str().unwrap(),
                "-o",
                lto_exe.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            lto_link.status.success(),
            "ThinLTO linking failed:\n{}",
            String::from_utf8_lossy(&lto_link.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&Command::new(&lto_exe).output().unwrap().stdout).trim(),
            "50"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn phase5_portable_simd_lane_ops_scoped_regions_and_bce_work() {
    let src = format!(
        r#"{PRINT_U64_IR}
fn @region_loop_sum(%n: u64) -> u64 {{
  entry:
    %r = region_enter
    %c8 = iconst u64 8
    %bytes = mul %n, %c8
    ; Allocate 1600 bytes (> 1024B inline stack fast-path -> exercises heap overflow chunk!)
    %buf = region_alloc %r, %bytes, align 16
    ; Also exercise small fast-path allocation inside a nested inner region
    %inner = region_enter
    %c16 = iconst u64 16
    %tmp = region_alloc %inner, %c16, align 8
    %k10 = iconst u64 10
    store u64 %tmp, %k10
    %bonus = load u64 %tmp
    region_exit %inner

    %z = iconst u64 0
    %one = iconst u64 1
    br loop(%z, %bonus)

  loop(%i: u64, %acc: u64):
    %in_b = icmp ult %i, %n
    br_if %in_b, body(), done(%acc)

  body:
    ; Redundant loop bounds check — proven and eliminated by `bounds_check_elim`!
    %oob = icmp uge %i, %n
    trap_if %oob, "redundant_loop_check"
    %off = mul %i, %c8
    %ep = ptr_add %buf, %off
    store u64 %ep, %i
    %lv = load u64 %ep
    %acc1 = add %acc, %lv
    %i1 = add %i, %one
    br loop(%i1, %acc1)

  done(%out: u64):
    region_exit %r
    ret %out
}}

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    ; 1. v4f64 splat + vinsert + vshuffle + vselect + vreduce_add + vextract
    %f1 = fconst f64 1.0
    %f2 = fconst f64 2.0
    %f3 = fconst f64 3.0
    %f4 = fconst f64 4.0
    %f10 = fconst f64 10.0
    %f20 = fconst f64 20.0
    %va0 = vsplat v4f64 %f1
    %va1 = vinsert %va0, %f2, 1
    %va2 = vinsert %va1, %f3, 2
    %va = vinsert %va2, %f4, 3
    %vb0 = vsplat v4f64 %f10
    %vb = vinsert %vb0, %f20, 1
    ; vshuffle(va, vb, [0, 5, 2, 4]) -> [1.0, 20.0, 3.0, 10.0]
    %sh = vshuffle %va, %vb, [0, 5, 2, 4]

    ; Build v4i32 mask: [1, 0, 1, 0] > [0, 0, 0, 0] -> select lanes 0 & 2 from %sh, lanes 1 & 3 from %va
    ; Result: [1.0, 2.0, 3.0, 4.0] -> vreduce_add = 10.0, vextract lane 1 of %sh = 20.0 -> sum = 30
    %z32 = iconst i32 0
    %o32 = iconst i32 1
    %vz = vsplat v4i32 %z32
    %m0 = vinsert %vz, %o32, 0
    %m1 = vinsert %m0, %o32, 2
    %mask = icmp sgt %m1, %vz
    %sel = vselect %mask, %sh, %va
    %red = vreduce_add %sel
    %ex = vextract %sh, 1
    %fsum = fadd %red, %ex
    %simd_u64 = fptoui u64 %fsum

    ; 2. v8i32 + v8i16 bitmask check: negative lanes set all 8 bits -> 0xff == 255
    %neg16 = iconst i16 -1
    %v8s = vsplat v8i16 %neg16
    %bm16 = vbitmask %v8s
    %bm16_u64 = zext u64 %bm16

    ; 3. Scoped region + overflow chunk + eliminated bounds check: 10 + sum(0..200) = 19910
    %n200 = iconst u64 200
    %reg_sum = call @region_loop_sum(%n200)

    ; Total = 30 + 255 + 19910 = 20195
    %t1 = add %simd_u64, %bm16_u64
    %total = add %t1, %reg_sum
    call @print_u64(%total)
    %ok = iconst i32 0
    ret %ok
}}
"#
    );

    let out_dir = std::env::temp_dir().join(format!("bedrock-p5-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();
    let path = out_dir.join("p5_all.brir");
    fs::write(&path, src).unwrap();

    // 1. Verify `bedrock opt --dump-passes` lowers regions and eliminates the redundant loop trap
    let dump = Command::new(bedrock_bin())
        .args(["opt", path.to_str().unwrap(), "--dump-passes"])
        .output()
        .unwrap();
    assert!(
        dump.status.success(),
        "opt dump failed:\n{}",
        String::from_utf8_lossy(&dump.stderr)
    );
    let dump_txt = String::from_utf8_lossy(&dump.stdout);
    assert!(
        dump_txt.contains("; === pass: region_lowering ==="),
        "{dump_txt}"
    );
    assert!(
        dump_txt.contains("; === pass: bounds_check_elim ==="),
        "{dump_txt}"
    );
    let after_bce = dump_txt
        .split("; === pass: bounds_check_elim ===")
        .nth(1)
        .unwrap();
    assert!(
        !after_bce.contains("redundant_loop_check"),
        "bounds_check_elim must remove redundant_loop_check:\n{after_bce}"
    );

    // 2. Run native executable at both -O3 and --no-opt (-O0)
    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args(["run", path.to_str().unwrap()]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "p5_all ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "20195",
            "p5_all mismatch ({opt_flag:?})"
        );
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn dx_cli_multifile_check_stdin_spec_link_inputs_and_spanned_json() {
    use std::io::Write;
    use std::process::Stdio;

    let out_dir = std::env::temp_dir().join(format!("bedrock-dx-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();

    // 1. `bedrock spec` prints the canonical BRIR spec including Lowering Patterns & Gotchas
    let spec_out = Command::new(bedrock_bin()).arg("spec").output().unwrap();
    assert!(spec_out.status.success());
    let spec_txt = String::from_utf8_lossy(&spec_out.stdout);
    assert!(spec_txt.contains("fpext"), "{spec_txt}");
    assert!(
        spec_txt.contains("Lowering Patterns & Gotchas"),
        "{spec_txt}"
    );

    // 2. `bedrock check - --diagnostics=json` reads stdin and returns MULTIPLE spanned errors with user %names
    let bad_stdin_src = r#"fn @broken(%a: i64, %b: i32, %flag: bool) -> i64 {
  entry:
    %sum = add %a, %b
    br_if %flag, left(), right()
  left:
    %secret = iconst i64 9
    br exit()
  right:
    br exit()
  exit:
    ret %secret
}
"#;
    let mut child = Command::new(bedrock_bin())
        .args(["check", "-", "--diagnostics=json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(bad_stdin_src.as_bytes())
        .unwrap();
    let chk_stdin = child.wait_with_output().unwrap();
    assert!(!chk_stdin.status.success());
    let stderr = String::from_utf8_lossy(&chk_stdin.stderr);
    assert!(stderr.contains("\"code\":\"E_VERIFY_TYPE\""), "{stderr}");
    assert!(stderr.contains("\"code\":\"E_VERIFY_DOM\""), "{stderr}");
    assert!(
        stderr.contains("%secret"),
        "expected user %name in diagnostic: {stderr}"
    );
    assert!(stderr.contains("\"file\":\"<stdin>\""), "{stderr}");
    assert!(
        stderr.contains("\"line\":3,"),
        "expected line 3 span: {stderr}"
    );
    assert!(
        stderr.contains("\"line\":11,"),
        "expected line 11 span: {stderr}"
    );

    // 3. Multi-file `bedrock check a.brir b.brir --diagnostics=json` catches cross-module link mismatch
    let mod_a = out_dir.join("mod_a.brir");
    let mod_b = out_dir.join("mod_b.brir");
    fs::write(
        &mod_a,
        "export fn @scale(%x: f32) -> f64 {\n entry:\n %d = fpext f64 %x\n ret %d\n}\n",
    )
    .unwrap();
    fs::write(
        &mod_b,
        "extern fn @scale(f64) -> f64\nfn @main() -> i32 {\n entry:\n %x = fconst f64 1.5\n _ = call @scale(%x)\n %z = iconst i32 0\n ret %z\n}\n",
    )
    .unwrap();
    let bad_link = Command::new(bedrock_bin())
        .args([
            "check",
            mod_a.to_str().unwrap(),
            mod_b.to_str().unwrap(),
            "--diagnostics=json",
        ])
        .output()
        .unwrap();
    assert!(!bad_link.status.success());
    let link_err = String::from_utf8_lossy(&bad_link.stderr);
    assert!(
        link_err.contains("\"code\":\"E_VERIFY_LINK\""),
        "{link_err}"
    );

    // 4. Multi-file `bedrock run` + native `.o` + `-L` / `-l` + `-Wl,...` + fpext/fptrunc/func_addr @extern/unreachable/float data
    let c_lib_src = r#"
#include <stdint.h>
int64_t c_triple_i64(int64_t x) { return x * 3; }
"#;
    let c_path = out_dir.join("c_triple.c");
    let c_obj = out_dir.join("c_triple.o");
    let c_ar = out_dir.join("libctriple.a");
    fs::write(&c_path, c_lib_src).unwrap();
    let cc = Command::new("clang")
        .args([
            "-O2",
            "-c",
            c_path.to_str().unwrap(),
            "-o",
            c_obj.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cc.status.success());
    let ar = Command::new("ar")
        .args(["rcs", c_ar.to_str().unwrap(), c_obj.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ar.status.success());

    let lib_brir = out_dir.join("math_lib.brir");
    let main_brir = out_dir.join("app_main.brir");
    fs::write(
        &lib_brir,
        r#"
data @fvals align 8 = [ f32 2.5, f64 3.5 ]
export fn @mix_floats(%x: f32) -> i64 {
  entry:
    %p = data_addr @fvals
    %a = load f32 %p
    %off4 = iconst u64 4
    %pb = ptr_add %p, %off4
    %b = load f64 %pb
    %ax = fadd %a, %x
    %ax64 = fpext f64 %ax
    %sum = fadd %ax64, %b
    %trunc = fptrunc f32 %sum
    %res = fptosi i64 %trunc
    ret %res
}
"#,
    )
    .unwrap();
    fs::write(
        &main_brir,
        format!(
            r#"{PRINT_U64_IR}
extern fn @mix_floats(f32) -> i64
extern fn @c_triple_i64(i64) -> i64

fn @main(%argc: i32, %argv: ptr) -> i32 {{
  entry:
    %f = fconst f32 4.0
    ; mix_floats(4.0) = (2.5 + 4.0) + 3.5 = 10
    %m = call @mix_floats(%f)
    ; Take address of extern C fn and invoke via call_indirect -> 10 * 3 = 30
    %fp = func_addr @c_triple_i64
    %t = call_indirect %fp(%m) : (i64) -> i64
    %hex = iconst i64 0x0A
    %bin = iconst i64 0b0010
    %s1 = add %t, %hex
    %s2 = add %s1, %bin
    ; 30 + 10 + 2 = 42
    %ok_flag = iconst bool true
    br_if %ok_flag, finish(%s2), impossible()

  finish(%val: i64):
    %u = bitcast u64 %val
    call @print_u64(%u)
    %z = iconst i32 0
    ret %z

  impossible:
    unreachable
}}
"#
        ),
    )
    .unwrap();

    // Multi-file `bedrock check` passes cleanly!
    let ok_chk = Command::new(bedrock_bin())
        .args([
            "check",
            lib_brir.to_str().unwrap(),
            main_brir.to_str().unwrap(),
            "--diagnostics=json",
        ])
        .output()
        .unwrap();
    assert!(
        ok_chk.status.success(),
        "multi-file check failed:\n{}",
        String::from_utf8_lossy(&ok_chk.stderr)
    );
    assert!(String::from_utf8_lossy(&ok_chk.stdout).contains("\"ok\":true"));

    // Multi-file `bedrock run` linking `.o` directly at both -O3 and --no-opt
    for opt_flag in [None, Some("--no-opt")] {
        let mut cmd = Command::new(bedrock_bin());
        cmd.args([
            "run",
            main_brir.to_str().unwrap(),
            lib_brir.to_str().unwrap(),
            c_obj.to_str().unwrap(),
        ]);
        if let Some(f) = opt_flag {
            cmd.arg(f);
        }
        let run = cmd.output().unwrap();
        assert!(
            run.status.success(),
            "multi-file run ({opt_flag:?}) failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42");
    }

    // `bedrock build` with `-L <dir> -lctriple -Wl,...` (host-appropriate linker flag)
    let app_bin = out_dir.join("dx_linked_app");
    let wl_flag = if cfg!(target_os = "macos") {
        "-Wl,-dead_strip"
    } else {
        "-Wl,--as-needed"
    };
    let build = Command::new(bedrock_bin())
        .args([
            "build",
            main_brir.to_str().unwrap(),
            lib_brir.to_str().unwrap(),
            "-L",
            out_dir.to_str().unwrap(),
            "-lctriple",
            wl_flag,
            "-o",
            app_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "build with -L/-l/-Wl failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run_app = Command::new(&app_bin).output().unwrap();
    assert!(run_app.status.success());
    assert_eq!(String::from_utf8_lossy(&run_app.stdout).trim(), "42");

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn cli_version_subcommand_help_doctor_opt_levels_and_single_pass_recovery() {
    use std::io::Write;
    use std::process::Stdio;

    // 1. `--version` and `-V` (text and JSON)
    let ver = Command::new(bedrock_bin())
        .arg("--version")
        .output()
        .unwrap();
    assert!(ver.status.success());
    assert!(
        String::from_utf8_lossy(&ver.stdout).contains("bedrock "),
        "{}",
        String::from_utf8_lossy(&ver.stdout)
    );
    let ver_json = Command::new(bedrock_bin())
        .args(["-V", "--diagnostics=json"])
        .output()
        .unwrap();
    assert!(ver_json.status.success());
    assert!(String::from_utf8_lossy(&ver_json.stdout).contains("\"ok\":true"));

    // 2. Per-subcommand `--help` exits 0 with focused usage
    for sub in [
        "check",
        "opt",
        "emit-ir",
        "emit-llvm",
        "build",
        "run",
        "doctor",
        "spec",
    ] {
        let help = Command::new(bedrock_bin())
            .args([sub, "--help"])
            .output()
            .unwrap();
        assert!(
            help.status.success(),
            "`bedrock {sub} --help` failed: {}",
            String::from_utf8_lossy(&help.stderr)
        );
        assert!(
            String::from_utf8_lossy(&help.stdout).contains("USAGE:"),
            "`bedrock {sub} --help` missing USAGE"
        );
    }

    // 3. `bedrock doctor` (text and JSON)
    let doc = Command::new(bedrock_bin()).arg("doctor").output().unwrap();
    assert!(
        doc.status.success(),
        "bedrock doctor failed:\n{}\n{}",
        String::from_utf8_lossy(&doc.stdout),
        String::from_utf8_lossy(&doc.stderr)
    );
    let doc_json = Command::new(bedrock_bin())
        .args(["doctor", "--diagnostics=json"])
        .output()
        .unwrap();
    assert!(doc_json.status.success());
    let dj = String::from_utf8_lossy(&doc_json.stdout);
    assert!(dj.contains("\"ok\":true"), "{dj}");
    assert!(dj.contains("\"clang\":{\"found\":true"), "{dj}");

    // 4. `bedrock check - --diagnostics=json` reports parse + resolution + verify errors in ONE pass
    let mixed_err_ir = "\
fn @bad(%x: i32) -> i64 {
  entry:
    %a = iconst u64 1
    %b = add %x, %a
    %c = add %undef, %a
    %d = addd %x, %x
    ret %b
}
";
    let mut child = Command::new(bedrock_bin())
        .args(["check", "-", "--diagnostics=json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(mixed_err_ir.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("\"code\":\"E_PARSE\""), "{stderr}");
    assert!(stderr.contains("unknown opcode `addd`"), "{stderr}");
    assert!(stderr.contains("undefined SSA value `%undef`"), "{stderr}");
    assert!(stderr.contains("\"code\":\"E_VERIFY_TYPE\""), "{stderr}");

    // 5. `-O0`/`-O1`/`-O2`/`-O3`/`-Os` and unified `--lto=false` in `bedrock build` + `run`
    let out_dir = std::env::temp_dir().join(format!("bedrock-cli-polish-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();

    // Intentionally use a non-.brir extension `.ir` to verify `bedrock run a.ir b.ir -- args` works!
    let helper_ir = out_dir.join("helper.ir");
    let main_ir = out_dir.join("main.ir");
    fs::write(
        &helper_ir,
        "export fn @answer() -> i32 {\n  entry:\n    %v = iconst i32 42\n    ret %v\n}\n",
    )
    .unwrap();
    fs::write(
        &main_ir,
        "extern fn @answer() -> i32\nfn @main(%argc: i32, %argv: ptr) -> i32 {\n  entry:\n    %v = call @answer()\n    %sum = add %v, %argc\n    ret %sum\n}\n",
    )
    .unwrap();

    // `bedrock build` with `-Os --lto=false`
    let bin = out_dir.join("app_os");
    let build_os = Command::new(bedrock_bin())
        .args([
            "build",
            "-Os",
            "--lto=false",
            helper_ir.to_str().unwrap(),
            main_ir.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_os.status.success(),
        "build -Os --lto=false failed: {}",
        String::from_utf8_lossy(&build_os.stderr)
    );
    let run_os = Command::new(&bin).output().unwrap();
    assert_eq!(run_os.status.code(), Some(43)); // 42 + argc(1)

    // `bedrock run` with `-O2`, non-`.brir` multi-file inputs before `--`, and program arg after `--`
    let run_o2 = Command::new(bedrock_bin())
        .args([
            "run",
            "-O2",
            helper_ir.to_str().unwrap(),
            main_ir.to_str().unwrap(),
            "--",
            "hello",
        ])
        .output()
        .unwrap();
    assert_eq!(run_o2.status.code(), Some(44)); // 42 + argc(2)

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn cli_full_lto_pgo_and_doctor_profdata() {
    // 1. `bedrock doctor --diagnostics=json` reports `profdata`
    let doc_json = Command::new(bedrock_bin())
        .args(["doctor", "--diagnostics=json"])
        .output()
        .unwrap();
    assert!(doc_json.status.success());
    let dj = String::from_utf8_lossy(&doc_json.stdout);
    assert!(dj.contains("\"profdata\":"), "{dj}");

    let out_dir = std::env::temp_dir().join(format!("bedrock-cli-ltopgo-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();

    let src_file = out_dir.join("app.brir");
    fs::write(
        &src_file,
        r#"
export fn @tri(%n: i64 noundef) -> i64 [pure, willreturn, noundef] {
  entry:
    %z = iconst i64 0
    %one = iconst i64 1
    br loop(%z, %z)
  loop(%i: i64, %acc: i64):
    %c = icmp slt %i, %n
    br_if %c, body(), done(%acc)
  body:
    %acc2 = add nsw %acc, %i
    %i2 = add nsw %i, %one
    br loop(%i2, %acc2) [loop(vectorize)]
  done(%res: i64):
    ret %res
}

fn @main() -> i32 {
  entry:
    %n = iconst i64 10
    %s = call @tri(%n)
    %r = trunc i32 %s
    ret %r
}
"#,
    )
    .unwrap();

    // 2. `bedrock build --lto=full`
    let bin_lto = out_dir.join("app_lto");
    let build_lto = Command::new(bedrock_bin())
        .args([
            "build",
            "--lto=full",
            src_file.to_str().unwrap(),
            "-o",
            bin_lto.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_lto.status.success(),
        "build --lto=full failed: {}",
        String::from_utf8_lossy(&build_lto.stderr)
    );
    let run_lto = Command::new(&bin_lto).output().unwrap();
    assert_eq!(run_lto.status.code(), Some(45));

    // 3. `bedrock build --pgo-generate=<dir>` -> run -> merge -> `bedrock build --pgo-use=<profdata>`
    let prof_dir = out_dir.join("profraw");
    fs::create_dir_all(&prof_dir).unwrap();
    let bin_gen = out_dir.join("app_pgo_gen");
    let build_gen = Command::new(bedrock_bin())
        .args([
            "build",
            &format!("--pgo-generate={}", prof_dir.display()),
            src_file.to_str().unwrap(),
            "-o",
            bin_gen.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_gen.status.success(),
        "build --pgo-generate failed: {}",
        String::from_utf8_lossy(&build_gen.stderr)
    );
    let run_gen = Command::new(&bin_gen).output().unwrap();
    assert_eq!(run_gen.status.code(), Some(45));

    let profraws: Vec<_> = fs::read_dir(&prof_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("profraw"))
        .collect();
    assert!(!profraws.is_empty(), "expected .profraw output");

    let profdata = out_dir.join("app.profdata");
    bedrock_sdk::merge_pgo_profiles(&profraws, &profdata).expect("merge_pgo_profiles");

    let bin_use = out_dir.join("app_pgo_use");
    let build_use = Command::new(bedrock_bin())
        .args([
            "build",
            &format!("--pgo-use={}", profdata.display()),
            src_file.to_str().unwrap(),
            "-o",
            bin_use.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build_use.status.success(),
        "build --pgo-use failed: {}",
        String::from_utf8_lossy(&build_use.stderr)
    );
    let run_use = Command::new(&bin_use).output().unwrap();
    assert_eq!(run_use.status.code(), Some(45));

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn cli_spec_and_guide_embed_docs() {
    let spec_out = Command::new(bedrock_bin()).args(["spec"]).output().unwrap();
    assert!(spec_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&spec_out.stdout),
        bedrock_ir::BRIR_SPEC
    );

    let guide_out = Command::new(bedrock_bin())
        .args(["guide"])
        .output()
        .unwrap();
    assert!(guide_out.status.success());
    let guide_txt = String::from_utf8_lossy(&guide_out.stdout);
    assert_eq!(guide_txt, bedrock_ir::LOWERING_GUIDE);
    assert!(guide_txt.contains("# Bedrock Lowering Guide"));

    let alias_out = Command::new(bedrock_bin())
        .args(["spec", "--lowering"])
        .output()
        .unwrap();
    assert!(alias_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&alias_out.stdout),
        bedrock_ir::LOWERING_GUIDE
    );

    let bad_spec = Command::new(bedrock_bin())
        .args(["spec", "--unknown"])
        .output()
        .unwrap();
    assert!(!bad_spec.status.success());

    let bad_guide = Command::new(bedrock_bin())
        .args(["guide", "extra"])
        .output()
        .unwrap();
    assert!(!bad_guide.status.success());
}
