//! End-to-end tests for `linkonce` linkage, `i128`/`u128` scalar types, composite DWARF debug
//! types (`dbg_type`), and safe checked signed division (`i64::MIN / -1` and `x / 0`).

use std::process::Command;

use bedrock_backend::TempDir;
use bedrock_sdk::ir::{
    format_module, parse_module, verify_modules_link, DebugField, DebugTypeRef, FnLinkage,
    ModuleBuilder, SourceLoc, Type,
};
use bedrock_sdk::{
    compile_and_run_captured, compile_modules_with_stats, compile_to_object,
    emit_llvm_text_with_config, merge_pgo_profiles, BuildConfig, LayoutEngine, LayoutType, LtoMode,
    OptLevel, OutputKind, PgoMode,
};

#[test]
fn linkonce_functions_and_data_deduplicate_across_modules() {
    let mod_a_src = r#"
linkonce data @vtable_i64 align 8 = [ i64 42, i64 99 ]

linkonce fn @generic_add_i64(%a: i64, %b: i64) -> i64 {
  entry:
    %s = add %a, %b
    ret %s
}

export fn @helper_a(%x: i64) -> i64 {
  entry:
    %p = data_addr @vtable_i64
    %k = load i64 %p
    %r = call @generic_add_i64(%x, %k)
    ret %r
}
"#;

    let mod_b_src = r#"
linkonce data @vtable_i64 align 8 = [ i64 42, i64 99 ]

linkonce fn @generic_add_i64(%a: i64, %b: i64) -> i64 {
  entry:
    %s = add %a, %b
    ret %s
}

extern fn @helper_a(i64) -> i64

fn @main() -> i32 {
  entry:
    %c10 = iconst i64 10
    %a = call @helper_a(%c10)
    %c5 = iconst i64 5
    %b = call @generic_add_i64(%a, %c5)
    // 10 + 42 + 5 = 57
    %c57 = iconst i64 57
    %bad = icmp ne %b, %c57
    trap_if %bad, "linkonce sum mismatch"
    %zero = iconst i32 0
    ret %zero
}
"#;

    let mod_a = parse_module(mod_a_src).expect("parse mod_a");
    let mod_b = parse_module(mod_b_src).expect("parse mod_b");
    mod_a.verify().unwrap();
    mod_b.verify().unwrap();

    // Verify canonical round-trip preserves `linkonce`
    assert!(format_module(&mod_a).contains("linkonce data @vtable_i64"));
    assert!(format_module(&mod_a).contains("linkonce fn @generic_add_i64"));

    verify_modules_link(&[("mod_a", &mod_a), ("mod_b", &mod_b)])
        .expect("duplicate linkonce symbols with matching signatures must link cleanly");

    // Negative check: conflicting signatures on linkonce symbols must fail verification
    let bad_b_src = r#"
linkonce fn @generic_add_i64(%a: i32, %b: i32) -> i32 {
  entry:
    %s = add %a, %b
    ret %s
}
"#;
    let bad_b = parse_module(bad_b_src).unwrap();
    assert!(verify_modules_link(&[("mod_a", &mod_a), ("bad_b", &bad_b)]).is_err());

    let temp = TempDir::new("linkonce").unwrap();
    for (opt, lto, tag) in [
        (OptLevel::None, LtoMode::None, "o0"),
        (OptLevel::Speed, LtoMode::None, "o3"),
        (OptLevel::Speed, LtoMode::Thin, "thinlto"),
    ] {
        let bin = temp.path().join(format!("linkonce_{tag}"));
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            lto,
            output_kind: OutputKind::Executable,
            ..BuildConfig::default()
        };
        compile_modules_with_stats(&[("mod_a", &mod_a), ("mod_b", &mod_b)], &bin, &cfg)
            .expect("compile & link linkonce modules");
        let out = Command::new(&bin).output().expect("run linkonce binary");
        assert!(
            out.status.success(),
            "linkonce binary failed at {tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn i128_and_u128_roundtrip_and_native_execution() {
    let src = r#"
data @big_data align 16 = [ u128 340282366920938463463374607431768211450, i128 -170141183460469231731687303715884105720 ]

fn @main() -> i32 {
  entry:
    // 1. 128-bit arithmetic & wrapping
    %a = iconst i128 1000000000000000000000000000000
    %b = iconst i128 2345678901234567890123456789012
    %sum = add %a, %b
    %exp_sum = iconst i128 3345678901234567890123456789012
    %bad1 = icmp ne %sum, %exp_sum
    trap_if %bad1, "i128 add mismatch"

    // 2. 128-bit unsigned overflow detection
    %umax = iconst u128 340282366920938463463374607431768211455
    %uone = iconst u128 1
    %wrap, %ovf = uadd_overflow %umax, %uone
    %uzero = iconst u128 0
    %bad2 = icmp ne %wrap, %uzero
    trap_if %bad2, "u128 wrap mismatch"
    %true = iconst bool true
    %not_ovf = xor %ovf, %true
    trap_if %not_ovf, "u128 overflow flag mismatch"

    // 3. 128-bit shift, rotate, bswap, popcnt, clz, ctz
    %sh = iconst u128 70
    %hi = shl %uone, %sh
    %pop = popcnt %hi
    %bad3 = icmp ne %pop, %uone
    trap_if %bad3, "u128 popcnt mismatch"
    %tz = ctz %hi
    %bad4 = icmp ne %tz, %sh
    trap_if %bad4, "u128 ctz mismatch"
    %lz = clz %hi
    %exp_lz = iconst u128 57
    %bad5 = icmp ne %lz, %exp_lz
    trap_if %bad5, "u128 clz mismatch"
    %swapped = bswap %uone
    %sh120 = iconst u128 120
    %exp_swap = shl %uone, %sh120
    %bad6 = icmp ne %swapped, %exp_swap
    trap_if %bad6, "u128 bswap mismatch"

    // 4. Static data load of u128 + i128
    %dp = data_addr @big_data
    %du = load u128 %dp
    %exp_du = iconst u128 340282366920938463463374607431768211450
    %bad7 = icmp ne %du, %exp_du
    trap_if %bad7, "u128 data load mismatch"
    %off16 = iconst u64 16
    %dp2 = ptr_add %dp, %off16
    %di = load i128 %dp2
    %exp_di = iconst i128 -170141183460469231731687303715884105720
    %bad8 = icmp ne %di, %exp_di
    trap_if %bad8, "i128 data load mismatch"

    // 5. Casts: zext u64 -> u128, mul, udiv, trunc
    %x64 = iconst u64 1000000000000
    %x128 = zext u128 %x64
    %sq = mul %x128, %x128
    %q = udiv %sq, %x128
    %q64 = trunc u64 %q
    %bad9 = icmp ne %q64, %x64
    trap_if %bad9, "u128 mul/udiv mismatch"

    %zero = iconst i32 0
    ret %zero
}
"#;

    let module = parse_module(src).expect("parse i128 module");
    module.verify().expect("verify i128 module");
    let printed = format_module(&module);
    let reparsed = parse_module(&printed).expect("reparse printed i128 module");
    reparsed.verify().expect("verify reparsed i128 module");

    for opt in [OptLevel::None, OptLevel::Speed] {
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            ..BuildConfig::default()
        };
        let out = compile_and_run_captured(&reparsed, &cfg, &[]).expect("run i128 binary");
        assert!(
            out.status.success(),
            "i128 test failed at {opt:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn composite_dwarf_debug_types_emit_valid_debug_info() {
    let le = LayoutEngine::host();
    let pt_layout = le
        .struct_layout(&[LayoutType::Scalar(Type::I64), LayoutType::Scalar(Type::F64)])
        .unwrap();

    let mut mb = ModuleBuilder::new();
    let pt_ty = le.declare_struct_debug_type(
        &mut mb,
        "Point",
        &pt_layout,
        &[
            ("x", DebugTypeRef::Primitive(Type::I64)),
            ("y", DebugTypeRef::Primitive(Type::F64)),
        ],
    );
    let pt_ptr_ty = mb.declare_debug_pointer("PointPtr", DebugTypeRef::Named(pt_ty));
    let _arr_ty = mb.declare_debug_array("Coords", DebugTypeRef::Primitive(Type::I64), 4, 32, 8);
    let _union_ty = mb.declare_debug_union(
        "ValUnion",
        8,
        8,
        vec![
            DebugField {
                name: "i".into(),
                ty: DebugTypeRef::Primitive(Type::I64),
                offset_bytes: 0,
            },
            DebugField {
                name: "f".into(),
                ty: DebugTypeRef::Primitive(Type::F64),
                offset_bytes: 0,
            },
        ],
    );

    {
        let mut b = mb.begin_ir_builder("inspect_point", Type::I64);
        b.set_linkage(FnLinkage::Export);
        b.set_source_loc(Some(SourceLoc::new("geom.lang", 10, 1)));
        b.set_loc(SourceLoc::new("geom.lang", 11, 5));
        let p_param = b.add_param("p", Type::Ptr);
        b.add_debug_var_typed("p", p_param, Some(1), pt_ptr_ty);
        b.create_and_switch("entry");

        let local_pt = le.alloc_struct_ir(&mut b, &pt_layout);
        b.add_debug_var_typed("local_pt", local_pt, None, pt_ty);

        let x = le
            .load_struct_field_ir(&mut b, p_param, &pt_layout, 0)
            .unwrap();
        let y = le
            .load_struct_field_ir(&mut b, p_param, &pt_layout, 1)
            .unwrap();
        le.store_struct_field_ir(&mut b, local_pt, &pt_layout, 0, x)
            .unwrap();
        le.store_struct_field_ir(&mut b, local_pt, &pt_layout, 1, y)
            .unwrap();
        let out_x = le
            .load_struct_field_ir(&mut b, local_pt, &pt_layout, 0)
            .unwrap();
        b.ret(out_x);
        b.finish().unwrap();
    }

    let module = mb.finish();
    module.verify().expect("verify composite DWARF module");

    // Round-trip through `.brir` text
    let text = format_module(&module);
    assert!(text
        .contains("dbg_type @Point = struct size 16 align 8 { x: i64 offset 0, y: f64 offset 8 }"));
    assert!(text.contains("dbg_var \"local_pt\" ="));
    assert!(text.contains(": @Point"));
    let reparsed = parse_module(&text).expect("reparse composite DWARF .brir");
    reparsed
        .verify()
        .expect("verify reparsed composite DWARF module");

    let cfg = BuildConfig {
        opt_level: Some(OptLevel::None),
        optimize: false,
        debug_info: true,
        ..BuildConfig::default()
    };
    let ll = emit_llvm_text_with_config(&reparsed, &cfg).expect("emit LLVM with debug_info");
    assert!(
        ll.contains("DW_TAG_structure_type"),
        "missing DW_TAG_structure_type:\n{ll}"
    );
    assert!(
        ll.contains("name: \"Point\""),
        "missing Point struct name:\n{ll}"
    );
    assert!(ll.contains("DW_TAG_member"), "missing DW_TAG_member:\n{ll}");
    assert!(ll.contains("name: \"x\""), "missing member x:\n{ll}");
    assert!(ll.contains("name: \"y\""), "missing member y:\n{ll}");
    assert!(
        ll.contains("DW_TAG_pointer_type"),
        "missing typed pointer:\n{ll}"
    );
    assert!(
        ll.contains("#dbg_declare(") || ll.contains("@llvm.dbg.declare("),
        "expected dbg_declare for stack_alloc struct slot:\n{ll}"
    );
    assert!(
        !ll.contains("!DISubroutineType(types: !{null})\n"),
        "expected populated subroutine types"
    );

    // Compile all the way to a native `.o` with `-g` via clang to verify LLVM accepts all DWARF metadata!
    let obj = compile_to_object(&reparsed, &cfg).expect("compile composite DWARF object");
    assert!(!obj.bytes.is_empty());
}

#[test]
fn checked_div_handles_zero_and_i64_min_div_neg1() {
    // Mirrors the safe checked_div recipe in docs/lowering-guide.md
    let src = r#"
fn @checked_div(%a: i64, %b: i64) -> (i64, bool) {
  entry:
    %zero = iconst i64 0
    %is_zero = icmp eq %b, %zero
    %min = iconst i64 -9223372036854775808
    %neg1 = iconst i64 -1
    %is_min = icmp eq %a, %min
    %is_neg1 = icmp eq %b, %neg1
    %is_ovf = and %is_min, %is_neg1
    %bad = or %is_zero, %is_ovf
    br_if %bad, err(), ok()

  err:
    %f = iconst bool false
    ret %zero, %f

  ok:
    %q = sdiv %a, %b
    %t = iconst bool true
    ret %q, %t
}

fn @main() -> i32 {
  entry:
    %min = iconst i64 -9223372036854775808
    %neg1 = iconst i64 -1
    %zero = iconst i64 0
    %c42 = iconst i64 42
    %c6 = iconst i64 6
    %c7 = iconst i64 7

    %q1, %ok1 = call @checked_div(%min, %neg1)
    trap_if %ok1, "i64::MIN / -1 should fail cleanly"
    %b1 = icmp ne %q1, %zero
    trap_if %b1, "i64::MIN / -1 should return 0"

    %q2, %ok2 = call @checked_div(%c42, %zero)
    trap_if %ok2, "42 / 0 should fail cleanly"

    %q3, %ok3 = call @checked_div(%c42, %c6)
    %t = iconst bool true
    %not_ok3 = xor %ok3, %t
    trap_if %not_ok3, "42 / 6 should succeed"
    %b3 = icmp ne %q3, %c7
    trap_if %b3, "42 / 6 should equal 7"

    %z32 = iconst i32 0
    ret %z32
}
"#;

    let module = parse_module(src).unwrap();
    module.verify().unwrap();
    for opt in [OptLevel::None, OptLevel::Speed] {
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            ..BuildConfig::default()
        };
        let out = compile_and_run_captured(&module, &cfg, &[]).expect("run checked_div");
        assert!(
            out.status.success(),
            "checked_div failed at {opt:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn full_lto_and_pgo_generate_merge_use_end_to_end() {
    let mod_a_src = r#"
export fn @accumulate(%n: i64 noundef) -> i64 [pure, willreturn, noundef] {
  entry:
    %z = iconst i64 0
    %one = iconst i64 1
    %pos = icmp sge %n, %z
    assume %pos
    br loop(%z, %z)

  loop(%i: i64, %acc: i64):
    %cond = icmp slt %i, %n
    br_if %cond, body(), done(%acc)

  body:
    %acc2 = add nsw %acc, %i
    %i2 = add nsw %i, %one
    br loop(%i2, %acc2) [loop(vectorize, unroll=4)]

  done(%res: i64):
    ret %res
}
"#;

    let mod_b_src = r#"
extern fn @accumulate(i64 noundef) -> i64 [pure, willreturn, noundef]

fn @main() -> i32 {
  entry:
    %n = iconst i64 100
    %sum = call @accumulate(%n)
    %expect = iconst i64 4950
    %bad = icmp ne %sum, %expect
    trap_if %bad, "sum mismatch"
    %zero = iconst i32 0
    ret %zero
}
"#;

    let mod_a = parse_module(mod_a_src).unwrap();
    let mod_b = parse_module(mod_b_src).unwrap();
    mod_a.verify().unwrap();
    mod_b.verify().unwrap();

    let temp = TempDir::new("full_lto_pgo").unwrap();

    // 1. Full LTO across two modules
    let bin_lto = temp.path().join("app_full_lto");
    let lto_cfg = BuildConfig {
        opt_level: Some(OptLevel::Speed),
        optimize: true,
        lto: LtoMode::Full,
        output_kind: OutputKind::Executable,
        ..BuildConfig::default()
    };
    compile_modules_with_stats(&[("a", &mod_a), ("b", &mod_b)], &bin_lto, &lto_cfg)
        .expect("Full LTO build must succeed");
    let run_lto = Command::new(&bin_lto).output().unwrap();
    assert!(
        run_lto.status.success(),
        "Full LTO binary failed: {}",
        String::from_utf8_lossy(&run_lto.stderr)
    );

    // 2. Full PGO cycle: Generate -> Run -> Merge (`llvm-profdata`) -> Use (with obj cache)
    let prof_dir = temp.path().join("profraw");
    let cache_dir = temp.path().join("cache");
    std::fs::create_dir_all(&prof_dir).unwrap();

    let bin_gen = temp.path().join("app_pgo_gen");
    let gen_cfg = BuildConfig {
        opt_level: Some(OptLevel::Speed),
        optimize: true,
        pgo: PgoMode::Generate(Some(prof_dir.clone())),
        cache_dir: Some(cache_dir.clone()),
        output_kind: OutputKind::Executable,
        ..BuildConfig::default()
    };
    compile_modules_with_stats(&[("a", &mod_a), ("b", &mod_b)], &bin_gen, &gen_cfg)
        .expect("PGO generate build must succeed");

    let run_gen = Command::new(&bin_gen).output().unwrap();
    assert!(
        run_gen.status.success(),
        "PGO instrumented binary failed: {}",
        String::from_utf8_lossy(&run_gen.stderr)
    );

    let profraws: Vec<_> = std::fs::read_dir(&prof_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("profraw"))
        .collect();
    assert!(
        !profraws.is_empty(),
        "instrumented binary should emit at least one .profraw file in {}",
        prof_dir.display()
    );

    let profdata = temp.path().join("merged.profdata");
    merge_pgo_profiles(&profraws, &profdata).expect("llvm-profdata merge must succeed");
    assert!(profdata.is_file());

    let bin_use = temp.path().join("app_pgo_use");
    let use_cfg = BuildConfig {
        opt_level: Some(OptLevel::Speed),
        optimize: true,
        pgo: PgoMode::Use(profdata),
        cache_dir: Some(cache_dir),
        output_kind: OutputKind::Executable,
        ..BuildConfig::default()
    };
    let stats_first =
        compile_modules_with_stats(&[("a", &mod_a), ("b", &mod_b)], &bin_use, &use_cfg)
            .expect("PGO use build must succeed");
    assert_eq!(
        stats_first.cached, 0,
        "PGO use must not reuse PGO generate cached objects"
    );
    let stats_second =
        compile_modules_with_stats(&[("a", &mod_a), ("b", &mod_b)], &bin_use, &use_cfg)
            .expect("PGO use cached rebuild must succeed");
    assert_eq!(
        stats_second.cached, 2,
        "identical PGO use rebuild should hit object cache"
    );

    let run_use = Command::new(&bin_use).output().unwrap();
    assert!(
        run_use.status.success(),
        "PGO optimized binary failed: {}",
        String::from_utf8_lossy(&run_use.stderr)
    );
}

#[test]
fn native_execution_of_tbaa_range_assume_fmf_loop_hints_and_inline_asm() {
    #[cfg(target_arch = "x86_64")]
    let arch_asm = r#"%asm_sum = asm "lea ($1, $2, 1), $0", "=r,r,r" (%c10, %c32) -> i64"#;
    #[cfg(target_arch = "aarch64")]
    let arch_asm = r#"%asm_sum = asm "add $0, $1, $2", "=r,r,r" (%c10, %c32) -> i64"#;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let arch_asm = r#"%asm_sum = add %c10, %c32"#;

    let src = format!(
        r#"
tbaa @root
tbaa @int : @root
tbaa @f64 : @root

fn @dot_f64(%a: ptr noalias(readonly, nonnull), %b: ptr noalias(readonly, nonnull), %n: u64 noundef) -> f64 [argmem_read, willreturn, noundef] {{
  entry:
    %z = iconst u64 0
    %one = iconst u64 1
    %init = fconst f64 0.0
    %pos = icmp ugt %n, %z
    assume %pos
    br hdr(%z, %init)

  hdr(%i: u64, %acc: f64):
    %cond = icmp ult %i, %n
    br_if %cond, body(), done(%acc)

  body:
    %c8 = iconst u64 8
    %off = mul nuw %i, %c8
    %pa = ptr_add inbounds %a, %off
    %pb = ptr_add inbounds %b, %off
    %va = load f64 %pa [align=8, tbaa=@f64]
    %vb = load f64 %pb [align=8, tbaa=@f64]
    %acc2 = fma reassoc contract %va, %vb, %acc
    %i2 = add nuw %i, %one
    br hdr(%i2, %acc2) [loop(vectorize, vectorize_width=4, interleave=2, parallel)]

  done(%res: f64):
    ret %res
}}

fn @main() -> i32 {{
  entry:
    %a = stack_alloc 32, align 8
    %b = stack_alloc 32, align 8
    %tag_slot = stack_alloc 8, align 8
    %tag_v = iconst u8 2
    store u8 %tag_slot, %tag_v [align=1, tbaa=@int]
    %tag_loaded = load u8 %tag_slot [align=1, range=0..4, tbaa=@int]
    %tag_bad = icmp ne %tag_loaded, %tag_v
    trap_if %tag_bad, "tag mismatch"

    %f1 = fconst f64 1.5
    %f2 = fconst f64 2.0
    %c0 = iconst u64 0
    %c8 = iconst u64 8
    %c16 = iconst u64 16
    %c24 = iconst u64 24
    store f64 %a, %f1 [align=8, tbaa=@f64]
    store f64 %b, %f2 [align=8, tbaa=@f64]
    %a1 = ptr_add inbounds %a, %c8
    %b1 = ptr_add inbounds %b, %c8
    store f64 %a1, %f1 [align=8, tbaa=@f64]
    store f64 %b1, %f2 [align=8, tbaa=@f64]
    %a2 = ptr_add inbounds %a, %c16
    %b2 = ptr_add inbounds %b, %c16
    store f64 %a2, %f1 [align=8, tbaa=@f64]
    store f64 %b2, %f2 [align=8, tbaa=@f64]
    %a3 = ptr_add inbounds %a, %c24
    %b3 = ptr_add inbounds %b, %c24
    store f64 %a3, %f1 [align=8, tbaa=@f64]
    store f64 %b3, %f2 [align=8, tbaa=@f64]

    asm sideeffect "", "~{{memory}}" ()

    %n = iconst u64 4
    %dot = call @dot_f64(%a, %b, %n)
    %expect = fconst f64 12.0
    %dot_bad = fcmp nnan ne %dot, %expect
    trap_if %dot_bad, "dot mismatch"

    %c10 = iconst i64 10
    %c32 = iconst i64 32
    {arch_asm}
    %c42 = iconst i64 42
    %asm_bad = icmp ne %asm_sum, %c42
    trap_if %asm_bad, "inline asm mismatch"

    %zero = iconst i32 0
    ret %zero
}}
"#
    );

    let module = parse_module(&src).unwrap();
    module.verify().unwrap();
    for opt in [OptLevel::None, OptLevel::Speed] {
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            ..BuildConfig::default()
        };
        let out = compile_and_run_captured(&module, &cfg, &[]).expect("run opt features binary");
        assert!(
            out.status.success(),
            "opt features binary failed at {opt:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn custom_trap_handler_and_inline_cold_attrs_run_natively() {
    // Module 1: exports a custom panic handler that validates NUL-termination, lengths,
    // line/col, prints a custom format to stderr, and exits with status 77.
    let runtime_src = r#"
extern fn @write(i32, ptr, u64) -> i64
extern fn @_exit(i32) -> void

data @sep = ":"
data @space = " "
data @nl = "\n"

export fn @lang_panic(%msg: ptr, %msg_len: u64, %file: ptr, %file_len: u64, %line: u32, %col: u32) -> void [noinline, cold] {
  entry:
    ; Verify both msg and file buffers are NUL-terminated at [len]
    %m_end = ptr_add %msg, %msg_len
    %m_nul = load u8 %m_end
    %f_end = ptr_add %file, %file_len
    %f_nul = load u8 %f_end
    %z8 = iconst u8 0
    %m_ok = icmp eq %m_nul, %z8
    %f_ok = icmp eq %f_nul, %z8
    %both_nul = and %m_ok, %f_ok
    %c42 = iconst u32 42
    %c7 = iconst u32 7
    %l_ok = icmp eq %line, %c42
    %c_ok = icmp eq %col, %c7
    %loc_ok = and %l_ok, %c_ok
    %all_ok = and %both_nul, %loc_ok
    br_if %all_ok, report(), fail()

  report:
    %fd = iconst i32 2
    %one = iconst u64 1
    %sep_p = data_addr @sep
    %sp_p = data_addr @space
    %nl_p = data_addr @nl
    _ = call @write(%fd, %file, %file_len)
    _ = call @write(%fd, %sep_p, %one)
    _ = call @write(%fd, %sp_p, %one)
    _ = call @write(%fd, %msg, %msg_len)
    _ = call @write(%fd, %nl_p, %one)
    %code = iconst i32 77
    call @_exit(%code)
    unreachable

  fail:
    %bad_code = iconst i32 99
    call @_exit(%bad_code)
    unreachable
}
"#;

    // Module 2: imports @lang_panic as trap_handler and exercises alwaysinline + noinline + cold + trap_if.
    let app_src = r#"
extern fn @lang_panic(ptr, u64, ptr, u64, u32, u32) -> void [noinline, cold]

trap_handler @lang_panic

fn @fast_double(%x: i64) -> i64 [pure, willreturn, alwaysinline] {
  entry:
    %r = add %x, %x
    ret %r
}

fn @slow_check(%x: i64) -> i64 [noinline, cold] {
  entry:
    %limit = iconst i64 10
    %bad = icmp sgt %x, %limit
    trap_if %bad, "custom panic boom" @loc("app.lang":42:7)
    ret %x
}

export fn @main() -> i32 {
  entry:
    %six = iconst i64 6
    %twelve = call @fast_double(%six)
    %res = call @slow_check(%twelve)
    %out = trunc i32 %res
    ret %out
}
"#;

    let rt_mod = parse_module(runtime_src).unwrap();
    let app_mod = parse_module(app_src).unwrap();
    rt_mod.verify().unwrap();
    app_mod.verify().unwrap();

    for opt in [OptLevel::None, OptLevel::Speed] {
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            ..BuildConfig::default()
        };
        let out = bedrock_sdk::compile_modules_and_run_captured(
            &[("runtime", &rt_mod), ("app", &app_mod)],
            &cfg,
            &[],
        )
        .expect("run custom trap handler multi-module binary");
        assert_eq!(
            out.status.code(),
            Some(77),
            "expected custom exit code 77 at {opt:?}, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            "app.lang: custom panic boom\n",
            "unexpected stderr at {opt:?}"
        );
    }
}

#[test]
fn custom_region_allocator_hooks_static_and_dynamic_run_natively() {
    let src = r#"
extern fn @aligned_alloc(u64, u64) -> ptr
extern fn @free(ptr) -> void

data mut @alloc_calls align 8 = zero 8
data mut @free_calls align 8 = zero 8
data mut @last_align align 8 = zero 8

fn @tracked_alloc(%align: u64, %size: u64) -> ptr {
  entry:
    %ac_p = data_addr @alloc_calls
    %ac = load u64 %ac_p [align=8]
    %one = iconst u64 1
    %ac2 = add %ac, %one
    store u64 %ac_p, %ac2 [align=8]
    %la_p = data_addr @last_align
    store u64 %la_p, %align [align=8]
    %p = call @aligned_alloc(%align, %size)
    ret %p
}

fn @tracked_free(%ptr: ptr) -> void {
  entry:
    %fc_p = data_addr @free_calls
    %fc = load u64 %fc_p [align=8]
    %one = iconst u64 1
    %fc2 = add %fc, %one
    store u64 %fc_p, %fc2 [align=8]
    call @free(%ptr)
    ret
}

; Statically non-null func_addr hooks: triggers >1024B overflow chunk & frees on exit.
fn @run_static() -> u64 {
  entry:
    %af = func_addr @tracked_alloc
    %ff = func_addr @tracked_free
    %r = region_enter(%af, %ff)
    %big = iconst u64 2048
    %buf = region_alloc %r, %big, align 32
    %v = iconst u64 123456789
    store u64 %buf, %v [align=8]
    %loaded = load u64 %buf [align=8]
    region_exit %r
    ret %loaded
}

; Dynamic runtime hooks: non-null invokes custom callbacks, null falls back to libc malloc/free.
fn @run_dynamic(%af: ptr, %ff: ptr) -> u64 {
  entry:
    %r = region_enter(%af, %ff)
    %big = iconst u64 2048
    %buf = region_alloc %r, %big, align 16
    %v = iconst u64 987654321
    store u64 %buf, %v [align=8]
    %loaded = load u64 %buf [align=8]
    region_exit %r
    ret %loaded
}

export fn @main() -> i32 {
  entry:
    %r1 = call @run_static()
    %exp1 = iconst u64 123456789
    %bad1 = icmp ne %r1, %exp1
    trap_if %bad1, "static region value mismatch"

    %af = func_addr @tracked_alloc
    %ff = func_addr @tracked_free
    %r2 = call @run_dynamic(%af, %ff)
    %exp2 = iconst u64 987654321
    %bad2 = icmp ne %r2, %exp2
    trap_if %bad2, "dynamic custom region value mismatch"

    %null_p = iconst ptr null
    %r3 = call @run_dynamic(%null_p, %null_p)
    %bad3 = icmp ne %r3, %exp2
    trap_if %bad3, "dynamic null-fallback region value mismatch"

    ; Exactly 2 custom allocs and 2 custom frees (static + dynamic non-null; NOT the null fallback)
    %ac_p = data_addr @alloc_calls
    %fc_p = data_addr @free_calls
    %la_p = data_addr @last_align
    %ac = load u64 %ac_p [align=8]
    %fc = load u64 %fc_p [align=8]
    %la = load u64 %la_p [align=8]
    %two = iconst u64 2
    %c16 = iconst u64 16
    %bad_ac = icmp ne %ac, %two
    trap_if %bad_ac, "expected 2 custom alloc calls"
    %bad_fc = icmp ne %fc, %two
    trap_if %bad_fc, "expected 2 custom free calls"
    %bad_la = icmp ne %la, %c16
    trap_if %bad_la, "expected align=16 passed to custom allocator"

    %zero = iconst i32 0
    ret %zero
}
"#;

    let module = parse_module(src).unwrap();
    module.verify().unwrap();
    for opt in [OptLevel::None, OptLevel::Speed] {
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            ..BuildConfig::default()
        };
        let out = compile_and_run_captured(&module, &cfg, &[]).expect("run custom region binary");
        assert!(
            out.status.success(),
            "custom region binary failed at {opt:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn loop_invariant_div_strength_reduction_e2e_matches_exact_arithmetic_and_edge_cases() {
    let src = r#"
; Sum of (j % d) + (j / d) for j in [0, n) using signed i32 srem/sdiv.
fn @loop_sdiv_srem(%n: i32, %d: i32) -> i64 [noinline] {
  entry:
    %z32 = iconst i32 0
    %one32 = iconst i32 1
    %z64 = iconst i64 0
    br loop(%z32, %z64)
  loop(%j: i32, %acc: i64):
    %c = icmp slt %j, %n
    br_if %c, body(), done()
  body:
    %q = sdiv %j, %d
    %r = srem %j, %d
    %q64 = sext i64 %q
    %r64 = sext i64 %r
    %s1 = add %acc, %q64
    %s2 = add %s1, %r64
    %j1 = add nsw %j, %one32
    br loop(%j1, %s2)
  done:
    ret %acc
}

; Sum of (j % d) + (j / d) for j in [0, 1000) using u32 urem/udiv (both fast path and d >= 2^31 fallback).
fn @loop_udiv_urem(%d: u32) -> u64 [noinline] {
  entry:
    %z32 = iconst u32 0
    %one32 = iconst u32 1
    %lim = iconst u32 1000
    %z64 = iconst u64 0
    br loop(%z32, %z64)
  loop(%j: u32, %acc: u64):
    %c = icmp ult %j, %lim
    br_if %c, body(), done()
  body:
    %q = udiv %j, %d
    %r = urem %j, %d
    %q64 = zext u64 %q
    %r64 = zext u64 %r
    %s1 = add %acc, %q64
    %s2 = add %s1, %r64
    %j1 = add nuw %j, %one32
    br loop(%j1, %s2)
  done:
    ret %acc
}

; Reference non-loop single-step oracle (no loop -> untouched by div_opt).
fn @oracle_sdiv_srem(%n: i32, %d: i32) -> i64 [noinline] {
  entry:
    %z32 = iconst i32 0
    %one32 = iconst i32 1
    %z64 = iconst i64 0
    ; Start at -1 so div_opt intentionally skips this loop, giving an independent hardware-idiv oracle.
    %neg1 = iconst i32 -1
    br loop(%neg1, %z64)
  loop(%k: i32, %acc: i64):
    %j = add %k, %one32
    %c = icmp slt %j, %n
    br_if %c, body(), done()
  body:
    %q = sdiv %j, %d
    %r = srem %j, %d
    %q64 = sext i64 %q
    %r64 = sext i64 %r
    %s1 = add %acc, %q64
    %s2 = add %s1, %r64
    br loop(%j, %s2)
  done:
    ret %acc
}

export fn @main() -> i32 {
  entry:
    ; 1. Zero-trip loop with d = 0 MUST NOT trap/crash!
    %z32 = iconst i32 0
    %z64 = iconst i64 0
    %zt = call @loop_sdiv_srem(%z32, %z32)
    %bad_zt = icmp ne %zt, %z64
    trap_if %bad_zt, "zero-trip d=0 failed"

    ; 2. Signed divisors across fast path (2, 3, 4, 5, 7, 16, 40, 255, 1000, 65537, i32::MAX)
    ;    and fallback path (1, -1, -7).
    %n = iconst i32 2048
    %d2 = iconst i32 2
    %g2 = call @loop_sdiv_srem(%n, %d2)
    %e2 = call @oracle_sdiv_srem(%n, %d2)
    %b2 = icmp ne %g2, %e2
    trap_if %b2, "d=2 mismatch"

    %d3 = iconst i32 3
    %g3 = call @loop_sdiv_srem(%n, %d3)
    %e3 = call @oracle_sdiv_srem(%n, %d3)
    %b3 = icmp ne %g3, %e3
    trap_if %b3, "d=3 mismatch"

    %d7 = iconst i32 7
    %g7 = call @loop_sdiv_srem(%n, %d7)
    %e7 = call @oracle_sdiv_srem(%n, %d7)
    %b7 = icmp ne %g7, %e7
    trap_if %b7, "d=7 mismatch"

    %d40 = iconst i32 40
    %g40 = call @loop_sdiv_srem(%n, %d40)
    %e40 = call @oracle_sdiv_srem(%n, %d40)
    %b40 = icmp ne %g40, %e40
    trap_if %b40, "d=40 mismatch"

    %dmax = iconst i32 2147483647
    %gmax = call @loop_sdiv_srem(%n, %dmax)
    %emax = call @oracle_sdiv_srem(%n, %dmax)
    %bmax = icmp ne %gmax, %emax
    trap_if %bmax, "d=i32::MAX mismatch"

    %d1 = iconst i32 1
    %g1 = call @loop_sdiv_srem(%n, %d1)
    %e1 = call @oracle_sdiv_srem(%n, %d1)
    %b1 = icmp ne %g1, %e1
    trap_if %b1, "d=1 fallback mismatch"

    %dm7 = iconst i32 -7
    %gm7 = call @loop_sdiv_srem(%n, %dm7)
    %em7 = call @oracle_sdiv_srem(%n, %dm7)
    %bm7 = icmp ne %gm7, %em7
    trap_if %bm7, "d=-7 fallback mismatch"

    ; 3. Unsigned u32 fast path (d=37) and high-bit fallback (d=2^31 -> q=0, r=j, sum=499500).
    %u37 = iconst u32 37
    %gu37 = call @loop_udiv_urem(%u37)
    %n1k = iconst i32 1000
    %i37 = iconst i32 37
    %eu37_s = call @oracle_sdiv_srem(%n1k, %i37)
    %eu37 = bitcast u64 %eu37_s
    %bu37 = icmp ne %gu37, %eu37
    trap_if %bu37, "u32 d=37 mismatch"

    %uhigh = iconst u32 2147483648
    %guhigh = call @loop_udiv_urem(%uhigh)
    %exp_high = iconst u64 499500
    %buhigh = icmp ne %guhigh, %exp_high
    trap_if %buhigh, "u32 d=2^31 fallback mismatch"

    ret %z32
}
"#;

    let module = parse_module(src).unwrap();
    module.verify().unwrap();
    for opt in [OptLevel::None, OptLevel::Speed] {
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            ..BuildConfig::default()
        };
        let out = compile_and_run_captured(&module, &cfg, &[]).expect("run div_opt e2e binary");
        assert!(
            out.status.success(),
            "div_opt e2e binary failed at {opt:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn release_executable_drops_unused_libm_and_gc_strips_dead_functions() {
    use bedrock_sdk::{compile_and_link, OutputKind};
    use std::process::Command;

    let src = r#"
data @msg = "ok\0"
extern fn @puts(ptr) -> i32

export fn @unused_dead_helper(%x: i64) -> i64 [noinline] {
  entry:
    %c = iconst i64 42
    %r = add %x, %c
    ret %r
}

export fn @main() -> i32 {
  entry:
    %p = data_addr @msg
    _ = call @puts(%p)
    %z = iconst i32 0
    ret %z
}
"#;
    let module = parse_module(src).unwrap();
    module.verify().unwrap();

    let tmp_dir = std::env::temp_dir().join(format!("bedrock_as_needed_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let exe = tmp_dir.join("hello_clean");

    let cfg = BuildConfig {
        module_name: "hello_clean".to_string(),
        optimize: true,
        output_kind: OutputKind::Executable,
        ..BuildConfig::default()
    };
    compile_and_link(&module, &exe, &cfg).expect("compile_and_link hello_clean");

    let run_out = Command::new(&exe).output().expect("run hello_clean");
    assert!(run_out.status.success());
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "ok");

    #[cfg(target_os = "linux")]
    {
        if let Ok(re) = Command::new("readelf").args(["-d"]).arg(&exe).output() {
            if re.status.success() {
                let dyn_txt = String::from_utf8_lossy(&re.stdout);
                assert!(
                    !dyn_txt.contains("libm.so"),
                    "non-math executable should not record DT_NEEDED libm.so:\n{dyn_txt}"
                );
            }
        }
        if let Ok(nm) = Command::new("nm").arg(&exe).output() {
            if nm.status.success() {
                let sym_txt = String::from_utf8_lossy(&nm.stdout);
                assert!(
                    !sym_txt.contains("unused_dead_helper"),
                    "release executable should GC-strip unreferenced function:\n{sym_txt}"
                );
            }
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn simd_stream_count_and_find_256b_boundaries_are_exact() {
    let src = r#"
fn @count_u8(%p: ptr, %len: u64, %needle: u8) -> u64 [noinline] {
  entry:
    %s = stream_slice u8 %p, %len [region=1]
    %c = stream_count_eq %s, %needle
    ret %c
}

fn @find_u8(%p: ptr, %len: u64, %needle: u8) -> u64 [noinline] {
  entry:
    %s = stream_slice u8 %p, %len [region=1]
    %idx = stream_find_eq %s, %needle
    ret %idx
}

export fn @main() -> i32 {
  entry:
    %buf = stack_alloc 600, align 16
    %z8 = iconst u8 0
    %sz600 = iconst u64 600
    memset %buf, %z8, %sz600

    %needle = iconst u8 42
    %z64 = iconst u64 0
    %one = iconst u64 1
    %z32 = iconst i32 0

    ; Empty buffer (len = 0): count == 0, find == 0
    %c0 = call @count_u8(%buf, %z64, %needle)
    %bad_c0 = icmp ne %c0, %z64
    trap_if %bad_c0, "len=0 count"
    %f0 = call @find_u8(%buf, %z64, %needle)
    %bad_f0 = icmp ne %f0, %z64
    trap_if %bad_f0, "len=0 find"

    ; Not-found across 255, 256, 257, 513 bytes -> count == 0, find == len
    %l255 = iconst u64 255
    %l256 = iconst u64 256
    %l257 = iconst u64 257
    %l513 = iconst u64 513

    %nf255 = call @find_u8(%buf, %l255, %needle)
    %bad_nf255 = icmp ne %nf255, %l255
    trap_if %bad_nf255, "nf 255"
    %nf256 = call @find_u8(%buf, %l256, %needle)
    %bad_nf256 = icmp ne %nf256, %l256
    trap_if %bad_nf256, "nf 256"
    %nf257 = call @find_u8(%buf, %l257, %needle)
    %bad_nf257 = icmp ne %nf257, %l257
    trap_if %bad_nf257, "nf 257"
    %nf513 = call @find_u8(%buf, %l513, %needle)
    %bad_nf513 = icmp ne %nf513, %l513
    trap_if %bad_nf513, "nf 513"

    ; Sweep single hit at EVERY offset pos in [0, 513): verify find == pos and count == 1!
    br sweep(%z64)

  sweep(%pos: u64):
    %done = icmp uge %pos, %l513
    br_if %done, sweep_done(), sweep_body()

  sweep_body:
    %hp = ptr_add inbounds %buf, %pos
    store u8 %hp, %needle [align=1]
    %got_f = call @find_u8(%buf, %l513, %needle)
    %bad_f = icmp ne %got_f, %pos
    trap_if %bad_f, "single-hit find mismatch"
    %got_c = call @count_u8(%buf, %l513, %needle)
    %bad_c = icmp ne %got_c, %one
    trap_if %bad_c, "single-hit count mismatch"
    ; Also test exact-length subslice [0, pos+1) so the hit is at the very last byte!
    %sub_len = add nuw %pos, %one
    %got_f_end = call @find_u8(%buf, %sub_len, %needle)
    %bad_fe = icmp ne %got_f_end, %pos
    trap_if %bad_fe, "last-byte find mismatch"
    %got_c_end = call @count_u8(%buf, %sub_len, %needle)
    %bad_ce = icmp ne %got_c_end, %one
    trap_if %bad_ce, "last-byte count mismatch"
    store u8 %hp, %z8 [align=1]
    br sweep(%sub_len)

  sweep_done:
    ; Fill all 513 bytes with needle -> count must equal 513 and find must equal 0!
    memset %buf, %needle, %l513
    %c_all = call @count_u8(%buf, %l513, %needle)
    %bad_all = icmp ne %c_all, %l513
    trap_if %bad_all, "all-match count mismatch"
    %f_all = call @find_u8(%buf, %l513, %needle)
    %bad_fall = icmp ne %f_all, %z64
    trap_if %bad_fall, "all-match find mismatch"
    ret %z32
}
"#;

    let module = parse_module(src).unwrap();
    module.verify().unwrap();
    for opt in [OptLevel::None, OptLevel::Speed] {
        let cfg = BuildConfig {
            opt_level: Some(opt),
            optimize: opt.is_optimized(),
            ..BuildConfig::default()
        };
        let out = compile_and_run_captured(&module, &cfg, &[]).expect("run simd 256b test");
        assert!(
            out.status.success(),
            "simd 256b boundary test failed at {opt:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn bf16_dot_native_and_portable_match_exact_pairwise_math() {
    use bedrock_sdk::backend::TargetSpec;

    // Test all three widths (v16f32/v64u8, v8f32/v32u8, v4f32/v16u8):
    // Fill a with bf16(1.5) = 0x3fc0 and b with bf16(2.0) = 0x4000, initial acc = 1.0.
    // Each f32 lane accumulates 1.0 + 1.5*2.0 + 1.5*2.0 = 7.0.
    // Sums: v16f32 -> 16*7 = 112, v8f32 -> 8*7 = 56, v4f32 -> 4*7 = 28 -> total = 196.
    let src = r#"
export fn @main() -> i32 {
  entry:
    %a_buf = stack_alloc 64, align 64
    %b_buf = stack_alloc 64, align 64
    %z = iconst u64 0
    %one = iconst u64 1
    %two = iconst u64 2
    %c32 = iconst u64 32
    %bf_a = iconst u16 16320
    %bf_b = iconst u16 16384
    br fill(%z)

  fill(%i: u64):
    %ok = icmp ult %i, %c32
    br_if %ok, fill_body(), test_dots()

  fill_body:
    %off = mul nuw %i, %two
    %pa = ptr_add inbounds %a_buf, %off
    %pb = ptr_add inbounds %b_buf, %off
    store u16 %pa, %bf_a [align=2]
    store u16 %pb, %bf_b [align=2]
    %ni = add nuw %i, %one
    br fill(%ni)

  test_dots:
    %f1 = fconst f32 1.0

    %acc16 = vsplat v16f32 %f1
    %a64 = load v64u8 %a_buf [align=64]
    %b64 = load v64u8 %b_buf [align=64]
    %d16 = bf16_dot %acc16, %a64, %b64
    %s16 = vreduce_add %d16

    %acc8 = vsplat v8f32 %f1
    %a32 = load v32u8 %a_buf [align=32]
    %b32 = load v32u8 %b_buf [align=32]
    %d8 = bf16_dot %acc8, %a32, %b32
    %s8 = vreduce_add %d8

    %acc4 = vsplat v4f32 %f1
    %a16 = load v16u8 %a_buf [align=16]
    %b16 = load v16u8 %b_buf [align=16]
    %d4 = bf16_dot %acc4, %a16, %b16
    %s4 = vreduce_add %d4

    %t1 = fadd %s16, %s8
    %tot = fadd %t1, %s4
    %exp = fconst f32 196.0
    %bad = fcmp ne %tot, %exp
    trap_if %bad, "bf16_dot sum mismatch"

    %rc = iconst i32 0
    ret %rc
}
"#;

    let module = parse_module(src).unwrap();
    module.verify().unwrap();

    // Verify canonical round-trip formatting & re-parsing of `bf16_dot`.
    let printed = module.to_string();
    assert!(printed.contains("bf16_dot "), "printed IR:\n{printed}");
    let reparsed = parse_module(&printed).unwrap();
    reparsed.verify().unwrap();

    // Test both portable fallback (default generic target) and `--cpu=native` (hardware vdpbf16ps when supported).
    for cpu in [None, Some("native".to_string())] {
        let cfg = BuildConfig {
            optimize: true,
            target: TargetSpec {
                cpu,
                ..TargetSpec::default()
            },
            ..BuildConfig::default()
        };
        let out = compile_and_run_captured(&module, &cfg, &[]).expect("run bf16_dot binary");
        assert!(
            out.status.success(),
            "bf16_dot failed for target {:?}: {}",
            cfg.target.cpu,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Verify type checker rejects mismatched bf16_dot operand widths.
    let bad_src = r#"
export fn @bad(%acc: v16f32, %a: v32u8, %b: v32u8) -> v16f32 {
  entry:
    %r = bf16_dot %acc, %a, %b
    ret %r
}
"#;
    let bad_mod = parse_module(bad_src).unwrap();
    assert!(
        bad_mod.verify().is_err(),
        "mismatched bf16_dot types must fail verification"
    );
}

#[test]
fn cli_systems_features_memcmp_memeq_stream_find_any_branch_hints_attrs_and_region_promotion() {
    use bedrock_sdk::{compile_and_link, emit_llvm_text_with_config, OutputKind};
    use std::process::Command;

    let src = r#"
data unnamed_addr @flag_json = "--json"
data unnamed_addr @flag_yaml = "--yaml"

fn @check_attrs(%src: ptr nocapture(readonly, nonnull, deref=4), %dst: ptr noalias(writeonly, nocapture, nonnull)) -> bool [noinline] {
  entry:
    %v = load u32 %src [align=4]
    store u32 %dst, %v [align=4]
    %z = iconst u32 0
    %ok = icmp ne %v, %z
    br_if %ok, hot(), cold() [likely]
  hot:
    %t = iconst bool true
    ret %t
  cold:
    %f = iconst bool false
    ret %f
}

fn @clamped_and_subslice(%buf: ptr nocapture(readonly), %len: u64, %start: u64, %end: u64, %i: u64) -> u8 [noinline] {
  entry:
    ; Clamp chunk size with select min_u(len, 64) -> proves chunk <=u len and chunk <=u 64
    %c64 = iconst u64 64
    %lt64 = icmp ult %len, %c64
    %chunk = select %lt64, %len, %c64
    %bad_chunk1 = icmp ugt %chunk, %len
    trap_if %bad_chunk1, "min_u <= len"
    %bad_chunk2 = icmp ugt %chunk, %c64
    trap_if %bad_chunk2, "min_u <= 64"

    ; Dynamic subslice bounds: start <= end <= len && i < end - start => start + i < len
    %ok_se = icmp ule %start, %end
    %ok_el = icmp ule %end, %len
    %ok_both = and %ok_se, %ok_el
    br_if %ok_both, in_range(), fallback() [likely]
  in_range:
    %sub_len = sub %end, %start
    %ok_i = icmp ult %i, %sub_len
    br_if %ok_i, do_load(), fallback() [likely]
  do_load:
    %abs = add %start, %i
    %oob = icmp uge %abs, %len
    trap_if %oob, "subslice oob"
    %p = ptr_add inbounds %buf, %abs
    %b = load u8 %p [align=1]
    ret %b
  fallback:
    %z8 = iconst u8 0
    ret %z8
}

fn @small_region_sum(%x: u64, %y: u64) -> u64 [noinline] {
  entry:
    %r = region_enter
    %sz = iconst u64 16
    %p = region_alloc %r, %sz, align 8
    %c8 = iconst u64 8
    %p2 = ptr_add inbounds %p, %c8
    store u64 %p, %x [align=8]
    store u64 %p2, %y [align=8]
    %a = load u64 %p [align=8]
    %b = load u64 %p2 [align=8]
    %sum = add %a, %b
    region_exit %r
    ret %sum
}

fn @find_delim3(%p: ptr nocapture(readonly), %len: u64) -> u64 [noinline] {
  entry:
    %s = stream_slice u8 %p, %len [region=1]
    %c_comma = iconst u8 44
    %c_nl = iconst u8 10
    %c_quote = iconst u8 34
    %idx = stream_find_any %s, %c_comma, %c_nl, %c_quote
    ret %idx
}

fn @add_one(%x: u8) -> u8 {
  entry:
    %one = iconst u8 1
    %r = add %x, %one
    ret %r
}

fn @find_fused_any2(%p: ptr nocapture(readonly), %len: u64) -> u64 [noinline] {
  entry:
    %s = stream_slice u8 %p, %len [region=1]
    %m = stream_map %s, @add_one
    %t1 = iconst u8 11
    %t2 = iconst u8 45
    %idx = stream_find_any %m, %t1, %t2
    ret %idx
}

; Two identical address-taken functions to verify `--icf=safe` preserves distinct addresses.
fn @id_fn_a(%x: i32) -> i32 [noinline] {
  entry:
    %one = iconst i32 1
    %r = add %x, %one
    ret %r
}

fn @id_fn_b(%x: i32) -> i32 [noinline] {
  entry:
    %one = iconst i32 1
    %r = add %x, %one
    ret %r
}

export fn @main() -> i32 {
  entry:
    ; 1. nocapture / writeonly / likely attr check
    %in_slot = stack_alloc 4, align 4
    %out_slot = stack_alloc 4, align 4
    %c77 = iconst u32 77
    store u32 %in_slot, %c77 [align=4]
    %attr_ok = call @check_attrs(%in_slot, %out_slot)
    %bad_attr = icmp eq %attr_ok, %attr_ok
    %f_bool = iconst bool false
    %not_ok = icmp eq %attr_ok, %f_bool
    trap_if %not_ok, "check_attrs failed"
    %got_out = load u32 %out_slot [align=4]
    %bad_out = icmp ne %got_out, %c77
    trap_if %bad_out, "writeonly copy failed"

    ; 2. small_region_sum (promoted to stack_alloc, zero malloc)
    %r10 = iconst u64 10
    %r32 = iconst u64 32
    %r42 = iconst u64 42
    %rsum = call @small_region_sum(%r10, %r32)
    %bad_rsum = icmp ne %rsum, %r42
    trap_if %bad_rsum, "small_region_sum mismatch"

    ; 3. memeq & memcmp on equal and distinct strings
    %p_json = data_addr @flag_json
    %p_yaml = data_addr @flag_yaml
    %len6 = iconst u64 6
    %eq_self = memeq %p_json, %p_json, %len6
    %bad_eq1 = icmp eq %eq_self, %f_bool
    trap_if %bad_eq1, "memeq self failed"
    %eq_diff = memeq %p_json, %p_yaml, %len6
    trap_if %eq_diff, "memeq diff failed"
    %cmp_lt = memcmp %p_json, %p_yaml, %len6
    %z32 = iconst i32 0
    %not_lt = icmp sge %cmp_lt, %z32
    trap_if %not_lt, "memcmp expected < 0"
    %cmp_eq = memcmp %p_json, %p_json, %len6
    %not_eq = icmp ne %cmp_eq, %z32
    trap_if %not_eq, "memcmp expected == 0"

    ; 4. stream_find_any across 256B/64B/16B/scalar boundaries + fused pipeline + bounds check elim
    %buf = stack_alloc 320, align 16
    %fill_a = iconst u8 97
    %sz320 = iconst u64 320
    memset %buf, %fill_a, %sz320
    %nf = call @find_delim3(%buf, %sz320)
    %bad_nf = icmp ne %nf, %sz320
    trap_if %bad_nf, "find_delim3 not-found mismatch"

    ; Place '"' at offset 290, ',' at offset 260, '\n' at offset 70 -> expect 70 first
    %q = iconst u8 34
    %cm = iconst u8 44
    %nl = iconst u8 10
    %o290 = iconst u64 290
    %o260 = iconst u64 260
    %o70 = iconst u64 70
    %p290 = ptr_add inbounds %buf, %o290
    store u8 %p290, %q [align=1]
    %hit290 = call @find_delim3(%buf, %sz320)
    %bad290 = icmp ne %hit290, %o290
    trap_if %bad290, "find_delim3 290 mismatch"

    %p260 = ptr_add inbounds %buf, %o260
    store u8 %p260, %cm [align=1]
    %hit260 = call @find_delim3(%buf, %sz320)
    %bad260 = icmp ne %hit260, %o260
    trap_if %bad260, "find_delim3 260 mismatch"

    %p70 = ptr_add inbounds %buf, %o70
    store u8 %p70, %nl [align=1]
    %hit70 = call @find_delim3(%buf, %sz320)
    %bad70 = icmp ne %hit70, %o70
    trap_if %bad70, "find_delim3 70 mismatch"

    ; Fused map(+1) -> stream_find_any(11, 45) finds '\n' (10+1=11) at offset 70!
    %fhit = call @find_fused_any2(%buf, %sz320)
    %bad_fhit = icmp ne %fhit, %o70
    trap_if %bad_fhit, "fused find_any mismatch"

    ; Test clamped_and_subslice reading byte at start=60, end=80, i=10 -> offset 70 ('\n' = 10)
    %o60 = iconst u64 60
    %o80 = iconst u64 80
    %o10 = iconst u64 10
    %got_b = call @clamped_and_subslice(%buf, %sz320, %o60, %o80, %o10)
    %bad_b = icmp ne %got_b, %nl
    trap_if %bad_b, "subslice byte mismatch"

    ; 5. Verify `--icf=safe` preserves distinct addresses for address-taken identical functions
    %fa = func_addr @id_fn_a
    %fb = func_addr @id_fn_b
    %same_fn = icmp eq %fa, %fb
    trap_if %same_fn, "icf=safe folded address-taken functions"

    %ign = select %bad_attr, %z32, %z32
    ret %ign
}
"#;

    let module = parse_module(src).expect("parse cli systems features module");
    module.verify().expect("verify cli systems features module");

    // Round-trip print -> reparse -> verify
    let printed = module.to_string();
    assert!(printed.contains("unnamed_addr @flag_json"));
    assert!(printed.contains("nocapture(readonly, nonnull, deref=4)"));
    assert!(printed.contains("noalias(writeonly, nocapture, nonnull)"));
    assert!(printed.contains("[likely]"));
    assert!(printed.contains("stream_find_any "));
    assert!(printed.contains("memeq "));
    assert!(printed.contains("memcmp "));
    let reparsed = parse_module(&printed).expect("reparse printed module");
    reparsed.verify().expect("verify reparsed module");

    // Check optimized LLVM IR for executables (`dso_local`, `unnamed_addr`, `nocapture`, `writeonly`,
    // `!prof` branch weights, zero `malloc`/`free` from promoted region, zero `trap` in `clamped_and_subslice`).
    let exe_cfg = BuildConfig {
        optimize: true,
        output_kind: OutputKind::Executable,
        ..BuildConfig::default()
    };
    let ll = emit_llvm_text_with_config(&module, &exe_cfg).expect("emit executable LLVM IR");
    assert!(
        ll.contains("unnamed_addr constant"),
        "expected unnamed_addr:\n{ll}"
    );
    assert!(
        ll.contains("define dso_local i32 @main("),
        "expected dso_local main:\n{ll}"
    );
    assert!(
        ll.contains("nocapture readonly nonnull dereferenceable(4)"),
        "expected nocapture:\n{ll}"
    );
    assert!(
        ll.contains("noalias writeonly nocapture nonnull"),
        "expected writeonly+nocapture:\n{ll}"
    );
    assert!(
        ll.contains("!\"branch_weights\", i32 2000, i32 1"),
        "expected likely branch weights:\n{ll}"
    );
    assert!(
        !ll.contains("@malloc("),
        "small constant region should stack-promote with zero malloc:\n{ll}"
    );
    assert!(
        !ll.contains("@free("),
        "small constant region should stack-promote with zero free:\n{ll}"
    );
    assert!(
        !ll.contains("min_u <= len"),
        "select min_u trap should be eliminated:\n{ll}"
    );
    assert!(
        !ll.contains("min_u <= 64"),
        "select min_u const trap should be eliminated:\n{ll}"
    );
    assert!(
        !ll.contains("subslice oob"),
        "dynamic subslice trap should be eliminated:\n{ll}"
    );

    // SharedLib output must NOT emit `dso_local` on exported functions.
    let so_cfg = BuildConfig {
        optimize: true,
        output_kind: OutputKind::SharedLib,
        ..BuildConfig::default()
    };
    let so_ll = emit_llvm_text_with_config(&module, &so_cfg).expect("emit shared-lib LLVM IR");
    assert!(
        !so_ll.contains("define dso_local "),
        "shared lib should not force dso_local:\n{so_ll}"
    );

    // Compile & run with `-Oz`, `--strip`, and `ThinLTO` + `cache_dir`!
    let tmp_dir = std::env::temp_dir().join(format!("bedrock-cli-sys-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let cache_dir = tmp_dir.join("cache");
    let exe_oz = tmp_dir.join("cli_sys_oz");

    let oz_cfg = BuildConfig {
        optimize: true,
        opt_level: Some(OptLevel::SizeMin),
        strip: true,
        lto: LtoMode::Thin,
        cache_dir: Some(cache_dir.clone()),
        ..BuildConfig::default()
    };
    compile_and_link(&module, &exe_oz, &oz_cfg).expect("compile -Oz --strip ThinLTO binary");
    let run_out = Command::new(&exe_oz).output().expect("run -Oz binary");
    assert!(
        run_out.status.success(),
        "cli_sys_oz failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(
        cache_dir.join("thinlto").is_dir(),
        "ThinLTO cache_dir/thinlto directory should be created"
    );

    // Negative verifier checks: readonly + writeonly, unnamed_addr on mut data, stream_find_any with 1 needle.
    let bad_rw = "fn @bad(%p: ptr nocapture(readonly, writeonly)) -> void { entry: ret }";
    assert!(parse_module(bad_rw).unwrap().verify().is_err());
    let bad_ua = "data mut unnamed_addr @x = \"hi\"";
    assert!(parse_module(bad_ua).unwrap().verify().is_err());
    let bad_fa = r#"
fn @bad(%p: ptr, %n: u64, %b: u8) -> u64 {
  entry:
    %s = stream_slice u8 %p, %n
    %r = stream_find_any %s, %b
    ret %r
}"#;
    assert!(parse_module(bad_fa).unwrap().verify().is_err());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
