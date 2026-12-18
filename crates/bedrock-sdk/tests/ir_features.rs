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
    emit_llvm_text_with_config, BuildConfig, LayoutEngine, LayoutType, LtoMode, OptLevel,
    OutputKind,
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
