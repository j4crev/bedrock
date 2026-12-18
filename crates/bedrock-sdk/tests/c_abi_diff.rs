//! Differential C ABI test suite validating Bedrock's C FFI lowering directly against `clang`
//! across variadic register-exhaustion boundaries, mixed GP/FP aggregates, sret/byval, unions,
//! packed structs, `__int128`, and cross-target Linux/Darwin AAPCS64 lowering.

use std::fs;
use std::process::Command;

use bedrock_backend::{find_clang, TempDir};
use bedrock_sdk::ir::{FnLinkage, ModuleBuilder, Type};
use bedrock_sdk::{
    compile_and_link, define_c_fn, emit_c_ret, emit_llvm_text_with_config, lower_c_signature,
    unpack_c_params, BuildConfig, CAbi, CAbiPassMode, CArgValue, CExternFn, CType, LayoutEngine,
    LayoutType, OptLevel, TargetSpec,
};

fn compile_c_oracle(temp: &TempDir, name: &str, c_src: &str, opt: &str) -> std::path::PathBuf {
    let clang = find_clang().expect("clang required for C ABI differential tests");
    let c_path = temp.path().join(format!("{name}.c"));
    let o_path = temp.path().join(format!("{name}.o"));
    fs::write(&c_path, c_src).expect("write C oracle");
    let out = Command::new(&clang)
        .args([opt, "-fPIC", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&o_path)
        .output()
        .expect("invoke clang");
    assert!(
        out.status.success(),
        "clang failed compiling C oracle:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    o_path
}

const C_VARIADIC_ORACLE: &str = r#"
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int64_t a; int64_t b; } Pair;
typedef struct { double x; int64_t y; } Mixed;
typedef struct { double a; double b; } FPair;
typedef struct { uint8_t a; uint8_t b; uint8_t c; } Small3;
typedef struct { int64_t a; int64_t b; int64_t c; } Big24;
typedef struct __attribute__((packed)) { uint8_t tag; int64_t val; } Packed9;
typedef union { int64_t i; double d; } ValUnion;

static int64_t hash_step(int64_t h, int64_t v) {
    return (int64_t)((uint64_t)h * 1315423911ULL ^ ((uint64_t)v + 0x9e3779b97f4a7c15ULL));
}

// 1. Exact reproducer: 5 fixed i64 + variadic Pair + i64
int64_t var_5gp_pair_i64(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, ...) {
    va_list ap;
    va_start(ap, e);
    Pair p = va_arg(ap, Pair);
    int64_t tail = va_arg(ap, int64_t);
    va_end(ap);
    return (a + b + c + d + e) + p.a * 1000 + p.b * 100 + tail;
}

// 2. 6 fixed i64 + variadic Mixed(double, int64) + double + int64
int64_t var_6gp_mixed(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, ...) {
    va_list ap;
    va_start(ap, f);
    Mixed m = va_arg(ap, Mixed);
    double td = va_arg(ap, double);
    int64_t ti = va_arg(ap, int64_t);
    va_end(ap);
    return (a + b + c + d + e + f) + (int64_t)(m.x * 10.0) + m.y * 100 + (int64_t)(td * 10.0) + ti;
}

// 3. 7 fixed doubles + variadic FPair(double, double) + double
int64_t var_7fp_fpair(double f0, double f1, double f2, double f3, double f4, double f5, double f6, ...) {
    va_list ap;
    va_start(ap, f6);
    FPair fp = va_arg(ap, FPair);
    double tail = va_arg(ap, double);
    va_end(ap);
    double sum = f0 + f1 + f2 + f3 + f4 + f5 + f6 + fp.a * 10.0 + fp.b * 100.0 + tail * 1000.0;
    return (int64_t)sum;
}

// 4. Sequential variadic structs crossing GP boundary mid-varargs (2 fixed ints + 3 Pairs + tail i64)
int64_t var_multi_pairs(int64_t a, int64_t b, ...) {
    va_list ap;
    va_start(ap, b);
    Pair p1 = va_arg(ap, Pair);
    Pair p2 = va_arg(ap, Pair);
    Pair p3 = va_arg(ap, Pair);
    int64_t tail = va_arg(ap, int64_t);
    va_end(ap);
    int64_t h = hash_step(a, b);
    h = hash_step(h, p1.a); h = hash_step(h, p1.b);
    h = hash_step(h, p2.a); h = hash_step(h, p2.b);
    h = hash_step(h, p3.a); h = hash_step(h, p3.b);
    h = hash_step(h, tail);
    return h;
}

// 5. Diverse variadic mix: 4 fixed ints + Small3 + Big24 + Packed9 + ValUnion + float-promoted + i8-promoted + Pair + tail
int64_t var_kitchen_sink(int64_t a, int64_t b, int64_t c, int64_t d, ...) {
    va_list ap;
    va_start(ap, d);
    Small3 s3 = va_arg(ap, Small3);
    Big24 bg = va_arg(ap, Big24);
    Packed9 pk = va_arg(ap, Packed9);
    ValUnion vu = va_arg(ap, ValUnion);
    double pf = va_arg(ap, double);
    int pi = va_arg(ap, int);
    Pair p = va_arg(ap, Pair);
    int64_t tail = va_arg(ap, int64_t);
    va_end(ap);
    int64_t h = hash_step(a + b + c + d, (int64_t)s3.a * 100 + (int64_t)s3.b * 10 + (int64_t)s3.c);
    h = hash_step(h, bg.a + bg.b * 3 + bg.c * 7);
    h = hash_step(h, (int64_t)pk.tag + pk.val);
    h = hash_step(h, vu.i);
    h = hash_step(h, (int64_t)(pf * 4.0));
    h = hash_step(h, (int64_t)pi);
    h = hash_step(h, p.a * 17 + p.b * 31);
    h = hash_step(h, tail);
    return h;
}

// 6. sret + variadic (on SysV64, sret consumes %rdi so 4 fixed ints + sret = 5 GP regs!)
Big24 var_sret_4gp_pair(int64_t a, int64_t b, int64_t c, int64_t d, ...) {
    va_list ap;
    va_start(ap, d);
    Pair p = va_arg(ap, Pair);
    int64_t tail = va_arg(ap, int64_t);
    va_end(ap);
    Big24 out;
    out.a = a + b + c + d + p.a;
    out.b = p.b;
    out.c = tail;
    return out;
}

// 7. Bidirectional non-variadic: C calls Bedrock-exported C-ABI function taking sret + byval + Pair + Mixed + __int128
extern Big24 br_export_combo(int64_t a, Pair p, Mixed m, Big24 bg, __int128 wide, int64_t z);

int64_t c_call_bedrock_combo(void) {
    Pair p = { 101, 202 };
    Mixed m = { 3.5, 404 };
    Big24 bg = { 5, 6, 7 };
    __int128 wide = ((__int128)1 << 70) + 99;
    Big24 res = br_export_combo(10, p, m, bg, wide, 77);
    return res.a * 13 + res.b * 7 + res.c;
}

// Reference values computed purely by native C calling the exact same C functions!
void c_oracle_expected(int64_t *out) {
    Pair p1 = { 11, 22 };
    Pair p2 = { 101, 202 };
    Pair p3 = { 303, 404 };
    Mixed m = { 2.5, 9 };
    FPair fp = { 1.5, 2.5 };
    Small3 s3 = { 3, 5, 7 };
    Big24 bg = { 1000, 2000, 3000 };
    Packed9 pk = { 9, 123456789LL };
    ValUnion vu; vu.i = 0x1122334455667788LL;

    out[0] = var_5gp_pair_i64(1, 2, 3, 4, 5, p1, (int64_t)33);
    out[1] = var_6gp_mixed(1, 2, 3, 4, 5, 6, m, 4.5, (int64_t)88);
    out[2] = var_7fp_fpair(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, fp, 3.5);
    out[3] = var_multi_pairs(7, 13, p1, p2, p3, (int64_t)999);
    out[4] = var_kitchen_sink(1, 2, 3, 4, s3, bg, pk, vu, (float)1.25f, (int8_t)-7, p1, (int64_t)555);
    Big24 sr = var_sret_4gp_pair(1, 2, 3, 4, p1, (int64_t)33);
    out[5] = sr.a * 10000 + sr.b * 100 + sr.c;
}
"#;

#[test]
fn differential_c_abi_variadic_and_bidirectional_matches_clang() {
    let abi = CAbi::host();
    let le = LayoutEngine::new(abi);

    let pair_ct = CType::Struct(vec![CType::I64, CType::I64]);
    let mixed_ct = CType::Struct(vec![CType::F64, CType::I64]);
    let fpair_ct = CType::Struct(vec![CType::F64, CType::F64]);
    let small3_ct = CType::Struct(vec![CType::U8, CType::U8, CType::U8]);
    let big24_ct = CType::Struct(vec![CType::I64, CType::I64, CType::I64]);
    let packed9_ct = CType::PackedStruct(vec![CType::U8, CType::I64]);
    let union_ct = CType::Union(vec![CType::I64, CType::F64]);

    let pair_l = le
        .struct_layout(&[LayoutType::Scalar(Type::I64), LayoutType::Scalar(Type::I64)])
        .unwrap();
    let mixed_l = le
        .struct_layout(&[LayoutType::Scalar(Type::F64), LayoutType::Scalar(Type::I64)])
        .unwrap();
    let fpair_l = le
        .struct_layout(&[LayoutType::Scalar(Type::F64), LayoutType::Scalar(Type::F64)])
        .unwrap();
    let small3_l = le
        .struct_layout(&[
            LayoutType::Scalar(Type::U8),
            LayoutType::Scalar(Type::U8),
            LayoutType::Scalar(Type::U8),
        ])
        .unwrap();
    let big24_l = le
        .struct_layout(&[
            LayoutType::Scalar(Type::I64),
            LayoutType::Scalar(Type::I64),
            LayoutType::Scalar(Type::I64),
        ])
        .unwrap();
    let packed9_l = le
        .packed_struct_layout(&[LayoutType::Scalar(Type::U8), LayoutType::Scalar(Type::I64)])
        .unwrap();
    let union_l = le
        .union_layout(&[LayoutType::Scalar(Type::I64), LayoutType::Scalar(Type::F64)])
        .unwrap();

    let mut mb = ModuleBuilder::new();
    let fn_5gp = CExternFn::declare_variadic(
        &mut mb,
        "var_5gp_pair_i64",
        "var_5gp_pair_i64",
        &vec![CType::I64; 5],
        Some(&CType::I64),
        abi,
    );
    let fn_6gp = CExternFn::declare_variadic(
        &mut mb,
        "var_6gp_mixed",
        "var_6gp_mixed",
        &vec![CType::I64; 6],
        Some(&CType::I64),
        abi,
    );
    let fn_7fp = CExternFn::declare_variadic(
        &mut mb,
        "var_7fp_fpair",
        "var_7fp_fpair",
        &vec![CType::F64; 7],
        Some(&CType::I64),
        abi,
    );
    let fn_multi = CExternFn::declare_variadic(
        &mut mb,
        "var_multi_pairs",
        "var_multi_pairs",
        &vec![CType::I64; 2],
        Some(&CType::I64),
        abi,
    );
    let fn_sink = CExternFn::declare_variadic(
        &mut mb,
        "var_kitchen_sink",
        "var_kitchen_sink",
        &vec![CType::I64; 4],
        Some(&CType::I64),
        abi,
    );
    let fn_sret = CExternFn::declare_variadic(
        &mut mb,
        "var_sret_4gp_pair",
        "var_sret_4gp_pair",
        &vec![CType::I64; 4],
        Some(&big24_ct),
        abi,
    );
    let fn_expected = CExternFn::declare(
        &mut mb,
        "c_oracle_expected",
        "c_oracle_expected",
        &[CType::Ptr],
        None,
        abi,
    );
    let fn_c_calls_br = CExternFn::declare(
        &mut mb,
        "c_call_bedrock_combo",
        "c_call_bedrock_combo",
        &[],
        Some(&CType::I64),
        abi,
    );

    // Exported Bedrock C-ABI callee called directly from C:
    let combo_params = vec![
        CType::I64,
        pair_ct.clone(),
        mixed_ct.clone(),
        big24_ct.clone(),
        CType::I128,
        CType::I64,
    ];
    let (combo_fid, combo_sig, combo_raw) = define_c_fn(
        &mut mb,
        "br_export_combo",
        FnLinkage::Export,
        &combo_params,
        Some(&big24_ct),
        abi,
    );
    {
        let mut b = mb.ir_builder(combo_fid);
        b.create_and_switch("entry");
        let (sret_ptr, params) =
            unpack_c_params(&mut b, &combo_params, &combo_sig, &combo_raw, abi);
        let a = params[0].unwrap();
        let p_ptr = params[1].unwrap();
        let m_ptr = params[2].unwrap();
        let bg_ptr = params[3].unwrap();
        let wide = params[4].unwrap();
        let z = params[5].unwrap();

        let p0 = le.load_struct_field_ir(&mut b, p_ptr, &pair_l, 0).unwrap();
        let p1 = le.load_struct_field_ir(&mut b, p_ptr, &pair_l, 1).unwrap();
        let mx = le.load_struct_field_ir(&mut b, m_ptr, &mixed_l, 0).unwrap();
        let my = le.load_struct_field_ir(&mut b, m_ptr, &mixed_l, 1).unwrap();
        let bg0 = le
            .load_struct_field_ir(&mut b, bg_ptr, &big24_l, 0)
            .unwrap();
        let bg1 = le
            .load_struct_field_ir(&mut b, bg_ptr, &big24_l, 1)
            .unwrap();
        let bg2 = le
            .load_struct_field_ir(&mut b, bg_ptr, &big24_l, 2)
            .unwrap();

        let sh70 = b.iconst(Type::I128, 70);
        let wide_hi = b.sshr(wide, sh70);
        let wide_hi64 = b.trunc(Type::I64, wide_hi);
        let wide_lo64 = b.trunc(Type::I64, wide);

        let two = b.fconst(Type::F64, 2.0);
        let mx2 = b.fmul(mx, two);
        let mx_i = b.fptosi(Type::I64, mx2);

        let s1 = b.add(a, p0);
        let s2 = b.add(s1, p1);
        let out_a = b.add(s2, mx_i);
        let s3 = b.add(my, bg0);
        let s4 = b.add(s3, bg1);
        let out_b = b.add(s4, bg2);
        let s5 = b.add(wide_hi64, wide_lo64);
        let out_c = b.add(s5, z);

        let out_slot = le.alloc_struct_ir(&mut b, &big24_l);
        le.store_struct_field_ir(&mut b, out_slot, &big24_l, 0, out_a)
            .unwrap();
        le.store_struct_field_ir(&mut b, out_slot, &big24_l, 1, out_b)
            .unwrap();
        le.store_struct_field_ir(&mut b, out_slot, &big24_l, 2, out_c)
            .unwrap();
        emit_c_ret(
            &mut b,
            Some(&big24_ct),
            Some(CArgValue::AggregatePtr(out_slot)),
            sret_ptr,
            &combo_sig,
            abi,
        );
        b.finish().unwrap();
    }

    // `main` executes every variadic C call, compares against `c_oracle_expected`, and checks bidirectional combo.
    {
        let mut b = mb.begin_ir_builder("main", Type::I32);
        b.create_and_switch("entry");

        // Allocate expected[6] array (48 bytes) and populate via native C oracle
        let exp_buf = b.stack_alloc(48, 8);
        fn_expected.emit_call(&mut b, &[CArgValue::Scalar(exp_buf)], None);

        // Prepare structs matching `c_oracle_expected`
        let p1 = le.alloc_struct_ir(&mut b, &pair_l);
        let c11 = b.iconst(Type::I64, 11);
        let c22 = b.iconst(Type::I64, 22);
        le.store_struct_field_ir(&mut b, p1, &pair_l, 0, c11)
            .unwrap();
        le.store_struct_field_ir(&mut b, p1, &pair_l, 1, c22)
            .unwrap();

        let p2 = le.alloc_struct_ir(&mut b, &pair_l);
        let c101 = b.iconst(Type::I64, 101);
        let c202 = b.iconst(Type::I64, 202);
        le.store_struct_field_ir(&mut b, p2, &pair_l, 0, c101)
            .unwrap();
        le.store_struct_field_ir(&mut b, p2, &pair_l, 1, c202)
            .unwrap();

        let p3 = le.alloc_struct_ir(&mut b, &pair_l);
        let c303 = b.iconst(Type::I64, 303);
        let c404 = b.iconst(Type::I64, 404);
        le.store_struct_field_ir(&mut b, p3, &pair_l, 0, c303)
            .unwrap();
        le.store_struct_field_ir(&mut b, p3, &pair_l, 1, c404)
            .unwrap();

        let m = le.alloc_struct_ir(&mut b, &mixed_l);
        let f25 = b.fconst(Type::F64, 2.5);
        let c9 = b.iconst(Type::I64, 9);
        le.store_struct_field_ir(&mut b, m, &mixed_l, 0, f25)
            .unwrap();
        le.store_struct_field_ir(&mut b, m, &mixed_l, 1, c9)
            .unwrap();

        let fp = le.alloc_struct_ir(&mut b, &fpair_l);
        let f15 = b.fconst(Type::F64, 1.5);
        le.store_struct_field_ir(&mut b, fp, &fpair_l, 0, f15)
            .unwrap();
        le.store_struct_field_ir(&mut b, fp, &fpair_l, 1, f25)
            .unwrap();

        let s3 = le.alloc_struct_ir(&mut b, &small3_l);
        let u3 = b.iconst(Type::U8, 3);
        let u5 = b.iconst(Type::U8, 5);
        let u7 = b.iconst(Type::U8, 7);
        le.store_struct_field_ir(&mut b, s3, &small3_l, 0, u3)
            .unwrap();
        le.store_struct_field_ir(&mut b, s3, &small3_l, 1, u5)
            .unwrap();
        le.store_struct_field_ir(&mut b, s3, &small3_l, 2, u7)
            .unwrap();

        let bg = le.alloc_struct_ir(&mut b, &big24_l);
        let c1000 = b.iconst(Type::I64, 1000);
        let c2000 = b.iconst(Type::I64, 2000);
        let c3000 = b.iconst(Type::I64, 3000);
        le.store_struct_field_ir(&mut b, bg, &big24_l, 0, c1000)
            .unwrap();
        le.store_struct_field_ir(&mut b, bg, &big24_l, 1, c2000)
            .unwrap();
        le.store_struct_field_ir(&mut b, bg, &big24_l, 2, c3000)
            .unwrap();

        let pk = le.alloc_struct_ir(&mut b, &packed9_l);
        let u9 = b.iconst(Type::U8, 9);
        let c123456789 = b.iconst(Type::I64, 123456789);
        le.store_struct_field_ir(&mut b, pk, &packed9_l, 0, u9)
            .unwrap();
        le.store_struct_field_ir(&mut b, pk, &packed9_l, 1, c123456789)
            .unwrap();

        let vu = b.stack_alloc(union_l.size, union_l.align);
        let uhex = b.iconst(Type::I64, 0x1122334455667788i64);
        b.store(Type::I64, vu, uhex);

        let c1 = b.iconst(Type::I64, 1);
        let c2 = b.iconst(Type::I64, 2);
        let c3 = b.iconst(Type::I64, 3);
        let c4 = b.iconst(Type::I64, 4);
        let c5 = b.iconst(Type::I64, 5);
        let c6 = b.iconst(Type::I64, 6);
        let c7 = b.iconst(Type::I64, 7);
        let c13 = b.iconst(Type::I64, 13);
        let c33 = b.iconst(Type::I64, 33);
        let c88 = b.iconst(Type::I64, 88);
        let c555 = b.iconst(Type::I64, 555);
        let c999 = b.iconst(Type::I64, 999);

        let r0 = fn_5gp
            .emit_call_variadic(
                &mut b,
                &[
                    CArgValue::Scalar(c1),
                    CArgValue::Scalar(c2),
                    CArgValue::Scalar(c3),
                    CArgValue::Scalar(c4),
                    CArgValue::Scalar(c5),
                ],
                &[
                    (pair_ct.clone(), CArgValue::AggregatePtr(p1)),
                    (CType::I64, CArgValue::Scalar(c33)),
                ],
                None,
            )
            .unwrap();

        let f45 = b.fconst(Type::F64, 4.5);
        let r1 = fn_6gp
            .emit_call_variadic(
                &mut b,
                &[
                    CArgValue::Scalar(c1),
                    CArgValue::Scalar(c2),
                    CArgValue::Scalar(c3),
                    CArgValue::Scalar(c4),
                    CArgValue::Scalar(c5),
                    CArgValue::Scalar(c6),
                ],
                &[
                    (mixed_ct.clone(), CArgValue::AggregatePtr(m)),
                    (CType::F64, CArgValue::Scalar(f45)),
                    (CType::I64, CArgValue::Scalar(c88)),
                ],
                None,
            )
            .unwrap();

        let fd1 = b.fconst(Type::F64, 1.0);
        let fd2 = b.fconst(Type::F64, 2.0);
        let fd3 = b.fconst(Type::F64, 3.0);
        let fd4 = b.fconst(Type::F64, 4.0);
        let fd5 = b.fconst(Type::F64, 5.0);
        let fd6 = b.fconst(Type::F64, 6.0);
        let fd7 = b.fconst(Type::F64, 7.0);
        let fd35 = b.fconst(Type::F64, 3.5);
        let r2 = fn_7fp
            .emit_call_variadic(
                &mut b,
                &[
                    CArgValue::Scalar(fd1),
                    CArgValue::Scalar(fd2),
                    CArgValue::Scalar(fd3),
                    CArgValue::Scalar(fd4),
                    CArgValue::Scalar(fd5),
                    CArgValue::Scalar(fd6),
                    CArgValue::Scalar(fd7),
                ],
                &[
                    (fpair_ct.clone(), CArgValue::AggregatePtr(fp)),
                    (CType::F64, CArgValue::Scalar(fd35)),
                ],
                None,
            )
            .unwrap();

        let r3 = fn_multi
            .emit_call_variadic(
                &mut b,
                &[CArgValue::Scalar(c7), CArgValue::Scalar(c13)],
                &[
                    (pair_ct.clone(), CArgValue::AggregatePtr(p1)),
                    (pair_ct.clone(), CArgValue::AggregatePtr(p2)),
                    (pair_ct.clone(), CArgValue::AggregatePtr(p3)),
                    (CType::I64, CArgValue::Scalar(c999)),
                ],
                None,
            )
            .unwrap();

        let f125 = b.fconst(Type::F32, 1.25);
        let i8_m7 = b.iconst(Type::I8, -7);
        let r4 = fn_sink
            .emit_call_variadic(
                &mut b,
                &[
                    CArgValue::Scalar(c1),
                    CArgValue::Scalar(c2),
                    CArgValue::Scalar(c3),
                    CArgValue::Scalar(c4),
                ],
                &[
                    (small3_ct.clone(), CArgValue::AggregatePtr(s3)),
                    (big24_ct.clone(), CArgValue::AggregatePtr(bg)),
                    (packed9_ct.clone(), CArgValue::AggregatePtr(pk)),
                    (union_ct.clone(), CArgValue::AggregatePtr(vu)),
                    (CType::F32, CArgValue::Scalar(f125)),
                    (CType::I8, CArgValue::Scalar(i8_m7)),
                    (pair_ct.clone(), CArgValue::AggregatePtr(p1)),
                    (CType::I64, CArgValue::Scalar(c555)),
                ],
                None,
            )
            .unwrap();

        let sr_ptr = fn_sret
            .emit_call_variadic(
                &mut b,
                &[
                    CArgValue::Scalar(c1),
                    CArgValue::Scalar(c2),
                    CArgValue::Scalar(c3),
                    CArgValue::Scalar(c4),
                ],
                &[
                    (pair_ct.clone(), CArgValue::AggregatePtr(p1)),
                    (CType::I64, CArgValue::Scalar(c33)),
                ],
                None,
            )
            .unwrap();
        let sra = le
            .load_struct_field_ir(&mut b, sr_ptr, &big24_l, 0)
            .unwrap();
        let srb = le
            .load_struct_field_ir(&mut b, sr_ptr, &big24_l, 1)
            .unwrap();
        let src = le
            .load_struct_field_ir(&mut b, sr_ptr, &big24_l, 2)
            .unwrap();
        let c10000 = b.iconst(Type::I64, 10000);
        let c100 = b.iconst(Type::I64, 100);
        let t1 = b.mul(sra, c10000);
        let t2 = b.mul(srb, c100);
        let t3 = b.add(t1, t2);
        let r5 = b.add(t3, src);

        let actuals = [r0, r1, r2, r3, r4, r5];
        for (idx, &act) in actuals.iter().enumerate() {
            let p = b.ptr_add_const(exp_buf, (idx * 8) as u64);
            let exp = b.load(Type::I64, p);
            let mismatch = b.icmp(bedrock_sdk::ir::IcmpOp::Ne, act, exp);
            b.trap_if(mismatch, format!("C ABI variadic mismatch at case #{idx}"));
        }

        // Verify bidirectional C -> Bedrock exported combo:
        // out_a = 10 + 101 + 202 + (3.5 * 2 = 7) = 320
        // out_b = 404 + 5 + 6 + 7 = 422
        // out_c = (1 + 99) + 77 = 177
        // expected = 320 * 13 + 422 * 7 + 177 = 4160 + 2954 + 177 = 7291
        let combo_got = fn_c_calls_br.emit_call(&mut b, &[], None).unwrap();
        let combo_exp = b.iconst(Type::I64, 7291);
        let combo_bad = b.icmp(bedrock_sdk::ir::IcmpOp::Ne, combo_got, combo_exp);
        b.trap_if(combo_bad, "bidirectional C -> Bedrock export mismatch");

        let zero = b.iconst(Type::I32, 0);
        b.ret(zero);
        b.finish().unwrap();
    }

    let module = mb.finish();
    module
        .verify()
        .expect("generated C ABI test module must verify");

    // Verify both -O0 and -O3 native execution against clang-compiled C oracle!
    let temp = TempDir::new("cabi-diff").unwrap();
    for (opt_lvl, c_opt, label) in [
        (OptLevel::None, "-O0", "o0"),
        (OptLevel::Speed, "-O3", "o3"),
    ] {
        let c_obj = compile_c_oracle(&temp, &format!("oracle_{label}"), C_VARIADIC_ORACLE, c_opt);
        let bin = temp.path().join(format!("cabi_diff_{label}"));
        let cfg = BuildConfig {
            opt_level: Some(opt_lvl),
            optimize: opt_lvl.is_optimized(),
            extra_link_args: vec![c_obj.to_string_lossy().into_owned()],
            ..BuildConfig::default()
        };
        compile_and_link(&module, &bin, &cfg).expect("link differential binary");
        let run = Command::new(&bin)
            .output()
            .expect("run differential binary");
        assert!(
            run.status.success(),
            "C ABI differential test failed at {label} (exit {:?}):\nstderr: {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

#[test]
fn darwin_and_linux_aapcs64_variadic_lowering_emits_valid_llvm() {
    let pair_ct = CType::Struct(vec![CType::I64, CType::I64]);
    let f3_ct = CType::Struct(vec![CType::F32, CType::F32, CType::F32]);
    let big_ct = CType::Struct(vec![CType::I64, CType::I64, CType::I64]);

    for (abi, triple, expect_byval) in [
        (CAbi::Aapcs64, "aarch64-unknown-linux-gnu", true),
        (CAbi::Aapcs64Darwin, "aarch64-apple-darwin", false),
    ] {
        // Verify fixed signature classification parity
        let sig = lower_c_signature(&vec![CType::I64; 7], Some(&CType::I64), abi);
        assert_eq!(sig.params.len(), 7);
        assert!(matches!(sig.ret_mode, CAbiPassMode::Direct(_)));

        let mut mb = ModuleBuilder::new();
        let vfn = CExternFn::declare_variadic(
            &mut mb,
            "vfn7",
            "vfn7",
            &vec![CType::I64; 7],
            Some(&CType::I64),
            abi,
        );
        {
            let mut b = mb.begin_ir_builder("caller", Type::I64);
            b.create_and_switch("entry");
            let p = b.stack_alloc(16, 8);
            let f3 = b.stack_alloc(12, 4);
            let bg = b.stack_alloc(24, 8);
            let fixed: Vec<CArgValue> = (1..=7)
                .map(|n| CArgValue::Scalar(b.iconst(Type::I64, n)))
                .collect();
            let c33 = b.iconst(Type::I64, 33);
            let res = vfn
                .emit_call_variadic(
                    &mut b,
                    &fixed,
                    &[
                        (pair_ct.clone(), CArgValue::AggregatePtr(p)),
                        (f3_ct.clone(), CArgValue::AggregatePtr(f3)),
                        (big_ct.clone(), CArgValue::AggregatePtr(bg)),
                        (CType::I64, CArgValue::Scalar(c33)),
                    ],
                    None,
                )
                .unwrap();
            b.ret(res);
            b.finish().unwrap();
        }
        let module = mb.finish();
        module.verify().unwrap();

        let cfg = BuildConfig {
            target: TargetSpec {
                triple: Some(triple.to_string()),
                cpu: None,
                features: Vec::new(),
            },
            ..BuildConfig::default()
        };
        let ll = emit_llvm_text_with_config(&module, &cfg).expect("emit LLVM IR");
        if expect_byval {
            assert!(
                ll.contains("byval([16 x i8]) align 8"),
                "Linux AAPCS64 should spill Pair via IndirectPadded + byval:\n{ll}"
            );
        } else {
            assert!(
                !ll.contains("byval("),
                "Darwin AAPCS64 variadics must pass 16B/HFA aggregates as stack words without byval:\n{ll}"
            );
        }
        // Compile emitted `.ll` to target assembly via clang to prove LLVM accepts it cleanly.
        let clang = find_clang().expect("clang required");
        let temp = TempDir::new("aapcs-var").unwrap();
        let ll_path = temp.path().join("test.ll");
        let s_path = temp.path().join("test.s");
        fs::write(&ll_path, &ll).unwrap();
        let out = Command::new(&clang)
            .args([&format!("--target={triple}"), "-O2", "-S", "-x", "ir"])
            .arg(&ll_path)
            .arg("-o")
            .arg(&s_path)
            .output()
            .expect("run clang");
        assert!(
            out.status.success(),
            "clang failed for {triple}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Deterministic xorshift64 PRNG so randomized differential C ABI tests are 100% reproducible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[derive(Clone, Copy)]
enum RandArgKind {
    I64,
    F64,
    F32Promoted,
    I16Promoted,
    Pair,   // struct { int64_t a, b; } (16B, 2 GP)
    Mixed,  // struct { double x; int64_t y; } (16B, 1 FP + 1 GP)
    FPair,  // struct { double a, b; } (16B, 2 FP)
    Small5, // struct { uint32_t a; uint8_t b; } (8B w/ padding -> 5 useful bytes, 1 GP)
    Big24,  // struct { int64_t a, b, c; } (24B, byval / IndirectCopy)
}

impl RandArgKind {
    const ALL: [Self; 9] = [
        Self::I64,
        Self::F64,
        Self::F32Promoted,
        Self::I16Promoted,
        Self::Pair,
        Self::Mixed,
        Self::FPair,
        Self::Small5,
        Self::Big24,
    ];

    fn c_type_name(self) -> &'static str {
        match self {
            Self::I64 => "int64_t",
            Self::F64 => "double",
            Self::F32Promoted => "float",
            Self::I16Promoted => "int16_t",
            Self::Pair => "Pair",
            Self::Mixed => "Mixed",
            Self::FPair => "FPair",
            Self::Small5 => "Small5",
            Self::Big24 => "Big24",
        }
    }

    fn c_va_arg_type(self) -> &'static str {
        match self {
            Self::F32Promoted => "double",
            Self::I16Promoted => "int",
            other => other.c_type_name(),
        }
    }

    fn bedrock_ctype(self) -> CType {
        match self {
            Self::I64 => CType::I64,
            Self::F64 => CType::F64,
            Self::F32Promoted => CType::F32,
            Self::I16Promoted => CType::I16,
            Self::Pair => CType::Struct(vec![CType::I64, CType::I64]),
            Self::Mixed => CType::Struct(vec![CType::F64, CType::I64]),
            Self::FPair => CType::Struct(vec![CType::F64, CType::F64]),
            Self::Small5 => CType::Struct(vec![CType::U32, CType::U8]),
            Self::Big24 => CType::Struct(vec![CType::I64, CType::I64, CType::I64]),
        }
    }
}

#[test]
fn randomized_differential_c_abi_matrix_matches_clang() {
    use std::fmt::Write as _;

    let abi = CAbi::host();
    let le = LayoutEngine::new(abi);
    let pair_l = le
        .struct_layout(&[LayoutType::Scalar(Type::I64), LayoutType::Scalar(Type::I64)])
        .unwrap();
    let mixed_l = le
        .struct_layout(&[LayoutType::Scalar(Type::F64), LayoutType::Scalar(Type::I64)])
        .unwrap();
    let fpair_l = le
        .struct_layout(&[LayoutType::Scalar(Type::F64), LayoutType::Scalar(Type::F64)])
        .unwrap();
    let small5_l = le
        .struct_layout(&[LayoutType::Scalar(Type::U32), LayoutType::Scalar(Type::U8)])
        .unwrap();
    let big24_l = le
        .struct_layout(&[
            LayoutType::Scalar(Type::I64),
            LayoutType::Scalar(Type::I64),
            LayoutType::Scalar(Type::I64),
        ])
        .unwrap();

    let mut rng = Rng(0xB3D0_C0DE_5EED_2026);
    let num_cases = 24usize;

    struct CaseSpec {
        variadic: bool,
        fixed: Vec<(RandArgKind, i64)>,
        varargs: Vec<(RandArgKind, i64)>,
    }

    let mut cases = Vec::with_capacity(num_cases);
    for idx in 0..num_cases {
        let variadic = idx % 2 == 0;
        let n_fixed = 1 + rng.range(8); // 1..=8 fixed params (crosses 6-GP / 8-GP boundaries)
        let n_var = if variadic { 1 + rng.range(5) } else { 0 };
        let mut fixed = Vec::with_capacity(n_fixed);
        for _ in 0..n_fixed {
            let k = RandArgKind::ALL[rng.range(RandArgKind::ALL.len())];
            let seed = (rng.next() % 900 + 10) as i64;
            fixed.push((k, seed));
        }
        let mut varargs = Vec::with_capacity(n_var);
        for _ in 0..n_var {
            let k = RandArgKind::ALL[rng.range(RandArgKind::ALL.len())];
            let seed = (rng.next() % 900 + 10) as i64;
            varargs.push((k, seed));
        }
        cases.push(CaseSpec {
            variadic,
            fixed,
            varargs,
        });
    }

    // Generate C oracle file containing all 24 functions + native C reference checker `c_rand_expected`.
    let mut c_src = String::from(
        r#"
#include <stdarg.h>
#include <stdint.h>

typedef struct { int64_t a; int64_t b; } Pair;
typedef struct { double x; int64_t y; } Mixed;
typedef struct { double a; double b; } FPair;
typedef struct { uint32_t a; uint8_t b; } Small5;
typedef struct { int64_t a; int64_t b; int64_t c; } Big24;

static int64_t mix(int64_t h, int64_t v) {
    return (int64_t)((uint64_t)h * 6364136223846793005ULL + (uint64_t)v + 1442695040888963407ULL);
}
"#,
    );

    let emit_c_mix = |buf: &mut String, k: RandArgKind, name: &str| match k {
        RandArgKind::I64 => writeln!(buf, "    h = mix(h, {name});").unwrap(),
        RandArgKind::F64 => writeln!(buf, "    h = mix(h, (int64_t)({name} * 4.0));").unwrap(),
        RandArgKind::F32Promoted => {
            writeln!(buf, "    h = mix(h, (int64_t)({name} * 4.0));").unwrap()
        }
        RandArgKind::I16Promoted => writeln!(buf, "    h = mix(h, (int64_t){name});").unwrap(),
        RandArgKind::Pair => writeln!(buf, "    h = mix(mix(h, {name}.a), {name}.b);").unwrap(),
        RandArgKind::Mixed => writeln!(
            buf,
            "    h = mix(mix(h, (int64_t)({name}.x * 4.0)), {name}.y);"
        )
        .unwrap(),
        RandArgKind::FPair => writeln!(
            buf,
            "    h = mix(mix(h, (int64_t)({name}.a * 4.0)), (int64_t)({name}.b * 4.0));"
        )
        .unwrap(),
        RandArgKind::Small5 => writeln!(
            buf,
            "    h = mix(mix(h, (int64_t){name}.a), (int64_t){name}.b);"
        )
        .unwrap(),
        RandArgKind::Big24 => writeln!(
            buf,
            "    h = mix(mix(mix(h, {name}.a), {name}.b), {name}.c);"
        )
        .unwrap(),
    };

    for (ci, spec) in cases.iter().enumerate() {
        write!(c_src, "\nint64_t rand_fn_{ci}(").unwrap();
        for (pi, (k, _)) in spec.fixed.iter().enumerate() {
            if pi > 0 {
                c_src.push_str(", ");
            }
            write!(c_src, "{} p{pi}", k.c_type_name()).unwrap();
        }
        if spec.variadic {
            c_src.push_str(", ...");
        }
        writeln!(c_src, ") {{").unwrap();
        writeln!(c_src, "    int64_t h = {};", (ci as i64) + 1).unwrap();
        for (pi, (k, _)) in spec.fixed.iter().enumerate() {
            emit_c_mix(&mut c_src, *k, &format!("p{pi}"));
        }
        if spec.variadic {
            let last_fixed = spec.fixed.len() - 1;
            writeln!(c_src, "    va_list ap; va_start(ap, p{last_fixed});").unwrap();
            for (vi, (k, _)) in spec.varargs.iter().enumerate() {
                writeln!(
                    c_src,
                    "    {} v{vi} = va_arg(ap, {});",
                    k.c_va_arg_type(),
                    k.c_va_arg_type()
                )
                .unwrap();
                emit_c_mix(&mut c_src, *k, &format!("v{vi}"));
            }
            writeln!(c_src, "    va_end(ap);").unwrap();
        }
        writeln!(c_src, "    return h;\n}}").unwrap();
    }

    writeln!(c_src, "\nvoid c_rand_expected(int64_t *out) {{").unwrap();
    for (ci, spec) in cases.iter().enumerate() {
        write!(c_src, "    out[{ci}] = rand_fn_{ci}(").unwrap();
        let all_args = spec.fixed.iter().chain(spec.varargs.iter());
        for (ai, &(k, s)) in all_args.enumerate() {
            if ai > 0 {
                c_src.push_str(", ");
            }
            match k {
                RandArgKind::I64 => write!(c_src, "(int64_t){s}LL").unwrap(),
                RandArgKind::F64 => write!(c_src, "(double)({s}.25)").unwrap(),
                RandArgKind::F32Promoted => write!(c_src, "(float)({s}.5f)").unwrap(),
                RandArgKind::I16Promoted => write!(c_src, "(int16_t){}", -(s % 300)).unwrap(),
                RandArgKind::Pair => write!(c_src, "(Pair){{ {}LL, {}LL }}", s, s * 3 + 1).unwrap(),
                RandArgKind::Mixed => {
                    write!(c_src, "(Mixed){{ {s}.25, {}LL }}", s * 5 + 2).unwrap()
                }
                RandArgKind::FPair => write!(c_src, "(FPair){{ {s}.25, {}.75 }}", s + 1).unwrap(),
                RandArgKind::Small5 => {
                    write!(c_src, "(Small5){{ {}u, {}u }}", s * 7, (s % 200) as u8).unwrap()
                }
                RandArgKind::Big24 => {
                    write!(c_src, "(Big24){{ {}LL, {}LL, {}LL }}", s, s * 2, s * 3).unwrap()
                }
            }
        }
        writeln!(c_src, ");").unwrap();
    }
    writeln!(c_src, "}}").unwrap();

    // Build matching Bedrock caller module
    let mut mb = ModuleBuilder::new();
    let fn_expected = CExternFn::declare(
        &mut mb,
        "c_rand_expected",
        "c_rand_expected",
        &[CType::Ptr],
        None,
        abi,
    );
    let mut decls = Vec::with_capacity(cases.len());
    for (ci, spec) in cases.iter().enumerate() {
        let fixed_cts: Vec<CType> = spec.fixed.iter().map(|(k, _)| k.bedrock_ctype()).collect();
        let fname = format!("rand_fn_{ci}");
        let ext = if spec.variadic {
            CExternFn::declare_variadic(&mut mb, &fname, &fname, &fixed_cts, Some(&CType::I64), abi)
        } else {
            CExternFn::declare(&mut mb, &fname, &fname, &fixed_cts, Some(&CType::I64), abi)
        };
        decls.push(ext);
    }

    {
        let mut b = mb.begin_ir_builder("main", Type::I32);
        b.create_and_switch("entry");
        let exp_buf = b.stack_alloc((cases.len() * 8) as u32, 8);
        fn_expected.emit_call(&mut b, &[CArgValue::Scalar(exp_buf)], None);

        let emit_arg = |b: &mut bedrock_sdk::ir::IrBuilder<'_>,
                        k: RandArgKind,
                        s: i64|
         -> CArgValue {
            match k {
                RandArgKind::I64 => CArgValue::Scalar(b.iconst(Type::I64, s)),
                RandArgKind::F64 => CArgValue::Scalar(b.fconst(Type::F64, s as f64 + 0.25)),
                RandArgKind::F32Promoted => CArgValue::Scalar(b.fconst(Type::F32, s as f64 + 0.5)),
                RandArgKind::I16Promoted => CArgValue::Scalar(b.iconst(Type::I16, -(s % 300))),
                RandArgKind::Pair => {
                    let slot = le.alloc_struct_ir(b, &pair_l);
                    let a = b.iconst(Type::I64, s);
                    let bv = b.iconst(Type::I64, s * 3 + 1);
                    le.store_struct_field_ir(b, slot, &pair_l, 0, a).unwrap();
                    le.store_struct_field_ir(b, slot, &pair_l, 1, bv).unwrap();
                    CArgValue::AggregatePtr(slot)
                }
                RandArgKind::Mixed => {
                    let slot = le.alloc_struct_ir(b, &mixed_l);
                    let x = b.fconst(Type::F64, s as f64 + 0.25);
                    let y = b.iconst(Type::I64, s * 5 + 2);
                    le.store_struct_field_ir(b, slot, &mixed_l, 0, x).unwrap();
                    le.store_struct_field_ir(b, slot, &mixed_l, 1, y).unwrap();
                    CArgValue::AggregatePtr(slot)
                }
                RandArgKind::FPair => {
                    let slot = le.alloc_struct_ir(b, &fpair_l);
                    let a = b.fconst(Type::F64, s as f64 + 0.25);
                    let bv = b.fconst(Type::F64, (s + 1) as f64 + 0.75);
                    le.store_struct_field_ir(b, slot, &fpair_l, 0, a).unwrap();
                    le.store_struct_field_ir(b, slot, &fpair_l, 1, bv).unwrap();
                    CArgValue::AggregatePtr(slot)
                }
                RandArgKind::Small5 => {
                    let slot = le.alloc_struct_ir(b, &small5_l);
                    let a = b.iconst(Type::U32, s * 7);
                    let bv = b.iconst(Type::U8, s % 200);
                    le.store_struct_field_ir(b, slot, &small5_l, 0, a).unwrap();
                    le.store_struct_field_ir(b, slot, &small5_l, 1, bv).unwrap();
                    CArgValue::AggregatePtr(slot)
                }
                RandArgKind::Big24 => {
                    let slot = le.alloc_struct_ir(b, &big24_l);
                    let a = b.iconst(Type::I64, s);
                    let bv = b.iconst(Type::I64, s * 2);
                    let c = b.iconst(Type::I64, s * 3);
                    le.store_struct_field_ir(b, slot, &big24_l, 0, a).unwrap();
                    le.store_struct_field_ir(b, slot, &big24_l, 1, bv).unwrap();
                    le.store_struct_field_ir(b, slot, &big24_l, 2, c).unwrap();
                    CArgValue::AggregatePtr(slot)
                }
            }
        };

        for (ci, spec) in cases.iter().enumerate() {
            let fixed_vals: Vec<CArgValue> = spec
                .fixed
                .iter()
                .map(|&(k, s)| emit_arg(&mut b, k, s))
                .collect();
            let got = if spec.variadic {
                let var_vals: Vec<(CType, CArgValue)> = spec
                    .varargs
                    .iter()
                    .map(|&(k, s)| (k.bedrock_ctype(), emit_arg(&mut b, k, s)))
                    .collect();
                decls[ci]
                    .emit_call_variadic(&mut b, &fixed_vals, &var_vals, None)
                    .unwrap()
            } else {
                decls[ci].emit_call(&mut b, &fixed_vals, None).unwrap()
            };
            let ep = b.ptr_add_const(exp_buf, (ci * 8) as u64);
            let exp = b.load(Type::I64, ep);
            let bad = b.icmp(bedrock_sdk::ir::IcmpOp::Ne, got, exp);
            b.trap_if(bad, format!("randomized C ABI mismatch at case #{ci}"));
        }

        let z = b.iconst(Type::I32, 0);
        b.ret(z);
        b.finish().unwrap();
    }

    let module = mb.finish();
    module.verify().unwrap();

    let temp = TempDir::new("cabi-rand").unwrap();
    for (opt_lvl, c_opt, label) in [
        (OptLevel::None, "-O0", "o0"),
        (OptLevel::Speed, "-O3", "o3"),
    ] {
        let c_obj = compile_c_oracle(&temp, &format!("rand_{label}"), &c_src, c_opt);
        let bin = temp.path().join(format!("cabi_rand_{label}"));
        let cfg = BuildConfig {
            opt_level: Some(opt_lvl),
            optimize: opt_lvl.is_optimized(),
            extra_link_args: vec![c_obj.to_string_lossy().into_owned()],
            ..BuildConfig::default()
        };
        compile_and_link(&module, &bin, &cfg).expect("link randomized differential binary");
        let run = Command::new(&bin).output().expect("run randomized binary");
        assert!(
            run.status.success(),
            "randomized C ABI matrix failed at {label}:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
}
