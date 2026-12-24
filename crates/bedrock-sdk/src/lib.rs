//! Single-dependency Rust SDK for building compiled native languages on Bedrock.
//!
//! Re-exports [`ir`] (`bedrock-ir`), [`opt`] (`bedrock-opt`), and [`backend`] (`bedrock-backend`),
//! and adds [`LayoutEngine`], SysV64/AAPCS64 [`c_abi`] lowering, [`SourceMap`]/[`Diagnostic`],
//! and a parallel incremental build driver ([`compile_and_link`], [`compile_and_run_captured`]).
//!
//! # Quick Start
//!
//! ```
//! use bedrock_sdk::ir::{ModuleBuilder, Type};
//! use bedrock_sdk::{compile_and_run_captured, BuildConfig};
//!
//! let mut mb = ModuleBuilder::new();
//! let msg = mb.intern_cstr("msg", "Hello from Bedrock!");
//! let puts = mb.declare_extern("puts", vec![Type::Ptr], Type::I32);
//!
//! {
//!     let mut b = mb.begin_ir_builder("main", Type::I32);
//!     b.create_and_switch("entry");
//!     let p = b.data_addr(msg);
//!     b.call(puts, vec![p]);
//!     let zero = b.iconst(Type::I32, 0);
//!     b.ret(zero);
//!     b.finish().unwrap();
//! }
//!
//! let module = mb.finish();
//! module.verify().unwrap();
//! let out = compile_and_run_captured(&module, &BuildConfig::default(), &[]).unwrap();
//! assert!(out.status.success());
//! assert_eq!(String::from_utf8_lossy(&out.stdout), "Hello from Bedrock!\n");
//! ```
//!
//! # Multi-Module Builds
//!
//! Mark public functions with [`ir::IrBuilder::set_exported`] and link modules together with
//! [`compile_modules_and_link`] or [`compile_modules_and_run_captured`]:
//!
//! ```
//! use bedrock_sdk::ir::{ModuleBuilder, Type};
//! use bedrock_sdk::{compile_modules_and_run_captured, BuildConfig};
//!
//! let mut math_mb = ModuleBuilder::new();
//! {
//!     let mut b = math_mb.begin_ir_builder("square", Type::I32);
//!     b.set_exported();
//!     let x = b.add_param("x", Type::I32);
//!     b.create_and_switch("entry");
//!     let r = b.mul(x, x);
//!     b.ret(r);
//!     b.finish().unwrap();
//! }
//! let math_mod = math_mb.finish();
//!
//! let mut main_mb = ModuleBuilder::new();
//! let square = main_mb.declare_extern("square", vec![Type::I32], Type::I32);
//! {
//!     let mut b = main_mb.begin_ir_builder("main", Type::I32);
//!     b.create_and_switch("entry");
//!     let six = b.iconst(Type::I32, 6);
//!     let res = b.call(square, vec![six]).unwrap();
//!     b.ret(res);
//!     b.finish().unwrap();
//! }
//! let main_mod = main_mb.finish();
//!
//! let out = compile_modules_and_run_captured(
//!     &[("math", &math_mod), ("main", &main_mod)],
//!     &BuildConfig::default(),
//!     &[],
//! )
//! .unwrap();
//! assert_eq!(out.status.code(), Some(36));
//! ```

pub mod c_abi;
pub mod diagnostics;
pub mod driver;
pub mod layout;

use std::collections::HashMap;
use std::sync::Arc;

// Re-export core Bedrock crates so external language frontends only need to depend on `bedrock-sdk`.
pub use bedrock_backend as backend;
pub use bedrock_ir as ir;
pub use bedrock_opt as opt;

pub use bedrock_backend::{LtoMode, OptLevel, PgoMode, TargetSpec};
pub use c_abi::{
    classify_param, classify_return, declare_c_extern, declare_c_variadic_extern, define_c_fn,
    emit_c_call, emit_c_call_indirect, emit_c_call_variadic, emit_c_ret, lower_c_signature,
    pack_c_arg, promote_c_variadic_arg, unpack_c_params, unpack_c_ret, CAbi, CAbiPassMode,
    CArgValue, CExternFn, CLayout, CStructLayout, CType, LoweredCSig,
};
pub use diagnostics::{
    diagnostics_error_envelope_json, diagnostics_to_json, json_quote, Diagnostic, Severity,
    SourceFile, SourceMap, Span,
};
pub use driver::{
    compile_and_link, compile_and_run_captured, compile_and_run_inherit, compile_modules_and_link,
    compile_modules_and_run_captured, compile_modules_and_run_inherit,
    compile_modules_and_run_inherit_preverified, compile_modules_with_stats,
    compile_modules_with_stats_preverified, compile_to_object, detect_archiver, emit_ir_text,
    emit_ir_text_preverified, emit_llvm_text, emit_llvm_text_with_config,
    emit_llvm_text_with_config_preverified, emit_opt_pass_dump, emit_opt_pass_dump_preverified,
    has_lld_on_path, has_mold_on_path, merge_pgo_profiles, parse_and_verify_brir_sources,
    parse_error_to_diagnostic, prepare_module, prepare_module_preverified,
    verify_error_to_diagnostic, verify_error_to_diagnostic_with_spans, BuildConfig, BuildStats,
    DriverError, LinkerKind, OutputKind, ParseVerifyFailure, ParsedSourceModule,
};
pub use layout::{
    ArrayLayout, EnumLayout, FieldLayout, LayoutEngine, LayoutError, LayoutInfo, LayoutType,
    StructLayout, UnionLayout,
};

/// Interned symbol identifier for identifiers, keywords, and type names.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Symbol(pub u32);

/// Arena-backed string interner for fast frontend lexing/parsing/typechecking.
#[derive(Default, Debug)]
pub struct Interner {
    map: HashMap<Arc<str>, Symbol>,
    strings: Vec<Arc<str>>,
}

impl Interner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, s: &str) -> Symbol {
        if let Some(&sym) = self.map.get(s) {
            return sym;
        }
        let sym = Symbol(self.strings.len() as u32);
        let shared: Arc<str> = Arc::from(s);
        self.strings.push(Arc::clone(&shared));
        self.map.insert(shared, sym);
        sym
    }

    pub fn resolve(&self, sym: Symbol) -> Option<&str> {
        self.strings.get(sym.0 as usize).map(|s| s.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bedrock_ir::{Callee, IntBinOp, ModuleBuilder, Term, Type};

    #[test]
    fn renders_diagnostic_with_line_col_and_carets() {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("hello.pbl", "fn main() {\n  let x = 1 + true\n}\n");
        let start = "fn main() {\n  let x = 1 + ".len() as u32;
        let span = Span::new(fid, start, start + 4);
        let diag = Diagnostic::error("mismatched types: expected `u64`, found `bool`")
            .with_code("E0308")
            .with_span(span)
            .with_note("try converting the boolean explicitly")
            .with_fix_hint("replace `true` with `1`");

        let rendered = diag.render(&sm);
        assert!(
            rendered.contains("error[E0308]: mismatched types"),
            "{rendered}"
        );
        assert!(rendered.contains("--> hello.pbl:2:15"), "{rendered}");
        assert!(rendered.contains("2 |   let x = 1 + true"), "{rendered}");
        assert!(rendered.contains("^^^^"), "{rendered}");
        assert!(rendered.contains("note: try converting"), "{rendered}");
        assert!(rendered.contains("help: replace `true`"), "{rendered}");

        let json = diag.to_json(&sm);
        assert!(json.contains("\"severity\":\"error\""), "{json}");
        assert!(json.contains("\"code\":\"E0308\""), "{json}");
        assert!(json.contains("\"file\":\"hello.pbl\""), "{json}");
        assert!(json.contains("\"line\":2,\"col\":15"), "{json}");
        assert!(
            json.contains("\"fix_hint\":\"replace `true` with `1`\""),
            "{json}"
        );
    }

    #[test]
    fn sdk_builds_and_runs_module_from_rust_builder() {
        let mut mb = ModuleBuilder::new();
        let putchar_ext = mb.declare_extern("putchar", vec![Type::I32], Type::I32);
        let (_, main_fn) = mb.begin_function("main", Type::I32);
        let _argc = main_fn.add_param(&mut mb, "argc", Type::I32);
        let _argv = main_fn.add_param(&mut mb, "argv", Type::Ptr);
        let entry = main_fn.create_block(&mut mb, "entry");
        let a = main_fn.iconst(&mut mb, entry, Type::I32, 40);
        let b = main_fn.iconst(&mut mb, entry, Type::I32, 2);
        let sum = main_fn.int_bin(&mut mb, entry, IntBinOp::Add, a, b);
        let ch = main_fn.iconst(&mut mb, entry, Type::I32, b'!' as i64);
        main_fn.call(&mut mb, entry, Callee::Extern(putchar_ext), vec![ch]);
        main_fn.terminate(&mut mb, entry, Term::Ret(vec![sum]));

        let module = mb.finish();
        let out = compile_and_run_captured(&module, &BuildConfig::default(), &[]).unwrap();
        assert_eq!(out.status.code(), Some(42));
        assert_eq!(String::from_utf8_lossy(&out.stdout), "!");
    }

    #[test]
    #[allow(deprecated)]
    fn sdk_ssa_builder_and_layout_engine_compile_and_run_natively() {
        use bedrock_ir::{BranchTarget, IcmpOp, SsaBuilder};

        // Build a program that uses:
        // - SsaBuilder for mutable `i` and `total` across a loop + branch
        // - LayoutEngine for an array of 4 tagged enums `enum Item { Empty, Val(i32) }`
        // Items: [Val(10), Empty, Val(25), Val(7)] -> sum = 42 (returned as exit code)
        let le = LayoutEngine::host();
        let item_enum = le
            .enum_layout(None, &[vec![], vec![LayoutType::Scalar(Type::I32)]])
            .unwrap();
        let item_ty = LayoutType::Enum {
            tag: None,
            variants: vec![vec![], vec![LayoutType::Scalar(Type::I32)]],
        };
        let arr_layout = le.array_layout(&item_ty, 4).unwrap();

        let mut mb = ModuleBuilder::new();
        let (_, fb) = mb.begin_function("main", Type::I32);
        let _argc = fb.add_param(&mut mb, "argc", Type::I32);
        let _argv = fb.add_param(&mut mb, "argv", Type::Ptr);
        let mut ssa = SsaBuilder::new(fb);
        let v_i = ssa.declare_named_var("i", Type::U64);
        let v_sum = ssa.declare_named_var("sum", Type::I32);

        let entry = fb.create_block(&mut mb, "entry");
        let hdr = fb.create_block(&mut mb, "hdr");
        let body = fb.create_block(&mut mb, "body");
        let case_val = fb.create_block(&mut mb, "case_val");
        let next = fb.create_block(&mut mb, "next");
        let done = fb.create_block(&mut mb, "done");

        ssa.seal_block(&mut mb, entry).unwrap();
        let arr_ptr = le.alloc_array(&mut mb, fb, entry, &arr_layout);
        le.zero_aggregate(&mut mb, fb, entry, arr_ptr, arr_layout.size);

        // Populate [Val(10), Empty, Val(25), Val(7)]
        for (idx, maybe_v) in [(0, Some(10)), (1, None), (2, Some(25)), (3, Some(7))] {
            let idx_v = fb.iconst(&mut mb, entry, Type::U64, idx);
            let slot = le.elem_ptr(&mut mb, fb, entry, arr_ptr, &arr_layout, idx_v);
            if let Some(n) = maybe_v {
                le.store_enum_tag(&mut mb, fb, entry, slot, &item_enum, 1)
                    .unwrap();
                let nv = fb.iconst(&mut mb, entry, Type::I32, n);
                le.store_enum_field(&mut mb, fb, entry, slot, &item_enum, 1, 0, nv)
                    .unwrap();
            } else {
                le.store_enum_tag(&mut mb, fb, entry, slot, &item_enum, 0)
                    .unwrap();
            }
        }

        let z64 = fb.iconst(&mut mb, entry, Type::U64, 0);
        let one64 = fb.iconst(&mut mb, entry, Type::U64, 1);
        let len4 = fb.iconst(&mut mb, entry, Type::U64, 4);
        let z32 = fb.iconst(&mut mb, entry, Type::I32, 0);
        ssa.def_var(&mb, entry, v_i, z64).unwrap();
        ssa.def_var(&mb, entry, v_sum, z32).unwrap();
        fb.terminate(
            &mut mb,
            entry,
            Term::Br(BranchTarget {
                block: hdr,
                args: vec![],
            }),
        );

        // hdr
        let cur_i = ssa.use_var(&mut mb, hdr, v_i).unwrap();
        let cond = fb.icmp(&mut mb, hdr, IcmpOp::Ult, cur_i, len4);
        fb.terminate(
            &mut mb,
            hdr,
            Term::BrIf {
                cond,
                then_target: BranchTarget {
                    block: body,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: done,
                    args: vec![],
                },
            },
        );

        // body
        ssa.seal_block(&mut mb, body).unwrap();
        let bi = ssa.use_var(&mut mb, body, v_i).unwrap();
        let elem = le.elem_ptr(&mut mb, fb, body, arr_ptr, &arr_layout, bi);
        let tag = le.load_enum_tag(&mut mb, fb, body, elem, &item_enum);
        fb.terminate(
            &mut mb,
            body,
            Term::Switch {
                scrutinee: tag,
                default: BranchTarget {
                    block: next,
                    args: vec![],
                },
                cases: vec![(
                    1,
                    BranchTarget {
                        block: case_val,
                        args: vec![],
                    },
                )],
            },
        );

        // case_val
        ssa.seal_block(&mut mb, case_val).unwrap();
        let v = le
            .load_enum_field(&mut mb, fb, case_val, elem, &item_enum, 1, 0)
            .unwrap();
        let s_in = ssa.use_var(&mut mb, case_val, v_sum).unwrap();
        let s_out = fb.int_bin(&mut mb, case_val, IntBinOp::Add, s_in, v);
        ssa.def_var(&mb, case_val, v_sum, s_out).unwrap();
        fb.terminate(
            &mut mb,
            case_val,
            Term::Br(BranchTarget {
                block: next,
                args: vec![],
            }),
        );

        // next
        ssa.seal_block(&mut mb, next).unwrap();
        let ni = ssa.use_var(&mut mb, next, v_i).unwrap();
        let ni1 = fb.int_bin(&mut mb, next, IntBinOp::Add, ni, one64);
        ssa.def_var(&mb, next, v_i, ni1).unwrap();
        fb.terminate(
            &mut mb,
            next,
            Term::Br(BranchTarget {
                block: hdr,
                args: vec![],
            }),
        );

        // done
        ssa.seal_block(&mut mb, done).unwrap();
        let final_sum = ssa.use_var(&mut mb, done, v_sum).unwrap();
        fb.terminate(&mut mb, done, Term::Ret(vec![final_sum]));

        ssa.seal_all_blocks(&mut mb).unwrap();
        let module = mb.finish();

        for optimize in [true, false] {
            let cfg = BuildConfig {
                optimize,
                ..BuildConfig::default()
            };
            let out = compile_and_run_captured(&module, &cfg, &[]).unwrap();
            assert_eq!(
                out.status.code(),
                Some(42),
                "mismatch for optimize={optimize}"
            );
        }
    }

    #[test]
    fn sdk_ir_builder_layout_and_c_abi_emit_c_call_real_c_interop() {
        use std::fs;
        use std::process::Command;

        let c_src = r#"
#include <stdint.h>

struct Rgb { uint8_t r, g, b; };
struct Vec3i { int32_t x, y, z; };
struct Mixed { int32_t a; float b; double c; };
struct Big3 { int64_t a, b, c; };

struct Rgb c_add_rgb(struct Rgb x, struct Rgb y) {
    struct Rgb out = { (uint8_t)(x.r + y.r), (uint8_t)(x.g + y.g), (uint8_t)(x.b + y.b) };
    return out;
}

struct Vec3i c_add_vec3i(struct Vec3i u, struct Vec3i v) {
    struct Vec3i out = { u.x + v.x, u.y + v.y, u.z + v.z };
    return out;
}

struct Mixed c_scale_mixed(struct Mixed m, double factor) {
    struct Mixed out = { m.a * 2, m.b + 1.5f, m.c * factor };
    return out;
}

struct Big3 c_combine_big3(struct Big3 x, struct Big3 y) {
    struct Big3 out = { x.a + y.a, x.b + y.b, x.c + y.c };
    return out;
}
"#;
        let out_dir =
            std::env::temp_dir().join(format!("bedrock-cabi-call-{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&out_dir).unwrap();
        let c_file = out_dir.join("cabi_helper.c");
        let obj_file = out_dir.join("cabi_helper.o");
        fs::write(&c_file, c_src).unwrap();

        let clang = Command::new("clang")
            .args([
                "-O2",
                "-fPIC",
                "-c",
                c_file.to_str().unwrap(),
                "-o",
                obj_file.to_str().unwrap(),
            ])
            .output()
            .expect("clang must be available");
        assert!(
            clang.status.success(),
            "clang failed:\n{}",
            String::from_utf8_lossy(&clang.stderr)
        );

        let abi = CAbi::host();
        let le = LayoutEngine::new(abi);

        let rgb_ct = CType::Struct(vec![CType::U8, CType::U8, CType::U8]);
        let vec3i_ct = CType::Struct(vec![CType::I32, CType::I32, CType::I32]);
        let mixed_ct = CType::Struct(vec![CType::I32, CType::F32, CType::F64]);
        let big3_ct = CType::Struct(vec![CType::I64, CType::I64, CType::I64]);

        let rgb_l = le
            .struct_layout(&[
                LayoutType::Scalar(Type::U8),
                LayoutType::Scalar(Type::U8),
                LayoutType::Scalar(Type::U8),
            ])
            .unwrap();
        let vec3i_l = le
            .struct_layout(&[
                LayoutType::Scalar(Type::I32),
                LayoutType::Scalar(Type::I32),
                LayoutType::Scalar(Type::I32),
            ])
            .unwrap();
        let mixed_l = le
            .struct_layout(&[
                LayoutType::Scalar(Type::I32),
                LayoutType::Scalar(Type::F32),
                LayoutType::Scalar(Type::F64),
            ])
            .unwrap();
        let big3_l = le
            .struct_layout(&[
                LayoutType::Scalar(Type::I64),
                LayoutType::Scalar(Type::I64),
                LayoutType::Scalar(Type::I64),
            ])
            .unwrap();

        let mut mb = ModuleBuilder::new();
        let (fn_rgb, _) = declare_c_extern(
            &mut mb,
            "c_add_rgb",
            "c_add_rgb",
            &[rgb_ct.clone(), rgb_ct.clone()],
            Some(&rgb_ct),
            abi,
        );
        let (fn_vec3i, _) = declare_c_extern(
            &mut mb,
            "c_add_vec3i",
            "c_add_vec3i",
            &[vec3i_ct.clone(), vec3i_ct.clone()],
            Some(&vec3i_ct),
            abi,
        );
        let (fn_mixed, _) = declare_c_extern(
            &mut mb,
            "c_scale_mixed",
            "c_scale_mixed",
            &[mixed_ct.clone(), CType::F64],
            Some(&mixed_ct),
            abi,
        );
        let (fn_big3, _) = declare_c_extern(
            &mut mb,
            "c_combine_big3",
            "c_combine_big3",
            &[big3_ct.clone(), big3_ct.clone()],
            Some(&big3_ct),
            abi,
        );

        {
            let mut b = mb.begin_ir_builder("main", Type::I32);
            let _argc = b.add_param("argc", Type::I32);
            let _argv = b.add_param("argv", Type::Ptr);
            let _entry = b.create_and_switch("entry");

            // 1. 3-byte struct Rgb(1, 2, 3) + Rgb(4, 5, 6) = Rgb(5, 7, 9) -> sum = 21
            let r1 = le.alloc_struct_ir(&mut b, &rgb_l);
            let r2 = le.alloc_struct_ir(&mut b, &rgb_l);
            for (slot, vals) in [(r1, [1, 2, 3]), (r2, [4, 5, 6])] {
                for (fi, val) in vals.into_iter().enumerate() {
                    let v = b.iconst(Type::U8, val);
                    le.store_struct_field_ir(&mut b, slot, &rgb_l, fi, v)
                        .unwrap();
                }
            }
            let r_out = emit_c_call(
                &mut b,
                fn_rgb,
                &[rgb_ct.clone(), rgb_ct.clone()],
                Some(&rgb_ct),
                &[CArgValue::AggregatePtr(r1), CArgValue::AggregatePtr(r2)],
                None,
                abi,
            )
            .unwrap();
            let rr = le.load_struct_field_ir(&mut b, r_out, &rgb_l, 0).unwrap();
            let rg = le.load_struct_field_ir(&mut b, r_out, &rgb_l, 1).unwrap();
            let rb = le.load_struct_field_ir(&mut b, r_out, &rgb_l, 2).unwrap();
            let rr32 = b.zext(Type::I32, rr);
            let rg32 = b.zext(Type::I32, rg);
            let rb32 = b.zext(Type::I32, rb);
            let t_rgb = b.add(rr32, rg32);
            let sum_rgb = b.add(t_rgb, rb32); // 21

            // 2. 12-byte struct Vec3i(1, 2, 3) + Vec3i(10, 20, 30) = (11, 22, 33) -> sum = 66
            let v1 = le.alloc_struct_ir(&mut b, &vec3i_l);
            let v2 = le.alloc_struct_ir(&mut b, &vec3i_l);
            for (slot, vals) in [(v1, [1, 2, 3]), (v2, [10, 20, 30])] {
                for (fi, val) in vals.into_iter().enumerate() {
                    let v = b.iconst(Type::I32, val);
                    le.store_struct_field_ir(&mut b, slot, &vec3i_l, fi, v)
                        .unwrap();
                }
            }
            let v_out = emit_c_call(
                &mut b,
                fn_vec3i,
                &[vec3i_ct.clone(), vec3i_ct.clone()],
                Some(&vec3i_ct),
                &[CArgValue::AggregatePtr(v1), CArgValue::AggregatePtr(v2)],
                None,
                abi,
            )
            .unwrap();
            let vx = le.load_struct_field_ir(&mut b, v_out, &vec3i_l, 0).unwrap();
            let vy = le.load_struct_field_ir(&mut b, v_out, &vec3i_l, 1).unwrap();
            let vz = le.load_struct_field_ir(&mut b, v_out, &vec3i_l, 2).unwrap();
            let t_v = b.add(vx, vy);
            let sum_vec3 = b.add(t_v, vz); // 66

            // 3. 16-byte mixed struct Mixed(5, 2.5f, 3.0) * 4.0 -> (10, 4.0f, 12.0) -> sum = 26
            let m1 = le.alloc_struct_ir(&mut b, &mixed_l);
            let ma = b.iconst(Type::I32, 5);
            let mb_f = b.fconst(Type::F32, 2.5);
            let mc_d = b.fconst(Type::F64, 3.0);
            le.store_struct_field_ir(&mut b, m1, &mixed_l, 0, ma)
                .unwrap();
            le.store_struct_field_ir(&mut b, m1, &mixed_l, 1, mb_f)
                .unwrap();
            le.store_struct_field_ir(&mut b, m1, &mixed_l, 2, mc_d)
                .unwrap();
            let factor = b.fconst(Type::F64, 4.0);
            let m_out = emit_c_call(
                &mut b,
                fn_mixed,
                &[mixed_ct.clone(), CType::F64],
                Some(&mixed_ct),
                &[CArgValue::AggregatePtr(m1), CArgValue::Scalar(factor)],
                None,
                abi,
            )
            .unwrap();
            let mo_a = le.load_struct_field_ir(&mut b, m_out, &mixed_l, 0).unwrap();
            let mo_b = le.load_struct_field_ir(&mut b, m_out, &mixed_l, 1).unwrap();
            let mo_c = le.load_struct_field_ir(&mut b, m_out, &mixed_l, 2).unwrap();
            let mo_b_i = b.float_to_int(Type::I32, mo_b, true);
            let mo_c_i = b.float_to_int(Type::I32, mo_c, true);
            let t_m = b.add(mo_a, mo_b_i);
            let sum_mixed = b.add(t_m, mo_c_i); // 26

            // 4. 24-byte struct Big3(7, 8, 9) + Big3(10, 11, 12) = (17, 19, 21) -> sum = 57
            let b1 = le.alloc_struct_ir(&mut b, &big3_l);
            let b2 = le.alloc_struct_ir(&mut b, &big3_l);
            for (slot, vals) in [(b1, [7, 8, 9]), (b2, [10, 11, 12])] {
                for (fi, val) in vals.into_iter().enumerate() {
                    let v = b.iconst(Type::I64, val);
                    le.store_struct_field_ir(&mut b, slot, &big3_l, fi, v)
                        .unwrap();
                }
            }
            let b_out = emit_c_call(
                &mut b,
                fn_big3,
                &[big3_ct.clone(), big3_ct.clone()],
                Some(&big3_ct),
                &[CArgValue::AggregatePtr(b1), CArgValue::AggregatePtr(b2)],
                None,
                abi,
            )
            .unwrap();
            let ba = le.load_struct_field_ir(&mut b, b_out, &big3_l, 0).unwrap();
            let bb_v = le.load_struct_field_ir(&mut b, b_out, &big3_l, 1).unwrap();
            let bc = le.load_struct_field_ir(&mut b, b_out, &big3_l, 2).unwrap();
            let t_b = b.add(ba, bb_v);
            let sum_big64 = b.add(t_b, bc);
            let sum_big = b.trunc(Type::I32, sum_big64); // 57

            // Grand total = 21 + 66 + 26 + 57 = 170 (fits cleanly in 0..255 exit code!)
            let g1 = b.add(sum_rgb, sum_vec3);
            let g2 = b.add(sum_mixed, sum_big);
            let total = b.add(g1, g2);
            b.ret(total);
        }

        let module = mb.finish();
        for optimize in [true, false] {
            let cfg = BuildConfig {
                optimize,
                extra_link_args: vec![obj_file.to_str().unwrap().to_string()],
                ..BuildConfig::default()
            };
            let out = compile_and_run_captured(&module, &cfg, &[]).unwrap();
            assert_eq!(
                out.status.code(),
                Some(170),
                "C-ABI emit_c_call mismatch for optimize={optimize}, stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn phase2_callee_c_abi_variadic_promotions_packed_and_union_interop() {
        use std::fs;
        use std::process::Command;

        let c_src = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { int64_t a; double b; } Pair;
typedef struct __attribute__((packed)) { uint8_t tag; uint64_t val; } Packed9;
typedef union { int32_t i; double d; } NumUnion;

typedef Pair (*pair_cb_t)(Pair p, int8_t delta);

int32_t c_call_bedrock_cb(pair_cb_t cb, Pair p, int8_t delta) {
    Pair r = cb(p, delta);
    return (int32_t)(r.a + (int64_t)r.b);
}

int32_t c_read_packed(Packed9 pk) {
    return (int32_t)(pk.tag + (uint32_t)pk.val);
}

int32_t c_read_union(NumUnion u) {
    return u.i;
}

int32_t c_check_variadic(const char *fmt, ...) {
    char buf[64];
    __builtin_va_list ap;
    __builtin_va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    __builtin_va_end(ap);
    return strcmp(buf, "-5:2.5") == 0 ? 11 : 0;
}
"#;
        let out_dir =
            std::env::temp_dir().join(format!("bedrock-p2-callee-{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&out_dir).unwrap();
        let c_file = out_dir.join("p2.c");
        let obj_file = out_dir.join("p2.o");
        fs::write(&c_file, c_src).unwrap();
        let cc = Command::new("clang")
            .args([
                "-O2",
                "-fPIC",
                "-c",
                c_file.to_str().unwrap(),
                "-o",
                obj_file.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(cc.success());

        let abi = CAbi::host();
        let pair_cty = CType::Struct(vec![CType::I64, CType::F64]);
        let packed_cty = CType::PackedStruct(vec![CType::U8, CType::U64]);
        let union_cty = CType::Union(vec![CType::I32, CType::F64]);

        let mut mb = ModuleBuilder::new();
        let fmt_sym = mb.intern_cstr("fmt", "%d:%.1f");
        let (ext_cb, _) = declare_c_extern(
            &mut mb,
            "c_call_bedrock_cb",
            "c_call_bedrock_cb",
            &[CType::Ptr, pair_cty.clone(), CType::I8],
            Some(&CType::I32),
            abi,
        );
        let (ext_packed, _) = declare_c_extern(
            &mut mb,
            "c_read_packed",
            "c_read_packed",
            std::slice::from_ref(&packed_cty),
            Some(&CType::I32),
            abi,
        );
        let (ext_union, _) = declare_c_extern(
            &mut mb,
            "c_read_union",
            "c_read_union",
            std::slice::from_ref(&union_cty),
            Some(&CType::I32),
            abi,
        );
        let (ext_var, _) = declare_c_variadic_extern(
            &mut mb,
            "c_check_variadic",
            "c_check_variadic",
            &[CType::Ptr],
            Some(&CType::I32),
            abi,
        );

        // Define Bedrock C-ABI callback `br_pair_cb(Pair, int8_t) -> Pair` using define_c_fn!
        let (cb_fid, cb_sig, cb_raw) = define_c_fn(
            &mut mb,
            "br_pair_cb",
            ir::FnLinkage::Export,
            &[pair_cty.clone(), CType::I8],
            Some(&pair_cty),
            abi,
        );
        {
            let mut b = ir::IrBuilder::new(&mut mb, cb_fid);
            b.create_and_switch("entry");
            let (sret_p, unpacked) = unpack_c_params(
                &mut b,
                &[pair_cty.clone(), CType::I8],
                &cb_sig,
                &cb_raw,
                abi,
            );
            let p_ptr = unpacked[0].unwrap();
            let delta_i8 = unpacked[1].unwrap();
            let delta_i64 = b.sext(Type::I64, delta_i8);
            let a = b.load(Type::I64, p_ptr);
            let b_ptr = b.ptr_add_const(p_ptr, 8);
            let bv = b.load(Type::F64, b_ptr);
            let na = b.add(a, delta_i64);
            let two = b.fconst(Type::F64, 2.0);
            let nb = b.float_bin(ir::FloatBinOp::Fmul, bv, two);
            let out_p = b.stack_alloc(16, 8);
            b.store(Type::I64, out_p, na);
            let out_bp = b.ptr_add_const(out_p, 8);
            b.store(Type::F64, out_bp, nb);
            emit_c_ret(
                &mut b,
                Some(&pair_cty),
                Some(CArgValue::AggregatePtr(out_p)),
                sret_p,
                &cb_sig,
                abi,
            );
        }

        // main: exercises callee-side cb, indirect C call, packed struct, union, and variadic promotions!
        {
            let mut b = mb.begin_ir_builder("main", Type::I32);
            b.create_and_switch("entry");

            let p_slot = b.stack_alloc(16, 8);
            let v10 = b.iconst(Type::I64, 10);
            let v3 = b.fconst(Type::F64, 3.0);
            b.store(Type::I64, p_slot, v10);
            let p_b = b.ptr_add_const(p_slot, 8);
            b.store(Type::F64, p_b, v3);
            let neg2 = b.iconst(Type::I8, -2); // tests signext i8!
            let cb_fp = b.func_addr(cb_fid);
            // (10 + -2) + (3.0 * 2.0) = 8 + 6 = 14
            let r_cb = emit_c_call(
                &mut b,
                ext_cb,
                &[CType::Ptr, pair_cty.clone(), CType::I8],
                Some(&CType::I32),
                &[
                    CArgValue::Scalar(cb_fp),
                    CArgValue::AggregatePtr(p_slot),
                    CArgValue::Scalar(neg2),
                ],
                None,
                abi,
            )
            .unwrap();

            // Indirect C call to our own C-ABI callback -> (10 + -2) = 8
            let ind_out = emit_c_call_indirect(
                &mut b,
                cb_fp,
                &[pair_cty.clone(), CType::I8],
                Some(&pair_cty),
                &[CArgValue::AggregatePtr(p_slot), CArgValue::Scalar(neg2)],
                None,
                abi,
            )
            .unwrap();
            let ind_a64 = b.load(Type::I64, ind_out);
            let ind_a = b.trunc(Type::I32, ind_a64); // 8

            // Packed9 { tag: 3, val: 20 } -> 23
            let pk_slot = b.stack_alloc(9, 1);
            let u3 = b.iconst(Type::U8, 3);
            let u20 = b.iconst(Type::U64, 20);
            b.store(Type::U8, pk_slot, u3);
            let pk_val = b.ptr_add_const(pk_slot, 1);
            b.store(Type::U64, pk_val, u20);
            let r_pk = emit_c_call(
                &mut b,
                ext_packed,
                std::slice::from_ref(&packed_cty),
                Some(&CType::I32),
                &[CArgValue::AggregatePtr(pk_slot)],
                None,
                abi,
            )
            .unwrap();

            // NumUnion { i: 7 } -> 7
            let u_slot = b.stack_alloc(8, 8);
            let i7 = b.iconst(Type::I32, 7);
            b.store(Type::I32, u_slot, i7);
            let r_u = emit_c_call(
                &mut b,
                ext_union,
                std::slice::from_ref(&union_cty),
                Some(&CType::I32),
                &[CArgValue::AggregatePtr(u_slot)],
                None,
                abi,
            )
            .unwrap();

            // Variadic call with i8 (-5) and f32 (2.5) auto-promoted to i32 and f64 -> 11
            let fmt_p = b.data_addr(fmt_sym);
            let neg5 = b.iconst(Type::I8, -5);
            let f25 = b.fconst(Type::F32, 2.5);
            let r_var = emit_c_call_variadic(
                &mut b,
                ext_var,
                &[CType::Ptr],
                Some(&CType::I32),
                &[CArgValue::Scalar(fmt_p)],
                &[
                    (CType::I8, CArgValue::Scalar(neg5)),
                    (CType::F32, CArgValue::Scalar(f25)),
                ],
                None,
                abi,
            )
            .unwrap();

            // Total = 14 + 8 + 23 + 7 + 11 = 63
            let s1 = b.add(r_cb, ind_a);
            let s2 = b.add(r_pk, r_u);
            let s3 = b.add(s1, s2);
            let total = b.add(s3, r_var);
            b.ret(total);
        }

        let module = mb.finish();
        for optimize in [true, false] {
            let cfg = BuildConfig {
                optimize,
                extra_link_args: vec![obj_file.to_str().unwrap().to_string()],
                ..BuildConfig::default()
            };
            let out = compile_and_run_captured(&module, &cfg, &[]).unwrap();
            assert_eq!(
                out.status.code(),
                Some(63),
                "Phase 2 C-ABI interop mismatch for optimize={optimize}, stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn sdk_dx_c_extern_fn_and_layout_struct_enum_copy_helpers() {
        let abi = CAbi::host();
        let le = LayoutEngine::new(abi);
        let pair_l = le
            .struct_layout(&[LayoutType::Scalar(Type::I64), LayoutType::Scalar(Type::I64)])
            .unwrap();
        let opt_l = le
            .enum_layout(None, &[vec![], vec![LayoutType::Scalar(Type::I64)]])
            .unwrap();

        let mut mb = ModuleBuilder::new();
        let printf = CExternFn::declare_variadic(
            &mut mb,
            "printf",
            "printf",
            &[CType::Ptr],
            Some(&CType::I32),
            abi,
        );

        {
            let mut b = mb.begin_ir_builder("main", Type::I32);
            b.create_and_switch("entry");

            // Struct store/copy/load using `*_struct_field_ir` + `copy_struct_ir`
            let s1 = le.alloc_struct_ir(&mut b, &pair_l);
            let s2 = le.alloc_struct_ir(&mut b, &pair_l);
            let v10 = b.iconst(Type::I64, 10);
            let v32 = b.iconst(Type::I64, 32);
            le.store_struct_field_ir(&mut b, s1, &pair_l, 0, v10)
                .unwrap();
            le.store_struct_field_ir(&mut b, s1, &pair_l, 1, v32)
                .unwrap();
            le.copy_struct_ir(&mut b, s2, s1, &pair_l);
            let a = le.load_struct_field_ir(&mut b, s2, &pair_l, 0).unwrap();
            let c = le.load_struct_field_ir(&mut b, s2, &pair_l, 1).unwrap();
            let sum = b.add(a, c); // 42

            // Enum store/copy/load using `copy_enum_ir`
            let e1 = le.alloc_enum_ir(&mut b, &opt_l);
            let e2 = le.alloc_enum_ir(&mut b, &opt_l);
            le.store_enum_tag_ir(&mut b, e1, &opt_l, 1).unwrap();
            le.store_enum_field_ir(&mut b, e1, &opt_l, 1, 0, sum)
                .unwrap();
            le.copy_enum_ir(&mut b, e2, e1, &opt_l);
            let val = le.load_enum_field_ir(&mut b, e2, &opt_l, 1, 0).unwrap();

            // Ergonomic variadic C call via `CExternFn::emit_call_variadic`
            let fmt_id = b.intern_cstr("fmt", "%lld");
            let fmt_p = b.data_addr(fmt_id);
            printf.emit_call_variadic(
                &mut b,
                &[CArgValue::Scalar(fmt_p)],
                &[(CType::I64, CArgValue::Scalar(val))],
                None,
            );

            let rc = b.trunc(Type::I32, val);
            b.ret(rc);
        }

        let module = mb.finish();
        module.verify().unwrap();
        let out = compile_and_run_captured(&module, &BuildConfig::default(), &[]).unwrap();
        assert_eq!(out.status.code(), Some(42));
        assert_eq!(String::from_utf8_lossy(&out.stdout), "42");
    }

    #[test]
    fn multi_error_driver_token_spans_and_opt_levels_work() {
        // 1. Multi-error DriverError returns ALL verify errors (not just the first).
        let bad_ir = "fn @bad(%x: i32) -> i64 {\n  entry:\n    %a = iconst u64 1\n    %b = add %x, %a\n    ret %b\n}\n";
        let mut bad_mod = bedrock_ir::parse_module(bad_ir).unwrap();
        let err = prepare_module(&mut bad_mod, true, true).unwrap_err();
        assert!(
            matches!(err, DriverError::VerifyAll(_)),
            "expected VerifyAll for multiple errors, got {err:?}"
        );
        assert_eq!(err.verify_errors().len(), 2, "{err}");

        // 2. Token-level spans underline just the offending token rather than rest of line.
        let mut sm = SourceMap::new();
        let fid = sm.add_file(
            "test.brir",
            "fn @f(%x: i32) -> i32 {\n  entry:\n    %y = addd %x, %x\n    ret %y\n}\n",
        );
        let (_, _, parse_errs) =
            bedrock_ir::parse_module_recovering(sm.file(fid).unwrap().src.as_str());
        let diag = parse_error_to_diagnostic(&parse_errs[0], fid, &sm);
        let rendered = diag.render(&sm);
        assert!(
            rendered.contains("    |          ^^^^\n") || rendered.contains(" |          ^^^^\n"),
            "{rendered}"
        );

        // 3. Fine-grained OptLevel variants compile and run natively.
        let ok_ir = "fn @main() -> i32 {\n  entry:\n    %a = iconst i32 42\n    ret %a\n}\n";
        let ok_mod = bedrock_ir::parse_module(ok_ir).unwrap();
        for lvl in [
            OptLevel::None,
            OptLevel::O1,
            OptLevel::O2,
            OptLevel::Speed,
            OptLevel::Size,
        ] {
            let cfg = BuildConfig {
                opt_level: Some(lvl),
                ..BuildConfig::default()
            };
            let out = compile_and_run_captured(&ok_mod, &cfg, &[]).unwrap();
            assert_eq!(out.status.code(), Some(42), "failed for {lvl:?}");
        }
    }
}
