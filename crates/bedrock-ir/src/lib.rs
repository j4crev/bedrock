pub mod builder;
pub mod cfg;
pub mod ir;
pub mod parser;
pub mod printer;
pub mod ssa;
pub mod verify;

/// Canonical Bedrock IR (`.brir`) specification text, embedded directly for `bedrock spec`
/// and `libbedrock`'s `bedrock_spec()`.
pub const BRIR_SPEC: &str = include_str!("../brir-spec.md");

/// Concrete frontend lowering recipes (`docs/lowering-guide.md`), embedded directly for
/// `bedrock guide` and `bedrock spec --lowering`.
pub const LOWERING_GUIDE: &str = include_str!("../lowering-guide.md");

pub use builder::{FnBuilder, IrBuilder, ModuleBuilder};
pub use cfg::CfgInfo;
pub use ir::{
    AtomicRmwOp, Block, BlockId, BranchHint, BranchTarget, Callee, DataDecl, DataId, DataInit,
    DataLinkage, DataRelocTarget, DebugField, DebugTypeDecl, DebugTypeId, DebugTypeKind,
    DebugTypeRef, DebugVar, ExternFn, ExternId, FastMathFlags, FcmpOp, FloatBinOp, FloatUnaryOp,
    FnAttrs, FnLinkage, FuncId, Function, HalfConvertOp, IcmpOp, InlineHint, Inst, IntBinOp,
    IntFlags, LoopHint, MemAttrs, MemOrder, MemoryEffect, Module, OverflowOp, ParamAttr, SoaField,
    SoaId, SoaSchema, SourceLoc, StreamElem, TbaaTypeDecl, TbaaTypeId, Term, Type, UnrollHint,
    ValueId,
};
pub use parser::{
    parse_module, parse_module_recovering, parse_module_with_spans, parse_module_with_spans_all,
    ParseError, ParseSpans, TextLoc,
};
pub use printer::format_module;
pub use ssa::{SsaBuilder, SsaError, VarId};
pub use verify::{
    is_valid_c_ident, is_valid_ir_symbol, verify_module, verify_module_all, verify_modules_link,
    LocatedVerifyError, VerifyError, VerifySite,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_verify_brir() {
        let src = r#"
data @greeting = "hello\n"
soa @Users { age: u64, score: u64, flags: u64 }

extern fn @core.print_u64(u64) -> void

export fn @divmod(%a: u64, %b: u64) -> (u64, u64) {
  entry:
    %q = udiv %a, %b
    %r = urem %a, %b
    ret %q, %r
}

tail fn @loop_tail(%n: u64, %acc: u64) -> u64 {
  entry:
    %z = iconst u64 0
    %done = icmp eq %n, %z
    br_if %done, finish(), step()

  finish:
    ret %acc

  step:
    %one = iconst u64 1
    %next_n = sub %n, %one
    %next_acc = add %acc, %n
    tail_call @loop_tail(%next_n, %next_acc)
}

fn @sum_to(%n: u64) -> u64 {
  entry:
    %zero = iconst u64 0
    %one = iconst u64 1
    %s = stack_alloc 32, align 8
    %msg = data_addr @greeting
    %fp = func_addr @divmod
    %q, %r = call_indirect %fp(%n, %one) : (u64, u64) -> (u64, u64)
    %f1 = fconst f64 1.5
    %f2 = fconst f64 2.25
    %f3 = fadd %f1, %f2
    %fi = fptosi i64 %f3
    %z1 = ctz %n
    %z2 = clz %n
    br loop(%zero, %zero)

  loop(%i: u64, %acc: u64):
    %cond = icmp ult %i, %n
    br_if %cond, body(), done(%acc)

  body:
    %next_acc = add %acc, %i
    %next_i = add %i, %one
    br loop(%next_i, %next_acc)

  done(%res: u64):
    call @core.print_u64(%res)
    ret %res
}
"#;
        let m1 = parse_module(src).expect("parse should succeed");
        verify_module(&m1).expect("verify should succeed");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("re-parse should succeed");
        verify_module(&m2).expect("re-verify should succeed");
        assert_eq!(m1, m2);
    }

    #[test]
    fn roundtrip_simd_and_mem_attrs() {
        let src = r#"
fn @simd_test(%p: ptr, %needle: u8) -> i32 {
  entry:
    %splat = vsplat v16u8 %needle
    %chunk = load v16u8 %p [region=1, readonly]
    %cmp = icmp eq %chunk, %splat
    %mask = vbitmask %cmp
    %cnt = popcnt %mask
    ret %cnt
}
"#;
        let m1 = parse_module(src).expect("parse should succeed");
        verify_module(&m1).expect("verify should succeed");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("re-parse should succeed");
        assert_eq!(m1, m2);
    }

    #[test]
    fn rejects_non_dominated_use() {
        let src = r#"
fn @bad(%cond: bool) -> i64 {
  entry:
    br_if %cond, left(), right()

  left:
    %x = iconst i64 42
    br exit()

  right:
    br exit()

  exit:
    ret %x
}
"#;
        let m = parse_module(src).expect("syntax is valid");
        let err = verify_module(&m).expect_err("dominance check must fail");
        assert!(matches!(err, VerifyError::UseNotDominated { .. }));
    }

    #[test]
    fn builder_api_creates_valid_module() {
        let mut mb = ModuleBuilder::new();
        let (_, fb) = mb.begin_function("add_one", Type::I64);
        let x = fb.add_param(&mut mb, "x", Type::I64);
        let entry = fb.create_block(&mut mb, "entry");
        let one = fb.iconst(&mut mb, entry, Type::I64, 1);
        let sum = fb.int_bin(&mut mb, entry, IntBinOp::Add, x, one);
        fb.terminate(&mut mb, entry, Term::Ret(vec![sum]));
        let module = mb.finish();
        verify_module(&module).expect("builder module must verify");
    }

    #[test]
    fn roundtrip_ai_ml_and_trap_ops() {
        let src = r#"
fn @ml_kernel(%p: ptr, %x: f32, %bad: bool) -> f32 @loc("ml.pbl":12:1) {
  entry:
    trap_if %bad, "invalid input" @loc("ml.pbl":13:5)
    %h16 = f32_to_f16 %x
    %x1 = f16_to_f32 %h16
    %b16 = f32_to_bf16 %x1
    %x2 = bf16_to_f32 %b16
    %v = vsplat v4f32 %x2
    %w = load v4f32 %p
    %acc = fma fast %v, %w, %v
    %sum = vreduce_add fast %acc
    %k = iconst i16 -5
    %kf = sitofp f32 %k
    %out = fadd fast %sum, %kf
    ret %out
}

fn @always_fail() -> void {
  entry:
    trap "unreachable branch" @loc("ml.pbl":30:3)
}
"#;
        let m1 = parse_module(src).expect("should parse AI/ML & trap IR");
        verify_module(&m1).expect("should verify AI/ML & trap IR");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("roundtrip parse failed");
        verify_module(&m2).expect("roundtrip verify failed");
        assert_eq!(m1, m2);
    }

    #[test]
    fn roundtrip_tail_call_indirect_and_vector_bf16_and_enforce_abi_firewall() {
        let src = r#"
tail fn @done(%acc: u64) -> u64 {
  entry:
    ret %acc
}

tail fn @step(%fp: ptr, %acc: u64) -> u64 {
  entry:
    tail_call_indirect %fp(%acc) : (u64) -> u64
}

fn @vec_bf16(%p: ptr) -> f32 {
  entry:
    %b8 = load v16u8 %p
    %f8 = bf16_to_f32 %b8
    %rt8 = f32_to_bf16 %f8
    %f8b = bf16_to_f32 %rt8
    %s8 = vreduce_add fast %f8b
    %b16 = load v32u8 %p
    %f16 = bf16_to_f32 %b16
    %rt16 = f32_to_bf16 %f16
    %f16b = bf16_to_f32 %rt16
    %s16 = vreduce_add fast %f16b
    %sum = fadd fast %s8, %s16
    ret %sum
}

fn @entry_call() -> u64 {
  entry:
    %fp = tail_func_addr @done
    %x = iconst u64 7
    %r = call @step(%fp, %x)
    ret %r
}
"#;
        let m1 = parse_module(src).expect("should parse tail_call_indirect & vector bf16");
        verify_module(&m1).expect("should verify tail_call_indirect & vector bf16");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("roundtrip parse failed");
        verify_module(&m2).expect("roundtrip verify failed");
        assert_eq!(m1, m2);

        // ABI firewall: `tail_func_addr` must reject regular `fn`
        let bad_tfa = parse_module(
            r#"
fn @reg() -> u64 {
  entry:
    %z = iconst u64 0
    ret %z
}
fn @bad() -> ptr {
  entry:
    %p = tail_func_addr @reg
    ret %p
}
"#,
        )
        .unwrap();
        assert!(verify_module(&bad_tfa).is_err());

        // ABI firewall: `func_addr` must reject `tail fn`
        let bad_fa = parse_module(
            r#"
tail fn @t() -> u64 {
  entry:
    %z = iconst u64 0
    ret %z
}
fn @bad() -> ptr {
  entry:
    %p = func_addr @t
    ret %p
}
"#,
        )
        .unwrap();
        assert!(verify_module(&bad_fa).is_err());

        // `tail_call_indirect` must reject non-tail enclosing function
        let bad_tci = parse_module(
            r#"
fn @bad(%fp: ptr) -> u64 {
  entry:
    tail_call_indirect %fp() : () -> u64
}
"#,
        )
        .unwrap();
        assert!(verify_module(&bad_tci).is_err());
    }

    #[test]
    fn roundtrip_and_verify_phase1_core_ir() {
        let src = r#"
data @hello = "abcdef"
export data mut @bss_buf align 16 = zero 64
extern data @ext_sym = "external_c_global"
data @vtable align 8 = [ func @helper, tail_func @tail_h, data @hello + 2, zero 8, i32 42 ]

fn @helper(%x: u32) -> u32 {
  entry:
    %r = bswap %x
    ret %r
}

tail fn @tail_h(%x: i8) -> i8 {
  entry:
    ret %x
}

fn @exercise(%p: ptr, %tag: i8, %a: u32, %b: u32, %f: f32) -> u64 {
  entry:
    %pi = ptr_to_int u64 %p
    %p2 = int_to_ptr %pi
    %fb = bitcast u32 %f
    %f2 = bitcast f32 %fb
    %nf = fneg %f2
    %af = fabs %nf
    %sf = fsqrt %af
    %mn = fmin %af, %sf
    %mx = fmax fast %mn, %sf
    %sh = iconst u32 5
    %rl = rotl %a, %sh
    %rr = rotr %rl, %sh
    %sum, %ovf = uadd_overflow %rr, %b
    %diff, %ovf2 = ssub_overflow %a, %b
    %prod, %ovf3 = umul_overflow %sum, %diff
    %z = iconst u8 0
    %n = iconst u64 8
    memset %p2, %z, %n
    memcpy %p2, %p, %n
    memmove %p2, %p, %n
    %p64 = zext u64 %prod
    switch %tag, default done(%p64), [0 => done(%pi), -1 => alt(%p64)]

  alt(%v: u64):
    %vt = data_addr @vtable
    %vi = ptr_to_int u64 %vt
    %res = add %v, %vi
    br done(%res)

  done(%out: u64):
    ret %out
}
"#;
        let m1 = parse_module(src).expect("should parse Phase 1 IR");
        verify_module(&m1).expect("should verify Phase 1 IR");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("roundtrip parse failed");
        verify_module(&m2).expect("roundtrip verify failed");
        assert_eq!(m1, m2);

        // Negative verifier checks:
        // 1. bitcast width mismatch
        let bad_bc = parse_module(
            r#"
fn @bad(%x: f32) -> u64 {
  entry:
    %y = bitcast u64 %x
    ret %y
}
"#,
        )
        .unwrap();
        assert!(verify_module(&bad_bc).is_err());

        // 2. duplicate wrapped switch case on u8 (0 == 256 mod 256)
        let bad_sw = parse_module(
            r#"
fn @bad(%x: u8) -> u64 {
  entry:
    %z = iconst u64 0
    switch %x, default d(%z), [0 => d(%z), 256 => d(%z)]
  d(%r: u64):
    ret %r
}
"#,
        )
        .unwrap();
        assert!(verify_module(&bad_sw).is_err());

        // 3. static data relocation ABI firewall: `func` targeting `tail fn` must fail
        let bad_reloc = parse_module(
            r#"
data @bad_vt align 8 = [ func @t ]
tail fn @t() -> u64 {
  entry:
    %z = iconst u64 0
    ret %z
}
"#,
        )
        .unwrap();
        assert!(verify_module(&bad_reloc).is_err());

        // 4. non-power-of-two alignment on static data must fail
        let bad_align = parse_module("data @bad align 3 = \"abc\"\n").unwrap();
        assert!(verify_module(&bad_align).is_err());
    }

    #[test]
    fn roundtrip_and_verify_phase2_concurrency_and_ffi() {
        let src = r#"
data tls mut @tls_slot align 8 = zero 8
export data tls mut @exported_tls align 8 = [ i64 7 ]
extern data tls mut @ext_tls = "c_tls_var"

extern fn @snprintf(ptr, u64, ptr, ...) -> i32
extern fn @c_transform(ptr sret(24, 8), ptr byval(24, 8), i64) -> void

export fn @br_sret_byval(%out: ptr sret(24, 8), %inp: ptr byval(24, 8)) -> void {
  entry:
    %v = load i64 %inp [volatile]
    store i64 %out, %v [volatile]
    ret
}

fn @exercise_atomics_and_ffi(%p: ptr, %fmt: ptr, %fp: ptr) -> u64 {
  entry:
    %tls = data_addr @tls_slot
    %z = iconst u64 0
    %one = iconst u64 1
    atomic_store u64 %tls, %z, release
    %v0 = atomic_load u64 %tls, acquire
    %old_add = atomic_rmw add %tls, %one, acq_rel
    %old_sub = atomic_rmw sub %tls, %one, relaxed
    %old_and = atomic_rmw and %tls, %one, seq_cst
    %old_or = atomic_rmw or %tls, %one, acquire
    %old_xor = atomic_rmw xor %tls, %one, release
    %old_smin = atomic_rmw smin %tls, %one, seq_cst
    %old_smax = atomic_rmw smax %tls, %one, seq_cst
    %old_umin = atomic_rmw umin %tls, %one, seq_cst
    %old_umax = atomic_rmw umax %tls, %one, seq_cst
    %old_ptr = atomic_rmw xchg %p, %tls, seq_cst
    %cas_old, %cas_ok = atomic_cmpxchg %tls, %v0, %one, acq_rel, acquire
    fence seq_cst

    %buf = stack_alloc 64, align 8
    %sz = iconst u64 64
    %n = call @snprintf(%buf, %sz, %fmt, %old_add)

    %s_in = stack_alloc 24, align 8
    %s_out = stack_alloc 24, align 8
    %k = iconst i64 9
    call @c_transform(%s_out, %s_in, %k)
    call_indirect %fp(%s_out, %s_in) : (ptr sret(24, 8), ptr byval(24, 8)) -> void

    %s1 = add %old_sub, %old_and
    %s2 = add %old_or, %old_xor
    %s3 = add %old_smin, %old_smax
    %s4 = add %old_umin, %old_umax
    %s5 = add %s1, %s2
    %s6 = add %s3, %s4
    %s7 = add %s5, %s6
    %res = add %s7, %cas_old
    ret %res
}
"#;
        let m1 = parse_module(src).expect("should parse Phase 2 IR");
        verify_module(&m1).expect("should verify Phase 2 IR");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("roundtrip parse failed");
        verify_module(&m2).expect("roundtrip verify failed");
        assert_eq!(m1, m2);

        // Negative verifier checks:
        // 1. atomic_load with release ordering must fail
        let bad_aload = parse_module(
            "fn @f(%p: ptr) -> u64 {\n entry:\n %v = atomic_load u64 %p, release\n ret %v\n}\n",
        )
        .unwrap();
        assert!(verify_module(&bad_aload).is_err());

        // 2. atomic_store with acquire ordering must fail
        let bad_astore = parse_module(
            "fn @f(%p: ptr, %v: u64) -> void {\n entry:\n atomic_store u64 %p, %v, acquire\n ret\n}\n",
        )
        .unwrap();
        assert!(verify_module(&bad_astore).is_err());

        // 3. atomic_cmpxchg with failure=release or failure stronger than success must fail
        let bad_cas1 = parse_module(
            "fn @f(%p: ptr, %a: u64, %b: u64) -> u64 {\n entry:\n %o, %ok = atomic_cmpxchg %p, %a, %b, seq_cst, release\n ret %o\n}\n",
        )
        .unwrap();
        assert!(verify_module(&bad_cas1).is_err());

        let bad_cas2 = parse_module(
            "fn @f(%p: ptr, %a: u64, %b: u64) -> u64 {\n entry:\n %o, %ok = atomic_cmpxchg %p, %a, %b, release, acquire\n ret %o\n}\n",
        )
        .unwrap();
        assert!(verify_module(&bad_cas2).is_err());

        // 4. fence relaxed must fail
        let bad_fence =
            parse_module("fn @f() -> void {\n entry:\n fence relaxed\n ret\n}\n").unwrap();
        assert!(verify_module(&bad_fence).is_err());

        // 5. sret on param #1 or non-void return must fail
        let bad_sret1 = parse_module("extern fn @bad(i64, ptr sret(24, 8)) -> void\n").unwrap();
        assert!(verify_module(&bad_sret1).is_err());

        let bad_sret2 = parse_module("extern fn @bad(ptr sret(24, 8)) -> i64\n").unwrap();
        assert!(verify_module(&bad_sret2).is_err());

        // 6. byval on non-ptr or non-power-of-two align must fail
        let bad_byval1 = parse_module("extern fn @bad(i64 byval(8, 8)) -> void\n").unwrap();
        assert!(verify_module(&bad_byval1).is_err());
        let bad_byval2 = parse_module("extern fn @bad(ptr byval(24, 3)) -> void\n").unwrap();
        assert!(verify_module(&bad_byval2).is_err());

        // 7. tail_call to variadic extern must fail
        let bad_vtail = parse_module(
            r#"
extern fn @printf(ptr, ...) -> i32
fn @f(%s: ptr) -> i32 {
  entry:
    tail_call @printf(%s)
}
"#,
        )
        .unwrap();
        assert!(verify_module(&bad_vtail).is_err());

        // 8. static data relocation referencing TLS global must fail
        let bad_tls_reloc =
            parse_module("data tls mut @t align 8 = zero 8\ndata @tbl align 8 = [ data @t ]\n")
                .unwrap();
        assert!(verify_module(&bad_tls_reloc).is_err());
    }

    #[test]
    fn roundtrip_and_verify_phase3_closure_streams_and_structured_errors() {
        let src = r#"
fn @gt_thresh(%x: u64, %thresh: u64) -> bool {
  entry:
    %ok = icmp ugt %x, %thresh
    ret %ok
}

fn @affine(%x: u64, %scale: u64, %bias: u64) -> u64 {
  entry:
    %p = mul %x, %scale
    %r = add %p, %bias
    ret %r
}

fn @weighted_sum(%acc: u64, %x: u64, %ctx: ptr) -> u64 {
  entry:
    %w = load u64 %ctx
    %t = mul %x, %w
    %r = add %acc, %t
    ret %r
}

fn @run_pipe(%n: u64, %thresh: u64, %scale: u64, %bias: u64, %ctx: ptr) -> u64 {
  entry:
    %z = iconst u64 0
    %s0 = stream_range %z, %n
    %s1 = stream_filter %s0, @gt_thresh(%thresh)
    %s2 = stream_map %s1, @affine(%scale, %bias)
    %res = stream_reduce %s2, %z, @weighted_sum(%ctx)
    ret %res
}
"#;
        let m1 = parse_module(src).expect("should parse closure-capable stream IR");
        verify_module(&m1).expect("should verify closure-capable stream IR");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("roundtrip parse failed");
        verify_module(&m2).expect("roundtrip verify failed");
        assert_eq!(m1, m2);

        // Negative: env type mismatch must fail with structured VerifyError metadata
        let bad_env = parse_module(
            r#"
fn @pred(%x: u64, %k: i32) -> bool {
  entry:
    %z = iconst u64 0
    %b = icmp eq %x, %z
    ret %b
}
fn @f(%n: u64) -> u64 {
  entry:
    %z = iconst u64 0
    %s0 = stream_range %z, %n
    %s1 = stream_filter %s0, @pred(%n)
    %c = stream_count_eq %s1, %z
    ret %c
}
"#,
        )
        .unwrap();
        let err = verify_module(&bad_env).expect_err("mismatched stream_filter env type must fail");
        assert_eq!(err.code(), "E_VERIFY_TYPE");
        assert!(err.location_hint().unwrap().contains("@f"));
        assert!(err.fix_hint().is_some());
    }

    #[test]
    fn roundtrip_phase4_instruction_source_locs() {
        let src = r#"
export fn @add_loc(%a: i64, %b: i64) -> i64 @loc("calc.lang":10:1) {
  entry:
    %c = iconst i64 5 @loc("calc.lang":11:5)
    %s1 = add %a, %b @loc("calc.lang":12:5)
    %s2 = add %s1, %c @loc("calc.lang":13:5)
    ret %s2
}
"#;
        let m1 = parse_module(src).expect("should parse instruction @loc metadata");
        verify_module(&m1).expect("should verify");
        assert_eq!(m1.functions[0].inst_loc_count(), 3);
        assert_eq!(
            m1.functions[0].inst_loc(BlockId(0), 1),
            Some(&SourceLoc::new("calc.lang", 12, 5))
        );
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("roundtrip parse failed");
        assert_eq!(m1, m2);
    }

    #[test]
    fn roundtrip_and_verify_phase5_simd_and_scoped_regions() {
        let src = r#"
fn @simd_lanes(%a: v4f64, %b: v4f64, %mi: v4i32, %ma: v4i32, %s16: i16, %u16v: u16, %i32v: i32) -> f64 {
  entry:
    %v8s = vsplat v8i16 %s16
    %v8u = vsplat v8u16 %u16v
    %v8i = vsplat v8i32 %i32v
    %v16i = vsplat v16i32 %i32v
    %bm1 = vbitmask %v8s
    %bm2 = vbitmask %v8i
    %bm3 = vbitmask %v16i

    %d0 = vextract %a, 0
    %a1 = vinsert %a, %d0, 3
    %sh = vshuffle %a1, %b, [0, 5, 2, 7]
    %cmp = icmp sgt %mi, %ma
    %sel = vselect %cmp, %sh, %b
    %sum = vreduce_add fast %sel

    %f0 = fconst f64 1.0
    %v2 = vsplat v2f64 %f0
    %s2 = vreduce_add %v2
    %out = fadd %sum, %s2
    ret %out
}

fn @scoped_region_ok(%n: u64) -> u64 {
  entry:
    %r = region_enter
    %p1 = region_alloc %r, %n, align 8
    %p2 = region_alloc %r, %n, align 8
    ; Storing a region pointer inside the SAME region is safe!
    store ptr %p2, %p1
    store u64 %p1, %n
    %loaded_p = load ptr %p2
    %val = load u64 %loaded_p
    region_exit %r
    ret %val
}
"#;
        let m1 = parse_module(src).expect("should parse Phase 5 SIMD + region IR");
        verify_module(&m1).expect("should verify Phase 5 SIMD + region IR");
        let printed = format_module(&m1);
        let m2 = parse_module(&printed).expect("roundtrip parse failed");
        verify_module(&m2).expect("roundtrip verify failed");
        assert_eq!(m1, m2);

        // Negative scoped region checks (all must return E_VERIFY_REGION):
        // 1. Returning region pointer (via ptr_add) must fail
        let bad_ret = parse_module(
            r#"
fn @bad() -> ptr {
  entry:
    %r = region_enter
    %sz = iconst u64 16
    %p = region_alloc %r, %sz, align 8
    %off = iconst u64 8
    %p2 = ptr_add %p, %off
    region_exit %r
    ret %p2
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&bad_ret).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 2. Missing region_exit before ret must fail
        let bad_leak = parse_module(
            r#"
fn @bad() -> u64 {
  entry:
    %r = region_enter
    %z = iconst u64 0
    ret %z
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&bad_leak).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 3. Double region_exit must fail
        let bad_double = parse_module(
            r#"
fn @bad() -> void {
  entry:
    %r = region_enter
    region_exit %r
    region_exit %r
    ret
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&bad_double).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 4. Use-after-exit must fail
        let bad_uaf = parse_module(
            r#"
fn @bad() -> u64 {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p = region_alloc %r, %sz, align 8
    region_exit %r
    %v = load u64 %p
    ret %v
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&bad_uaf).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 5. Storing region pointer into outer/heap memory must fail
        let bad_escape_store = parse_module(
            r#"
fn @bad(%outer: ptr) -> void {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p = region_alloc %r, %sz, align 8
    store ptr %outer, %p
    region_exit %r
    ret
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&bad_escape_store).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 6. Out-of-range vextract lane must fail
        let bad_lane = parse_module(
            r#"
fn @bad(%v: v2f64) -> f64 {
  entry:
    %x = vextract %v, 2
    ret %x
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&bad_lane).unwrap_err().code(),
            "E_VERIFY_TYPE"
        );
    }

    #[test]
    fn dx_roundtrip_literals_fp_casts_extern_func_addr_discard_unreachable_and_dbg_var() {
        let src = r#"
data @floats align 8 = [ f32 1.5, f64 -2.25, u32 0xff, u8 0b1010_0101, u64 1_000_000 ]
extern fn @puts(ptr) -> i32

export fn @dx_all(%x: f32, %v: v4f32, %flag: bool, %s: ptr) -> f64 @loc("dx.lang":1:1) {
  dbg_var "x" = %x arg 1 @loc("dx.lang":1:12)
  dbg_var "wide" = %d @loc("dx.lang":4:5)

  entry:
    %h = iconst u64 0xDEAD_BEEF
    %b = iconst u8 0b1100_0011
    %t = iconst bool true
    %f = iconst bool false
    %np = iconst ptr null
    %n1 = fconst f64 nan
    %n2 = fconst f64 NaN
    %n3 = fconst f64 -nan
    %inf1 = fconst f64 -inf
    %d = fpext f64 %x @loc("dx.lang":4:5)
    %back = fptrunc f32 %d
    %vd = fpext v4f64 %v
    %vb = fptrunc v4f32 %vd
    %ep = func_addr @puts
    _ = call @puts(%s)
    %c1 = iconst u64 10
    %c2 = iconst u64 20
    _, %ovf = uadd_overflow %c1, %c2
    br_if %flag, ok(%d), dead() @loc("dx.lang":10:5)

  ok(%out: f64):
    ret %out @loc("dx.lang":12:5)

  dead:
    unreachable @loc("dx.lang":14:5)
}
"#;
        let m1 = parse_module(src).expect("should parse all DX syntax features");
        verify_module(&m1).expect("should verify all DX features");
        assert_eq!(m1.functions[0].debug_vars.len(), 2);
        assert_eq!(
            m1.functions[0].term_loc(BlockId(1)),
            Some(&SourceLoc::new("dx.lang", 12, 5))
        );
        let printed = format_module(&m1);
        assert!(printed.contains("dbg_var \"x\" = %x arg 1"), "{printed}");
        assert!(printed.contains("fpext f64 %x"), "{printed}");
        assert!(printed.contains("fptrunc f32 %d"), "{printed}");
        assert!(printed.contains("func_addr @puts"), "{printed}");
        assert!(
            printed.contains("unreachable @loc(\"dx.lang\":14:5)"),
            "{printed}"
        );
        let m2 = parse_module(&printed).expect("re-parse failed");
        verify_module(&m2).expect("re-verify failed");
        assert_eq!(m1.data, m2.data);
        assert_eq!(m1.functions[0].blocks, m2.functions[0].blocks);
        assert_eq!(m1.functions[0].debug_vars, m2.functions[0].debug_vars);
        assert_eq!(format_module(&m2), printed);
    }

    #[test]
    fn dx_parser_suggestions_spans_multi_error_verifier_and_cross_module_link() {
        // 1. Parser "did you mean" fix_hint on misspelled opcode
        let pe = parse_module("fn @f(%x: i64) -> i64 {\n entry:\n %y = addd %x, %x\n ret %y\n}\n")
            .unwrap_err();
        assert!(
            pe.fix_hint.as_deref().unwrap_or("").contains("add"),
            "expected suggestion for `addd`, got: {pe:?}"
        );

        // 2. Multi-error verify_module_all + exact spans + user %name in errors
        let src = r#"
fn @multi_bad(%a: i64, %b: i32, %c: bool) -> i64 {
  entry:
    %sum = add %a, %b
    br_if %c, left(), right()
  left:
    %secret = iconst i64 7
    br exit()
  right:
    br exit()
  exit:
    ret %secret
}
"#;
        let (m, spans) = parse_module_with_spans(src).expect("syntax is valid");
        let errs = verify_module_all(&m).expect_err("should report multiple errors");
        assert!(errs.len() >= 2, "expected >= 2 errors, got {errs:?}");
        // First error is type mismatch on line 4 (`%sum = add %a, %b`)
        let loc0 = errs[0].site.and_then(|s| s.resolve_in(&spans)).unwrap();
        assert_eq!(loc0.line, 4, "expected error 0 on line 4, got {loc0:?}");
        // Second error is UseNotDominated mentioning user name `%secret` on line 12!
        let dom_err = errs
            .iter()
            .find(|e| matches!(e.error, VerifyError::UseNotDominated { .. }))
            .expect("expected UseNotDominated error");
        assert!(
            dom_err.error.to_string().contains("%secret"),
            "expected user name %secret in error: {}",
            dom_err.error
        );
        let dom_loc = dom_err.site.and_then(|s| s.resolve_in(&spans)).unwrap();
        assert_eq!(
            dom_loc.line, 12,
            "expected dominance error on line 12, got {dom_loc:?}"
        );

        // 3. Unterminated block caught by verifier (E_VERIFY_UNTERMINATED)
        let mut mb = ModuleBuilder::new();
        let (_, fb) = mb.begin_function("forgot_term", Type::Void);
        let _entry = fb.create_block(&mut mb, "entry");
        let bad_unterm = mb.finish();
        let err = verify_module(&bad_unterm).expect_err("unterminated block must fail");
        assert_eq!(err.code(), "E_VERIFY_UNTERMINATED");

        // 4. Cross-module link mismatch detection (E_VERIFY_LINK)
        let mod_a = parse_module(
            "export fn @compute(%x: i64) -> i64 {\n entry:\n ret %x\n}\nexport data tls mut @g align 8 = zero 8\n",
        )
        .unwrap();
        let mod_b = parse_module(
            "extern fn @compute(i32) -> i64\nextern data mut @g = \"g\"\nfn @main() -> i32 {\n entry:\n %z = iconst i32 0\n _ = call @compute(%z)\n ret %z\n}\n",
        )
        .unwrap();
        let link_errs = verify_modules_link(&[("a.brir", &mod_a), ("b.brir", &mod_b)]).unwrap_err();
        assert_eq!(
            link_errs.len(),
            2,
            "expected fn mismatch + TLS mismatch, got {link_errs:?}"
        );
        assert!(link_errs.iter().all(|e| e.code() == "E_VERIFY_LINK"));
    }

    #[test]
    fn dx_ir_builder_cursor_and_interning() {
        let mut mb = ModuleBuilder::new();
        let s1 = mb.intern_cstr("str", "hello");
        let s2 = mb.intern_cstr("str", "hello");
        let s3 = mb.intern_cstr("str", "world");
        assert_eq!(s1, s2, "identical interned strings should deduplicate");
        assert_ne!(s1, s3);

        let puts = mb.declare_extern("puts", vec![Type::Ptr], Type::I32);
        {
            let mut b = mb.begin_ir_builder("demo", Type::F64);
            let x = b.add_param("x", Type::F32);
            let entry = b.create_and_switch("entry");
            b.set_loc(SourceLoc::new("demo.src", 10, 1));
            b.seal_block(entry).unwrap();
            let v_acc = b.declare_named_var("acc", Type::F64);
            let wide = b.fpext(Type::F64, x);
            b.name_value(wide, "wide");
            b.def_var(v_acc, wide).unwrap();
            let msg = b.data_addr(s1);
            let _fp = b.func_addr(puts);
            let _ = b.call(puts, vec![msg]);
            assert!(!b.is_terminated());
            let res = b.use_var(v_acc).unwrap();
            b.set_loc(SourceLoc::new("demo.src", 15, 5));
            b.ret(res);
            assert!(b.is_terminated());
            b.seal_all_blocks().unwrap();
        }
        assert!(mb.find_func("demo").is_some());
        assert!(mb.find_extern("puts").is_some());
        let m = mb.finish();
        verify_module(&m).expect("IrBuilder module must verify cleanly");
        assert_eq!(
            m.functions[0].term_loc(BlockId(0)),
            Some(&SourceLoc::new("demo.src", 15, 5))
        );
    }

    #[test]
    fn phase1_range_checks_f32_rounding_trap_locs_and_narrow_bitops() {
        // 1. Out-of-range narrow iconst and switch cases must be rejected.
        let bad_iconst = r#"
fn @f() -> i8 {
  entry:
    %x = iconst i8 200
    ret %x
}
"#;
        let m_bad = parse_module(bad_iconst).unwrap();
        assert!(
            verify_module(&m_bad).is_err(),
            "iconst i8 200 must fail verify"
        );

        let bad_switch = r#"
fn @f(%x: u8) -> i32 {
  entry:
    switch %x, default d(), [300 => d()]
  d:
    %z = iconst i32 0
    ret %z
}
"#;
        let m_bad_sw = parse_module(bad_switch).unwrap();
        assert!(
            verify_module(&m_bad_sw).is_err(),
            "switch u8 case 300 must fail verify"
        );

        // 2. f32 literal avoids f64 double-rounding (7038531e-32 rounds differently via f64 vs direct f32).
        let f32_lit = "16777217.0";
        let exact_f32: f32 = f32_lit.parse().unwrap();
        let src_f32 =
            format!("fn @f() -> f32 {{\n  entry:\n    %x = fconst f32 {f32_lit}\n    ret %x\n}}\n");
        let m_f32 = parse_module(&src_f32).unwrap();
        verify_module(&m_f32).unwrap();
        if let Inst::FConst { bits, .. } = m_f32.functions[0].blocks[0].insts[0] {
            assert_eq!(bits, exact_f32.to_bits() as u64);
        } else {
            panic!("expected FConst");
        }

        // 3. Trap/TrapIf loc round-trip equality via builder & parser.
        let mut mb = ModuleBuilder::new();
        let (_, fb) = mb.begin_function("trapper", Type::Void);
        let bb = fb.create_block(&mut mb, "entry");
        let cond = fb.iconst(&mut mb, bb, Type::Bool, 0);
        fb.trap_if(
            &mut mb,
            bb,
            cond,
            "nope",
            Some(SourceLoc::new("t.src", 4, 2)),
        );
        fb.trap(&mut mb, bb, "boom", Some(SourceLoc::new("t.src", 5, 2)));
        let m_trap = mb.finish();
        verify_module(&m_trap).unwrap();
        let rt_trap = parse_module(&format_module(&m_trap)).unwrap();
        assert_eq!(
            m_trap.functions[0].blocks[0], rt_trap.functions[0].blocks[0],
            "Trap/TrapIf locs must round-trip losslessly"
        );
        assert_eq!(rt_trap, parse_module(&format_module(&rt_trap)).unwrap());

        // 4. Reject Type::Soa in extern fn and [readonly, volatile] on load.
        let bad_ext = "soa @S { x: i32 }\nextern fn @bad(soa<@S>) -> void\n";
        assert!(verify_module(&parse_module(bad_ext).unwrap()).is_err());

        let bad_load = r#"
fn @f(%p: ptr) -> u64 {
  entry:
    %v = load u64 %p [readonly, volatile]
    ret %v
}
"#;
        assert!(verify_module(&parse_module(bad_load).unwrap()).is_err());

        // 5. 8/16-bit popcnt/ctz/clz & unreachable-to-unreachable dominance accepted.
        let ok_src = r#"
fn @bits(%a: u8, %b: i16) -> (u8, i16) {
  entry:
    %p8 = popcnt %a
    %z8 = ctz %p8
    %l16 = clz %b
    ret %z8, %l16
  dead1:
    %d = iconst u8 1
    br dead2()
  dead2:
    %d2 = add %d, %d
    ret %d2, %l16
}
"#;
        let m_ok = parse_module(ok_src).unwrap();
        verify_module(&m_ok).expect("8/16-bit bitops and dead1->dead2 dominance must verify");
    }

    #[test]
    fn phase5_region_soundness_all_four_exploits_blocked_and_simd_complete() {
        // Exploit 1: Type-punned `load u64` of stored region pointer escaping via store/ret.
        let exp1 = parse_module(
            r#"
fn @uaf(%slot: ptr) -> u64 {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p1 = region_alloc %r, %sz, align 8
    %p2 = region_alloc %r, %sz, align 8
    store ptr %p2, %p1
    %bits = load u64 %p2
    store u64 %slot, %bits
    region_exit %r
    ret %sz
}
"#,
        )
        .unwrap();
        let e1 = verify_module(&exp1).unwrap_err();
        assert_eq!(
            e1.code(),
            "E_VERIFY_REGION",
            "exploit 1 must be blocked: {e1}"
        );

        // Exploit 2: `atomic_load` / `atomic_rmw` dropping region provenance.
        let exp2 = parse_module(
            r#"
fn @atomic_escape() -> ptr {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p1 = region_alloc %r, %sz, align 8
    %p2 = region_alloc %r, %sz, align 8
    store ptr %p2, %p1
    %escaped = atomic_load ptr %p2, relaxed
    region_exit %r
    ret %escaped
}
"#,
        )
        .unwrap();
        let e2 = verify_module(&exp2).unwrap_err();
        assert_eq!(
            e2.code(),
            "E_VERIFY_REGION",
            "exploit 2 must be blocked: {e2}"
        );

        // Exploit 3: Type-punned `stream_slice u64` over region alloc holding stored pointers.
        let exp3 = parse_module(
            r#"
fn @id_step(%acc: u64, %x: u64) -> u64 {
  entry:
    ret %x
}
fn @stream_escape() -> u64 {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p1 = region_alloc %r, %sz, align 8
    %p2 = region_alloc %r, %sz, align 8
    store ptr %p2, %p1
    %one = iconst u64 1
    %z = iconst u64 0
    %s = stream_slice u64 %p2, %one
    %leaked = stream_reduce %s, %z, @id_step
    region_exit %r
    ret %leaked
}
"#,
        )
        .unwrap();
        let e3 = verify_module(&exp3).unwrap_err();
        assert_eq!(
            e3.code(),
            "E_VERIFY_REGION",
            "exploit 3 must be blocked: {e3}"
        );

        // Exploit 4: Non-LIFO overlapping regions (`enter r1; enter r2; exit r1; exit r2`).
        let exp4 = parse_module(
            r#"
fn @non_lifo() -> void {
  entry:
    %r1 = region_enter
    %r2 = region_enter
    region_exit %r1
    region_exit %r2
    ret
}
"#,
        )
        .unwrap();
        let e4 = verify_module(&exp4).unwrap_err();
        assert_eq!(
            e4.code(),
            "E_VERIFY_REGION",
            "exploit 4 must be blocked: {e4}"
        );

        // Musttail stack_alloc smuggling through store/load must also be rejected.
        let exp_tail = parse_module(
            r#"
tail fn @sink(%p: ptr) -> i64 {
  entry:
    %v = load i64 %p
    ret %v
}
tail fn @smuggle(%slot: ptr) -> i64 {
  entry:
    %local = stack_alloc 8, align 8
    store ptr %slot, %local
    %reloaded = load ptr %slot
    tail_call @sink(%reloaded)
}
"#,
        )
        .unwrap();
        assert!(
            verify_module(&exp_tail).is_err(),
            "musttail stack smuggling must be rejected"
        );

        // Complete portable SIMD: `v4i64`, vector `fcmp` -> `vselect`, integer `vreduce_add`.
        let simd_src = r#"
export fn @simd_complete(%a: v4f64, %b: v4f64, %iv: v4i64) -> (f64, i64) {
  entry:
    %mask = fcmp gt %a, %b
    %sel = vselect %mask, %a, %b
    %fsum = vreduce_add %sel
    %isum = vreduce_add %iv
    %msum = vreduce_add %mask
    %itot = add %isum, %msum
    ret %fsum, %itot
}
"#;
        let m_simd = parse_module(simd_src).unwrap();
        verify_module(&m_simd).expect("v4i64 + SIMD fcmp + int vreduce_add must verify");
        let rt = parse_module(&format_module(&m_simd)).unwrap();
        assert_eq!(m_simd, rt);
    }

    #[test]
    fn ir_builder_dx_shorthands_declare_func_switch_display_and_auto_seal() {
        let mut mb = ModuleBuilder::new();
        let helper_id = mb.declare_func("helper", Type::I64);
        let main_id = mb.declare_func("entry_fn", Type::I64);

        {
            let mut b = mb.ir_builder(helper_id);
            b.set_exported();
            let x = b.add_param("x", Type::I64);
            let y = b.add_param("y", Type::I64);
            let _msg = b.intern_cstr("tag", "ok");
            let entry = b.create_and_switch("entry");
            b.seal_block(entry).unwrap();

            let q = b.sdiv(x, y);
            let r = b.srem(x, y);
            let xr = b.xor(q, r);
            let fx = b.sitofp(Type::F64, xr);
            let fy = b.fconst(Type::F64, 2.5);
            let fp = b.fadd(fx, fy);
            let fm = b.fmul(fp, fy);
            let fn_neg = b.fneg(fm);
            let fa = b.fabs(fn_neg);
            let out = b.fptosi(Type::I64, fa);
            b.ret(out);
        }

        // Exercise `switch` with bare `BlockId`s and auto-seal on drop (no manual seal_block calls).
        {
            let mut b = mb.ir_builder(main_id);
            let n = b.add_param("n", Type::I64);
            let v_acc = b.declare_named_var("acc", Type::I64);
            let _entry = b.create_and_switch("entry");
            let b0 = b.create_block("case0");
            let bdef = b.create_block("default");
            let done = b.create_block("done");

            let zero = b.iconst(Type::I64, 0);
            b.def_var(v_acc, zero).unwrap();
            b.switch(n, bdef, [(0, b0)]);

            b.switch_to_block(b0);
            let one = b.iconst(Type::I64, 1);
            let h = b.call(helper_id, vec![one, one]).unwrap();
            b.def_var(v_acc, h).unwrap();
            b.br(done, vec![]);

            b.switch_to_block(bdef);
            b.def_var(v_acc, n).unwrap();
            b.br(done, vec![]);

            b.switch_to_block(done);
            let final_v = b.use_var(v_acc).unwrap();
            b.ret(final_v);
            // Drop auto-seals all remaining blocks.
        }

        let module = mb.finish();
        module.verify().expect("DX builder module must verify");
        let text = module.to_string();
        assert_eq!(text, format_module(&module));
        assert!(text.contains("export fn @helper"));
        assert!(text.contains("sdiv"));
        assert!(text.contains("fadd"));
        assert!(text.contains("sitofp"));
        assert!(text.contains("fptosi"));
    }

    #[test]
    fn roundtrip_align_inbounds_nsw_nuw_and_noalias_param_attrs() {
        let src = r#"
export fn @fast_copy(%dst: ptr noalias(nonnull, deref=16), %src: ptr noalias(readonly, nonnull), %idx: i64) -> i64 {
  entry:
    %c1 = iconst i64 1
    %c8 = iconst u64 8
    %next = add nsw %idx, %c1
    %u = bitcast u64 %next
    %off = mul nuw %u, %c8
    %sp = ptr_add inbounds %src, %off
    %dp = ptr_add inbounds %dst, %off
    %v = load i64 %sp [readonly, align=8]
    store i64 %dp, %v [align=8]
    ret %v
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).expect("new optimization attrs must verify");
        let printed = format_module(&m);
        assert!(printed.contains("noalias(nonnull, deref=16)"), "{printed}");
        assert!(printed.contains("noalias(readonly, nonnull)"), "{printed}");
        assert!(printed.contains("add nsw "), "{printed}");
        assert!(printed.contains("mul nuw "), "{printed}");
        assert!(printed.contains("ptr_add inbounds "), "{printed}");
        assert!(printed.contains("[readonly, align=8]"), "{printed}");
        let rt = parse_module(&printed).unwrap();
        assert_eq!(m, rt);

        // Reject invalid nsw on bitwise op and non-power-of-two align.
        let bad_flag = "fn @b(%x: i64) -> i64 { entry: %y = and nsw %x, %x\n ret %y }\n";
        assert!(verify_module(&parse_module(bad_flag).unwrap()).is_err());
        let bad_align = "fn @b(%p: ptr) -> i64 { entry: %v = load i64 %p [align=3]\n ret %v }\n";
        assert!(parse_module(bad_align).is_err());
    }

    #[test]
    fn parser_recovery_collects_multiple_errors_with_token_spans_and_suppresses_cascades() {
        let src = "\
fn @f(%x: i32) -> i64 {
  entry:
    %a = iconst u64 1
    %b = add %x, %a
    %c = add %undef, %a
    %cascade = add %c, %a
    %d = addd %x, %x
    ret %b
}
fn @g(%y: i64) -> i64 {
  entry:
    %z = subb %y, %y
    ret %y
}
";
        let (module, spans, parse_errs) = parse_module_recovering(src);
        // Should collect `addd`, `subb`, and `%undef`, without cascading `%c` undefined noise.
        assert_eq!(parse_errs.len(), 3, "parse_errs={parse_errs:#?}");
        let addd_err = parse_errs
            .iter()
            .find(|e| e.message.contains("unknown opcode `addd`"))
            .expect("expected addd error");
        assert_eq!(addd_err.line, 7);
        assert_eq!(addd_err.col, 10);
        assert_eq!(addd_err.len, 4);

        let undef_err = parse_errs
            .iter()
            .find(|e| e.message.contains("undefined SSA value `%undef`"))
            .expect("expected %undef error");
        assert_eq!(undef_err.line, 5);
        assert_eq!(undef_err.col, 14);
        assert_eq!(undef_err.len, 6);

        assert!(
            !parse_errs.iter().any(|e| e.message.contains("`%c`")),
            "poisoned dst `%c` must not cascade: {parse_errs:#?}"
        );
        assert!(
            parse_errs
                .iter()
                .any(|e| e.message.contains("unknown opcode `subb`")),
            "should recover into second function @g: {parse_errs:#?}"
        );

        // Valid instructions in the recovered module are still verifiable in the same pass!
        let verify_errs = verify_module_all(&module).unwrap_err();
        assert!(
            verify_errs.len() >= 2,
            "expected add + ret type mismatches in recovered module: {verify_errs:#?}"
        );
        // Ensure spans remain aligned with retained instructions.
        let add_loc = verify_errs[0]
            .site
            .and_then(|s| s.resolve_in(&spans))
            .unwrap();
        assert_eq!(add_loc.line, 4);
        assert_eq!(add_loc.col, 5);
        assert!(add_loc.len > 0);
    }

    #[test]
    fn ir_builder_drop_records_deferred_ssa_errors_and_finish_surfaces_eagerly() {
        // 1. Relying on Drop (without calling finish/seal_all_blocks) must NOT swallow SsaError.
        let mut mb = ModuleBuilder::new();
        {
            let mut b = mb.begin_ir_builder("broken_ssa", Type::I64);
            let v = b.declare_named_var("x", Type::I64);
            let entry = b.create_and_switch("entry");
            let loop_bb = b.create_block("loop");
            b.seal_block(entry).unwrap();
            // Intentionally forget to define `v` before branching to unsealed `loop_bb`.
            b.br(loop_bb, vec![]);
            b.switch_to_block(loop_bb);
            let val = b.use_var(v).unwrap();
            b.ret(val);
            // Drop without sealing `loop_bb` -> Drop seals and records deferred SSA error.
        }
        let m = mb.finish();
        let err = m
            .verify()
            .expect_err("deferred SSA error must fail verify()");
        assert_eq!(err.code(), "E_VERIFY_SSA");
        assert!(err.fix_hint().is_some());

        // 2. Calling `b.finish()` eagerly returns `Err(SsaError)`.
        let mut mb2 = ModuleBuilder::new();
        let res = {
            let mut b = mb2.begin_ir_builder("eager_ssa", Type::I64);
            let v = b.declare_named_var("y", Type::I64);
            let entry = b.create_and_switch("entry");
            let next = b.create_block("next");
            b.seal_block(entry).unwrap();
            b.br(next, vec![]);
            b.switch_to_block(next);
            let val = b.use_var(v).unwrap();
            b.ret(val);
            b.finish()
        };
        assert!(res.is_err(), "finish() must surface SsaError eagerly");
    }

    #[test]
    fn roundtrip_purity_tbaa_loop_hints_fmf_scalable_vectors_and_inline_asm() {
        let src = r#"
tbaa @root
tbaa @int : @root
tbaa @float : @root

extern fn @ext_pure(i64 noundef) -> i64 [pure, willreturn, speculatable, noundef]
extern fn @ext_argmem(ptr noalias(readonly, nonnull)) -> u32 [argmem_read, willreturn]

export fn @opt_attrs(%p: ptr noalias(nonnull), %q: ptr noalias(nonnull), %n: u64 noundef, %a: f64 noundef, %b: f64 noundef) -> f64 [argmem_readwrite, willreturn, noundef] {
  entry:
    %zero = iconst u64 0
    %pos = icmp ugt %n, %zero
    assume %pos
    %p_loaded = load ptr %p [align=8, nonnull, tbaa=@root]
    %tag = load u8 %p_loaded [align=1, range=0..4, tbaa=@int]
    %fa = load f64 %q [align=8, tbaa=@float]
    %neg = fneg nnan nsz %fa
    %ab = fabs nnan %neg
    %sq = fsqrt nnan ninf afn %ab
    %sum = fadd reassoc contract %sq, %a
    %prod = fma fast %sum, %b, %a
    %cmp = fcmp nnan ninf lt %prod, %b
    assume %cmp
    asm sideeffect alignstack "", "~{memory}" ()
    %out = asm "nop", "=r,r" (%n) -> u64
    %out_a, %out_b = asm sideeffect inteldialect "nop", "=r,=r,r" (%out) -> (u64, u64)
    %one = iconst u64 1
    br loop(%zero, %prod)

  loop(%i: u64, %acc: f64):
    %cond = icmp ult %i, %n
    br_if %cond, body(), done(%acc) [loop(vectorize, vectorize_width=4, interleave=2, unroll=4, parallel)]

  body:
    %c8 = iconst u64 8
    %off = mul nuw %i, %c8
    %ep = ptr_add inbounds %q, %off
    %v = load f64 %ep [align=8, tbaa=@float]
    %acc2 = fadd reassoc contract %acc, %v
    store f64 %ep, %acc2 [align=8, tbaa=@float]
    %i2 = add nuw %i, %one
    br loop(%i2, %acc2) [loop(unroll=disable)]

  done(%res: f64):
    ret %res
}

export fn @scalable_demo(%x: f32, %y: f32, %k: i32) -> (f32, u64) [pure, willreturn] {
  entry:
    %vs = vscale u64
    %va = vsplat nxv4f32 %x
    %vb = vsplat nxv4f32 %y
    %vc = fma reassoc contract %va, %vb, %va
    %lane0 = vextract %vc, 0
    %vc2 = vinsert %vc, %lane0, 3
    %mask = fcmp nnan gt %vc2, %vb
    %sel = vselect %mask, %vc2, %vb
    %red = vreduce_add reassoc %sel
    %vi = vsplat nxv4i32 %k
    %bits = bitcast nxv4f32 %vi
    %sum_f = fadd fast %red, %lane0
    ret %sum_f, %vs
}
"#;
        let m1 = parse_module(src).expect("should parse all 5 new opt features");
        verify_module(&m1).expect("should verify all 5 new opt features");
        let printed = format_module(&m1);
        assert!(printed.contains("tbaa @root"), "{printed}");
        assert!(printed.contains("tbaa @int : @root"), "{printed}");
        assert!(
            printed.contains("[pure, willreturn, speculatable, noundef]"),
            "{printed}"
        );
        assert!(printed.contains("[argmem_read, willreturn]"), "{printed}");
        assert!(
            printed.contains("[argmem_readwrite, willreturn, noundef]"),
            "{printed}"
        );
        assert!(printed.contains("noundef"), "{printed}");
        assert!(printed.contains("assume %"), "{printed}");
        assert!(printed.contains("nonnull, tbaa=@root"), "{printed}");
        assert!(printed.contains("range=0..4, tbaa=@int"), "{printed}");
        assert!(printed.contains("fadd contract reassoc"), "{printed}");
        assert!(printed.contains("fcmp nnan ninf lt"), "{printed}");
        assert!(printed.contains("asm sideeffect alignstack"), "{printed}");
        assert!(printed.contains("asm sideeffect inteldialect"), "{printed}");
        assert!(
            printed
                .contains("[loop(vectorize, vectorize_width=4, interleave=2, unroll=4, parallel)]"),
            "{printed}"
        );
        assert!(printed.contains("[loop(unroll=disable)]"), "{printed}");
        assert!(printed.contains("vscale u64"), "{printed}");
        assert!(printed.contains("vsplat nxv4f32"), "{printed}");
        assert!(printed.contains("vreduce_add reassoc"), "{printed}");

        let m2 = parse_module(&printed).expect("roundtrip re-parse must succeed");
        verify_module(&m2).expect("roundtrip re-verify must succeed");
        assert_eq!(m1, m2);
    }

    #[test]
    fn verifier_rejects_invalid_tbaa_range_nonnull_loop_hint_fmf_scalable_and_asm() {
        // 1. Forward-referenced parent rejected by parser; cyclic TBAA parent rejected by verifier
        assert!(parse_module("tbaa @a : @b\ntbaa @b : @a\n").is_err());
        let mut cyc = Module::new();
        cyc.tbaa_types.push(TbaaTypeDecl {
            name: "a".into(),
            parent: Some(TbaaTypeId(1)),
        });
        cyc.tbaa_types.push(TbaaTypeDecl {
            name: "b".into(),
            parent: Some(TbaaTypeId(0)),
        });
        assert!(
            verify_module(&cyc).is_err(),
            "cyclic TBAA must be rejected by verifier"
        );

        // 2. `noundef` return on void function
        let bad_noundef_void = "fn @f() -> void [noundef] {\n entry:\n ret\n}\n";
        assert!(verify_module(&parse_module(bad_noundef_void).unwrap()).is_err());

        // 3. `nonnull` on non-pointer load or on store
        let bad_nonnull_ty =
            "fn @f(%p: ptr) -> u64 {\n entry:\n %v = load u64 %p [nonnull]\n ret %v\n}\n";
        assert!(verify_module(&parse_module(bad_nonnull_ty).unwrap()).is_err());
        let bad_nonnull_store =
            "fn @f(%p: ptr, %q: ptr) -> void {\n entry:\n store ptr %p, %q [nonnull]\n ret\n}\n";
        assert!(verify_module(&parse_module(bad_nonnull_store).unwrap()).is_err());

        // 4. `range` on float, equal bounds, or out-of-range for u8
        let bad_range_fp =
            "fn @f(%p: ptr) -> f64 {\n entry:\n %v = load f64 %p [range=0..10]\n ret %v\n}\n";
        assert!(verify_module(&parse_module(bad_range_fp).unwrap()).is_err());
        let bad_range_eq =
            "fn @f(%p: ptr) -> u8 {\n entry:\n %v = load u8 %p [range=5..5]\n ret %v\n}\n";
        assert!(verify_module(&parse_module(bad_range_eq).unwrap()).is_err());
        let bad_range_oob =
            "fn @f(%p: ptr) -> u8 {\n entry:\n %v = load u8 %p [range=0..300]\n ret %v\n}\n";
        assert!(verify_module(&parse_module(bad_range_oob).unwrap()).is_err());

        // 5. Loop hint on `ret` or non-power-of-two vectorize_width
        let bad_loop_ret = "fn @f() -> void {\n entry:\n ret [loop(vectorize)]\n}\n";
        assert!(parse_module(bad_loop_ret).is_err());
        let bad_loop_vw = "fn @f() -> void {\n entry:\n br entry() [loop(vectorize_width=3)]\n}\n";
        assert!(verify_module(&parse_module(bad_loop_vw).unwrap()).is_err());

        // 6. Scalable vector disallowed in `soa`, `vbitmask`, `vshuffle`, and fixed/scalable `bitcast`
        let bad_soa_sv = "soa @S { x: nxv4f32 }\n";
        assert!(verify_module(&parse_module(bad_soa_sv).unwrap()).is_err());
        let bad_vbm = "fn @f(%v: nxv4i32) -> u64 {\n entry:\n %m = vbitmask %v\n ret %m\n}\n";
        assert!(verify_module(&parse_module(bad_vbm).unwrap()).is_err());
        let bad_shuf = "fn @f(%v: nxv4f32) -> nxv4f32 {\n entry:\n %s = vshuffle %v, %v, [0, 1, 2, 3]\n ret %s\n}\n";
        assert!(verify_module(&parse_module(bad_shuf).unwrap()).is_err());
        let bad_bc = "fn @f(%v: nxv4f32) -> v4f32 {\n entry:\n %c = bitcast v4f32 %v\n ret %c\n}\n";
        assert!(verify_module(&parse_module(bad_bc).unwrap()).is_err());

        // 7. Fast-math flags on integer `vreduce_add` rejected
        let bad_fmf_int =
            "fn @f(%v: v4i32) -> i32 {\n entry:\n %s = vreduce_add reassoc %v\n ret %s\n}\n";
        assert!(verify_module(&parse_module(bad_fmf_int).unwrap()).is_err());

        // 8. `assume` requires `bool`
        let bad_assume = "fn @f(%x: i64) -> void {\n entry:\n assume %x\n ret\n}\n";
        assert!(verify_module(&parse_module(bad_assume).unwrap()).is_err());

        // 9. `vscale` requires i32/u32/i64/u64
        let bad_vscale = "fn @f() -> f64 {\n entry:\n %v = vscale f64\n ret %v\n}\n";
        assert!(verify_module(&parse_module(bad_vscale).unwrap()).is_err());

        // 10. `asm` with NUL byte rejected by verifier
        let mut mb = ModuleBuilder::new();
        {
            let mut b = mb.begin_ir_builder("bad_asm", Type::Void);
            let entry = b.create_and_switch("entry");
            b.seal_block(entry).unwrap();
            b.inline_asm("nop\0bad", "", vec![], vec![], true, false, false);
            b.ret_void();
        }
        assert!(verify_module(&mb.finish()).is_err());

        // 11. `tail fn` allows `noalias`/`noundef` param attrs, while still rejecting `byval`/`sret`
        let ok_tail = "tail fn @tf(%p: ptr noalias(readonly, nonnull), %x: u64 noundef) -> u64 [argmem_read, willreturn, noundef] {\n entry:\n ret %x\n}\n";
        verify_module(&parse_module(ok_tail).unwrap())
            .expect("tail fn should accept noalias/noundef param attrs");
        let bad_tail_byval = "tail fn @tf(%p: ptr byval(16, 8)) -> void {\n entry:\n ret\n}\n";
        assert!(verify_module(&parse_module(bad_tail_byval).unwrap()).is_err());
    }

    #[test]
    fn ir_builder_new_opt_apis_build_verified_module() {
        let mut mb = ModuleBuilder::new();
        let t_root = mb.declare_tbaa_type("root", None);
        let t_f64 = mb.declare_tbaa_type("f64", Some(t_root));
        assert_eq!(mb.find_tbaa_type("f64"), Some(t_f64));

        let ext = mb.declare_extern("c_pure", vec![Type::I64], Type::I64);
        mb.set_extern_attrs(
            ext,
            FnAttrs::new()
                .with_memory(MemoryEffect::None)
                .with_willreturn()
                .with_ret_noundef(),
        );

        {
            let mut b = mb.begin_ir_builder("builder_opts", Type::F64);
            b.set_exported();
            b.set_fn_attrs(
                FnAttrs::new()
                    .with_memory(MemoryEffect::ArgMemReadWrite)
                    .with_willreturn()
                    .with_ret_noundef(),
            );
            let p = b.add_param_with_attr(
                "p",
                Type::Ptr,
                Some(ParamAttr::NoAlias {
                    readonly: false,
                    writeonly: false,
                    nocapture: true,
                    nonnull: true,
                    dereferenceable: 8,
                }),
            );
            let n = b.add_param_with_attr("n", Type::I64, Some(ParamAttr::NoUndef));

            let entry = b.create_and_switch("entry");
            b.seal_block(entry).unwrap();
            let zero = b.iconst(Type::I64, 0);
            let ok = b.icmp(IcmpOp::Sgt, n, zero);
            b.assume(ok);
            let _ = b.call(ext, vec![n]);
            let _vs = b.vscale(Type::U64);
            b.inline_asm("", "~{memory}", vec![], vec![], true, false, false);

            let attrs = MemAttrs::new()
                .with_natural_align(Type::F64)
                .with_tbaa(t_f64);
            let x = b.load_with_attrs(Type::F64, p, attrs);
            let y = b.load_aligned(Type::F64, p, 8);
            let sum = b.float_bin_fmf(
                FloatBinOp::Fadd,
                x,
                y,
                FastMathFlags {
                    reassoc: true,
                    contract: true,
                    ..FastMathFlags::NONE
                },
            );
            b.store_aligned(Type::F64, p, sum, 8);

            let exit = b.create_block("exit");
            b.set_loop_hint(LoopHint {
                vectorize: Some(true),
                vectorize_width: Some(4),
                interleave_count: Some(2),
                unroll: Some(UnrollHint::Count(4)),
                parallel: true,
            });
            b.br(exit, vec![]);
            b.switch_to_block(exit);
            b.seal_block(exit).unwrap();
            b.ret(sum);
            b.finish().unwrap();
        }

        let m = mb.finish();
        m.verify().expect("IrBuilder new opt APIs must verify");
        let printed = format_module(&m);
        let rt = parse_module(&printed).unwrap();
        rt.verify().expect("re-parsed IrBuilder module must verify");
        assert_eq!(format_module(&rt), printed);
        assert_eq!(m.tbaa_types, rt.tbaa_types);
        assert_eq!(m.externs, rt.externs);
        assert_eq!(m.functions[0].attrs, rt.functions[0].attrs);
        assert_eq!(m.functions[0].blocks, rt.functions[0].blocks);
    }

    #[test]
    fn fn_inline_cold_trap_handler_and_custom_region_roundtrip_and_verify() {
        let src = r#"
extern fn @ext_panic(ptr, u64, ptr, u64, u32, u32) -> void [noinline, cold]
extern fn @custom_alloc(u64, u64) -> ptr
extern fn @custom_free(ptr) -> void

trap_handler @ext_panic

fn @slow_path(%x: i64) -> i64 [noinline, cold] {
  entry:
    ret %x
}

fn @hot_helper(%x: i64) -> i64 [pure, willreturn, alwaysinline] {
  entry:
    %one = iconst i64 1
    %r = add %x, %one
    ret %r
}

export fn @work(%x: i64) -> i64 {
  entry:
    %afn = func_addr @custom_alloc
    %ffn = func_addr @custom_free
    %r = region_enter(%afn, %ffn)
    %r2 = region_enter
    %sum, %ovf = sadd_overflow %x, %x
    trap_if %ovf, "overflow" @loc("test.lang":12:4)
    %sz = iconst u64 32
    %p = region_alloc %r, %sz, align 8
    store i64 %p, %sum [align=8]
    %v = load i64 %p [align=8]
    region_exit %r2
    region_exit %r
    %h = call @hot_helper(%v)
    %s = call @slow_path(%h)
    ret %s
}
"#;
        let m = parse_module(src).expect("should parse new attrs, trap_handler, and region hooks");
        verify_module(&m).expect("should verify");
        assert_eq!(m.externs[0].attrs.inline, InlineHint::NoInline);
        assert!(m.externs[0].attrs.cold);
        assert_eq!(m.functions[0].attrs.inline, InlineHint::NoInline);
        assert!(m.functions[0].attrs.cold);
        assert_eq!(m.functions[1].attrs.inline, InlineHint::AlwaysInline);
        assert!(!m.functions[1].attrs.cold);
        assert_eq!(m.trap_handler, Some(Callee::Extern(ExternId(0))));

        let printed = format_module(&m);
        assert!(printed.contains("[noinline, cold]"), "{printed}");
        assert!(
            printed.contains("[pure, willreturn, alwaysinline]"),
            "{printed}"
        );
        assert!(printed.contains("trap_handler @ext_panic"), "{printed}");
        assert!(printed.contains("region_enter(%afn, %ffn)"), "{printed}");
        let rt = parse_module(&printed).unwrap();
        verify_module(&rt).unwrap();
        assert_eq!(format_module(&rt), printed);

        // Builder API check for set_trap_handler, FnAttrs fluent helpers, and region_enter_with_allocator
        let mut mb = ModuleBuilder::new();
        let panic_fn = mb.declare_extern(
            "panic_hook",
            vec![
                Type::Ptr,
                Type::U64,
                Type::Ptr,
                Type::U64,
                Type::U32,
                Type::U32,
            ],
            Type::Void,
        );
        mb.set_extern_attrs(panic_fn, FnAttrs::new().with_noinline().with_cold());
        mb.set_trap_handler(panic_fn);
        assert_eq!(mb.trap_handler(), Some(Callee::Extern(panic_fn)));
        let alloc_ext = mb.declare_extern("my_alloc", vec![Type::U64, Type::U64], Type::Ptr);
        let free_ext = mb.declare_extern("my_free", vec![Type::Ptr], Type::Void);
        {
            let mut b = mb.begin_ir_builder("entry_fn", Type::I64);
            b.set_fn_attrs(FnAttrs::new().with_alwaysinline());
            let entry = b.create_and_switch("entry");
            b.seal_block(entry).unwrap();
            let a = b.func_addr(alloc_ext);
            let f = b.func_addr(free_ext);
            let r = b.region_enter_with_allocator(a, f);
            let sz = b.iconst(Type::U64, 16);
            let p = b.region_alloc(r, sz, 8);
            let c42 = b.iconst(Type::I64, 42);
            b.store_aligned(Type::I64, p, c42, 8);
            let out = b.load_aligned(Type::I64, p, 8);
            b.region_exit(r);
            b.ret(out);
            b.finish().unwrap();
        }
        let built = mb.finish();
        built.verify().unwrap();
        assert!(format_module(&built).contains("trap_handler @panic_hook"));
    }

    #[test]
    fn rejects_invalid_inline_attrs_trap_handler_and_region_hooks() {
        // Contradictory noinline + alwaysinline
        let err = parse_module("fn @f() -> void [noinline, alwaysinline] {\n entry:\n ret\n}\n")
            .unwrap_err();
        assert!(err.message.contains("contradictory"), "{err}");

        // alwaysinline on extern fn
        let m = parse_module("extern fn @e() -> void [alwaysinline]\n").unwrap();
        let verr = verify_module(&m).unwrap_err();
        assert!(verr.to_string().contains("alwaysinline"), "{verr}");

        // Duplicate trap_handler
        let dup = r#"
extern fn @p(ptr, u64, ptr, u64, u32, u32) -> void
trap_handler @p
trap_handler @p
"#;
        let derr = parse_module(dup).unwrap_err();
        assert!(derr.message.contains("duplicate `trap_handler`"), "{derr}");

        // Wrong trap_handler signature
        let bad_sig = r#"
fn @bad_panic(%msg: ptr, %len: u64) -> void {
  entry:
    ret
}
trap_handler @bad_panic
"#;
        let m_bad = parse_module(bad_sig).unwrap();
        let serr = verify_module(&m_bad).unwrap_err();
        assert!(
            serr.to_string()
                .contains("(ptr, u64, ptr, u64, u32, u32) -> void"),
            "{serr}"
        );

        // tail fn as trap_handler
        let bad_tail = r#"
tail fn @tail_panic(%m: ptr, %ml: u64, %f: ptr, %fl: u64, %l: u32, %c: u32) -> void {
  entry:
    ret
}
trap_handler @tail_panic
"#;
        let m_tail = parse_module(bad_tail).unwrap();
        let terr = verify_module(&m_tail).unwrap_err();
        assert!(terr.to_string().contains("tail fn"), "{terr}");

        // Non-ptr allocator on region_enter
        let bad_reg = r#"
fn @f(%n: u64) -> void {
  entry:
    %r = region_enter(%n, %n)
    region_exit %r
    ret
}
"#;
        let m_reg = parse_module(bad_reg).unwrap();
        let rerr = verify_module(&m_reg).unwrap_err();
        assert!(rerr.to_string().contains("must be `ptr`"), "{rerr}");
    }

    #[test]
    fn security_region_verifier_blocks_must_region_alloc_prov_asm_and_musttail_escapes() {
        // 1. select(cond, region_ptr, outer_ptr) must NOT satisfy same-region store destination check.
        let sel_escape = parse_module(
            r#"
fn @sel_escape(%outer: ptr, %cond: bool) -> void {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p = region_alloc %r, %sz, align 8
    %dst = select %cond, %p, %outer
    store ptr %dst, %p
    region_exit %r
    ret
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&sel_escape).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 2. Block parameter merging region_ptr and outer_ptr must NOT allow storing region_ptr.
        let phi_escape = parse_module(
            r#"
fn @phi_escape(%outer: ptr, %cond: bool) -> void {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p = region_alloc %r, %sz, align 8
    br_if %cond, merge(%p), merge(%outer)
  merge(%dst: ptr):
    store ptr %dst, %p
    region_exit %r
    ret
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&phi_escape).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 3. Tainted zero offset added to outer_ptr must NOT turn outer_ptr into a must-region target.
        let zero_off_escape = parse_module(
            r#"
fn @zero_off_escape(%outer: ptr) -> void {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p = region_alloc %r, %sz, align 8
    %pi = ptr_to_int u64 %p
    %z = xor %pi, %pi
    %dst = ptr_add %outer, %z
    store ptr %dst, %p
    region_exit %r
    ret
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&zero_off_escape).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 4. Merging Known({p1}) with Unknown alloc_prov on block param must stay Unknown (not drop taint).
        let alloc_prov_escape = parse_module(
            r#"
fn @alloc_prov_escape(%cond: bool) -> ptr {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p1 = region_alloc %r, %sz, align 8
    %p2 = region_alloc %r, %sz, align 8
    %p3 = region_alloc %r, %sz, align 8
    store ptr %p2, %p3
    %i2 = ptr_to_int u64 %p2
    %unk = int_to_ptr %i2
    br_if %cond, merge(%p1), merge(%unk)
  merge(%slot: ptr):
    %leaked = load ptr %slot
    region_exit %r
    ret %leaked
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&alloc_prov_escape).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 5. Inline asm must not receive region-derived pointers.
        let asm_escape = parse_module(
            r#"
fn @asm_escape(%outer: ptr) -> void {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %p = region_alloc %r, %sz, align 8
    asm sideeffect "", "r,r" (%p, %outer)
    region_exit %r
    ret
}
"#,
        )
        .unwrap();
        assert_eq!(
            verify_module(&asm_escape).unwrap_err().code(),
            "E_VERIFY_REGION"
        );

        // 6. musttail stack_alloc escape via helper call or soa_store/soa_load must be blocked.
        let tail_call_escape = parse_module(
            r#"
fn @id_ptr(%p: ptr) -> ptr {
  entry:
    ret %p
}
tail fn @sink(%p: ptr) -> void {
  entry:
    ret
}
tail fn @bad_tail() -> void {
  entry:
    %s = stack_alloc 8, align 8
    %q = call @id_ptr(%s)
    tail_call @sink(%q)
}
"#,
        )
        .unwrap();
        assert!(verify_module(&tail_call_escape).is_err());

        let tail_soa_escape = parse_module(
            r#"
soa @Box { p: ptr }
tail fn @sink(%p: ptr) -> void {
  entry:
    ret
}
tail fn @bad_soa_tail(%t: soa<@Box>) -> void {
  entry:
    %s = stack_alloc 8, align 8
    %z = iconst u64 0
    soa_store @Box.p %t, %z, %s
    %q = soa_load @Box.p %t, %z
    tail_call @sink(%q)
}
"#,
        )
        .unwrap();
        assert!(verify_module(&tail_soa_escape).is_err());
    }
}
