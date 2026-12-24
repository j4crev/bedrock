use std::collections::HashSet;

use crate::ir::{
    AtomicRmwOp, BranchTarget, Callee, Function, HalfConvertOp, Inst, MemOrder, Module, ParamAttr,
    StreamElem, Term, Type, ValueId,
};

use super::{
    int_lit_fits_type, is_atomic_int_or_ptr, is_atomic_scalar_int, is_valid_extern_type,
    is_valid_non_stream_type, verify_param_attrs, VerifyError,
};

pub(super) fn verify_inst<F>(
    module: &Module,
    func: &Function,
    bi: usize,
    ii: usize,
    inst: &Inst,
    check_use: &F,
) -> Result<(), VerifyError>
where
    F: Fn(ValueId, usize, usize) -> Result<Type, VerifyError>,
{
    let bname = &func.blocks[bi].name;
    let pos = ii + 1;
    match inst {
        Inst::IConst { dst, ty, value } => {
            let dst_ty = func.value_type(*dst).unwrap();
            if !(ty.is_int_or_ptr() || *ty == Type::Bool) || dst_ty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid iconst `{ty}` (dst `{dst_ty}`)"),
                });
            }
            if !int_lit_fits_type(*ty, *value) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`iconst {ty}` literal `{value}` is out of range for `{ty}`"),
                });
            }
        }
        Inst::FConst { dst, ty, bits } => {
            let dst_ty = func.value_type(*dst).unwrap();
            if !ty.is_float() || dst_ty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid fconst `{ty}` (dst `{dst_ty}`)"),
                });
            }
            if *ty == Type::F32 && (*bits >> 32) != 0 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`fconst f32` must have zero upper 32 bits, got `0x{bits:016x}`"
                    ),
                });
            }
        }
        Inst::IntBin {
            dst,
            op,
            lhs,
            rhs,
            flags,
        } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let bool_ok = lty == Type::Bool
                && matches!(
                    op,
                    crate::ir::IntBinOp::And | crate::ir::IntBinOp::Or | crate::ir::IntBinOp::Xor
                );
            let ok_ty = lty.is_int() || bool_ok || (lty.is_int_vec() && op.supports_vec());
            if !ok_ty || lty != rty || dty != lty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires matching int/int-SIMD (or bool for and/or/xor) types (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
            if !flags.is_empty()
                && !matches!(
                    op,
                    crate::ir::IntBinOp::Add
                        | crate::ir::IntBinOp::Sub
                        | crate::ir::IntBinOp::Mul
                        | crate::ir::IntBinOp::Shl
                )
            {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`nsw`/`nuw` flags are only valid on add/sub/mul/shl, not `{op}`"
                    ),
                });
            }
        }
        Inst::IntOverflow { dsts, op, lhs, rhs } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let r0ty = func.value_type(dsts[0]).unwrap();
            let r1ty = func.value_type(dsts[1]).unwrap();
            if !lty.is_int() || lty != rty || r0ty != lty || r1ty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires matching scalar int operands -> (T, bool), got (`{lty}`, `{rty}`) -> (`{r0ty}`, `{r1ty}`)"
                            ),
                        });
            }
        }
        Inst::FloatUnary { dst, op, val, .. } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_float_or_float_vec() || dty != vty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires float/float-SIMD type with matching dst, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::FloatBin {
            dst, op, lhs, rhs, ..
        } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !lty.is_float_or_float_vec() || lty != rty || dty != lty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires matching float/float-SIMD types (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Fma { dst, a, b, c, .. } => {
            let aty = check_use(*a, bi, pos)?;
            let bty = check_use(*b, bi, pos)?;
            let cty = check_use(*c, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !aty.is_float_or_float_vec() || bty != aty || cty != aty || dty != aty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fma` requires matching float/float-SIMD types (got `{aty}`, `{bty}`, `{cty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Bf16Dot { dst, acc, a, b } => {
            let accty = check_use(*acc, bi, pos)?;
            let aty = check_use(*a, bi, pos)?;
            let bty = check_use(*b, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let valid = matches!(
                (accty, aty, bty),
                (Type::V16F32, Type::V64U8, Type::V64U8)
                    | (Type::V8F32, Type::V32U8, Type::V32U8)
                    | (Type::V4F32, Type::V16U8, Type::V16U8)
            ) && dty == accty;
            if !valid {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`bf16_dot` requires `(v16f32, v64u8, v64u8)`, `(v8f32, v32u8, v32u8)`, or `(v4f32, v16u8, v16u8)` with matching dst (got `{accty}`, `{aty}`, `{bty}` -> `{dty}`)"
                    ),
                });
            }
        }
        Inst::VReduceAdd { dst, val, fmf } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_vec() || vty.vec_elem() != Some(dty) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`vreduce_add` requires SIMD vector -> element scalar, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
            if !fmf.is_empty() && !vty.is_float_vec() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vreduce_add` fast-math flags are only valid on float SIMD vectors, got `{vty}`"
                    ),
                });
            }
        }
        Inst::HalfConvert { dst, op, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = match op {
                HalfConvertOp::Bf16ToF32 => matches!(
                    (vty, dty),
                    (Type::U16, Type::F32)
                        | (Type::V16U8, Type::V8F32)
                        | (Type::V8U16, Type::V8F32)
                        | (Type::V32U8, Type::V16F32)
                ),
                HalfConvertOp::F16ToF32 => (vty, dty) == (Type::U16, Type::F32),
                HalfConvertOp::F32ToF16 => (vty, dty) == (Type::F32, Type::U16),
                HalfConvertOp::F32ToBf16 => matches!(
                    (vty, dty),
                    (Type::F32, Type::U16)
                        | (Type::V8F32, Type::V8U16)
                        | (Type::V16F32, Type::V32U8)
                ),
            };
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`{op}` invalid conversion types `{vty}` -> `{dty}`"),
                });
            }
        }
        Inst::TrapIf { cond, .. } => {
            let cty = check_use(*cond, bi, pos)?;
            if cty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`trap_if` condition must be `bool`, got `{cty}`"),
                });
            }
        }
        Inst::Assume { cond } => {
            let cty = check_use(*cond, bi, pos)?;
            if cty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`assume` condition must be `bool`, got `{cty}`"),
                });
            }
        }
        Inst::VScale { dst, ty } => {
            let dty = func.value_type(*dst).unwrap();
            if !matches!(ty, Type::I32 | Type::U32 | Type::I64 | Type::U64) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vscale` requires `i32`/`u32`/`i64`/`u64` with matching dst, got `{ty}` -> `{dty}`"
                    ),
                });
            }
        }
        Inst::InlineAsm {
            dsts,
            template,
            constraints,
            args,
            ret_tys,
            ..
        } => {
            if template.as_bytes().contains(&0) || constraints.as_bytes().contains(&0) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`asm` template and constraints cannot contain NUL bytes".into(),
                });
            }
            if dsts.len() != ret_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`asm` dst count ({}) does not match return type count ({})",
                        dsts.len(),
                        ret_tys.len()
                    ),
                });
            }
            for (idx, (&d, &rt)) in dsts.iter().zip(ret_tys.iter()).enumerate() {
                let dty = func.value_type(d).unwrap();
                if !is_valid_extern_type(rt) || dty != rt {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`asm` result #{idx} invalid type (expected `{rt}`, dst `{dty}`)"
                        ),
                    });
                }
            }
            for (idx, &arg) in args.iter().enumerate() {
                let aty = check_use(arg, bi, pos)?;
                if !is_valid_extern_type(aty) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`asm` operand #{idx} has unsupported type `{aty}`"),
                    });
                }
            }
        }
        Inst::Icmp { dst, op, lhs, rhs } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if lty.is_int_vec() {
                if rty != lty || dty != lty {
                    return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "SIMD `icmp {op}` requires matching vector types (got `{lty}`, `{rty}` -> `{dty}`)"
                                ),
                            });
                }
            } else if !(lty.is_int_or_ptr() || lty == Type::Bool) || lty != rty || dty != Type::Bool
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`icmp {op}` requires matching int/ptr/bool -> bool (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Fcmp {
            dst, op, lhs, rhs, ..
        } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if let Some(mask_ty) = lty.float_vec_mask() {
                if rty != lty || dty != mask_ty {
                    return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "SIMD `fcmp {op}` requires matching float SIMD -> `{mask_ty}` mask (got `{lty}`, `{rty}` -> `{dty}`)"
                                ),
                            });
                }
            } else if !lty.is_float() || lty != rty || dty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fcmp {op}` requires matching float operands -> bool (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Select {
            dst,
            cond,
            then_val,
            else_val,
        } => {
            let cty = check_use(*cond, bi, pos)?;
            let tty = check_use(*then_val, bi, pos)?;
            let ety = check_use(*else_val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if cty != Type::Bool
                || !is_valid_non_stream_type(module, tty)
                || tty != ety
                || dty != tty
            {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`select` mismatch (cond `{cty}`, then `{tty}`, else `{ety}`, dst `{dty}`)"
                    ),
                });
            }
        }
        Inst::Zext { dst, ty, val } | Inst::Sext { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let valid_src = vty.is_int() || vty == Type::Bool;
            if !valid_src || !ty.is_int() || dty != *ty || ty.bit_width() <= vty.bit_width() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid int extension `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::Trunc { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let valid_dst = ty.is_int() || *ty == Type::Bool;
            if !vty.is_int() || !valid_dst || dty != *ty || ty.bit_width() >= vty.bit_width() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid int truncation `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::IntToFloat { dst, ty, val, .. } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_int() || !ty.is_float() || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid int-to-float `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::FloatToInt { dst, ty, val, .. } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_float() || !ty.is_int() || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid float-to-int `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::FpExt { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = matches!(
                (vty, *ty),
                (Type::F32, Type::F64) | (Type::V4F32, Type::V4F64)
            );
            if !ok || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fpext` requires `f32` -> `f64` or `v4f32` -> `v4f64`, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::FpTrunc { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = matches!(
                (vty, *ty),
                (Type::F64, Type::F32) | (Type::V4F64, Type::V4F32)
            );
            if !ok || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fptrunc` requires `f64` -> `f32` or `v4f64` -> `v4f32`, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Bitcast { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let disallowed = |t: Type| {
                matches!(
                    t,
                    Type::Void
                        | Type::Bool
                        | Type::Ptr
                        | Type::Soa(_)
                        | Type::Stream(_)
                        | Type::Region
                )
            };
            let same_scalable = vty.is_scalable_vec()
                && ty.is_scalable_vec()
                && vty.min_byte_size() == ty.min_byte_size();
            let same_fixed = !vty.is_scalable_vec()
                && !ty.is_scalable_vec()
                && vty.byte_size().is_some()
                && vty.byte_size() == ty.byte_size();
            if disallowed(vty) || disallowed(*ty) || !(same_fixed || same_scalable) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`bitcast` requires equal-width non-ptr/non-bool value types, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::PtrToInt { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if vty != Type::Ptr || !matches!(ty, Type::I64 | Type::U64) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`ptr_to_int` requires `ptr` -> `i64`/`u64`, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::IntToPtr { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !matches!(vty, Type::I64 | Type::U64) || dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`int_to_ptr` requires `i64`/`u64` -> `ptr`, got `{vty}` -> `{dty}`"
                    ),
                });
            }
        }
        Inst::Bswap { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !matches!(
                vty,
                Type::I16
                    | Type::U16
                    | Type::I32
                    | Type::U32
                    | Type::I64
                    | Type::U64
                    | Type::I128
                    | Type::U128
            ) || dty != vty
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`bswap` requires 16/32/64/128-bit integer with matching dst, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::VSplat { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if ty.vec_elem() != Some(vty) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`vsplat {ty}` mismatch (got `{vty}` -> `{dty}`)"),
                });
            }
        }
        Inst::VBitmask { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if vty.bitmask_type() != Some(dty) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vbitmask` requires matching int SIMD -> i32/u64, got `{vty}` -> `{dty}`"
                    ),
                });
            }
        }
        Inst::VExtract { dst, vec, lane } => {
            let vty = check_use(*vec, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = vty.vec_elem() == Some(dty) && vty.vec_min_lanes().is_some_and(|n| *lane < n);
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`vextract` lane {lane} invalid for `{vty}` -> `{dty}`"),
                });
            }
        }
        Inst::VInsert {
            dst,
            vec,
            val,
            lane,
        } => {
            let vty = check_use(*vec, bi, pos)?;
            let ety = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = vty.vec_elem() == Some(ety)
                && dty == vty
                && vty.vec_min_lanes().is_some_and(|n| *lane < n);
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vinsert` lane {lane} invalid for (`{vty}`, `{ety}`) -> `{dty}`"
                    ),
                });
            }
        }
        Inst::VShuffle { dst, a, b, lanes } => {
            let aty = check_use(*a, bi, pos)?;
            let bty = check_use(*b, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = aty.is_fixed_vec()
                && bty == aty
                && dty == aty
                && aty
                    .vec_lanes()
                    .is_some_and(|n| lanes.len() == n as usize && lanes.iter().all(|&l| l < 2 * n));
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vshuffle` invalid for (`{aty}`, `{bty}`) with {} lanes -> `{dty}`",
                        lanes.len()
                    ),
                });
            }
        }
        Inst::VSelect {
            dst,
            mask,
            then_val,
            else_val,
        } => {
            let mty = check_use(*mask, bi, pos)?;
            let tty = check_use(*then_val, bi, pos)?;
            let ety = check_use(*else_val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = mty.is_int_vec()
                && tty.is_vec()
                && ety == tty
                && dty == tty
                && mty.is_scalable_vec() == tty.is_scalable_vec()
                && mty.vec_min_lanes() == tty.vec_min_lanes();
            if !ok {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`vselect` requires int-vec mask matching lane count of vector operands, got (`{mty}`, `{tty}`, `{ety}`) -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::Popcnt { dst, val } | Inst::Ctz { dst, val } | Inst::Clz { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_int() || dty != vty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "bitop requires scalar integer type with matching dst, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::StackAlloc { dst, size, align } => {
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr || *size == 0 || *align == 0 || !align.is_power_of_two() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid `stack_alloc {size}, align {align}` (dst `{dty}`)"),
                });
            }
        }
        Inst::DataAddr { dst, data } => {
            if module.data_decl(*data).is_none() {
                return Err(VerifyError::InvalidDataRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    data: *data,
                });
            }
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`data_addr` must return `ptr`, got `{dty}`"),
                });
            }
        }
        Inst::FuncAddr { dst, callee } => {
            match *callee {
                Callee::Func(target_fn) => {
                    let Some(target) = module.functions.get(target_fn.0 as usize) else {
                        return Err(VerifyError::InvalidFuncRef {
                            func: func.name.clone(),
                            block: bname.clone(),
                            target: target_fn,
                        });
                    };
                    if target.is_tail {
                        return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "`func_addr` cannot target `tail fn @{}` (incompatible with C-ABI `call_indirect`)",
                                        target.name
                                    ),
                                });
                    }
                }
                Callee::Extern(eid) => {
                    if module.externs.get(eid.0 as usize).is_none() {
                        return Err(VerifyError::InvalidCallee {
                            func: func.name.clone(),
                            block: bname.clone(),
                            callee: *callee,
                        });
                    }
                }
            }
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`func_addr` must return `ptr`, got `{dty}`"),
                });
            }
        }
        Inst::TailFuncAddr {
            dst,
            func: target_fn,
        } => {
            let Some(target) = module.functions.get(target_fn.0 as usize) else {
                return Err(VerifyError::InvalidFuncRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    target: *target_fn,
                });
            };
            if !target.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`tail_func_addr` requires a `tail fn`, got regular `fn @{}`",
                        target.name
                    ),
                });
            }
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`tail_func_addr` must return `ptr`, got `{dty}`"),
                });
            }
        }
        Inst::PtrAdd {
            dst, base, offset, ..
        } => {
            let bty = check_use(*base, bi, pos)?;
            let oty = check_use(*offset, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if bty != Type::Ptr || !matches!(oty, Type::U64 | Type::I64) || dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`ptr_add` requires (ptr, u64|i64) -> ptr, got ({bty}, {oty}) -> {dty}"
                    ),
                });
            }
        }
        Inst::Load {
            dst,
            ty,
            addr,
            attrs,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if aty != Type::Ptr || !is_valid_non_stream_type(module, *ty) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`load` mismatch (addr `{aty}`, load `{ty}`, dst `{dty}`)"),
                });
            }
            if attrs.readonly && attrs.volatile {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail:
                        "`load` cannot combine contradictory `readonly` and `volatile` attributes"
                            .into(),
                });
            }
            if let Some(a) = attrs.align {
                if a == 0 || !a.is_power_of_two() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`load` align must be a positive power of two, got `{a}`"),
                    });
                }
            }
            if attrs.nonnull && *ty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`load` `nonnull` attribute requires `ptr` type, got `{ty}`"),
                });
            }
            if let Some((lo, hi)) = attrs.range {
                if !ty.is_int() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`load` `range` attribute requires scalar integer type, got `{ty}`"
                        ),
                    });
                }
                if lo == hi || !int_lit_fits_type(*ty, lo) || !int_lit_fits_type(*ty, hi) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`load` `range={lo}..{hi}` invalid for `{ty}` (bounds must differ and fit in `{ty}`)"
                        ),
                    });
                }
            }
            if let Some(tid) = attrs.tbaa {
                if module.tbaa_type(tid).is_none() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`load` references unknown tbaa type #{}", tid.0),
                    });
                }
            }
        }
        Inst::Store {
            ty,
            addr,
            val,
            attrs,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            if aty != Type::Ptr || !is_valid_non_stream_type(module, *ty) || vty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`store` mismatch (addr `{aty}`, store `{ty}`, val `{vty}`)"),
                });
            }
            if attrs.readonly {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`store` cannot carry the `readonly` memory attribute".into(),
                });
            }
            if attrs.nonnull {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`store` cannot carry the `nonnull` memory attribute".into(),
                });
            }
            if attrs.range.is_some() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`store` cannot carry the `range` memory attribute".into(),
                });
            }
            if let Some(a) = attrs.align {
                if a == 0 || !a.is_power_of_two() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`store` align must be a positive power of two, got `{a}`"),
                    });
                }
            }
            if let Some(tid) = attrs.tbaa {
                if module.tbaa_type(tid).is_none() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`store` references unknown tbaa type #{}", tid.0),
                    });
                }
            }
        }
        Inst::Memcpy { dst, src, len } | Inst::Memmove { dst, src, len } => {
            let dty = check_use(*dst, bi, pos)?;
            let sty = check_use(*src, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            if dty != Type::Ptr || sty != Type::Ptr || lty != Type::U64 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`memcpy`/`memmove` requires (ptr, ptr, u64), got ({dty}, {sty}, {lty})"
                    ),
                });
            }
        }
        Inst::Memset { dst, val, len } => {
            let dty = check_use(*dst, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            if dty != Type::Ptr || vty != Type::U8 || lty != Type::U64 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`memset` requires (ptr, u8, u64), got ({dty}, {vty}, {lty})"),
                });
            }
        }
        Inst::Memcmp { dst, lhs, rhs, len } => {
            let lty_p = check_use(*lhs, bi, pos)?;
            let rty_p = check_use(*rhs, bi, pos)?;
            let nty = check_use(*len, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if lty_p != Type::Ptr || rty_p != Type::Ptr || nty != Type::U64 || dty != Type::I32 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`memcmp` requires (ptr, ptr, u64) -> i32, got ({lty_p}, {rty_p}, {nty}) -> {dty}"
                    ),
                });
            }
        }
        Inst::Memeq { dst, lhs, rhs, len } => {
            let lty_p = check_use(*lhs, bi, pos)?;
            let rty_p = check_use(*rhs, bi, pos)?;
            let nty = check_use(*len, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if lty_p != Type::Ptr || rty_p != Type::Ptr || nty != Type::U64 || dty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`memeq` requires (ptr, ptr, u64) -> bool, got ({lty_p}, {rty_p}, {nty}) -> {dty}"
                    ),
                });
            }
        }
        Inst::AtomicLoad {
            dst,
            ty,
            addr,
            order,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if aty != Type::Ptr || !is_atomic_int_or_ptr(*ty) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_load` requires ptr -> 8..=64-bit int|ptr, got ({aty}, {ty}) -> {dty}"
                            ),
                        });
            }
            if matches!(order, MemOrder::Release | MemOrder::AcqRel) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_load` ordering cannot be `{order}` (use relaxed, acquire, or seq_cst)"
                            ),
                        });
            }
        }
        Inst::AtomicStore {
            ty,
            addr,
            val,
            order,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            if aty != Type::Ptr || !is_atomic_int_or_ptr(*ty) || vty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_store` requires (ptr, 8..=64-bit int|ptr), got ({aty}, {ty}, {vty})"
                            ),
                        });
            }
            if matches!(order, MemOrder::Acquire | MemOrder::AcqRel) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_store` ordering cannot be `{order}` (use relaxed, release, or seq_cst)"
                            ),
                        });
            }
        }
        Inst::AtomicRmw {
            dst,
            op,
            addr,
            val,
            order: _,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok_ty = is_atomic_scalar_int(vty) || (*op == AtomicRmwOp::Xchg && vty == Type::Ptr);
            if aty != Type::Ptr || !ok_ty || dty != vty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_rmw {op}` requires (ptr, 8..=64-bit int) -> matching type, got ({aty}, {vty}) -> {dty}"
                            ),
                        });
            }
        }
        Inst::AtomicCmpxchg {
            dsts,
            addr,
            expected,
            desired,
            success,
            failure,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let ety = check_use(*expected, bi, pos)?;
            let vty = check_use(*desired, bi, pos)?;
            let r0ty = func.value_type(dsts[0]).unwrap();
            let r1ty = func.value_type(dsts[1]).unwrap();
            if aty != Type::Ptr
                || !is_atomic_int_or_ptr(ety)
                || vty != ety
                || r0ty != ety
                || r1ty != Type::Bool
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_cmpxchg` requires (ptr, T, T) -> (T, bool) for 8..=64-bit int|ptr, got ({aty}, {ety}, {vty}) -> ({r0ty}, {r1ty})"
                            ),
                        });
            }
            let valid_fail = match (success, failure) {
                (_, MemOrder::Release | MemOrder::AcqRel) => false,
                (MemOrder::Relaxed | MemOrder::Release, MemOrder::Relaxed) => true,
                (MemOrder::Acquire | MemOrder::AcqRel, MemOrder::Relaxed | MemOrder::Acquire) => {
                    true
                }
                (MemOrder::SeqCst, MemOrder::Relaxed | MemOrder::Acquire | MemOrder::SeqCst) => {
                    true
                }
                _ => false,
            };
            if !valid_fail {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_cmpxchg` failure ordering `{failure}` is invalid for success ordering `{success}`"
                            ),
                        });
            }
        }
        Inst::Fence { order } => {
            if *order == MemOrder::Relaxed {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`fence` ordering cannot be `relaxed`".into(),
                });
            }
        }
        Inst::Call {
            dsts,
            callee,
            args,
            arg_attrs,
        } => {
            let (cname, param_tys, ret_tys) =
                module
                    .callee_signature(*callee)
                    .ok_or(VerifyError::InvalidCallee {
                        func: func.name.clone(),
                        block: bname.clone(),
                        callee: *callee,
                    })?;
            let is_variadic = match *callee {
                Callee::Extern(eid) => module.externs[eid.0 as usize].variadic,
                Callee::Func(_) => false,
            };
            if !arg_attrs.is_empty() && arg_attrs.len() != args.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "call `@{cname}` arg_attrs len ({}) must match args len ({})",
                        arg_attrs.len(),
                        args.len()
                    ),
                });
            }
            if is_variadic {
                if args.len() < param_tys.len() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "variadic call `@{cname}` expected at least {} args, got {}",
                            param_tys.len(),
                            args.len()
                        ),
                    });
                }
                for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                    let actual = check_use(arg, bi, pos)?;
                    if actual != expected {
                        return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "call `@{cname}` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                    }
                    if let Some(Some(attr)) = arg_attrs.get(idx) {
                        return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "call `@{cname}` fixed arg #{idx} cannot specify call-site `{attr}` (declare it on the `extern fn` signature)"
                                    ),
                                });
                    }
                }
                for (idx, &arg) in args.iter().enumerate().skip(param_tys.len()) {
                    let actual = check_use(arg, bi, pos)?;
                    if !is_valid_extern_type(actual) {
                        return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "variadic call `@{cname}` arg #{idx}: invalid type `{actual}`"
                            ),
                        });
                    }
                    if let Some(Some(attr)) = arg_attrs.get(idx) {
                        match attr {
                            ParamAttr::ByVal { size, align } => {
                                if actual != Type::Ptr {
                                    return Err(VerifyError::TypeMismatch {
                                                func: func.name.clone(),
                                                block: bname.clone(),
                                                detail: format!(
                                                    "variadic call `@{cname}` arg #{idx} `byval` requires `ptr`, got `{actual}`"
                                                ),
                                            });
                                }
                                if *size == 0 || *align == 0 || !align.is_power_of_two() {
                                    return Err(VerifyError::TypeMismatch {
                                                func: func.name.clone(),
                                                block: bname.clone(),
                                                detail: format!(
                                                    "variadic call `@{cname}` arg #{idx} invalid `byval({size}, {align})`"
                                                ),
                                            });
                                }
                            }
                            other => {
                                return Err(VerifyError::TypeMismatch {
                                            func: func.name.clone(),
                                            block: bname.clone(),
                                            detail: format!(
                                                "variadic call `@{cname}` arg #{idx} only supports `byval(...)`, got `{other}`"
                                            ),
                                        });
                            }
                        }
                    }
                }
            } else {
                if arg_attrs.iter().any(Option::is_some) {
                    return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "call-site argument attributes are only allowed on variadic `extern fn` calls (not `@{cname}`)"
                                ),
                            });
                }
                if args.len() != param_tys.len() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "call `@{cname}` expected {} args, got {}",
                            param_tys.len(),
                            args.len()
                        ),
                    });
                }
                for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                    let actual = check_use(arg, bi, pos)?;
                    if actual != expected {
                        return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "call `@{cname}` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                    }
                }
            }
            if dsts.len() != ret_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "call `@{cname}` returns {} value(s), bound {}",
                        ret_tys.len(),
                        dsts.len()
                    ),
                });
            }
            for (idx, (&d, &r)) in dsts.iter().zip(ret_tys.iter()).enumerate() {
                let dty = func.value_type(d).unwrap();
                if dty != r {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "call `@{cname}` return #{idx}: expected `{r}`, dst is `{dty}`"
                        ),
                    });
                }
            }
        }
        Inst::CallIndirect {
            dsts,
            callee_ptr,
            param_tys,
            param_attrs,
            ret_tys,
            args,
        } => {
            verify_param_attrs(&func.name, bname, param_tys, param_attrs, ret_tys)?;
            let pty = check_use(*callee_ptr, bi, pos)?;
            if pty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`call_indirect` callee must be `ptr`, got `{pty}`"),
                });
            }
            for &expected in param_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`call_indirect` invalid param type `{expected}`"),
                    });
                }
            }
            for &expected in ret_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`call_indirect` invalid return type `{expected}`"),
                    });
                }
            }
            if args.len() != param_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`call_indirect` expected {} args, got {}",
                        param_tys.len(),
                        args.len()
                    ),
                });
            }
            for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                let actual = check_use(arg, bi, pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`call_indirect` arg #{idx}: expected `{expected}`, got `{actual}`"
                        ),
                    });
                }
            }
            if dsts.len() != ret_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`call_indirect` returns {} value(s), bound {}",
                        ret_tys.len(),
                        dsts.len()
                    ),
                });
            }
            for (idx, (&d, &r)) in dsts.iter().zip(ret_tys.iter()).enumerate() {
                let dty = func.value_type(d).unwrap();
                if dty != r {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`call_indirect` return #{idx}: expected `{r}`, dst is `{dty}`"
                        ),
                    });
                }
            }
        }
        Inst::SoaAlloc {
            dst,
            schema,
            count,
            allocator,
        } => {
            if module.soa_schema(*schema).is_none() {
                return Err(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: 0,
                });
            }
            let cty = check_use(*count, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if cty != Type::U64 || dty != Type::Soa(*schema) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_alloc` requires (u64) -> soa, got ({cty}) -> {dty}"),
                });
            }
            if let Some(alloc_fn) = allocator {
                let aty = check_use(*alloc_fn, bi, pos)?;
                if aty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`soa_alloc` optional allocator must be `ptr`, got `{aty}`"
                        ),
                    });
                }
            }
        }
        Inst::SoaFree { table, deallocator } => {
            let tty = check_use(*table, bi, pos)?;
            if !matches!(tty, Type::Soa(_)) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_free` requires `soa` handle, got `{tty}`"),
                });
            }
            if let Some(dealloc_fn) = deallocator {
                let dty = check_use(*dealloc_fn, bi, pos)?;
                if dty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`soa_free` optional deallocator must be `ptr`, got `{dty}`"
                        ),
                    });
                }
            }
        }
        Inst::SoaLoad {
            dst,
            schema,
            field,
            table,
            index,
        } => {
            let soa = module
                .soa_schema(*schema)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let fdef = soa
                .fields
                .get(*field as usize)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let tty = check_use(*table, bi, pos)?;
            let ity = check_use(*index, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if tty != Type::Soa(*schema) || ity != Type::U64 || dty != fdef.ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_load @{}.{}` mismatch", soa.name, fdef.name),
                });
            }
        }
        Inst::SoaStore {
            schema,
            field,
            table,
            index,
            val,
        } => {
            let soa = module
                .soa_schema(*schema)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let fdef = soa
                .fields
                .get(*field as usize)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let tty = check_use(*table, bi, pos)?;
            let ity = check_use(*index, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            if tty != Type::Soa(*schema) || ity != Type::U64 || vty != fdef.ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_store @{}.{}` mismatch", soa.name, fdef.name),
                });
            }
        }
        Inst::StreamSlice {
            dst,
            elem,
            base,
            len,
            align,
            ..
        } => {
            let bty = check_use(*base, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if bty != Type::Ptr || lty != Type::U64 || dty != Type::Stream(*elem) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_slice {elem}` mismatch"),
                });
            }
            if let Some(a) = *align {
                if a == 0 || !a.is_power_of_two() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`stream_slice` align `{a}` must be a power of two"),
                    });
                }
            }
        }
        Inst::StreamSoa {
            dst,
            schema,
            field,
            table,
            len,
        } => {
            let soa = module
                .soa_schema(*schema)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let fdef = soa
                .fields
                .get(*field as usize)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let Some(elem) = StreamElem::from_type(fdef.ty) else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`stream_soa @{}.{}` field not streamable",
                        soa.name, fdef.name
                    ),
                });
            };
            let tty = check_use(*table, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if tty != Type::Soa(*schema) || lty != Type::U64 || dty != Type::Stream(elem) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_soa @{}.{}` mismatch", soa.name, fdef.name),
                });
            }
        }
        Inst::StreamRange { dst, start, end } => {
            let sty = check_use(*start, bi, pos)?;
            let ety = check_use(*end, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if sty != Type::U64 || ety != Type::U64 || dty != Type::Stream(StreamElem::U64) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`stream_range` requires (u64, u64) -> stream<u64>".into(),
                });
            }
        }
        Inst::StreamMap {
            dst,
            stream,
            func: map_fn,
            env,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_map` requires stream, got `{sty}`"),
                });
            };
            let mut env_tys = Vec::with_capacity(env.len());
            for &e in env {
                env_tys.push(check_use(e, bi, pos)?);
            }
            let (fname, p_tys, ret_tys) = module.callee_signature(Callee::Func(*map_fn)).ok_or(
                VerifyError::InvalidCallee {
                    func: func.name.clone(),
                    block: bname.clone(),
                    callee: Callee::Func(*map_fn),
                },
            )?;
            let callee_fn = &module.functions[map_fn.0 as usize];
            if callee_fn.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_map @{fname}` callback cannot be a `tail fn`"),
                });
            }
            if callee_fn
                .param_attrs
                .iter()
                .any(|a| matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. })))
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_map @{fname}` callback cannot use `byval`/`sret` parameter attributes"
                            ),
                        });
            }
            let ret_ty = ret_tys.first().copied().unwrap_or(Type::Void);
            let Some(out_elem) = StreamElem::from_type(ret_ty) else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_map @{fname}` return `{ret_ty}` not streamable"),
                });
            };
            let dty = func.value_type(*dst).unwrap();
            let env_ok = p_tys.len() == 1 + env_tys.len() && p_tys[1..] == env_tys[..];
            if !env_ok || ret_tys.len() != 1 || p_tys[0] != in_elem || dty != Type::Stream(out_elem)
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_map @{fname}` signature mismatch: expected `({in_elem}, env={env_tys:?}) -> {out_elem}`, got `{p_tys:?} -> {ret_tys:?}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::StreamFilter {
            dst,
            stream,
            pred,
            env,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_filter` requires stream, got `{sty}`"),
                });
            };
            let mut env_tys = Vec::with_capacity(env.len());
            for &e in env {
                env_tys.push(check_use(e, bi, pos)?);
            }
            let (fname, p_tys, ret_tys) =
                module
                    .callee_signature(Callee::Func(*pred))
                    .ok_or(VerifyError::InvalidCallee {
                        func: func.name.clone(),
                        block: bname.clone(),
                        callee: Callee::Func(*pred),
                    })?;
            let callee_fn = &module.functions[pred.0 as usize];
            if callee_fn.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_filter @{fname}` predicate cannot be a `tail fn`"),
                });
            }
            if callee_fn
                .param_attrs
                .iter()
                .any(|a| matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. })))
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_filter @{fname}` predicate cannot use `byval`/`sret` parameter attributes"
                            ),
                        });
            }
            let dty = func.value_type(*dst).unwrap();
            let env_ok = p_tys.len() == 1 + env_tys.len() && p_tys[1..] == env_tys[..];
            if !env_ok || ret_tys.as_slice() != [Type::Bool] || p_tys[0] != in_elem || dty != sty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_filter @{fname}` signature mismatch: expected `({in_elem}, env={env_tys:?}) -> bool`, got `{p_tys:?} -> {ret_tys:?}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::StreamReduce {
            dst,
            stream,
            init,
            func: step_fn,
            env,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_reduce` requires stream, got `{sty}`"),
                });
            };
            let ity = check_use(*init, bi, pos)?;
            let mut env_tys = Vec::with_capacity(env.len());
            for &e in env {
                env_tys.push(check_use(e, bi, pos)?);
            }
            let (fname, p_tys, ret_tys) = module.callee_signature(Callee::Func(*step_fn)).ok_or(
                VerifyError::InvalidCallee {
                    func: func.name.clone(),
                    block: bname.clone(),
                    callee: Callee::Func(*step_fn),
                },
            )?;
            let callee_fn = &module.functions[step_fn.0 as usize];
            if callee_fn.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_reduce @{fname}` step callback cannot be a `tail fn`"),
                });
            }
            if callee_fn
                .param_attrs
                .iter()
                .any(|a| matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. })))
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_reduce @{fname}` step callback cannot use `byval`/`sret` parameter attributes"
                            ),
                        });
            }
            let dty = func.value_type(*dst).unwrap();
            let env_ok = p_tys.len() == 2 + env_tys.len() && p_tys[2..] == env_tys[..];
            if !env_ok
                || ret_tys.as_slice() != [ity]
                || p_tys[0] != ity
                || p_tys[1] != in_elem
                || dty != ity
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_reduce @{fname}` signature mismatch: expected `({ity}, {in_elem}, env={env_tys:?}) -> {ity}`, got `{p_tys:?} -> {ret_tys:?}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::StreamCountEq {
            dst,
            stream,
            needle,
        }
        | Inst::StreamFindEq {
            dst,
            stream,
            needle,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("stream search op requires stream, got `{sty}`"),
                });
            };
            let nty = check_use(*needle, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if nty != in_elem || dty != Type::U64 {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "stream search op requires needle `{in_elem}` -> `u64`, got `{nty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::StreamFindAny {
            dst,
            stream,
            needles,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_find_any` requires stream, got `{sty}`"),
                });
            };
            if !(2..=4).contains(&needles.len()) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`stream_find_any` requires 2 to 4 needles, got {}",
                        needles.len()
                    ),
                });
            }
            for &needle in needles {
                let nty = check_use(needle, bi, pos)?;
                if nty != in_elem {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`stream_find_any` requires needle `{in_elem}`, got `{nty}`"
                        ),
                    });
                }
            }
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::U64 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_find_any` must return `u64`, got `{dty}`"),
                });
            }
        }
        Inst::RegionEnter {
            dst,
            allocator,
            deallocator,
        } => {
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Region {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`region_enter` must return `region`, got `{dty}`"),
                });
            }
            if allocator.is_some() != deallocator.is_some() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`region_enter` custom allocator and deallocator hooks must both be provided (pass `iconst ptr null` to use libc fallback for either)".into(),
                });
            }
            if let Some(alloc_fn) = allocator {
                let aty = check_use(*alloc_fn, bi, pos)?;
                if aty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`region_enter` optional allocator must be `ptr`, got `{aty}`"
                        ),
                    });
                }
            }
            if let Some(dealloc_fn) = deallocator {
                let fty = check_use(*dealloc_fn, bi, pos)?;
                if fty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`region_enter` optional deallocator must be `ptr`, got `{fty}`"
                        ),
                    });
                }
            }
        }
        Inst::RegionAlloc {
            dst,
            region,
            size,
            align,
        } => {
            let rty = check_use(*region, bi, pos)?;
            let sty = check_use(*size, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if rty != Type::Region
                || sty != Type::U64
                || dty != Type::Ptr
                || *align == 0
                || !align.is_power_of_two()
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "invalid `region_alloc` (region `{rty}`, size `{sty}`, align {align}) -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::RegionExit { region } => {
            let rty = check_use(*region, bi, pos)?;
            if rty != Type::Region {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`region_exit` requires `region`, got `{rty}`"),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn verify_term<F>(
    module: &Module,
    func: &Function,
    bi: usize,
    term: &Term,
    check_use: &F,
) -> Result<(), VerifyError>
where
    F: Fn(ValueId, usize, usize) -> Result<Type, VerifyError>,
{
    let block = &func.blocks[bi];
    let bname = &block.name;
    let term_pos = block.insts.len() + 1;
    match term {
        Term::Br(target) => {
            verify_branch_target(func, bi, term_pos, target, &check_use)?;
        }
        Term::BrIf {
            cond,
            then_target,
            else_target,
        } => {
            let cty = check_use(*cond, bi, term_pos)?;
            if cty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`br_if` condition must be `bool`, got `{cty}`"),
                });
            }
            verify_branch_target(func, bi, term_pos, then_target, &check_use)?;
            verify_branch_target(func, bi, term_pos, else_target, &check_use)?;
        }
        Term::Switch {
            scrutinee,
            default,
            cases,
        } => {
            let sty = check_use(*scrutinee, bi, term_pos)?;
            if !sty.is_int() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`switch` scrutinee must be an integer, got `{sty}`"),
                });
            }
            verify_branch_target(func, bi, term_pos, default, &check_use)?;
            let mut seen_cases: HashSet<u64> = HashSet::with_capacity(cases.len());
            for (val, target) in cases {
                if !int_lit_fits_type(sty, *val as i128) {
                    return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`switch` case value `{val}` is out of range for scrutinee type `{sty}`"
                            ),
                        });
                }
                let norm = match sty {
                    Type::I8 | Type::U8 => (*val as u8) as u64,
                    Type::I16 | Type::U16 => (*val as u16) as u64,
                    Type::I32 | Type::U32 => (*val as u32) as u64,
                    Type::I64 | Type::U64 | Type::I128 | Type::U128 => *val as u64,
                    _ => unreachable!(),
                };
                if !seen_cases.insert(norm) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`switch` has duplicate case value `{val}` for type `{sty}`"
                        ),
                    });
                }
                verify_branch_target(func, bi, term_pos, target, &check_use)?;
            }
        }
        Term::Ret(vals) => {
            if vals.len() != func.rets.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`ret` expected {} value(s), got {}",
                        func.rets.len(),
                        vals.len()
                    ),
                });
            }
            for (idx, (&v, &expected)) in vals.iter().zip(func.rets.iter()).enumerate() {
                let actual = check_use(v, bi, term_pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`ret` value #{idx}: expected `{expected}`, got `{actual}`"
                        ),
                    });
                }
            }
        }
        Term::TailCall { callee, args } => {
            match *callee {
                Callee::Extern(eid) => {
                    if let Some(ext) = module.externs.get(eid.0 as usize) {
                        if ext.variadic {
                            return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "`tail_call` cannot target variadic extern `@{}`",
                                    ext.name
                                ),
                            });
                        }
                        if ext.param_attrs.iter().any(|a| {
                            matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. }))
                        }) {
                            return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "`tail_call` cannot target extern `@{}` with `byval`/`sret` parameter attributes",
                                        ext.name
                                    ),
                                });
                        }
                    }
                }
                Callee::Func(target_fid) => {
                    if let Some(target_fn) = module.functions.get(target_fid.0 as usize) {
                        if target_fn.param_attrs.iter().any(|a| {
                            matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. }))
                        }) {
                            return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "`tail_call` cannot target `@{}` with `byval`/`sret` parameter attributes",
                                        target_fn.name
                                    ),
                                });
                        }
                    }
                }
            }
            let (cname, param_tys, ret_tys) =
                module
                    .callee_signature(*callee)
                    .ok_or(VerifyError::InvalidCallee {
                        func: func.name.clone(),
                        block: bname.clone(),
                        callee: *callee,
                    })?;
            if ret_tys != func.rets {
                return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`tail_call @{cname}` returns `{ret_tys:?}`, enclosing function returns `{:?}`",
                            func.rets
                        ),
                    });
            }
            if args.len() != param_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`tail_call @{cname}` expected {} args, got {}",
                        param_tys.len(),
                        args.len()
                    ),
                });
            }
            for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                let actual = check_use(arg, bi, term_pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`tail_call @{cname}` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                }
            }
        }
        Term::TailCallIndirect {
            callee_ptr,
            param_tys,
            ret_tys,
            args,
        } => {
            if !func.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`tail_call_indirect` is only permitted inside a `tail fn`".into(),
                });
            }
            let pty = check_use(*callee_ptr, bi, term_pos)?;
            if pty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`tail_call_indirect` callee must be `ptr`, got `{pty}`"),
                });
            }
            for &expected in param_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`tail_call_indirect` invalid param type `{expected}`"),
                    });
                }
            }
            for &expected in ret_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`tail_call_indirect` invalid return type `{expected}`"),
                    });
                }
            }
            if *ret_tys != func.rets {
                return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`tail_call_indirect` returns `{ret_tys:?}`, enclosing function returns `{:?}`",
                            func.rets
                        ),
                    });
            }
            if args.len() != param_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`tail_call_indirect` expected {} args, got {}",
                        param_tys.len(),
                        args.len()
                    ),
                });
            }
            for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                let actual = check_use(arg, bi, term_pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`tail_call_indirect` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                }
            }
        }
        Term::Trap { .. } | Term::Unreachable => {}
        Term::Unterminated => {
            return Err(VerifyError::UnterminatedBlock {
                func: func.name.clone(),
                block: bname.clone(),
            });
        }
    }
    Ok(())
}

fn verify_branch_target<F>(
    func: &Function,
    bi: usize,
    term_pos: usize,
    target: &BranchTarget,
    check_use: &F,
) -> Result<(), VerifyError>
where
    F: Fn(ValueId, usize, usize) -> Result<Type, VerifyError>,
{
    let dest = &func.blocks[target.block.0 as usize];
    if target.args.len() != dest.params.len() {
        return Err(VerifyError::TypeMismatch {
            func: func.name.clone(),
            block: func.blocks[bi].name.clone(),
            detail: format!(
                "branch to `{}` expected {} args, got {}",
                dest.name,
                dest.params.len(),
                target.args.len()
            ),
        });
    }
    for (idx, (&arg, &param)) in target.args.iter().zip(dest.params.iter()).enumerate() {
        let actual = check_use(arg, bi, term_pos)?;
        let expected = func.value_type(param).unwrap();
        if actual != expected {
            return Err(VerifyError::TypeMismatch {
                func: func.name.clone(),
                block: func.blocks[bi].name.clone(),
                detail: format!(
                    "branch to `{}` arg #{idx}: expected `{expected}`, got `{actual}`",
                    dest.name,
                ),
            });
        }
    }
    Ok(())
}
