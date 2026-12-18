use std::collections::HashMap;

use bedrock_sdk::ir::{
    Callee, DebugTypeId, DebugTypeRef, ExternId, FcmpOp, FuncId, IcmpOp, IrBuilder, Module,
    ModuleBuilder, SourceLoc, Type, ValueId, VarId,
};
use bedrock_sdk::{
    CAbi, CArgValue, CExternFn, CType, Diagnostic, EnumLayout, LayoutEngine, LayoutType,
    SourceMap, Span, StructLayout,
};

use crate::ast::{BinOp, EnumDecl, Expr, FnDecl, Item, Stmt, StructDecl, TypeName};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    I64,
    F64,
    Bool,
    Void,
    Str,
    Struct(String),
    Enum(String),
}

impl Ty {
    fn ir_type(&self) -> Type {
        match self {
            Ty::I64 => Type::I64,
            Ty::F64 => Type::F64,
            Ty::Bool => Type::Bool,
            Ty::Void => Type::Void,
            Ty::Str | Ty::Struct(_) | Ty::Enum(_) => Type::Ptr,
        }
    }

    fn is_aggregate(&self) -> bool {
        matches!(self, Ty::Struct(_) | Ty::Enum(_))
    }

    fn mangle(&self) -> String {
        match self {
            Ty::I64 => "i64".into(),
            Ty::F64 => "f64".into(),
            Ty::Bool => "bool".into(),
            Ty::Void => "void".into(),
            Ty::Str => "str".into(),
            Ty::Struct(s) | Ty::Enum(s) => s.clone(),
        }
    }
}

struct StructInfo {
    fields: Vec<(String, Ty)>,
    layout: StructLayout,
    dbg_type: DebugTypeId,
}

struct EnumInfo {
    variants: Vec<(String, Vec<Ty>)>,
    layout: EnumLayout,
}

#[derive(Clone)]
struct FnSig {
    callee: Callee,
    params: Vec<Ty>,
    ret: Ty,
}

enum LocalBinding {
    Scalar(VarId, Ty),
    Slot(ValueId, Ty),
}

struct Lowerer<'a> {
    sm: &'a SourceMap,
    le: LayoutEngine,
    structs: HashMap<String, StructInfo>,
    enums: HashMap<String, EnumInfo>,
    sigs: HashMap<String, FnSig>,
    generics: HashMap<String, FnDecl>,
    pending_monos: Vec<(String, FnDecl, Ty)>,
    printf: CExternFn,
    puts: ExternId,
    blk_seq: u32,
}

impl<'a> Lowerer<'a> {
    fn fresh_block(&mut self, b: &mut IrBuilder<'_>, prefix: &str) -> bedrock_sdk::ir::BlockId {
        let id = self.blk_seq;
        self.blk_seq += 1;
        b.create_block(format!("{prefix}_{id}"))
    }
    fn resolve_type(&self, tn: &TypeName, type_subst: Option<(&str, &Ty)>, sp: Span) -> Result<Ty, Diagnostic> {
        match tn {
            TypeName::I64 => Ok(Ty::I64),
            TypeName::F64 => Ok(Ty::F64),
            TypeName::Bool => Ok(Ty::Bool),
            TypeName::Void => Ok(Ty::Void),
            TypeName::Named(n) => {
                if let Some((tp, concrete)) = type_subst {
                    if n == tp {
                        return Ok(concrete.clone());
                    }
                }
                if self.structs.contains_key(n) {
                    Ok(Ty::Struct(n.clone()))
                } else if self.enums.contains_key(n) {
                    Ok(Ty::Enum(n.clone()))
                } else {
                    Err(Diagnostic::error(format!("unknown type `{n}`")).with_span(sp))
                }
            }
        }
    }

    fn to_layout_type(&self, ty: &Ty, sp: Span) -> Result<LayoutType, Diagnostic> {
        match ty {
            Ty::I64 => Ok(LayoutType::Scalar(Type::I64)),
            Ty::F64 => Ok(LayoutType::Scalar(Type::F64)),
            Ty::Bool => Ok(LayoutType::Scalar(Type::Bool)),
            Ty::Str => Ok(LayoutType::Scalar(Type::Ptr)),
            Ty::Struct(_) | Ty::Enum(_) => Ok(LayoutType::Scalar(Type::Ptr)),
            Ty::Void => Err(Diagnostic::error("`void` cannot be a field type").with_span(sp)),
        }
    }

    fn set_loc(&self, b: &mut IrBuilder<'_>, sp: Span) {
        if let Some(f) = self.sm.file(sp.file_id) {
            let (line, col) = f.line_col(sp.start);
            b.set_loc(SourceLoc::new(f.name.clone(), line as u32, col as u32));
        }
    }

    fn ensure_monomorphized(
        &mut self,
        mb: &mut ModuleBuilder,
        name: &str,
        targ: &Ty,
        sp: Span,
    ) -> Result<FnSig, Diagnostic> {
        let mangled = format!("{name}__{}", targ.mangle());
        if let Some(sig) = self.sigs.get(&mangled) {
            return Ok(sig.clone());
        }
        let decl = self
            .generics
            .get(name)
            .ok_or_else(|| Diagnostic::error(format!("unknown generic function `{name}`")).with_span(sp))?
            .clone();
        let tp = decl.type_param.as_deref().unwrap();
        let mut param_tys = Vec::with_capacity(decl.params.len());
        for (_, ptn) in &decl.params {
            param_tys.push(self.resolve_type(ptn, Some((tp, targ)), decl.span)?);
        }
        let ret_ty = self.resolve_type(&decl.ret, Some((tp, targ)), decl.span)?;
        let fid = mb.declare_func(&mangled, ret_ty.ir_type());
        let sig = FnSig {
            callee: Callee::Func(fid),
            params: param_tys,
            ret: ret_ty,
        };
        self.sigs.insert(mangled.clone(), sig.clone());
        self.pending_monos.push((mangled, decl, targ.clone()));
        Ok(sig)
    }

    fn lower_fn_body(
        &mut self,
        mb: &mut ModuleBuilder,
        fid: FuncId,
        decl: &FnDecl,
        linkonce: bool,
        type_subst: Option<(&str, &Ty)>,
    ) -> Result<(), Diagnostic> {
        let mut param_tys = Vec::with_capacity(decl.params.len());
        for (_, ptn) in &decl.params {
            param_tys.push(self.resolve_type(ptn, type_subst, decl.span)?);
        }
        let ret_ty = self.resolve_type(&decl.ret, type_subst, decl.span)?;
        let is_main = decl.name == "main" && !linkonce;

        let mut locals: HashMap<String, LocalBinding> = HashMap::new();
        let mut b = mb.ir_builder(fid);
        if linkonce {
            b.set_linkonce();
        } else if decl.exported || is_main {
            b.set_exported();
        }
        if let Some(f) = self.sm.file(decl.span.file_id) {
            let (line, col) = f.line_col(decl.span.start);
            b.set_source_loc(Some(SourceLoc::new(f.name.clone(), line as u32, col as u32)));
        }
        self.set_loc(&mut b, decl.span);

        let entry = b.create_and_switch("entry");
        b.seal_block(entry).unwrap();

        for (idx, ((pname, _), pty)) in decl.params.iter().zip(param_tys.iter()).enumerate() {
            let pval = b.add_param(pname, pty.ir_type());
            if pty.is_aggregate() {
                if let Ty::Struct(sname) = pty {
                    let dbg_ptr = b.mb_mut().declare_debug_pointer(
                        format!("{sname}Ptr_{}_{}", decl.name, idx),
                        DebugTypeRef::Named(self.structs[sname].dbg_type),
                    );
                    b.add_debug_var_typed(pname, pval, Some((idx + 1) as u32), dbg_ptr);
                }
                locals.insert(pname.clone(), LocalBinding::Slot(pval, pty.clone()));
            } else {
                let var = b.declare_named_var(pname, pty.ir_type());
                b.def_var(var, pval).unwrap();
                b.add_debug_var(pname, pval, Some((idx + 1) as u32));
                locals.insert(pname.clone(), LocalBinding::Scalar(var, pty.clone()));
            }
        }

        self.lower_stmts(&mut b, &decl.body, &mut locals, &ret_ty, is_main, type_subst)?;

        if !b.is_terminated() {
            if is_main {
                let z = b.iconst(Type::I32, 0);
                b.ret(z);
            } else if ret_ty == Ty::Void {
                b.ret_void();
            } else {
                return Err(Diagnostic::error(format!(
                    "function `{}` may fall through without returning `{ret_ty:?}`",
                    decl.name
                ))
                .with_span(decl.span));
            }
        }
        b.finish()
            .map_err(|e| Diagnostic::error(e.to_string()).with_span(decl.span))?;
        Ok(())
    }

    fn lower_stmts(
        &mut self,
        b: &mut IrBuilder<'_>,
        stmts: &[Stmt],
        locals: &mut HashMap<String, LocalBinding>,
        fn_ret: &Ty,
        is_main: bool,
        type_subst: Option<(&str, &Ty)>,
    ) -> Result<(), Diagnostic> {
        for stmt in stmts {
            if b.is_terminated() {
                break;
            }
            match stmt {
                Stmt::Let {
                    name,
                    ty,
                    init,
                    span,
                } => {
                    self.set_loc(b, *span);
                    let (val, inferred) = self.lower_expr(b, init, locals, type_subst)?;
                    if let Some(ann) = ty {
                        let expected = self.resolve_type(ann, type_subst, *span)?;
                        if expected != inferred {
                            return Err(Diagnostic::error(format!(
                                "type mismatch in `let {name}`: expected `{expected:?}`, got `{inferred:?}`"
                            ))
                            .with_span(*span));
                        }
                    }
                    match &inferred {
                        Ty::Struct(sname) => {
                            let dbg_ty = self.structs[sname].dbg_type;
                            b.add_debug_var_typed(name, val, None, dbg_ty);
                            locals.insert(name.clone(), LocalBinding::Slot(val, inferred));
                        }
                        Ty::Enum(_) => {
                            locals.insert(name.clone(), LocalBinding::Slot(val, inferred));
                        }
                        Ty::Void => {
                            return Err(Diagnostic::error("cannot bind `void` to a variable")
                                .with_span(*span));
                        }
                        _ => {
                            let var = b.declare_named_var(name, inferred.ir_type());
                            b.def_var(var, val).unwrap();
                            b.add_debug_var(name, val, None);
                            locals.insert(name.clone(), LocalBinding::Scalar(var, inferred));
                        }
                    }
                }
                Stmt::Assign {
                    name,
                    field,
                    value,
                    span,
                } => {
                    self.set_loc(b, *span);
                    let (val, vty) = self.lower_expr(b, value, locals, type_subst)?;
                    match field {
                        None => match locals.get(name) {
                            Some(LocalBinding::Scalar(var, lty)) => {
                                if *lty != vty {
                                    return Err(Diagnostic::error(format!(
                                        "cannot assign `{vty:?}` to `{name}` of type `{lty:?}`"
                                    ))
                                    .with_span(*span));
                                }
                                b.def_var(*var, val).unwrap();
                            }
                            Some(LocalBinding::Slot(dst_slot, lty)) => {
                                if *lty != vty {
                                    return Err(Diagnostic::error(format!(
                                        "cannot assign `{vty:?}` to `{name}` of type `{lty:?}`"
                                    ))
                                    .with_span(*span));
                                }
                                match lty {
                                    Ty::Struct(sn) => {
                                        self.le.copy_struct_ir(b, *dst_slot, val, &self.structs[sn].layout);
                                    }
                                    Ty::Enum(en) => {
                                        self.le.copy_enum_ir(b, *dst_slot, val, &self.enums[en].layout);
                                    }
                                    _ => unreachable!(),
                                }
                            }
                            None => {
                                return Err(Diagnostic::error(format!("undefined variable `{name}`"))
                                    .with_span(*span));
                            }
                        },
                        Some(fname) => {
                            let (slot, sname) = match locals.get(name) {
                                Some(LocalBinding::Slot(s, Ty::Struct(sn))) => (*s, sn.clone()),
                                _ => {
                                    return Err(Diagnostic::error(format!(
                                        "`{name}` is not a struct variable"
                                    ))
                                    .with_span(*span));
                                }
                            };
                            let sinfo = &self.structs[&sname];
                            let (fidx, (_, fty)) = sinfo
                                .fields
                                .iter()
                                .enumerate()
                                .find(|(_, (n, _))| n == fname)
                                .ok_or_else(|| {
                                    Diagnostic::error(format!(
                                        "struct `{sname}` has no field `{fname}`"
                                    ))
                                    .with_span(*span)
                                })?;
                            if *fty != vty {
                                return Err(Diagnostic::error(format!(
                                    "field `{sname}.{fname}` expects `{fty:?}`, got `{vty:?}`"
                                ))
                                .with_span(*span));
                            }
                            self.le
                                .store_struct_field_ir(b, slot, &sinfo.layout, fidx, val)
                                .unwrap();
                        }
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    span,
                } => {
                    self.set_loc(b, *span);
                    let (cval, cty) = self.lower_expr(b, cond, locals, type_subst)?;
                    if cty != Ty::Bool {
                        return Err(Diagnostic::error(format!(
                            "`if` condition must be `bool`, got `{cty:?}`"
                        ))
                        .with_span(*span));
                    }
                    let then_bb = self.fresh_block(b, "if_then");
                    let else_bb = self.fresh_block(b, "if_else");
                    let merge_bb = self.fresh_block(b, "if_merge");
                    b.br_if(cval, then_bb, vec![], else_bb, vec![]);

                    b.switch_to_block(then_bb);
                    b.seal_block(then_bb).unwrap();
                    self.lower_stmts(b, then_body, locals, fn_ret, is_main, type_subst)?;
                    let then_falls = !b.is_terminated();
                    if then_falls {
                        b.br(merge_bb, vec![]);
                    }

                    b.switch_to_block(else_bb);
                    b.seal_block(else_bb).unwrap();
                    self.lower_stmts(b, else_body, locals, fn_ret, is_main, type_subst)?;
                    let else_falls = !b.is_terminated();
                    if else_falls {
                        b.br(merge_bb, vec![]);
                    }

                    b.switch_to_block(merge_bb);
                    b.seal_block(merge_bb).unwrap();
                    if !then_falls && !else_falls {
                        b.unreachable();
                    }
                }
                Stmt::While { cond, body, span } => {
                    self.set_loc(b, *span);
                    let hdr = self.fresh_block(b, "while_hdr");
                    let body_bb = self.fresh_block(b, "while_body");
                    let exit_bb = self.fresh_block(b, "while_exit");
                    b.br(hdr, vec![]);

                    b.switch_to_block(hdr);
                    let (cval, cty) = self.lower_expr(b, cond, locals, type_subst)?;
                    if cty != Ty::Bool {
                        return Err(Diagnostic::error(format!(
                            "`while` condition must be `bool`, got `{cty:?}`"
                        ))
                        .with_span(*span));
                    }
                    b.br_if(cval, body_bb, vec![], exit_bb, vec![]);

                    b.switch_to_block(body_bb);
                    b.seal_block(body_bb).unwrap();
                    self.lower_stmts(b, body, locals, fn_ret, is_main, type_subst)?;
                    if !b.is_terminated() {
                        b.br(hdr, vec![]);
                    }

                    b.switch_to_block(exit_bb);
                    b.seal_block(hdr).unwrap();
                    b.seal_block(exit_bb).unwrap();
                }
                Stmt::Match {
                    scrutinee,
                    arms,
                    span,
                } => {
                    self.set_loc(b, *span);
                    let (sval, sty) = self.lower_expr(b, scrutinee, locals, type_subst)?;
                    let Ty::Enum(ename) = sty else {
                        return Err(Diagnostic::error(format!(
                            "`match` requires an enum value, got `{sty:?}`"
                        ))
                        .with_span(*span));
                    };
                    let einfo_variants = self.enums[&ename].variants.clone();
                    let elayout = self.enums[&ename].layout.clone();

                    let tag = self.le.load_enum_tag_ir(b, sval, &elayout);
                    let default_bb = self.fresh_block(b, "match_trap");
                    let merge_bb = self.fresh_block(b, "match_merge");

                    let mut arm_bbs = Vec::with_capacity(arms.len());
                    let mut cases = Vec::with_capacity(arms.len());
                    for arm in arms {
                        let vidx = einfo_variants
                            .iter()
                            .position(|(vn, _)| vn == &arm.variant)
                            .ok_or_else(|| {
                                Diagnostic::error(format!(
                                    "enum `{ename}` has no variant `{}`",
                                    arm.variant
                                ))
                                .with_span(arm.span)
                            })?;
                        let abb = self.fresh_block(b, &format!("arm_{}", arm.variant));
                        arm_bbs.push((abb, vidx));
                        cases.push((vidx as i64, abb));
                    }
                    b.switch(tag, default_bb, cases);

                    b.switch_to_block(default_bb);
                    b.seal_block(default_bb).unwrap();
                    b.trap(format!("non-exhaustive match on enum `{ename}`"));

                    let mut any_falls = false;
                    for (arm, (abb, vidx)) in arms.iter().zip(arm_bbs) {
                        b.switch_to_block(abb);
                        b.seal_block(abb).unwrap();
                        let payload_tys = &einfo_variants[vidx].1;
                        if arm.bindings.len() != payload_tys.len() {
                            return Err(Diagnostic::error(format!(
                                "variant `{ename}::{}` expects {} binding(s), got {}",
                                arm.variant,
                                payload_tys.len(),
                                arm.bindings.len()
                            ))
                            .with_span(arm.span));
                        }
                        let mut saved = Vec::new();
                        for (fidx, (bname, bty)) in
                            arm.bindings.iter().zip(payload_tys.iter()).enumerate()
                        {
                            let val = self
                                .le
                                .load_enum_field_ir(b, sval, &elayout, vidx, fidx)
                                .unwrap();
                            let var = b.declare_named_var(bname, bty.ir_type());
                            b.def_var(var, val).unwrap();
                            b.add_debug_var(bname, val, None);
                            let prev = locals.insert(
                                bname.clone(),
                                LocalBinding::Scalar(var, bty.clone()),
                            );
                            saved.push((bname.clone(), prev));
                        }
                        self.lower_stmts(b, &arm.body, locals, fn_ret, is_main, type_subst)?;
                        for (bname, prev) in saved {
                            match prev {
                                Some(old) => {
                                    locals.insert(bname, old);
                                }
                                None => {
                                    locals.remove(&bname);
                                }
                            }
                        }
                        if !b.is_terminated() {
                            any_falls = true;
                            b.br(merge_bb, vec![]);
                        }
                    }

                    b.switch_to_block(merge_bb);
                    b.seal_block(merge_bb).unwrap();
                    if !any_falls {
                        b.unreachable();
                    }
                }
                Stmt::Return { value, span } => {
                    self.set_loc(b, *span);
                    match value {
                        None => {
                            if is_main {
                                let z = b.iconst(Type::I32, 0);
                                b.ret(z);
                            } else if *fn_ret == Ty::Void {
                                b.ret_void();
                            } else {
                                return Err(Diagnostic::error(format!(
                                    "expected return value of type `{fn_ret:?}`"
                                ))
                                .with_span(*span));
                            }
                        }
                        Some(expr) => {
                            let (val, ty) = self.lower_expr(b, expr, locals, type_subst)?;
                            if ty != *fn_ret {
                                return Err(Diagnostic::error(format!(
                                    "return type mismatch: expected `{fn_ret:?}`, got `{ty:?}`"
                                ))
                                .with_span(*span));
                            }
                            if is_main && *fn_ret == Ty::I64 {
                                let rc = b.trunc(Type::I32, val);
                                b.ret(rc);
                            } else {
                                b.ret(val);
                            }
                        }
                    }
                }
                Stmt::Expr { expr, span } => {
                    self.set_loc(b, *span);
                    let _ = self.lower_expr(b, expr, locals, type_subst)?;
                }
            }
        }
        Ok(())
    }

    fn lower_expr(
        &mut self,
        b: &mut IrBuilder<'_>,
        expr: &Expr,
        locals: &HashMap<String, LocalBinding>,
        type_subst: Option<(&str, &Ty)>,
    ) -> Result<(ValueId, Ty), Diagnostic> {
        match expr {
            Expr::Int(v, sp) => {
                self.set_loc(b, *sp);
                Ok((b.iconst(Type::I64, *v), Ty::I64))
            }
            Expr::Float(v, sp) => {
                self.set_loc(b, *sp);
                Ok((b.fconst(Type::F64, *v), Ty::F64))
            }
            Expr::Bool(v, sp) => {
                self.set_loc(b, *sp);
                Ok((b.bool_const(*v), Ty::Bool))
            }
            Expr::Str(s, sp) => {
                self.set_loc(b, *sp);
                let did = b.intern_cstr("str", s);
                Ok((b.data_addr(did), Ty::Str))
            }
            Expr::Var(name, sp) => {
                self.set_loc(b, *sp);
                match locals.get(name) {
                    Some(LocalBinding::Scalar(var, ty)) => Ok((b.use_var(*var).unwrap(), ty.clone())),
                    Some(LocalBinding::Slot(ptr, ty)) => Ok((*ptr, ty.clone())),
                    None => {
                        Err(Diagnostic::error(format!("undefined variable `{name}`")).with_span(*sp))
                    }
                }
            }
            Expr::Neg(inner, sp) => {
                let (v, ty) = self.lower_expr(b, inner, locals, type_subst)?;
                self.set_loc(b, *sp);
                match ty {
                    Ty::I64 => {
                        let z = b.iconst(Type::I64, 0);
                        Ok((b.sub(z, v), Ty::I64))
                    }
                    Ty::F64 => Ok((b.fneg(v), Ty::F64)),
                    _ => Err(Diagnostic::error(format!("cannot negate `{ty:?}`")).with_span(*sp)),
                }
            }
            Expr::Bin(op, lhs, rhs, sp) => {
                let (lv, lt) = self.lower_expr(b, lhs, locals, type_subst)?;
                let (rv, rt) = self.lower_expr(b, rhs, locals, type_subst)?;
                self.set_loc(b, *sp);
                if lt != rt {
                    return Err(Diagnostic::error(format!(
                        "binary operator `{op:?}` type mismatch: `{lt:?}` vs `{rt:?}`"
                    ))
                    .with_span(*sp));
                }
                match lt {
                    Ty::I64 => match op {
                        BinOp::Add => Ok((b.add(lv, rv), Ty::I64)),
                        BinOp::Sub => Ok((b.sub(lv, rv), Ty::I64)),
                        BinOp::Mul => Ok((b.mul(lv, rv), Ty::I64)),
                        BinOp::Div => {
                            // Safe checked signed division: guard BOTH divisor == 0 AND i64::MIN / -1!
                            let zero = b.iconst(Type::I64, 0);
                            let is_zero = b.icmp(IcmpOp::Eq, rv, zero);
                            let min = b.iconst(Type::I64, i64::MIN);
                            let neg1 = b.iconst(Type::I64, -1);
                            let is_min = b.icmp(IcmpOp::Eq, lv, min);
                            let is_neg1 = b.icmp(IcmpOp::Eq, rv, neg1);
                            let is_ovf = b.and(is_min, is_neg1);
                            let bad = b.or(is_zero, is_ovf);
                            b.trap_if(bad, "division by zero or signed i64 overflow");
                            Ok((b.sdiv(lv, rv), Ty::I64))
                        }
                        BinOp::Lt => Ok((b.icmp(IcmpOp::Slt, lv, rv), Ty::Bool)),
                        BinOp::Le => Ok((b.icmp(IcmpOp::Sle, lv, rv), Ty::Bool)),
                        BinOp::Gt => Ok((b.icmp(IcmpOp::Sgt, lv, rv), Ty::Bool)),
                        BinOp::Ge => Ok((b.icmp(IcmpOp::Sge, lv, rv), Ty::Bool)),
                        BinOp::Eq => Ok((b.icmp(IcmpOp::Eq, lv, rv), Ty::Bool)),
                        BinOp::Ne => Ok((b.icmp(IcmpOp::Ne, lv, rv), Ty::Bool)),
                    },
                    Ty::F64 => match op {
                        BinOp::Add => Ok((b.fadd(lv, rv), Ty::F64)),
                        BinOp::Sub => Ok((b.fsub(lv, rv), Ty::F64)),
                        BinOp::Mul => Ok((b.fmul(lv, rv), Ty::F64)),
                        BinOp::Div => Ok((b.fdiv(lv, rv), Ty::F64)),
                        BinOp::Lt => Ok((b.fcmp(FcmpOp::Lt, lv, rv), Ty::Bool)),
                        BinOp::Le => Ok((b.fcmp(FcmpOp::Le, lv, rv), Ty::Bool)),
                        BinOp::Gt => Ok((b.fcmp(FcmpOp::Gt, lv, rv), Ty::Bool)),
                        BinOp::Ge => Ok((b.fcmp(FcmpOp::Ge, lv, rv), Ty::Bool)),
                        BinOp::Eq => Ok((b.fcmp(FcmpOp::Eq, lv, rv), Ty::Bool)),
                        BinOp::Ne => Ok((b.fcmp(FcmpOp::Ne, lv, rv), Ty::Bool)),
                    },
                    _ => Err(Diagnostic::error(format!(
                        "operator `{op:?}` unsupported for `{lt:?}`"
                    ))
                    .with_span(*sp)),
                }
            }
            Expr::StructLit { name, fields, span } => {
                self.set_loc(b, *span);
                let (sfields, slayout) = {
                    let sinfo = self.structs.get(name).ok_or_else(|| {
                        Diagnostic::error(format!("unknown struct `{name}`")).with_span(*span)
                    })?;
                    (sinfo.fields.clone(), sinfo.layout.clone())
                };
                if fields.len() != sfields.len() {
                    return Err(Diagnostic::error(format!(
                        "struct `{name}` expects {} fields, got {}",
                        sfields.len(),
                        fields.len()
                    ))
                    .with_span(*span));
                }
                let slot = self.le.alloc_struct_ir(b, &slayout);
                for (fname, fexpr) in fields {
                    let (fidx, (_, fty)) = sfields
                        .iter()
                        .enumerate()
                        .find(|(_, (n, _))| n == fname)
                        .ok_or_else(|| {
                            Diagnostic::error(format!("struct `{name}` has no field `{fname}`"))
                                .with_span(*span)
                        })?;
                    let (val, vty) = self.lower_expr(b, fexpr, locals, type_subst)?;
                    if vty != *fty {
                        return Err(Diagnostic::error(format!(
                            "field `{name}.{fname}` expects `{fty:?}`, got `{vty:?}`"
                        ))
                        .with_span(*span));
                    }
                    self.le.store_struct_field_ir(b, slot, &slayout, fidx, val).unwrap();
                }
                Ok((slot, Ty::Struct(name.clone())))
            }
            Expr::EnumLit {
                enum_name,
                variant,
                args,
                span,
            } => {
                self.set_loc(b, *span);
                let (variants, elayout) = {
                    let einfo = self.enums.get(enum_name).ok_or_else(|| {
                        Diagnostic::error(format!("unknown enum `{enum_name}`")).with_span(*span)
                    })?;
                    (einfo.variants.clone(), einfo.layout.clone())
                };
                let (vidx, (_, payload_tys)) = variants
                    .iter()
                    .enumerate()
                    .find(|(_, (vn, _))| vn == variant)
                    .ok_or_else(|| {
                        Diagnostic::error(format!(
                            "enum `{enum_name}` has no variant `{variant}`"
                        ))
                        .with_span(*span)
                    })?;
                if args.len() != payload_tys.len() {
                    return Err(Diagnostic::error(format!(
                        "`{enum_name}::{variant}` expects {} arg(s), got {}",
                        payload_tys.len(),
                        args.len()
                    ))
                    .with_span(*span));
                }
                let slot = self.le.alloc_enum_ir(b, &elayout);
                self.le.store_enum_tag_ir(b, slot, &elayout, vidx).unwrap();
                for (fidx, (aexpr, pty)) in args.iter().zip(payload_tys.iter()).enumerate() {
                    let (val, vty) = self.lower_expr(b, aexpr, locals, type_subst)?;
                    if vty != *pty {
                        return Err(Diagnostic::error(format!(
                            "`{enum_name}::{variant}` arg #{fidx} expects `{pty:?}`, got `{vty:?}`"
                        ))
                        .with_span(*span));
                    }
                    self.le
                        .store_enum_field_ir(b, slot, &elayout, vidx, fidx, val)
                        .unwrap();
                }
                Ok((slot, Ty::Enum(enum_name.clone())))
            }
            Expr::Field { base, field, span } => {
                let (bval, bty) = self.lower_expr(b, base, locals, type_subst)?;
                self.set_loc(b, *span);
                let Ty::Struct(sname) = bty else {
                    return Err(Diagnostic::error(format!(
                        "field access `.{field}` requires struct, got `{bty:?}`"
                    ))
                    .with_span(*span));
                };
                let sinfo = &self.structs[&sname];
                let (fidx, (_, fty)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _))| n == field)
                    .ok_or_else(|| {
                        Diagnostic::error(format!("struct `{sname}` has no field `{field}`"))
                            .with_span(*span)
                    })?;
                let v = self.le.load_struct_field_ir(b, bval, &sinfo.layout, fidx).unwrap();
                Ok((v, fty.clone()))
            }
            Expr::Call {
                name,
                type_arg,
                args,
                span,
            } => {
                let mut evals = Vec::with_capacity(args.len());
                for a in args {
                    evals.push(self.lower_expr(b, a, locals, type_subst)?);
                }
                self.set_loc(b, *span);
                match name.as_str() {
                    "print_i64" if evals.len() == 1 && evals[0].1 == Ty::I64 => {
                        let fmt = b.intern_cstr("fmt_i64", "%lld\n");
                        let fp = b.data_addr(fmt);
                        self.printf.emit_call_variadic(
                            b,
                            &[CArgValue::Scalar(fp)],
                            &[(CType::I64, CArgValue::Scalar(evals[0].0))],
                            None,
                        );
                        Ok((b.iconst(Type::I64, 0), Ty::Void))
                    }
                    "print_f64" if evals.len() == 1 && evals[0].1 == Ty::F64 => {
                        let fmt = b.intern_cstr("fmt_f64", "%.2f\n");
                        let fp = b.data_addr(fmt);
                        self.printf.emit_call_variadic(
                            b,
                            &[CArgValue::Scalar(fp)],
                            &[(CType::F64, CArgValue::Scalar(evals[0].0))],
                            None,
                        );
                        Ok((b.iconst(Type::I64, 0), Ty::Void))
                    }
                    "println" if evals.len() == 1 && evals[0].1 == Ty::Str => {
                        b.call(self.puts, vec![evals[0].0]);
                        Ok((b.iconst(Type::I64, 0), Ty::Void))
                    }
                    _ => {
                        let sig = if let Some(targ_tn) = type_arg {
                            let concrete = self.resolve_type(targ_tn, type_subst, *span)?;
                            self.ensure_monomorphized(b.mb_mut(), name, &concrete, *span)?
                        } else {
                            self.sigs.get(name).cloned().ok_or_else(|| {
                                Diagnostic::error(format!("unknown function `{name}`"))
                                    .with_span(*span)
                            })?
                        };
                        if evals.len() != sig.params.len() {
                            return Err(Diagnostic::error(format!(
                                "call `{name}` expects {} args, got {}",
                                sig.params.len(),
                                evals.len()
                            ))
                            .with_span(*span));
                        }
                        let mut arg_ids = Vec::with_capacity(evals.len());
                        for (i, ((av, at), want)) in
                            evals.into_iter().zip(sig.params.iter()).enumerate()
                        {
                            if at != *want {
                                return Err(Diagnostic::error(format!(
                                    "call `{name}` arg #{i} expects `{want:?}`, got `{at:?}`"
                                ))
                                .with_span(*span));
                            }
                            arg_ids.push(av);
                        }
                        let res = b.call(sig.callee, arg_ids);
                        let rv = res.unwrap_or_else(|| b.iconst(Type::I64, 0));
                        Ok((rv, sig.ret))
                    }
                }
            }
        }
    }
}

pub fn compile_items(sm: &SourceMap, items: &[Item]) -> Result<Module, Diagnostic> {
    let mut mb = ModuleBuilder::new();
    let le = LayoutEngine::host();
    let printf = CExternFn::declare_variadic(
        &mut mb,
        "printf",
        "printf",
        &[CType::Ptr],
        Some(&CType::I32),
        CAbi::host(),
    );
    let puts = mb.declare_extern("puts", vec![Type::Ptr], Type::I32);

    let mut lowerer = Lowerer {
        sm,
        le,
        structs: HashMap::new(),
        enums: HashMap::new(),
        sigs: HashMap::new(),
        generics: HashMap::new(),
        pending_monos: Vec::new(),
        printf,
        puts,
        blk_seq: 0,
    };

    // Pass 1: register structs (layout + composite DWARF debug type) & enums
    let struct_decls: Vec<&StructDecl> = items
        .iter()
        .filter_map(|it| match it {
            Item::Struct(s) => Some(s),
            _ => None,
        })
        .collect();
    for s in &struct_decls {
        // Pre-insert placeholder so cross-references resolve
        lowerer.structs.insert(
            s.name.clone(),
            StructInfo {
                fields: Vec::new(),
                layout: StructLayout {
                    size: 0,
                    align: 1,
                    fields: Vec::new(),
                },
                dbg_type: bedrock_sdk::ir::DebugTypeId(0),
            },
        );
    }
    for s in &struct_decls {
        let mut rfields = Vec::with_capacity(s.fields.len());
        let mut lfields = Vec::with_capacity(s.fields.len());
        for (fname, ftn) in &s.fields {
            let fty = lowerer.resolve_type(ftn, None, s.span)?;
            lfields.push(lowerer.to_layout_type(&fty, s.span)?);
            rfields.push((fname.clone(), fty));
        }
        let layout = lowerer
            .le
            .struct_layout(&lfields)
            .map_err(|e| Diagnostic::error(e.to_string()).with_span(s.span))?;
        let dbg_fields: Vec<(&str, DebugTypeRef)> = rfields
            .iter()
            .map(|(fnm, fty)| (fnm.as_str(), DebugTypeRef::Primitive(fty.ir_type())))
            .collect();
        let dbg_type = lowerer
            .le
            .declare_struct_debug_type(&mut mb, &s.name, &layout, &dbg_fields);
        lowerer.structs.insert(
            s.name.clone(),
            StructInfo {
                fields: rfields,
                layout,
                dbg_type,
            },
        );
    }

    let enum_decls: Vec<&EnumDecl> = items
        .iter()
        .filter_map(|it| match it {
            Item::Enum(e) => Some(e),
            _ => None,
        })
        .collect();
    for e in &enum_decls {
        let mut rvars = Vec::with_capacity(e.variants.len());
        let mut lvars = Vec::with_capacity(e.variants.len());
        for v in &e.variants {
            let mut ptys = Vec::with_capacity(v.payload.len());
            let mut lptys = Vec::with_capacity(v.payload.len());
            for ptn in &v.payload {
                let pty = lowerer.resolve_type(ptn, None, e.span)?;
                lptys.push(lowerer.to_layout_type(&pty, e.span)?);
                ptys.push(pty);
            }
            rvars.push((v.name.clone(), ptys));
            lvars.push(lptys);
        }
        let layout = lowerer
            .le
            .enum_layout(None, &lvars)
            .map_err(|err| Diagnostic::error(err.to_string()).with_span(e.span))?;
        lowerer
            .enums
            .insert(e.name.clone(), EnumInfo { variants: rvars, layout });
    }

    // Pass 2: declare externs, concrete functions, and record generic templates
    let mut concrete_fns: Vec<(FuncId, &FnDecl)> = Vec::new();
    for it in items {
        match it {
            Item::Extern(ext) => {
                let mut ptys = Vec::with_capacity(ext.params.len());
                let mut ir_ptys = Vec::with_capacity(ext.params.len());
                for (_, ptn) in &ext.params {
                    let t = lowerer.resolve_type(ptn, None, ext.span)?;
                    ir_ptys.push(t.ir_type());
                    ptys.push(t);
                }
                let ret = lowerer.resolve_type(&ext.ret, None, ext.span)?;
                let eid = mb.declare_extern(&ext.name, ir_ptys, ret.ir_type());
                lowerer.sigs.insert(
                    ext.name.clone(),
                    FnSig {
                        callee: Callee::Extern(eid),
                        params: ptys,
                        ret,
                    },
                );
            }
            Item::Fn(f) => {
                if f.type_param.is_some() {
                    lowerer.generics.insert(f.name.clone(), f.clone());
                } else {
                    let mut ptys = Vec::with_capacity(f.params.len());
                    for (_, ptn) in &f.params {
                        ptys.push(lowerer.resolve_type(ptn, None, f.span)?);
                    }
                    let ret = lowerer.resolve_type(&f.ret, None, f.span)?;
                    let ir_ret = if f.name == "main" {
                        Type::I32
                    } else {
                        ret.ir_type()
                    };
                    let fid = mb.declare_func(&f.name, ir_ret);
                    lowerer.sigs.insert(
                        f.name.clone(),
                        FnSig {
                            callee: Callee::Func(fid),
                            params: ptys,
                            ret,
                        },
                    );
                    concrete_fns.push((fid, f));
                }
            }
            Item::Struct(_) | Item::Enum(_) => {}
        }
    }

    // Pass 3: lower concrete function bodies
    for (fid, decl) in concrete_fns {
        lowerer.lower_fn_body(&mut mb, fid, decl, false, None)?;
    }

    // Pass 4: lower all monomorphized generic instantiations with `linkonce` linkage
    let mut cursor = 0;
    while cursor < lowerer.pending_monos.len() {
        let (mangled, decl, targ) = lowerer.pending_monos[cursor].clone();
        cursor += 1;
        let Callee::Func(fid) = lowerer.sigs[&mangled].callee else {
            unreachable!()
        };
        let tp = decl.type_param.as_deref().unwrap();
        lowerer.lower_fn_body(&mut mb, fid, &decl, true, Some((tp, &targ)))?;
    }

    Ok(mb.finish())
}
