use crate::ir::{
    AtomicRmwOp, BranchHint, FcmpOp, FloatBinOp, FloatUnaryOp, FnLinkage, HalfConvertOp, IcmpOp,
    IntBinOp, IntFlags, LoopHint, OverflowOp, ParamAttr, SourceLoc, StreamElem, Type,
};

use super::lexer::{suggest_closest, TokKind, DISCARD_DST, KNOWN_OPCODES};
use super::raw::{ParsedFuncRaw, RawBlock, RawDebugVar, RawInst, RawTarget, RawTerm};
use super::{ParseError, Parser, TextLoc};

type ParsedTerm = (
    RawTerm,
    Option<SourceLoc>,
    Option<LoopHint>,
    Option<BranchHint>,
    TextLoc,
);

impl Parser {
    pub(super) fn parse_raw_func(
        &mut self,
        linkage: FnLinkage,
        is_tail: bool,
    ) -> Result<ParsedFuncRaw, ParseError> {
        let (name, fn_line, fn_col) = self.expect_global()?;
        let effective_linkage = if name == "main" {
            FnLinkage::Export
        } else {
            linkage
        };
        self.expect(&TokKind::LParen)?;
        let mut params = Vec::new();
        let mut param_attrs = Vec::new();
        if self.peek().kind != TokKind::RParen {
            loop {
                let (pname, _, _) = self.expect_local()?;
                self.expect(&TokKind::Colon)?;
                let pty = self.parse_type()?;
                let attr = self.parse_opt_param_attr()?;
                params.push((pname, pty));
                param_attrs.push(attr);
                if self.peek().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        self.expect(&TokKind::Arrow)?;
        let rets = self.parse_ret_types()?;
        let attrs = self.parse_opt_fn_attrs()?;
        let source_loc = self.parse_opt_loc()?;
        self.expect(&TokKind::LBrace)?;

        let mut debug_vars = Vec::new();
        while matches!(&self.peek().kind, TokKind::Ident(s) if s == "dbg_var")
            && matches!(&self.peek_at(1).kind, TokKind::Str(_))
        {
            let tok = self.bump();
            let vname_bytes = self.expect_str()?;
            let vname = String::from_utf8(vname_bytes)
                .map_err(|_| self.err("invalid UTF-8 in dbg_var name"))?;
            self.expect(&TokKind::Eq)?;
            let (val, _, _) = self.expect_local()?;
            let dbg_type = if self.peek().kind == TokKind::Colon {
                self.bump();
                let (tname, tl, tc) = self.expect_global()?;
                let &tid = self.debug_type_names.get(&tname).ok_or_else(|| {
                    ParseError::new(tl, tc, format!("unknown dbg_type `@{tname}`")).with_hint(
                        "declare `dbg_type @Name = ...` at module top-level before referencing it",
                    )
                })?;
                Some(tid)
            } else {
                None
            };
            let arg_index = if matches!(&self.peek().kind, TokKind::Ident(s) if s == "arg") {
                self.bump();
                Some(self.expect_u32("dbg_var arg index")?)
            } else {
                None
            };
            let loc = self.parse_opt_loc()?;
            debug_vars.push(RawDebugVar {
                name: vname,
                value: val,
                dbg_type,
                arg_index,
                loc,
                line: tok.line,
                col: tok.col,
            });
        }

        let mut blocks = Vec::new();
        while !matches!(self.peek().kind, TokKind::RBrace | TokKind::Eof) {
            let start_pos = self.pos;
            match self.parse_raw_block() {
                Ok(block) => blocks.push(block),
                Err(err) => {
                    self.errors.push(err);
                    if self.pos == start_pos {
                        self.bump();
                    }
                    self.sync_to_next_block_or_rbrace();
                }
            }
        }
        if self.peek().kind == TokKind::RBrace {
            self.bump();
        } else {
            self.errors
                .push(self.err(format!("missing closing `}}` for function `@{name}`")));
        }

        let param_attrs = if param_attrs.iter().any(|a| a.is_some()) {
            param_attrs
        } else {
            Vec::new()
        };

        let loc = TextLoc::with_len(fn_line, fn_col, name.chars().count() + 1);
        Ok(ParsedFuncRaw {
            name,
            linkage: effective_linkage,
            is_tail,
            source_loc,
            params,
            param_attrs,
            rets,
            attrs,
            debug_vars,
            blocks,
            loc,
        })
    }

    fn parse_inline_asm(
        &mut self,
        dsts: Vec<String>,
        line: usize,
        col: usize,
    ) -> Result<RawInst, ParseError> {
        let mut side_effects = false;
        let mut align_stack = false;
        let mut intel_dialect = false;
        loop {
            match &self.peek().kind {
                TokKind::Ident(s) if s == "sideeffect" => {
                    self.bump();
                    side_effects = true;
                }
                TokKind::Ident(s) if s == "alignstack" => {
                    self.bump();
                    align_stack = true;
                }
                TokKind::Ident(s) if s == "inteldialect" => {
                    self.bump();
                    intel_dialect = true;
                }
                _ => break,
            }
        }
        let tpl_bytes = self.expect_str()?;
        let template = String::from_utf8(tpl_bytes)
            .map_err(|_| self.err("invalid UTF-8 in inline asm template"))?;
        self.expect(&TokKind::Comma)?;
        let cons_bytes = self.expect_str()?;
        let constraints = String::from_utf8(cons_bytes)
            .map_err(|_| self.err("invalid UTF-8 in inline asm constraints"))?;
        let args = self.parse_arg_list()?;
        let ret_tys = if self.peek().kind == TokKind::Arrow {
            self.bump();
            self.parse_ret_types()?
        } else {
            Vec::new()
        };
        Ok(RawInst::InlineAsm {
            dsts,
            template,
            constraints,
            args,
            ret_tys,
            side_effects,
            align_stack,
            intel_dialect,
            line,
            col,
        })
    }

    fn parse_block_step(
        &mut self,
        block_name: &str,
        insts: &mut Vec<(RawInst, Option<SourceLoc>, TextLoc)>,
    ) -> Result<Option<ParsedTerm>, ParseError> {
        if matches!(self.peek().kind, TokKind::Local(_)) {
            let tok = self.bump();
            let TokKind::Local(first_dst) = tok.kind else {
                unreachable!()
            };
            let mut dsts = vec![first_dst];
            while self.peek().kind == TokKind::Comma {
                self.bump();
                dsts.push(self.expect_dst_local()?.0);
            }
            self.expect(&TokKind::Eq)?;
            let raw_inst = self.parse_value_inst(dsts, tok.line, tok.col)?;
            let span = self.span_from(tok.line, tok.col);
            let loc = self.parse_opt_loc()?;
            insts.push((raw_inst, loc, span));
            return Ok(None);
        }
        if matches!(&self.peek().kind, TokKind::Ident(kw) if kw == "_")
            && matches!(self.peek_at(1).kind, TokKind::Eq | TokKind::Comma)
        {
            let tok = self.bump();
            let mut dsts = vec![DISCARD_DST.to_string()];
            while self.peek().kind == TokKind::Comma {
                self.bump();
                dsts.push(self.expect_dst_local()?.0);
            }
            self.expect(&TokKind::Eq)?;
            let raw_inst = self.parse_value_inst(dsts, tok.line, tok.col)?;
            let span = self.span_from(tok.line, tok.col);
            let loc = self.parse_opt_loc()?;
            insts.push((raw_inst, loc, span));
            return Ok(None);
        }
        match self.peek().kind.clone() {
            TokKind::Ident(kw) => match kw.as_str() {
                "store" => {
                    let tok = self.bump();
                    let ty = self.parse_type()?;
                    let (addr, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (val, _, _) = self.expect_local()?;
                    let attrs = self.parse_mem_attrs()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::Store { ty, addr, val, attrs, line: tok.line, col: tok.col },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "memcpy" => {
                    let tok = self.bump();
                    let (dst, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (src, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (len, _, _) = self.expect_local()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::Memcpy { dst, src, len, line: tok.line, col: tok.col },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "memmove" => {
                    let tok = self.bump();
                    let (dst, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (src, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (len, _, _) = self.expect_local()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::Memmove { dst, src, len, line: tok.line, col: tok.col },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "memset" => {
                    let tok = self.bump();
                    let (dst, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (val, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (len, _, _) = self.expect_local()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::Memset { dst, val, len, line: tok.line, col: tok.col },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "atomic_store" => {
                    let tok = self.bump();
                    let ty = self.parse_type()?;
                    let (addr, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (val, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let order = self.parse_mem_order()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::AtomicStore {
                            ty,
                            addr,
                            val,
                            order,
                            line: tok.line,
                            col: tok.col,
                        },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "fence" => {
                    let tok = self.bump();
                    let order = self.parse_mem_order()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((RawInst::Fence { order }, loc, span));
                    Ok(None)
                }
                "soa_store" => {
                    let tok = self.bump();
                    let (schema_field, _, _) = self.expect_global()?;
                    let (table, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (index, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (val, _, _) = self.expect_local()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::SoaStore {
                            schema_field,
                            table,
                            index,
                            val,
                            line: tok.line,
                            col: tok.col,
                        },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "soa_free" => {
                    let tok = self.bump();
                    let (table, _, _) = self.expect_local()?;
                    let deallocator = if matches!(self.peek().kind, TokKind::Comma) {
                        self.bump();
                        let (d, _, _) = self.expect_local()?;
                        Some(d)
                    } else {
                        None
                    };
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::SoaFree {
                            table,
                            deallocator,
                            line: tok.line,
                            col: tok.col,
                        },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "region_exit" => {
                    let tok = self.bump();
                    let (region, _, _) = self.expect_local()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::RegionExit {
                            region,
                            line: tok.line,
                            col: tok.col,
                        },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "call" => {
                    let tok = self.bump();
                    let (callee, _, _) = self.expect_global()?;
                    let (args, arg_attrs) = self.parse_call_arg_list()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::Call {
                            dsts: Vec::new(),
                            callee,
                            args,
                            arg_attrs,
                            line: tok.line,
                            col: tok.col,
                        },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "call_indirect" => {
                    let tok = self.bump();
                    let raw_inst = self.parse_call_indirect(Vec::new(), tok.line, tok.col)?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((raw_inst, loc, span));
                    Ok(None)
                }
                "trap_if" => {
                    let tok = self.bump();
                    let (cond, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let msg_bytes = self.expect_str()?;
                    let message = String::from_utf8(msg_bytes)
                        .map_err(|_| self.err("invalid UTF-8 in trap_if message"))?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::TrapIf {
                            cond,
                            message,
                            loc: loc.clone(),
                            line: tok.line,
                            col: tok.col,
                        },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "assume" => {
                    let tok = self.bump();
                    let (cond, _, _) = self.expect_local()?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((
                        RawInst::Assume {
                            cond,
                            line: tok.line,
                            col: tok.col,
                        },
                        loc,
                        span,
                    ));
                    Ok(None)
                }
                "asm" => {
                    let tok = self.bump();
                    let raw_inst = self.parse_inline_asm(Vec::new(), tok.line, tok.col)?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    insts.push((raw_inst, loc, span));
                    Ok(None)
                }
                "trap" => {
                    let tok = self.bump();
                    let msg_bytes = self.expect_str()?;
                    let message = String::from_utf8(msg_bytes)
                        .map_err(|_| self.err("invalid UTF-8 in trap message"))?;
                    let span = self.span_from(tok.line, tok.col);
                    let loc = self.parse_opt_loc()?;
                    Ok(Some((
                        RawTerm::Trap {
                            message,
                            loc: loc.clone(),
                        },
                        loc,
                        None,
                        None,
                        span,
                    )))
                }
                "unreachable" => {
                    let tok = self.bump();
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((RawTerm::Unreachable, term_loc, None, None, span)))
                }
                "br" => {
                    let tok = self.bump();
                    let target = self.parse_raw_target()?;
                    let (loop_hint, branch_hint) = self.parse_opt_branch_attrs(false)?;
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((
                        RawTerm::Br(target),
                        term_loc,
                        loop_hint,
                        branch_hint,
                        span,
                    )))
                }
                "br_if" => {
                    let tok = self.bump();
                    let (cond, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let then_target = self.parse_raw_target()?;
                    self.expect(&TokKind::Comma)?;
                    let else_target = self.parse_raw_target()?;
                    let (loop_hint, branch_hint) = self.parse_opt_branch_attrs(true)?;
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((
                        RawTerm::BrIf {
                            cond,
                            then_target,
                            else_target,
                            line: tok.line,
                            col: tok.col,
                        },
                        term_loc,
                        loop_hint,
                        branch_hint,
                        span,
                    )))
                }
                "switch" => {
                    let tok = self.bump();
                    let (scrutinee, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (def_kw, dl, dc) = self.expect_ident()?;
                    if def_kw != "default" {
                        return Err(ParseError::new(
                            dl,
                            dc,
                            format!("expected `default` in `switch`, got `{def_kw}`"),
                        )
                        .with_len(def_kw.chars().count())
                        .with_hint(
                            "syntax: `switch %val, default def_bb(), [0 => b0(), 1 => b1()]`",
                        ));
                    }
                    let default = self.parse_raw_target()?;
                    self.expect(&TokKind::Comma)?;
                    self.expect(&TokKind::LBracket)?;
                    let mut cases = Vec::new();
                    while self.peek().kind != TokKind::RBracket {
                        let val = self.expect_int()?;
                        self.expect(&TokKind::FatArrow)?;
                        let target = self.parse_raw_target()?;
                        cases.push((val, target));
                        if self.peek().kind == TokKind::Comma {
                            self.bump();
                            if self.peek().kind == TokKind::RBracket {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokKind::RBracket)?;
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((
                        RawTerm::Switch {
                            scrutinee,
                            default,
                            cases,
                            line: tok.line,
                            col: tok.col,
                        },
                        term_loc,
                        None,
                        None,
                        span,
                    )))
                }
                "ret" => {
                    let tok = self.bump();
                    let mut vals = Vec::new();
                    if matches!(self.peek().kind, TokKind::Local(_)) {
                        vals.push(self.expect_local()?.0);
                        while self.peek().kind == TokKind::Comma {
                            self.bump();
                            vals.push(self.expect_local()?.0);
                        }
                    }
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((
                        RawTerm::Ret { vals, line: tok.line, col: tok.col },
                        term_loc,
                        None,
                        None,
                        span,
                    )))
                }
                "tail_call" => {
                    let tok = self.bump();
                    let (callee, _, _) = self.expect_global()?;
                    let args = self.parse_arg_list()?;
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((
                        RawTerm::TailCall { callee, args, line: tok.line, col: tok.col },
                        term_loc,
                        None,
                        None,
                        span,
                    )))
                }
                "tail_call_indirect" => {
                    let tok = self.bump();
                    let (callee_ptr, _, _) = self.expect_local()?;
                    let args = self.parse_arg_list()?;
                    self.expect(&TokKind::Colon)?;
                    self.expect(&TokKind::LParen)?;
                    let mut param_tys = Vec::new();
                    if self.peek().kind != TokKind::RParen {
                        loop {
                            param_tys.push(self.parse_type()?);
                            if self.peek().kind == TokKind::Comma {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&TokKind::RParen)?;
                    self.expect(&TokKind::Arrow)?;
                    let ret_tys = self.parse_ret_types()?;
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((
                        RawTerm::TailCallIndirect {
                            callee_ptr,
                            args,
                            param_tys,
                            ret_tys,
                            line: tok.line,
                            col: tok.col,
                        },
                        term_loc,
                        None,
                        None,
                        span,
                    )))
                }
                other => {
                    let mut err = self.err(format!(
                        "unexpected instruction or missing terminator before `{other}`"
                    ));
                    if matches!(self.peek_at(1).kind, TokKind::Colon | TokKind::LParen) {
                        err = err.with_hint(format!(
                            "end block `{block_name}` with a terminator (`br`, `br_if`, `switch`, `ret`, `tail_call`, `trap`, or `unreachable`) before starting block `{other}`"
                        ));
                    } else if let Some(sug) = suggest_closest(other, KNOWN_OPCODES.iter().copied())
                    {
                        err = err.with_hint(format!("did you mean `{sug}`?"));
                    }
                    Err(err)
                }
            },
            _ => Err(self
                .err(format!("block `{block_name}` is missing a terminator"))
                .with_hint("end every basic block with `br`, `br_if`, `switch`, `ret`, `tail_call`, `tail_call_indirect`, `trap`, or `unreachable`")),
        }
    }

    fn parse_raw_block(&mut self) -> Result<RawBlock, ParseError> {
        let (name, line, col) = self.expect_ident()?;
        let mut params = Vec::new();
        if self.peek().kind == TokKind::LParen {
            self.bump();
            if self.peek().kind != TokKind::RParen {
                loop {
                    let (pname, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Colon)?;
                    let pty = self.parse_type()?;
                    params.push((pname, pty));
                    if self.peek().kind == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&TokKind::RParen)?;
        }
        self.expect(&TokKind::Colon)?;

        let mut insts = Vec::new();
        let mut had_block_error = false;
        loop {
            if matches!(self.peek().kind, TokKind::RBrace | TokKind::Eof)
                || self.is_block_header_ahead()
            {
                if !had_block_error {
                    let err = if self.is_block_header_ahead() {
                        let next_name = match &self.peek().kind {
                            TokKind::Ident(s) => s.clone(),
                            _ => String::new(),
                        };
                        self.err(format!(
                            "unexpected instruction or missing terminator before `{next_name}`"
                        ))
                        .with_hint(format!(
                            "end block `{name}` with a terminator (`br`, `br_if`, `switch`, `ret`, `tail_call`, `trap`, or `unreachable`) before starting block `{next_name}`"
                        ))
                    } else {
                        self.err(format!("block `{name}` is missing a terminator"))
                            .with_hint("end every basic block with `br`, `br_if`, `switch`, `ret`, `tail_call`, `tail_call_indirect`, `trap`, or `unreachable`")
                    };
                    self.errors.push(err);
                }
                return Ok(RawBlock {
                    name,
                    line,
                    col,
                    params,
                    insts,
                    term: RawTerm::Recovered,
                    term_loc: None,
                    loop_hint: None,
                    branch_hint: None,
                    term_span: TextLoc::new(line, col),
                });
            }
            let step_line = self.peek().line;
            match self.parse_block_step(&name, &mut insts) {
                Ok(Some((term, term_loc, loop_hint, branch_hint, term_span))) => {
                    return Ok(RawBlock {
                        name,
                        line,
                        col,
                        params,
                        insts,
                        term,
                        term_loc,
                        loop_hint,
                        branch_hint,
                        term_span,
                    });
                }
                Ok(None) => {}
                Err(err) => {
                    had_block_error = true;
                    let err_line = err.line.max(step_line);
                    self.errors.push(err);
                    self.sync_block_line(err_line);
                }
            }
        }
    }

    fn parse_call_indirect(
        &mut self,
        dsts: Vec<String>,
        line: usize,
        col: usize,
    ) -> Result<RawInst, ParseError> {
        let (callee_ptr, _, _) = self.expect_local()?;
        let args = self.parse_arg_list()?;
        self.expect(&TokKind::Colon)?;
        self.expect(&TokKind::LParen)?;
        let mut param_tys = Vec::new();
        let mut param_attrs = Vec::new();
        if self.peek().kind != TokKind::RParen {
            loop {
                param_tys.push(self.parse_type()?);
                param_attrs.push(self.parse_opt_param_attr()?);
                if self.peek().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        self.expect(&TokKind::Arrow)?;
        let ret_tys = self.parse_ret_types()?;
        let param_attrs = if param_attrs.iter().any(|a| a.is_some()) {
            param_attrs
        } else {
            Vec::new()
        };
        Ok(RawInst::CallIndirect {
            dsts,
            callee_ptr,
            args,
            param_tys,
            param_attrs,
            ret_tys,
            line,
            col,
        })
    }

    fn parse_value_inst(
        &mut self,
        dsts: Vec<String>,
        line: usize,
        col: usize,
    ) -> Result<RawInst, ParseError> {
        let (op, op_line, op_col) = self.expect_ident()?;
        if op == "call" {
            let (callee, _, _) = self.expect_global()?;
            let (args, arg_attrs) = self.parse_call_arg_list()?;
            return Ok(RawInst::Call {
                dsts,
                callee,
                args,
                arg_attrs,
                line,
                col,
            });
        }
        if op == "call_indirect" {
            return self.parse_call_indirect(dsts, line, col);
        }
        if op == "asm" {
            return self.parse_inline_asm(dsts, line, col);
        }
        if op == "atomic_cmpxchg" {
            if dsts.len() != 2 {
                return Err(ParseError::new(
                    line,
                    col,
                    format!(
                        "opcode `atomic_cmpxchg` returns 2 values `(old, ok)`, bound {}",
                        dsts.len()
                    ),
                )
                .with_hint("bind both results, e.g. `%old, %ok = atomic_cmpxchg ...` (or use `_` to discard one)"));
            }
            let (addr, _, _) = self.expect_local()?;
            self.expect(&TokKind::Comma)?;
            let (expected, _, _) = self.expect_local()?;
            self.expect(&TokKind::Comma)?;
            let (desired, _, _) = self.expect_local()?;
            self.expect(&TokKind::Comma)?;
            let success = self.parse_mem_order()?;
            self.expect(&TokKind::Comma)?;
            let failure = self.parse_mem_order()?;
            let mut it = dsts.into_iter();
            return Ok(RawInst::AtomicCmpxchg {
                dsts: [it.next().unwrap(), it.next().unwrap()],
                addr,
                expected,
                desired,
                success,
                failure,
                line,
                col,
            });
        }
        if matches!(
            op.as_str(),
            "sadd_overflow"
                | "uadd_overflow"
                | "ssub_overflow"
                | "usub_overflow"
                | "smul_overflow"
                | "umul_overflow"
        ) {
            if dsts.len() != 2 {
                return Err(ParseError::new(
                    line,
                    col,
                    format!("opcode `{op}` returns 2 values `(val, overflow)`, bound {}", dsts.len()),
                )
                .with_hint(format!("bind both results, e.g. `%res, %ovf = {op} %a, %b` (or use `_` to discard one)")));
            }
            let ovf_op = match op.as_str() {
                "sadd_overflow" => OverflowOp::Sadd,
                "uadd_overflow" => OverflowOp::Uadd,
                "ssub_overflow" => OverflowOp::Ssub,
                "usub_overflow" => OverflowOp::Usub,
                "smul_overflow" => OverflowOp::Smul,
                "umul_overflow" => OverflowOp::Umul,
                _ => unreachable!(),
            };
            let (lhs, _, _) = self.expect_local()?;
            self.expect(&TokKind::Comma)?;
            let (rhs, _, _) = self.expect_local()?;
            let mut it = dsts.into_iter();
            return Ok(RawInst::IntOverflow {
                dsts: [it.next().unwrap(), it.next().unwrap()],
                op: ovf_op,
                lhs,
                rhs,
                line,
                col,
            });
        }
        if dsts.len() != 1 {
            return Err(ParseError::new(
                line,
                col,
                format!(
                    "opcode `{op}` returns a single value, cannot bind {} results",
                    dsts.len()
                ),
            ));
        }
        let dst = dsts.into_iter().next().unwrap();

        match op.as_str() {
            "iconst" => {
                let ty = self.parse_type()?;
                let value = self.expect_iconst_lit(ty)?;
                Ok(RawInst::IConst {
                    dst,
                    ty,
                    value,
                    line,
                    col,
                })
            }
            "fconst" => {
                let ty = self.parse_type()?;
                let bits = match ty {
                    Type::F32 => self.expect_f32()?.to_bits() as u64,
                    _ => self.expect_f64()?.to_bits(),
                };
                Ok(RawInst::FConst {
                    dst,
                    ty,
                    bits,
                    line,
                    col,
                })
            }
            "fneg" | "fabs" | "fsqrt" => {
                let uop = match op.as_str() {
                    "fneg" => FloatUnaryOp::Fneg,
                    "fabs" => FloatUnaryOp::Fabs,
                    "fsqrt" => FloatUnaryOp::Fsqrt,
                    _ => unreachable!(),
                };
                let fmf = self.parse_opt_fmf();
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::FloatUnary {
                    dst,
                    op: uop,
                    val,
                    fmf,
                    line,
                    col,
                })
            }
            "fadd" | "fsub" | "fmul" | "fdiv" | "fmin" | "fmax" => {
                let fop = match op.as_str() {
                    "fadd" => FloatBinOp::Fadd,
                    "fsub" => FloatBinOp::Fsub,
                    "fmul" => FloatBinOp::Fmul,
                    "fdiv" => FloatBinOp::Fdiv,
                    "fmin" => FloatBinOp::Fmin,
                    "fmax" => FloatBinOp::Fmax,
                    _ => unreachable!(),
                };
                let fmf = self.parse_opt_fmf();
                let (lhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (rhs, _, _) = self.expect_local()?;
                Ok(RawInst::FloatBin {
                    dst,
                    op: fop,
                    lhs,
                    rhs,
                    fmf,
                    line,
                    col,
                })
            }
            "fma" => {
                let fmf = self.parse_opt_fmf();
                let (a, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (b, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (c, _, _) = self.expect_local()?;
                Ok(RawInst::Fma {
                    dst,
                    a,
                    b,
                    c,
                    fmf,
                    line,
                    col,
                })
            }
            "bf16_dot" => {
                let (acc, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (a, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (b, _, _) = self.expect_local()?;
                Ok(RawInst::Bf16Dot {
                    dst,
                    acc,
                    a,
                    b,
                    line,
                    col,
                })
            }
            "vreduce_add" => {
                let fmf = self.parse_opt_fmf();
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::VReduceAdd {
                    dst,
                    val,
                    fmf,
                    line,
                    col,
                })
            }
            "vscale" => {
                let ty = self.parse_type()?;
                Ok(RawInst::VScale { dst, ty, line, col })
            }
            "f16_to_f32" | "f32_to_f16" | "bf16_to_f32" | "f32_to_bf16" => {
                let hop = match op.as_str() {
                    "f16_to_f32" => HalfConvertOp::F16ToF32,
                    "f32_to_f16" => HalfConvertOp::F32ToF16,
                    "bf16_to_f32" => HalfConvertOp::Bf16ToF32,
                    "f32_to_bf16" => HalfConvertOp::F32ToBf16,
                    _ => unreachable!(),
                };
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::HalfConvert {
                    dst,
                    op: hop,
                    val,
                    line,
                    col,
                })
            }
            "icmp" => {
                let (pred, pl, pc) = self.expect_ident()?;
                let cmp = match pred.as_str() {
                    "eq" => IcmpOp::Eq,
                    "ne" => IcmpOp::Ne,
                    "slt" => IcmpOp::Slt,
                    "sle" => IcmpOp::Sle,
                    "sgt" => IcmpOp::Sgt,
                    "sge" => IcmpOp::Sge,
                    "ult" => IcmpOp::Ult,
                    "ule" => IcmpOp::Ule,
                    "ugt" => IcmpOp::Ugt,
                    "uge" => IcmpOp::Uge,
                    _ => {
                        let mut err =
                            ParseError::new(pl, pc, format!("unknown icmp predicate `{pred}`"));
                        if let Some(sug) = suggest_closest(
                            &pred,
                            [
                                "eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge",
                            ],
                        ) {
                            err = err.with_hint(format!("did you mean `{sug}`?"));
                        } else {
                            err = err.with_hint("valid icmp predicates: `eq`, `ne`, `slt`, `sle`, `sgt`, `sge`, `ult`, `ule`, `ugt`, `uge`");
                        }
                        return Err(err);
                    }
                };
                let (lhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (rhs, _, _) = self.expect_local()?;
                Ok(RawInst::Icmp {
                    dst,
                    op: cmp,
                    lhs,
                    rhs,
                    line,
                    col,
                })
            }
            "fcmp" => {
                let fmf = self.parse_opt_fmf();
                let (pred, pl, pc) = self.expect_ident()?;
                let cmp = match pred.as_str() {
                    "eq" => FcmpOp::Eq,
                    "ne" => FcmpOp::Ne,
                    "lt" => FcmpOp::Lt,
                    "le" => FcmpOp::Le,
                    "gt" => FcmpOp::Gt,
                    "ge" => FcmpOp::Ge,
                    _ => {
                        let mut err =
                            ParseError::new(pl, pc, format!("unknown fcmp predicate `{pred}`"));
                        if let Some(sug) =
                            suggest_closest(&pred, ["eq", "ne", "lt", "le", "gt", "ge"])
                        {
                            err = err.with_hint(format!("did you mean `{sug}`?"));
                        } else {
                            err = err.with_hint(
                                "valid fcmp predicates: `eq`, `ne`, `lt`, `le`, `gt`, `ge`",
                            );
                        }
                        return Err(err);
                    }
                };
                let (lhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (rhs, _, _) = self.expect_local()?;
                Ok(RawInst::Fcmp {
                    dst,
                    op: cmp,
                    lhs,
                    rhs,
                    fmf,
                    line,
                    col,
                })
            }
            "select" => {
                let (cond, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (then_val, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (else_val, _, _) = self.expect_local()?;
                Ok(RawInst::Select {
                    dst,
                    cond,
                    then_val,
                    else_val,
                    line,
                    col,
                })
            }
            "zext" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Zext {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "sext" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Sext {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "trunc" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Trunc {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "sitofp" | "uitofp" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::IntToFloat {
                    dst,
                    ty,
                    val,
                    signed: op == "sitofp",
                    line,
                    col,
                })
            }
            "fptosi" | "fptoui" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::FloatToInt {
                    dst,
                    ty,
                    val,
                    signed: op == "fptosi",
                    line,
                    col,
                })
            }
            "fpext" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::FpExt {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "fptrunc" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::FpTrunc {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "bitcast" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Bitcast {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "ptr_to_int" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::PtrToInt {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "int_to_ptr" => {
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::IntToPtr {
                    dst,
                    val,
                    line,
                    col,
                })
            }
            "bswap" => {
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Bswap {
                    dst,
                    val,
                    line,
                    col,
                })
            }
            "vsplat" => {
                let ty = self.parse_type()?;
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::VSplat {
                    dst,
                    ty,
                    val,
                    line,
                    col,
                })
            }
            "vbitmask" => {
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::VBitmask {
                    dst,
                    val,
                    line,
                    col,
                })
            }
            "vextract" => {
                let (vec, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let lane = self.expect_u32("vextract lane")?;
                Ok(RawInst::VExtract {
                    dst,
                    vec,
                    lane,
                    line,
                    col,
                })
            }
            "vinsert" => {
                let (vec, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (val, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let lane = self.expect_u32("vinsert lane")?;
                Ok(RawInst::VInsert {
                    dst,
                    vec,
                    val,
                    lane,
                    line,
                    col,
                })
            }
            "vshuffle" => {
                let (a, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (b, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect(&TokKind::LBracket)?;
                let mut lanes = Vec::new();
                while self.peek().kind != TokKind::RBracket {
                    lanes.push(self.expect_u32("vshuffle lane")?);
                    if self.peek().kind == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokKind::RBracket)?;
                Ok(RawInst::VShuffle {
                    dst,
                    a,
                    b,
                    lanes,
                    line,
                    col,
                })
            }
            "vselect" => {
                let (mask, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (then_val, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (else_val, _, _) = self.expect_local()?;
                Ok(RawInst::VSelect {
                    dst,
                    mask,
                    then_val,
                    else_val,
                    line,
                    col,
                })
            }
            "popcnt" => {
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Popcnt {
                    dst,
                    val,
                    line,
                    col,
                })
            }
            "ctz" => {
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Ctz {
                    dst,
                    val,
                    line,
                    col,
                })
            }
            "clz" => {
                let (val, _, _) = self.expect_local()?;
                Ok(RawInst::Clz {
                    dst,
                    val,
                    line,
                    col,
                })
            }
            "stack_alloc" => {
                let size = self.expect_u32("stack_alloc size")?;
                let align = if self.peek().kind == TokKind::Comma {
                    self.bump();
                    let (akw, al, ac) = self.expect_ident()?;
                    if akw != "align" {
                        return Err(ParseError::new(
                            al,
                            ac,
                            format!("expected `align`, got `{akw}`"),
                        ));
                    }
                    self.expect_u32("stack_alloc align")?
                } else {
                    8
                };
                Ok(RawInst::StackAlloc {
                    dst,
                    size,
                    align,
                    line,
                    col,
                })
            }
            "data_addr" => {
                let (data, _, _) = self.expect_global()?;
                Ok(RawInst::DataAddr {
                    dst,
                    data,
                    line,
                    col,
                })
            }
            "func_addr" => {
                let (func, _, _) = self.expect_global()?;
                Ok(RawInst::FuncAddr {
                    dst,
                    func,
                    line,
                    col,
                })
            }
            "tail_func_addr" => {
                let (func, _, _) = self.expect_global()?;
                Ok(RawInst::TailFuncAddr {
                    dst,
                    func,
                    line,
                    col,
                })
            }
            "ptr_add" => {
                let inbounds = if matches!(&self.peek().kind, TokKind::Ident(s) if s == "inbounds")
                {
                    self.bump();
                    true
                } else {
                    false
                };
                let (base, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (offset, _, _) = self.expect_local()?;
                Ok(RawInst::PtrAdd {
                    dst,
                    base,
                    offset,
                    inbounds,
                    line,
                    col,
                })
            }
            "load" => {
                let ty = self.parse_type()?;
                let (addr, _, _) = self.expect_local()?;
                let attrs = self.parse_mem_attrs()?;
                Ok(RawInst::Load {
                    dst,
                    ty,
                    addr,
                    attrs,
                    line,
                    col,
                })
            }
            "atomic_load" => {
                let ty = self.parse_type()?;
                let (addr, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let order = self.parse_mem_order()?;
                Ok(RawInst::AtomicLoad {
                    dst,
                    ty,
                    addr,
                    order,
                    line,
                    col,
                })
            }
            "atomic_rmw" => {
                let (rmw_kw, rl, rc) = self.expect_ident()?;
                let rmw_op = match rmw_kw.as_str() {
                    "xchg" => AtomicRmwOp::Xchg,
                    "add" => AtomicRmwOp::Add,
                    "sub" => AtomicRmwOp::Sub,
                    "and" => AtomicRmwOp::And,
                    "or" => AtomicRmwOp::Or,
                    "xor" => AtomicRmwOp::Xor,
                    "smin" => AtomicRmwOp::Smin,
                    "smax" => AtomicRmwOp::Smax,
                    "umin" => AtomicRmwOp::Umin,
                    "umax" => AtomicRmwOp::Umax,
                    other => {
                        let mut err =
                            ParseError::new(rl, rc, format!("unknown atomic_rmw op `{other}`"));
                        if let Some(sug) = suggest_closest(
                            other,
                            [
                                "xchg", "add", "sub", "and", "or", "xor", "smin", "smax", "umin",
                                "umax",
                            ],
                        ) {
                            err = err.with_hint(format!("did you mean `{sug}`?"));
                        }
                        return Err(err);
                    }
                };
                let (addr, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (val, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let order = self.parse_mem_order()?;
                Ok(RawInst::AtomicRmw {
                    dst,
                    op: rmw_op,
                    addr,
                    val,
                    order,
                    line,
                    col,
                })
            }
            "soa_alloc" => {
                let (schema, _, _) = self.expect_global()?;
                self.expect(&TokKind::Comma)?;
                let (count, _, _) = self.expect_local()?;
                let allocator = if matches!(self.peek().kind, TokKind::Comma) {
                    self.bump();
                    let (a, _, _) = self.expect_local()?;
                    Some(a)
                } else {
                    None
                };
                Ok(RawInst::SoaAlloc {
                    dst,
                    schema,
                    count,
                    allocator,
                    line,
                    col,
                })
            }
            "soa_load" => {
                let (schema_field, _, _) = self.expect_global()?;
                let (table, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (index, _, _) = self.expect_local()?;
                Ok(RawInst::SoaLoad {
                    dst,
                    schema_field,
                    table,
                    index,
                    line,
                    col,
                })
            }
            "stream_slice" => {
                let ty = self.parse_type()?;
                let elem = StreamElem::from_type(ty).ok_or_else(|| {
                    ParseError::new(line, col, format!("type `{ty}` cannot be streamed"))
                })?;
                let (base, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (len, _, _) = self.expect_local()?;
                let (alias_region, align) = if matches!(self.peek().kind, TokKind::LBracket) {
                    let attrs = self.parse_mem_attrs()?;
                    if attrs.readonly
                        || attrs.volatile
                        || attrs.nonnull
                        || attrs.range.is_some()
                        || attrs.tbaa.is_some()
                    {
                        return Err(ParseError::new(
                            line,
                            col,
                            "`stream_slice` only accepts `[region=N, align=A]` attributes",
                        ));
                    }
                    (attrs.alias_region, attrs.align)
                } else {
                    (None, None)
                };
                Ok(RawInst::StreamSlice {
                    dst,
                    elem,
                    base,
                    len,
                    alias_region,
                    align,
                    line,
                    col,
                })
            }
            "stream_soa" => {
                let (schema_field, _, _) = self.expect_global()?;
                let (table, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (len, _, _) = self.expect_local()?;
                Ok(RawInst::StreamSoa {
                    dst,
                    schema_field,
                    table,
                    len,
                    line,
                    col,
                })
            }
            "stream_range" => {
                let (start, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (end, _, _) = self.expect_local()?;
                Ok(RawInst::StreamRange {
                    dst,
                    start,
                    end,
                    line,
                    col,
                })
            }
            "stream_map" => {
                let (stream, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (func, _, _) = self.expect_global()?;
                let env = if self.peek().kind == TokKind::LParen {
                    self.parse_arg_list()?
                } else {
                    Vec::new()
                };
                Ok(RawInst::StreamMap {
                    dst,
                    stream,
                    func,
                    env,
                    line,
                    col,
                })
            }
            "stream_filter" => {
                let (stream, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (pred, _, _) = self.expect_global()?;
                let env = if self.peek().kind == TokKind::LParen {
                    self.parse_arg_list()?
                } else {
                    Vec::new()
                };
                Ok(RawInst::StreamFilter {
                    dst,
                    stream,
                    pred,
                    env,
                    line,
                    col,
                })
            }
            "stream_reduce" => {
                let (stream, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (init, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (func, _, _) = self.expect_global()?;
                let env = if self.peek().kind == TokKind::LParen {
                    self.parse_arg_list()?
                } else {
                    Vec::new()
                };
                Ok(RawInst::StreamReduce {
                    dst,
                    stream,
                    init,
                    func,
                    env,
                    line,
                    col,
                })
            }
            "stream_count_eq" => {
                let (stream, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (needle, _, _) = self.expect_local()?;
                Ok(RawInst::StreamCountEq {
                    dst,
                    stream,
                    needle,
                    line,
                    col,
                })
            }
            "memcmp" => {
                let (lhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (rhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (len, _, _) = self.expect_local()?;
                Ok(RawInst::Memcmp {
                    dst,
                    lhs,
                    rhs,
                    len,
                    line,
                    col,
                })
            }
            "memeq" => {
                let (lhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (rhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (len, _, _) = self.expect_local()?;
                Ok(RawInst::Memeq {
                    dst,
                    lhs,
                    rhs,
                    len,
                    line,
                    col,
                })
            }
            "stream_find_eq" => {
                let (stream, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (needle, _, _) = self.expect_local()?;
                Ok(RawInst::StreamFindEq {
                    dst,
                    stream,
                    needle,
                    line,
                    col,
                })
            }
            "stream_find_any" => {
                let (stream, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let mut needles = Vec::with_capacity(4);
                needles.push(self.expect_local()?.0);
                while self.peek().kind == TokKind::Comma {
                    self.bump();
                    needles.push(self.expect_local()?.0);
                }
                Ok(RawInst::StreamFindAny {
                    dst,
                    stream,
                    needles,
                    line,
                    col,
                })
            }
            "region_enter" => {
                let (allocator, deallocator) = if self.peek().kind == TokKind::LParen {
                    self.bump();
                    let (a, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let (d, _, _) = self.expect_local()?;
                    self.expect(&TokKind::RParen)?;
                    (Some(a), Some(d))
                } else {
                    (None, None)
                };
                Ok(RawInst::RegionEnter {
                    dst,
                    allocator,
                    deallocator,
                    line,
                    col,
                })
            }
            "region_alloc" => {
                let (region, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (size, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (kw, kl, kc) = self.expect_ident()?;
                if kw != "align" {
                    return Err(ParseError::new(
                        kl,
                        kc,
                        format!("expected `align` in `region_alloc`, got `{kw}`"),
                    ));
                }
                let align = self.expect_u32("region_alloc align")?;
                Ok(RawInst::RegionAlloc {
                    dst,
                    region,
                    size,
                    align,
                    line,
                    col,
                })
            }
            other => {
                let bin = match other {
                    "add" => IntBinOp::Add,
                    "sub" => IntBinOp::Sub,
                    "mul" => IntBinOp::Mul,
                    "sdiv" => IntBinOp::Sdiv,
                    "udiv" => IntBinOp::Udiv,
                    "srem" => IntBinOp::Srem,
                    "urem" => IntBinOp::Urem,
                    "and" => IntBinOp::And,
                    "or" => IntBinOp::Or,
                    "xor" => IntBinOp::Xor,
                    "shl" => IntBinOp::Shl,
                    "ushr" => IntBinOp::Ushr,
                    "sshr" => IntBinOp::Sshr,
                    "rotl" => IntBinOp::Rotl,
                    "rotr" => IntBinOp::Rotr,
                    _ => {
                        let mut err =
                            ParseError::new(op_line, op_col, format!("unknown opcode `{other}`"))
                                .with_len(other.chars().count());
                        if other == "div" {
                            err = err.with_hint(
                                "use `sdiv` (signed int), `udiv` (unsigned int), or `fdiv` (float)",
                            );
                        } else if other == "rem" || other == "mod" {
                            err = err.with_hint("use `srem` (signed int) or `urem` (unsigned int)");
                        } else if other == "shr" {
                            err = err.with_hint("use `ushr` (logical) or `sshr` (arithmetic)");
                        } else if other == "neg" {
                            err = err
                                .with_hint("use `fneg` for floats or `sub` from zero for integers");
                        } else if let Some(sug) =
                            suggest_closest(other, KNOWN_OPCODES.iter().copied())
                        {
                            err = err.with_hint(format!("did you mean `{sug}`?"));
                        }
                        return Err(err);
                    }
                };
                let mut flags = IntFlags::NONE;
                loop {
                    match &self.peek().kind {
                        TokKind::Ident(s) if s == "nsw" && !flags.nsw => {
                            self.bump();
                            flags.nsw = true;
                        }
                        TokKind::Ident(s) if s == "nuw" && !flags.nuw => {
                            self.bump();
                            flags.nuw = true;
                        }
                        _ => break,
                    }
                }
                let (lhs, _, _) = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let (rhs, _, _) = self.expect_local()?;
                Ok(RawInst::IntBin {
                    dst,
                    op: bin,
                    lhs,
                    rhs,
                    flags,
                    line,
                    col,
                })
            }
        }
    }

    fn parse_call_arg_list(&mut self) -> Result<(Vec<String>, Vec<Option<ParamAttr>>), ParseError> {
        self.expect(&TokKind::LParen)?;
        let mut args = Vec::new();
        let mut arg_attrs = Vec::new();
        if self.peek().kind != TokKind::RParen {
            loop {
                args.push(self.expect_local()?.0);
                arg_attrs.push(self.parse_opt_param_attr()?);
                if self.peek().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        if !arg_attrs.iter().any(Option::is_some) {
            arg_attrs.clear();
        }
        Ok((args, arg_attrs))
    }

    fn parse_arg_list(&mut self) -> Result<Vec<String>, ParseError> {
        self.expect(&TokKind::LParen)?;
        let mut args = Vec::new();
        if self.peek().kind != TokKind::RParen {
            loop {
                args.push(self.expect_local()?.0);
                if self.peek().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        Ok(args)
    }

    fn parse_raw_target(&mut self) -> Result<RawTarget, ParseError> {
        let (block, line, col) = self.expect_ident()?;
        let args = if self.peek().kind == TokKind::LParen {
            self.parse_arg_list()?
        } else {
            Vec::new()
        };
        Ok(RawTarget {
            block,
            args,
            line,
            col,
        })
    }
}
