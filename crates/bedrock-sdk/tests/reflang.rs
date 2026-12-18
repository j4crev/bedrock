//! End-to-end general-purpose reference language testbed (`reflang`) built on `bedrock-sdk`.
//!
//! Compiles real multi-file `reflang` source code (`math.rl` + `main.rl`) through a lexer,
//! recursive-descent parser, type-aware AST lowerer, and `bedrock-sdk` SDK exercising every
//! Bedrock pillar end-to-end:
//! - Real `SourceMap`/`Span` -> per-instruction `SourceLoc` & `dbg_var` DWARF debug info
//! - Multi-file parallel compilation with SHA-256 incremental `.o` caching
//! - Monomorphized generics (`fn clamp<T>` instantiated for `i64` and `f64`)
//! - `struct` declarations, construction, and field access lowered via `LayoutEngine`
//! - Tagged `enum` declarations, construction, and `match` lowered via `LayoutEngine` + `Term::Switch`
//! - Mutable locals, `if`/`else`, `while` loops, and function calls lowered via `IrBuilder`/`SsaBuilder`
//! - Bounds-checked slice indexing inside loops (proven & eliminated by `bedrock-opt/src/bounds.rs`)
//! - Capturing stream pipelines (`stream_range` + `stream_filter` + `stream_map` + `stream_reduce`)
//! - Verified scoped regions (`region_enter` / `region_alloc` / `region_exit`, fast-path + overflow)
//! - Exported static vtables (`DataInit::SymAddr`) + `call_indirect`
//! - Real atomic RC (`atomic_rmw add` retain + `atomic_cmpxchg` release-to-zero CAS), `data tls`, and POSIX `pthread` concurrency
//! - Real zero-shim C struct-by-value FFI (`c_abi::declare_c_extern` + `c_abi::emit_c_call`) linked against `clang`-compiled C + variadic `snprintf`
//! - `-O3` / `-O0` parity, ThinLTO, and portable Linux/macOS DWARF `.debug_line` + `.debug_info` verification

use std::collections::HashMap;
use std::fs;
use std::process::Command;

use bedrock_sdk::ir::{
    AtomicRmwOp, BranchTarget, Callee, DataInit, DataLinkage, FcmpOp, FloatBinOp, FnLinkage,
    FuncId, IcmpOp, IntBinOp, IrBuilder, MemOrder, Module, ModuleBuilder, SourceLoc, Type, ValueId,
    VarId,
};
use bedrock_sdk::opt::{optimize_module_with_trace, OptConfig};
use bedrock_sdk::{
    compile_modules_with_stats, declare_c_extern, emit_c_call, BuildConfig, CAbi, CArgValue, CType,
    EnumLayout, LayoutEngine, LayoutType, LtoMode, OutputKind, SourceMap, Span, StructLayout,
};

// ---------------------------------------------------------------------------
// `reflang` Lexer with byte `Span`s resolved via `bedrock_sdk::SourceMap`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Struct,
    Enum,
    Match,
    Fn,
    Export,
    Let,
    If,
    Else,
    While,
    Return,
    Ident(String),
    Int(i64),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Colon,
    ColonColon,
    Semi,
    Comma,
    Dot,
    Arrow,
    FatArrow,
    Lt,
    Gt,
    Le,
    Eq,
    EqEq,
    Plus,
    Minus,
    Star,
    Eof,
}

#[derive(Clone, Debug)]
struct SpannedTok {
    tok: Tok,
    span: Span,
}

fn lex_reflang(file_id: u32, src: &str) -> Vec<SpannedTok> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i as u32;
        if b.is_ascii_alphabetic() || b == b'_' {
            let s = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[s..i];
            let tok = match word {
                "struct" => Tok::Struct,
                "enum" => Tok::Enum,
                "match" => Tok::Match,
                "fn" => Tok::Fn,
                "export" => Tok::Export,
                "let" => Tok::Let,
                "if" => Tok::If,
                "else" => Tok::Else,
                "while" => Tok::While,
                "return" => Tok::Return,
                _ => Tok::Ident(word.to_string()),
            };
            out.push(SpannedTok {
                tok,
                span: Span::new(file_id, start, i as u32),
            });
            continue;
        }
        if b.is_ascii_digit() {
            let s = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let v: i64 = src[s..i].parse().unwrap();
            out.push(SpannedTok {
                tok: Tok::Int(v),
                span: Span::new(file_id, start, i as u32),
            });
            continue;
        }
        let (tok, len) = match b {
            b'(' => (Tok::LParen, 1),
            b')' => (Tok::RParen, 1),
            b'{' => (Tok::LBrace, 1),
            b'}' => (Tok::RBrace, 1),
            b':' if i + 1 < bytes.len() && bytes[i + 1] == b':' => (Tok::ColonColon, 2),
            b':' => (Tok::Colon, 1),
            b';' => (Tok::Semi, 1),
            b',' => (Tok::Comma, 1),
            b'.' => (Tok::Dot, 1),
            b'+' => (Tok::Plus, 1),
            b'*' => (Tok::Star, 1),
            b'-' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => (Tok::Arrow, 2),
            b'-' => (Tok::Minus, 1),
            b'<' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => (Tok::Le, 2),
            b'<' => (Tok::Lt, 1),
            b'>' => (Tok::Gt, 1),
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => (Tok::FatArrow, 2),
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => (Tok::EqEq, 2),
            b'=' => (Tok::Eq, 1),
            other => panic!("unexpected reflang char `{}` at byte {i}", other as char),
        };
        i += len;
        out.push(SpannedTok {
            tok,
            span: Span::new(file_id, start, i as u32),
        });
    }
    let eof_pos = bytes.len() as u32;
    out.push(SpannedTok {
        tok: Tok::Eof,
        span: Span::new(file_id, eof_pos, eof_pos),
    });
    out
}

// ---------------------------------------------------------------------------
// `reflang` AST & Recursive-Descent Parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct StructDecl {
    name: String,
    fields: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
struct EnumDecl {
    name: String,
    variants: Vec<(String, Vec<String>)>,
}

#[derive(Clone, Debug)]
struct FnDecl {
    name: String,
    exported: bool,
    type_param: Option<String>,
    params: Vec<(String, String)>,
    ret_ty: String,
    body: Vec<Stmt>,
    span: Span,
}

#[derive(Clone, Debug)]
enum Item {
    Struct(StructDecl),
    Enum(EnumDecl),
    Fn(FnDecl),
}

#[derive(Clone, Debug)]
struct MatchArm {
    variant: String,
    bindings: Vec<String>,
    body: Expr,
}

#[derive(Clone, Debug)]
enum Stmt {
    Let(String, Expr, Span),
    Assign(String, Expr, Span),
    If(Expr, Vec<Stmt>, Vec<Stmt>, Span),
    While(Expr, Vec<Stmt>, Span),
    Return(Expr, Span),
}

#[derive(Copy, Clone, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Lt,
    Gt,
    Le,
    Eq,
}

#[derive(Clone, Debug)]
enum Expr {
    Int(i64, Span),
    Var(String),
    Call {
        name: String,
        type_arg: Option<String>,
        args: Vec<Expr>,
        span: Span,
    },
    StructInit {
        name: String,
        fields: Vec<(String, Expr)>,
        span: Span,
    },
    FieldAccess {
        base: Box<Expr>,
        field: String,
        span: Span,
    },
    EnumInit {
        enum_name: String,
        variant: String,
        args: Vec<Expr>,
        span: Span,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
        span: Span,
    },
    Bin(BinOp, Box<Expr>, Box<Expr>, Span),
}

struct Parser {
    toks: Vec<SpannedTok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &SpannedTok {
        &self.toks[self.pos]
    }
    fn peek2(&self) -> &Tok {
        &self.toks[(self.pos + 1).min(self.toks.len() - 1)].tok
    }
    fn bump(&mut self) -> SpannedTok {
        let t = self.toks[self.pos].clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, expected: Tok) -> Span {
        let got = self.bump();
        assert_eq!(
            got.tok, expected,
            "expected {expected:?}, got {:?}",
            got.tok
        );
        got.span
    }
    fn expect_ident(&mut self) -> (String, Span) {
        let got = self.bump();
        match got.tok {
            Tok::Ident(s) => (s, got.span),
            other => panic!("expected ident, got {other:?}"),
        }
    }

    fn parse_file(&mut self) -> Vec<Item> {
        let mut items = Vec::new();
        while self.peek().tok != Tok::Eof {
            match self.peek().tok {
                Tok::Struct => items.push(Item::Struct(self.parse_struct())),
                Tok::Enum => items.push(Item::Enum(self.parse_enum())),
                Tok::Export | Tok::Fn => items.push(Item::Fn(self.parse_fn())),
                ref other => panic!("unexpected top-level token {other:?}"),
            }
        }
        items
    }

    fn parse_struct(&mut self) -> StructDecl {
        self.expect(Tok::Struct);
        let (name, _) = self.expect_ident();
        self.expect(Tok::LBrace);
        let mut fields = Vec::new();
        while self.peek().tok != Tok::RBrace {
            let (fname, _) = self.expect_ident();
            self.expect(Tok::Colon);
            let (fty, _) = self.expect_ident();
            fields.push((fname, fty));
            if self.peek().tok == Tok::Comma {
                self.bump();
            }
        }
        self.expect(Tok::RBrace);
        StructDecl { name, fields }
    }

    fn parse_enum(&mut self) -> EnumDecl {
        self.expect(Tok::Enum);
        let (name, _) = self.expect_ident();
        self.expect(Tok::LBrace);
        let mut variants = Vec::new();
        while self.peek().tok != Tok::RBrace {
            let (vname, _) = self.expect_ident();
            let mut payload = Vec::new();
            if self.peek().tok == Tok::LParen {
                self.bump();
                while self.peek().tok != Tok::RParen {
                    let (pty, _) = self.expect_ident();
                    payload.push(pty);
                    if self.peek().tok == Tok::Comma {
                        self.bump();
                    }
                }
                self.expect(Tok::RParen);
            }
            variants.push((vname, payload));
            if self.peek().tok == Tok::Comma {
                self.bump();
            }
        }
        self.expect(Tok::RBrace);
        EnumDecl { name, variants }
    }

    fn parse_fn(&mut self) -> FnDecl {
        let exported = if self.peek().tok == Tok::Export {
            self.bump();
            true
        } else {
            false
        };
        let fn_span = self.expect(Tok::Fn);
        let (name, _) = self.expect_ident();
        let type_param = if self.peek().tok == Tok::Lt {
            self.bump();
            let (tp, _) = self.expect_ident();
            self.expect(Tok::Gt);
            Some(tp)
        } else {
            None
        };
        self.expect(Tok::LParen);
        let mut params = Vec::new();
        while self.peek().tok != Tok::RParen {
            let (pname, _) = self.expect_ident();
            self.expect(Tok::Colon);
            let (pty, _) = self.expect_ident();
            params.push((pname, pty));
            if self.peek().tok == Tok::Comma {
                self.bump();
            }
        }
        self.expect(Tok::RParen);
        self.expect(Tok::Arrow);
        let (ret_ty, _) = self.expect_ident();
        let body = self.parse_block();
        FnDecl {
            name,
            exported,
            type_param,
            params,
            ret_ty,
            body,
            span: fn_span,
        }
    }

    fn parse_block(&mut self) -> Vec<Stmt> {
        self.expect(Tok::LBrace);
        let mut stmts = Vec::new();
        while self.peek().tok != Tok::RBrace {
            stmts.push(self.parse_stmt());
        }
        self.expect(Tok::RBrace);
        stmts
    }

    fn parse_stmt(&mut self) -> Stmt {
        match self.peek().tok {
            Tok::Let => {
                let sp = self.bump().span;
                let (name, _) = self.expect_ident();
                self.expect(Tok::Eq);
                let expr = self.parse_expr();
                self.expect(Tok::Semi);
                Stmt::Let(name, expr, sp)
            }
            Tok::Return => {
                let sp = self.bump().span;
                let expr = self.parse_expr();
                self.expect(Tok::Semi);
                Stmt::Return(expr, sp)
            }
            Tok::If => {
                let sp = self.bump().span;
                let cond = self.parse_expr();
                let then_b = self.parse_block();
                let else_b = if self.peek().tok == Tok::Else {
                    self.bump();
                    self.parse_block()
                } else {
                    Vec::new()
                };
                Stmt::If(cond, then_b, else_b, sp)
            }
            Tok::While => {
                let sp = self.bump().span;
                let cond = self.parse_expr();
                let body = self.parse_block();
                Stmt::While(cond, body, sp)
            }
            Tok::Ident(_) => {
                let (name, sp) = self.expect_ident();
                self.expect(Tok::Eq);
                let expr = self.parse_expr();
                self.expect(Tok::Semi);
                Stmt::Assign(name, expr, sp)
            }
            ref other => panic!("unexpected statement token {other:?}"),
        }
    }

    fn parse_expr(&mut self) -> Expr {
        let mut lhs = self.parse_add();
        while matches!(self.peek().tok, Tok::Lt | Tok::Gt | Tok::Le | Tok::EqEq) {
            let t = self.bump();
            let op = match t.tok {
                Tok::Lt => BinOp::Lt,
                Tok::Gt => BinOp::Gt,
                Tok::Le => BinOp::Le,
                Tok::EqEq => BinOp::Eq,
                _ => unreachable!(),
            };
            let rhs = self.parse_add();
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs), t.span);
        }
        lhs
    }

    fn parse_add(&mut self) -> Expr {
        let mut lhs = self.parse_mul();
        while matches!(self.peek().tok, Tok::Plus | Tok::Minus) {
            let t = self.bump();
            let op = if t.tok == Tok::Plus {
                BinOp::Add
            } else {
                BinOp::Sub
            };
            let rhs = self.parse_mul();
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs), t.span);
        }
        lhs
    }

    fn parse_mul(&mut self) -> Expr {
        let mut lhs = self.parse_postfix();
        while self.peek().tok == Tok::Star {
            let t = self.bump();
            let rhs = self.parse_postfix();
            lhs = Expr::Bin(BinOp::Mul, Box::new(lhs), Box::new(rhs), t.span);
        }
        lhs
    }

    fn parse_postfix(&mut self) -> Expr {
        let mut base = self.parse_atom();
        while self.peek().tok == Tok::Dot {
            let sp = self.bump().span;
            let (field, _) = self.expect_ident();
            base = Expr::FieldAccess {
                base: Box::new(base),
                field,
                span: sp,
            };
        }
        base
    }

    fn parse_atom(&mut self) -> Expr {
        let t = self.bump();
        match t.tok {
            Tok::Int(v) => Expr::Int(v, t.span),
            Tok::Match => {
                let scrutinee = self.parse_expr();
                self.expect(Tok::LBrace);
                let mut arms = Vec::new();
                while self.peek().tok != Tok::RBrace {
                    let (variant, _) = self.expect_ident();
                    let mut bindings = Vec::new();
                    if self.peek().tok == Tok::LParen {
                        self.bump();
                        while self.peek().tok != Tok::RParen {
                            let (bname, _) = self.expect_ident();
                            bindings.push(bname);
                            if self.peek().tok == Tok::Comma {
                                self.bump();
                            }
                        }
                        self.expect(Tok::RParen);
                    }
                    self.expect(Tok::FatArrow);
                    let body = self.parse_expr();
                    if self.peek().tok == Tok::Comma {
                        self.bump();
                    }
                    arms.push(MatchArm {
                        variant,
                        bindings,
                        body,
                    });
                }
                self.expect(Tok::RBrace);
                Expr::Match {
                    scrutinee: Box::new(scrutinee),
                    arms,
                    span: t.span,
                }
            }
            Tok::Ident(name) => {
                // Enum constructor: `Enum::Variant(args...)`
                if self.peek().tok == Tok::ColonColon {
                    self.bump();
                    let (variant, _) = self.expect_ident();
                    let mut args = Vec::new();
                    if self.peek().tok == Tok::LParen {
                        self.bump();
                        while self.peek().tok != Tok::RParen {
                            args.push(self.parse_expr());
                            if self.peek().tok == Tok::Comma {
                                self.bump();
                            }
                        }
                        self.expect(Tok::RParen);
                    }
                    return Expr::EnumInit {
                        enum_name: name,
                        variant,
                        args,
                        span: t.span,
                    };
                }
                // Struct literal: `Struct { f: expr, ... }` (only when `{ ident :` follows)
                if self.peek().tok == Tok::LBrace && matches!(self.peek2(), Tok::Ident(_)) {
                    let saved = self.pos;
                    self.bump(); // `{`
                    if matches!(self.peek2(), Tok::Colon) {
                        let mut fields = Vec::new();
                        while self.peek().tok != Tok::RBrace {
                            let (fname, _) = self.expect_ident();
                            self.expect(Tok::Colon);
                            let val = self.parse_expr();
                            fields.push((fname, val));
                            if self.peek().tok == Tok::Comma {
                                self.bump();
                            }
                        }
                        self.expect(Tok::RBrace);
                        return Expr::StructInit {
                            name,
                            fields,
                            span: t.span,
                        };
                    } else {
                        self.pos = saved;
                    }
                }
                // Generic call: `name<T>(args...)`
                if self.peek().tok == Tok::Lt && matches!(self.peek2(), Tok::Ident(_)) {
                    let saved = self.pos;
                    self.bump(); // `<`
                    let (targ, _) = self.expect_ident();
                    if self.peek().tok == Tok::Gt {
                        self.bump(); // `>`
                        if self.peek().tok == Tok::LParen {
                            self.bump();
                            let mut args = Vec::new();
                            while self.peek().tok != Tok::RParen {
                                args.push(self.parse_expr());
                                if self.peek().tok == Tok::Comma {
                                    self.bump();
                                }
                            }
                            self.expect(Tok::RParen);
                            return Expr::Call {
                                name,
                                type_arg: Some(targ),
                                args,
                                span: t.span,
                            };
                        }
                    }
                    self.pos = saved;
                }
                // Regular call: `name(args...)`
                if self.peek().tok == Tok::LParen {
                    self.bump();
                    let mut args = Vec::new();
                    while self.peek().tok != Tok::RParen {
                        args.push(self.parse_expr());
                        if self.peek().tok == Tok::Comma {
                            self.bump();
                        }
                    }
                    self.expect(Tok::RParen);
                    return Expr::Call {
                        name,
                        type_arg: None,
                        args,
                        span: t.span,
                    };
                }
                Expr::Var(name)
            }
            Tok::LParen => {
                let inner = self.parse_expr();
                self.expect(Tok::RParen);
                inner
            }
            other => panic!("unexpected expr token {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// `reflang` Type Environment & AST -> Bedrock IR Lowerer (using IrBuilder + LayoutEngine)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum RlType {
    Scalar(Type),
    Struct(String),
    Enum(String),
}

impl RlType {
    fn ir_ty(&self) -> Type {
        match self {
            RlType::Scalar(t) => *t,
            RlType::Struct(_) | RlType::Enum(_) => Type::Ptr,
        }
    }
}

struct StructMeta {
    fields: Vec<(String, Type)>,
    layout: StructLayout,
}

struct EnumMeta {
    variants: Vec<(String, Vec<Type>)>,
    layout: EnumLayout,
}

struct CompilerEnv<'s> {
    sources: &'s SourceMap,
    le: LayoutEngine,
    structs: HashMap<String, StructMeta>,
    enums: HashMap<String, EnumMeta>,
    callables: HashMap<String, (Callee, Vec<Type>, Type)>,
}

impl<'s> CompilerEnv<'s> {
    fn new(sources: &'s SourceMap) -> Self {
        Self {
            sources,
            le: LayoutEngine::host(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            callables: HashMap::new(),
        }
    }

    fn resolve_scalar(name: &str, mono_t: Option<(&str, Type)>) -> Type {
        if let Some((tp, concrete)) = mono_t {
            if name == tp {
                return concrete;
            }
        }
        match name {
            "i32" => Type::I32,
            "i64" => Type::I64,
            "u64" => Type::U64,
            "f64" => Type::F64,
            "bool" => Type::Bool,
            "ptr" => Type::Ptr,
            other => panic!("unknown reflang scalar type `{other}`"),
        }
    }

    fn span_to_loc(&self, span: Span) -> SourceLoc {
        let f = self.sources.file(span.file_id).unwrap();
        let (line, col) = f.line_col(span.start);
        SourceLoc::new(&f.name, line as u32, col as u32)
    }

    fn register_struct(&mut self, sd: &StructDecl) {
        let fields: Vec<(String, Type)> = sd
            .fields
            .iter()
            .map(|(n, ty)| (n.clone(), Self::resolve_scalar(ty, None)))
            .collect();
        let lt_fields: Vec<LayoutType> =
            fields.iter().map(|(_, t)| LayoutType::Scalar(*t)).collect();
        let layout = self.le.struct_layout(&lt_fields).unwrap();
        self.structs
            .insert(sd.name.clone(), StructMeta { fields, layout });
    }

    fn register_enum(&mut self, ed: &EnumDecl) {
        let variants: Vec<(String, Vec<Type>)> = ed
            .variants
            .iter()
            .map(|(vname, ptys)| {
                (
                    vname.clone(),
                    ptys.iter().map(|t| Self::resolve_scalar(t, None)).collect(),
                )
            })
            .collect();
        let lt_variants: Vec<Vec<LayoutType>> = variants
            .iter()
            .map(|(_, ptys)| ptys.iter().map(|&t| LayoutType::Scalar(t)).collect())
            .collect();
        let layout = self.le.enum_layout(None, &lt_variants).unwrap();
        self.enums
            .insert(ed.name.clone(), EnumMeta { variants, layout });
    }

    fn lower_fn(
        &mut self,
        mb: &mut ModuleBuilder,
        ast: &FnDecl,
        emitted_name: &str,
        mono_t: Option<Type>,
    ) -> FuncId {
        let tp_pair = ast.type_param.as_deref().zip(mono_t);
        let ret_ty = Self::resolve_scalar(&ast.ret_ty, tp_pair);
        let param_tys: Vec<Type> = ast
            .params
            .iter()
            .map(|(_, t)| Self::resolve_scalar(t, tp_pair))
            .collect();

        let fid = {
            let mut b = mb.begin_ir_builder(emitted_name, ret_ty);
            if ast.exported {
                b.set_linkage(FnLinkage::Export);
            }
            let fn_loc = self.span_to_loc(ast.span);
            b.set_source_loc(Some(fn_loc.clone()));

            let mut vars: HashMap<String, (VarId, RlType)> = HashMap::new();
            let mut param_vals = Vec::new();
            for ((pname, _), &pty) in ast.params.iter().zip(param_tys.iter()) {
                let pv = b.add_param(pname.clone(), pty);
                param_vals.push((pname.clone(), pty, pv));
            }
            let entry = b.create_and_switch("entry");
            b.seal_block(entry).unwrap();
            b.set_loc(fn_loc);
            for (idx, (pname, pty, pv)) in param_vals.into_iter().enumerate() {
                let var = b.declare_named_var(pname.clone(), pty);
                b.def_var(var, pv).unwrap();
                b.add_debug_var(pname.clone(), pv, Some((idx + 1) as u32));
                vars.insert(pname, (var, RlType::Scalar(pty)));
            }

            let mut seq = 0usize;
            self.lower_stmts(&mut b, &mut vars, &mut seq, ret_ty, &ast.body);
            b.seal_all_blocks().unwrap();
            b.func_id()
        };

        self.callables.insert(
            emitted_name.to_string(),
            (Callee::Func(fid), param_tys, ret_ty),
        );
        fid
    }

    fn lower_expr(
        &self,
        b: &mut IrBuilder<'_>,
        vars: &mut HashMap<String, (VarId, RlType)>,
        seq: &mut usize,
        hint_ty: Type,
        expr: &Expr,
    ) -> (ValueId, RlType) {
        match expr {
            Expr::Int(v, sp) => {
                b.set_loc(self.span_to_loc(*sp));
                let val = match hint_ty {
                    Type::F64 => b.fconst(Type::F64, *v as f64),
                    other => b.iconst(other, *v),
                };
                (val, RlType::Scalar(hint_ty))
            }
            Expr::Var(name) => {
                let (var, rty) = vars
                    .get(name)
                    .unwrap_or_else(|| panic!("undefined reflang variable `{name}`"));
                (b.use_var(*var).unwrap(), rty.clone())
            }
            Expr::Call {
                name,
                type_arg,
                args,
                span,
            } => {
                let target_name = match type_arg {
                    Some(ta) => format!("{name}_{ta}"),
                    None => name.clone(),
                };
                let &(callee, ref ptys, rty) = self
                    .callables
                    .get(&target_name)
                    .unwrap_or_else(|| panic!("unknown reflang function `{target_name}`"));
                assert_eq!(
                    args.len(),
                    ptys.len(),
                    "arity mismatch calling `{target_name}`"
                );
                let mut ir_args = Vec::with_capacity(args.len());
                for (arg_expr, &pty) in args.iter().zip(ptys.iter()) {
                    let (av, _) = self.lower_expr(b, vars, seq, pty, arg_expr);
                    ir_args.push(av);
                }
                b.set_loc(self.span_to_loc(*span));
                let res = b
                    .call(callee, ir_args)
                    .expect("reflang call returns a value");
                (res, RlType::Scalar(rty))
            }
            Expr::StructInit { name, fields, span } => {
                let meta = self
                    .structs
                    .get(name)
                    .unwrap_or_else(|| panic!("unknown struct `{name}`"));
                b.set_loc(self.span_to_loc(*span));
                let slot = self.le.alloc_struct_ir(b, &meta.layout);
                for (fname, fexpr) in fields {
                    let fidx = meta
                        .fields
                        .iter()
                        .position(|(n, _)| n == fname)
                        .unwrap_or_else(|| panic!("unknown field `{name}.{fname}`"));
                    let fty = meta.fields[fidx].1;
                    let (fv, _) = self.lower_expr(b, vars, seq, fty, fexpr);
                    b.set_loc(self.span_to_loc(*span));
                    self.le
                        .store_struct_field_ir(b, slot, &meta.layout, fidx, fv)
                        .unwrap();
                }
                (slot, RlType::Struct(name.clone()))
            }
            Expr::FieldAccess { base, field, span } => {
                let (base_v, base_rty) = self.lower_expr(b, vars, seq, Type::Ptr, base);
                let RlType::Struct(sname) = base_rty else {
                    panic!("field access `.{field}` on non-struct {base_rty:?}");
                };
                let meta = &self.structs[&sname];
                let fidx = meta
                    .fields
                    .iter()
                    .position(|(n, _)| n == field)
                    .unwrap_or_else(|| panic!("unknown field `{sname}.{field}`"));
                let fty = meta.fields[fidx].1;
                b.set_loc(self.span_to_loc(*span));
                let v = self
                    .le
                    .load_struct_field_ir(b, base_v, &meta.layout, fidx)
                    .unwrap();
                (v, RlType::Scalar(fty))
            }
            Expr::EnumInit {
                enum_name,
                variant,
                args,
                span,
            } => {
                let meta = self
                    .enums
                    .get(enum_name)
                    .unwrap_or_else(|| panic!("unknown enum `{enum_name}`"));
                let vidx = meta
                    .variants
                    .iter()
                    .position(|(vn, _)| vn == variant)
                    .unwrap_or_else(|| panic!("unknown variant `{enum_name}::{variant}`"));
                b.set_loc(self.span_to_loc(*span));
                let slot = self.le.alloc_enum_ir(b, &meta.layout);
                self.le
                    .store_enum_tag_ir(b, slot, &meta.layout, vidx)
                    .unwrap();
                for (fidx, (aexpr, &fty)) in
                    args.iter().zip(meta.variants[vidx].1.iter()).enumerate()
                {
                    let (av, _) = self.lower_expr(b, vars, seq, fty, aexpr);
                    b.set_loc(self.span_to_loc(*span));
                    self.le
                        .store_enum_field_ir(b, slot, &meta.layout, vidx, fidx, av)
                        .unwrap();
                }
                (slot, RlType::Enum(enum_name.clone()))
            }
            Expr::Match {
                scrutinee,
                arms,
                span,
            } => {
                let (scr_v, scr_rty) = self.lower_expr(b, vars, seq, Type::Ptr, scrutinee);
                let RlType::Enum(ename) = scr_rty else {
                    panic!("match on non-enum {scr_rty:?}");
                };
                let meta = &self.enums[&ename];
                b.set_loc(self.span_to_loc(*span));
                let tag = self.le.load_enum_tag_ir(b, scr_v, &meta.layout);

                let tag_id = *seq;
                *seq += 1;
                let merge_bb = b.create_block(format!("match{tag_id}_merge"));
                let trap_bb = b.create_block(format!("match{tag_id}_trap"));
                let mut arm_bbs = Vec::with_capacity(arms.len());
                let mut cases = Vec::with_capacity(arms.len());
                for (ai, arm) in arms.iter().enumerate() {
                    let vidx = meta
                        .variants
                        .iter()
                        .position(|(vn, _)| vn == &arm.variant)
                        .unwrap_or_else(|| {
                            panic!("unknown match variant `{ename}::{}`", arm.variant)
                        });
                    let abb = b.create_block(format!("match{tag_id}_arm{ai}"));
                    arm_bbs.push((abb, vidx, arm));
                    cases.push((
                        vidx as i64,
                        BranchTarget {
                            block: abb,
                            args: vec![],
                        },
                    ));
                }
                b.switch(
                    tag,
                    BranchTarget {
                        block: trap_bb,
                        args: vec![],
                    },
                    cases,
                );

                b.switch_to_block(trap_bb);
                b.seal_block(trap_bb).unwrap();
                b.trap("exhaustive match unreachable");

                let result_var = b.declare_var(hint_ty);
                for (abb, vidx, arm) in arm_bbs {
                    b.switch_to_block(abb);
                    b.seal_block(abb).unwrap();
                    let mut saved = Vec::new();
                    for (fidx, bname) in arm.bindings.iter().enumerate() {
                        let fty = meta.variants[vidx].1[fidx];
                        let fv = self
                            .le
                            .load_enum_field_ir(b, scr_v, &meta.layout, vidx, fidx)
                            .unwrap();
                        let bv = b.declare_named_var(bname.clone(), fty);
                        b.def_var(bv, fv).unwrap();
                        let prev = vars.insert(bname.clone(), (bv, RlType::Scalar(fty)));
                        saved.push((bname.clone(), prev));
                    }
                    let (arm_val, _) = self.lower_expr(b, vars, seq, hint_ty, &arm.body);
                    b.def_var(result_var, arm_val).unwrap();
                    b.br(merge_bb, vec![]);
                    for (bname, prev) in saved {
                        if let Some(p) = prev {
                            vars.insert(bname, p);
                        } else {
                            vars.remove(&bname);
                        }
                    }
                }
                b.switch_to_block(merge_bb);
                b.seal_block(merge_bb).unwrap();
                (b.use_var(result_var).unwrap(), RlType::Scalar(hint_ty))
            }
            Expr::Bin(op, lhs, rhs, sp) => {
                let (lv, lrty) = self.lower_expr(b, vars, seq, hint_ty, lhs);
                let op_ty = lrty.ir_ty();
                let (rv, _) = self.lower_expr(b, vars, seq, op_ty, rhs);
                b.set_loc(self.span_to_loc(*sp));
                let is_unsigned = matches!(op_ty, Type::U8 | Type::U16 | Type::U32 | Type::U64);
                let (res, out_ty) = if op_ty == Type::F64 {
                    match op {
                        BinOp::Add => (b.float_bin(FloatBinOp::Fadd, lv, rv), op_ty),
                        BinOp::Sub => (b.float_bin(FloatBinOp::Fsub, lv, rv), op_ty),
                        BinOp::Mul => (b.float_bin(FloatBinOp::Fmul, lv, rv), op_ty),
                        BinOp::Lt => (b.fcmp(FcmpOp::Lt, lv, rv), Type::Bool),
                        BinOp::Gt => (b.fcmp(FcmpOp::Gt, lv, rv), Type::Bool),
                        BinOp::Le => (b.fcmp(FcmpOp::Le, lv, rv), Type::Bool),
                        BinOp::Eq => (b.fcmp(FcmpOp::Eq, lv, rv), Type::Bool),
                    }
                } else {
                    match op {
                        BinOp::Add => (b.int_bin(IntBinOp::Add, lv, rv), op_ty),
                        BinOp::Sub => (b.int_bin(IntBinOp::Sub, lv, rv), op_ty),
                        BinOp::Mul => (b.int_bin(IntBinOp::Mul, lv, rv), op_ty),
                        BinOp::Lt => (
                            b.icmp(
                                if is_unsigned {
                                    IcmpOp::Ult
                                } else {
                                    IcmpOp::Slt
                                },
                                lv,
                                rv,
                            ),
                            Type::Bool,
                        ),
                        BinOp::Gt => (
                            b.icmp(
                                if is_unsigned {
                                    IcmpOp::Ugt
                                } else {
                                    IcmpOp::Sgt
                                },
                                lv,
                                rv,
                            ),
                            Type::Bool,
                        ),
                        BinOp::Le => (
                            b.icmp(
                                if is_unsigned {
                                    IcmpOp::Ule
                                } else {
                                    IcmpOp::Sle
                                },
                                lv,
                                rv,
                            ),
                            Type::Bool,
                        ),
                        BinOp::Eq => (b.icmp(IcmpOp::Eq, lv, rv), Type::Bool),
                    }
                };
                (res, RlType::Scalar(out_ty))
            }
        }
    }

    fn lower_stmts(
        &self,
        b: &mut IrBuilder<'_>,
        vars: &mut HashMap<String, (VarId, RlType)>,
        seq: &mut usize,
        ret_ty: Type,
        stmts: &[Stmt],
    ) -> bool {
        for st in stmts {
            match st {
                Stmt::Let(name, expr, sp) => {
                    let (v, rty) = self.lower_expr(b, vars, seq, ret_ty, expr);
                    let var = b.declare_named_var(name.clone(), rty.ir_ty());
                    b.def_var(var, v).unwrap();
                    b.set_loc(self.span_to_loc(*sp));
                    b.add_debug_var(name.clone(), v, None);
                    vars.insert(name.clone(), (var, rty));
                }
                Stmt::Assign(name, expr, sp) => {
                    let (var, rty) = vars[name].clone();
                    let (v, _) = self.lower_expr(b, vars, seq, rty.ir_ty(), expr);
                    b.def_var(var, v).unwrap();
                    b.set_loc(self.span_to_loc(*sp));
                    b.add_debug_var(name.clone(), v, None);
                }
                Stmt::Return(expr, sp) => {
                    let (v, _) = self.lower_expr(b, vars, seq, ret_ty, expr);
                    b.set_loc(self.span_to_loc(*sp));
                    b.ret(v);
                    return false;
                }
                Stmt::If(cond, then_s, else_s, sp) => {
                    let (cv, _) = self.lower_expr(b, vars, seq, ret_ty, cond);
                    let id = *seq;
                    *seq += 1;
                    let then_bb = b.create_block(format!("if{id}_then"));
                    let else_bb = b.create_block(format!("if{id}_else"));
                    let merge_bb = b.create_block(format!("if{id}_merge"));
                    b.set_loc(self.span_to_loc(*sp));
                    b.br_if(cv, then_bb, vec![], else_bb, vec![]);

                    b.switch_to_block(then_bb);
                    b.seal_block(then_bb).unwrap();
                    let then_open = self.lower_stmts(b, vars, seq, ret_ty, then_s);
                    if then_open {
                        b.br(merge_bb, vec![]);
                    }

                    b.switch_to_block(else_bb);
                    b.seal_block(else_bb).unwrap();
                    let else_open = self.lower_stmts(b, vars, seq, ret_ty, else_s);
                    if else_open {
                        b.br(merge_bb, vec![]);
                    }

                    b.switch_to_block(merge_bb);
                    b.seal_block(merge_bb).unwrap();
                    if !then_open && !else_open {
                        return false;
                    }
                }
                Stmt::While(cond, body_s, sp) => {
                    let id = *seq;
                    *seq += 1;
                    let hdr_bb = b.create_block(format!("while{id}_hdr"));
                    let body_bb = b.create_block(format!("while{id}_body"));
                    let exit_bb = b.create_block(format!("while{id}_exit"));
                    b.set_loc(self.span_to_loc(*sp));
                    b.br(hdr_bb, vec![]);

                    b.switch_to_block(hdr_bb);
                    let (cv, _) = self.lower_expr(b, vars, seq, ret_ty, cond);
                    b.br_if(cv, body_bb, vec![], exit_bb, vec![]);

                    b.switch_to_block(body_bb);
                    b.seal_block(body_bb).unwrap();
                    if self.lower_stmts(b, vars, seq, ret_ty, body_s) {
                        b.br(hdr_bb, vec![]);
                    }
                    b.seal_block(hdr_bb).unwrap();

                    b.switch_to_block(exit_bb);
                    b.seal_block(exit_bb).unwrap();
                }
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Module 1: `math.rl` — 100% compiled from real `reflang` source text
// ---------------------------------------------------------------------------

fn compile_math_module(sources: &mut SourceMap) -> Module {
    let math_src = r#"
struct Point {
    x: i64,
    y: i64,
}

enum Expr {
    Lit(i64),
    Add(i64, i64),
    Mul(i64, i64),
}

export fn clamp<T>(x: T, lo: T, hi: T) -> T {
    let out = x;
    if out < lo {
        out = lo;
    } else {
        if out > hi {
            out = hi;
        }
    }
    return out;
}

export fn sum_to(n: i64) -> i64 {
    let i = 1;
    let acc = 0;
    while i <= n {
        acc = acc + i;
        i = i + 1;
    }
    return acc;
}

export fn point_dot(x1: i64, y1: i64, x2: i64, y2: i64) -> i64 {
    let p1 = Point { x: x1, y: y1 };
    let p2 = Point { x: x2, y: y2 };
    let prod = p1.x * p2.x + p1.y * p2.y;
    return prod;
}

export fn eval_expr_demo(a: i64, b: i64) -> i64 {
    let e = Expr::Add(a, b);
    let r = match e {
        Lit(v) => v,
        Add(x, y) => x + y,
        Mul(x, y) => x * y,
    };
    return r;
}

fn v_add(a: i64, b: i64) -> i64 {
    return a + b;
}

fn v_mul(a: i64, b: i64) -> i64 {
    return a * b;
}
"#;
    let fid = sources.add_file("math.rl", math_src);
    let toks = lex_reflang(fid, math_src);
    let mut parser = Parser { toks, pos: 0 };
    let items = parser.parse_file();

    let mut mb = ModuleBuilder::new();
    let mut env = CompilerEnv::new(sources);
    let mut fn_ids: HashMap<String, FuncId> = HashMap::new();

    for item in &items {
        match item {
            Item::Struct(sd) => env.register_struct(sd),
            Item::Enum(ed) => env.register_enum(ed),
            Item::Fn(f) => {
                if f.type_param.is_some() {
                    let f_i64 =
                        env.lower_fn(&mut mb, f, &format!("{}_i64", f.name), Some(Type::I64));
                    let f_f64 =
                        env.lower_fn(&mut mb, f, &format!("{}_f64", f.name), Some(Type::F64));
                    fn_ids.insert(format!("{}_i64", f.name), f_i64);
                    fn_ids.insert(format!("{}_f64", f.name), f_f64);
                } else {
                    let id = env.lower_fn(&mut mb, f, &f.name, None);
                    fn_ids.insert(f.name.clone(), id);
                }
            }
        }
    }

    // Exported static `.rodata` vtable with `func` relocations referencing compiled reflang fns.
    mb.declare_data_items(
        "ops_vtable",
        DataLinkage::Export,
        false,
        8,
        vec![
            DataInit::SymAddr {
                target: bedrock_sdk::ir::DataRelocTarget::Func(fn_ids["v_add"]),
                addend: 0,
            },
            DataInit::SymAddr {
                target: bedrock_sdk::ir::DataRelocTarget::Func(fn_ids["v_mul"]),
                addend: 0,
            },
        ],
    );

    mb.finish()
}

// ---------------------------------------------------------------------------
// Module 2: `main.rl` — real `reflang` driver source + Bedrock stdlib/runtime intrinsics
// ---------------------------------------------------------------------------

fn compile_main_module(sources: &mut SourceMap, threshold: i64) -> Module {
    let mut mb = ModuleBuilder::new();
    let abi = CAbi::host();
    let point_cty = CType::Struct(vec![CType::I64, CType::I64]);

    // External C & cross-module declarations
    let ext_clamp_i64 = mb.declare_extern(
        "clamp_i64",
        vec![Type::I64, Type::I64, Type::I64],
        Type::I64,
    );
    let ext_sum_to = mb.declare_extern("sum_to", vec![Type::I64], Type::I64);
    let ext_point_dot = mb.declare_extern(
        "point_dot",
        vec![Type::I64, Type::I64, Type::I64, Type::I64],
        Type::I64,
    );
    let ext_eval_expr = mb.declare_extern("eval_expr_demo", vec![Type::I64, Type::I64], Type::I64);
    let ext_vtable = mb.declare_extern_data("ops_vtable", "ops_vtable", false);

    let ext_malloc = mb.declare_extern("malloc", vec![Type::U64], Type::Ptr);
    let ext_free = mb.declare_extern("free", vec![Type::Ptr], Type::Void);
    let ext_puts = mb.declare_extern("puts", vec![Type::Ptr], Type::I32);
    let ext_snprintf = mb.declare_extern_full(
        "snprintf",
        "snprintf",
        vec![Type::Ptr, Type::U64, Type::Ptr],
        Vec::new(),
        true,
        vec![Type::I32],
    );
    let ext_pthread_create = mb.declare_extern(
        "pthread_create",
        vec![Type::Ptr, Type::Ptr, Type::Ptr, Type::Ptr],
        Type::I32,
    );
    let ext_pthread_join = mb.declare_extern("pthread_join", vec![Type::U64, Type::Ptr], Type::I32);

    // Zero-shim C struct-by-value FFI function (`Point c_scale_point(Point p, int64_t k)`)!
    let (ext_c_scale_point, _) = declare_c_extern(
        &mut mb,
        "c_scale_point",
        "c_scale_point",
        &[point_cty.clone(), CType::I64],
        Some(&point_cty),
        abi,
    );

    let fmt_data = mb.intern_cstr("out_fmt", "reflang=%lld");
    let tls_acc = mb.declare_tls_data(
        "tls_worker_acc",
        DataLinkage::Local,
        true,
        8,
        vec![DataInit::Zero(8)],
    );

    // Stdlib intrinsic 1: static vtable dispatch (`ops_vtable[0](a, b) + ops_vtable[1](a, b)`)
    let fn_vtable_dispatch = {
        let mut b = mb.begin_ir_builder("rt_vtable_dispatch", Type::I64);
        let a = b.add_param("a", Type::I64);
        let b_arg = b.add_param("b", Type::I64);
        b.create_and_switch("entry");
        let vt = b.data_addr(ext_vtable);
        let fp0 = b.load(Type::Ptr, vt);
        let vt1 = b.ptr_add_const(vt, 8);
        let fp1 = b.load(Type::Ptr, vt1);
        let r0 = b.call_indirect(
            fp0,
            vec![Type::I64, Type::I64],
            vec![Type::I64],
            vec![a, b_arg],
        )[0];
        let r1 = b.call_indirect(
            fp1,
            vec![Type::I64, Type::I64],
            vec![Type::I64],
            vec![a, b_arg],
        )[0];
        let sum = b.add(r0, r1);
        b.ret(sum);
        b.func_id()
    };

    // Stdlib intrinsic 2: capturing stream pipeline (`stream_range` + `filter` + `map` + `reduce`)
    let fn_pred = {
        let mut b = mb.begin_ir_builder("pipe_gt", Type::Bool);
        let x = b.add_param("x", Type::U64);
        let thr = b.add_param("thr", Type::U64);
        b.create_and_switch("entry");
        let cmp = b.icmp(IcmpOp::Ugt, x, thr);
        b.ret(cmp);
        b.func_id()
    };
    let fn_map = {
        let mut b = mb.begin_ir_builder("pipe_mul", Type::U64);
        let x = b.add_param("x", Type::U64);
        let k = b.add_param("k", Type::U64);
        b.create_and_switch("entry");
        let prod = b.mul(x, k);
        b.ret(prod);
        b.func_id()
    };
    let fn_reduce = {
        let mut b = mb.begin_ir_builder("pipe_sum", Type::U64);
        let acc = b.add_param("acc", Type::U64);
        let x = b.add_param("x", Type::U64);
        b.create_and_switch("entry");
        let s = b.add(acc, x);
        b.ret(s);
        b.func_id()
    };
    let fn_stream_demo = {
        let mut b = mb.begin_ir_builder("rt_stream_sum", Type::I64);
        let thr_i = b.add_param("thr_i", Type::I64);
        b.create_and_switch("entry");
        let thr = b.bitcast(Type::U64, thr_i);
        let z = b.iconst(Type::U64, 0);
        let ten = b.iconst(Type::U64, 10);
        let two = b.iconst(Type::U64, 2);
        let s0 = b.stream_range(z, ten);
        let s1 = b.stream_filter(s0, fn_pred, vec![thr]);
        let s2 = b.stream_map(s1, fn_map, vec![two]);
        let res_u = b.stream_reduce(s2, z, fn_reduce, vec![]);
        let res = b.bitcast(Type::I64, res_u);
        b.ret(res);
        b.func_id()
    };

    // Stdlib intrinsic 3: verified scoped region (stack fast-path + overflow chunk) + BCE-eliminated slice check
    let fn_region_sum = {
        let mut b = mb.begin_ir_builder("rt_region_sum", Type::I64);
        let n_i = b.add_param("n_i", Type::I64);
        let entry = b.create_and_switch("entry");
        let fill_hdr = b.create_block("fill_hdr");
        let fill_body = b.create_block("fill_body");
        let sum_hdr = b.create_block("sum_hdr");
        let sum_body = b.create_block("sum_body");
        let done = b.create_block("done");

        let n = b.bitcast(Type::U64, n_i);
        let reg = b.region_enter();
        let c8 = b.iconst(Type::U64, 8);
        let bytes = b.mul(n, c8);
        let buf = b.region_alloc(reg, bytes, 8);
        let z = b.iconst(Type::U64, 0);
        let one = b.iconst(Type::U64, 1);
        b.br(fill_hdr, vec![z]);

        let fi = b.add_block_param(fill_hdr, "fi", Type::U64);
        b.switch_to_block(fill_hdr);
        let fcond = b.icmp(IcmpOp::Ult, fi, n);
        b.br_if(fcond, fill_body, vec![], sum_hdr, vec![z, z]);

        b.switch_to_block(fill_body);
        let foob = b.icmp(IcmpOp::Uge, fi, n);
        b.trap_if(foob, "slice index out of bounds");
        let foff = b.mul(fi, c8);
        let fptr = b.ptr_add(buf, foff);
        b.store(Type::U64, fptr, fi);
        let fnext = b.add(fi, one);
        b.br(fill_hdr, vec![fnext]);

        let si = b.add_block_param(sum_hdr, "si", Type::U64);
        let sacc = b.add_block_param(sum_hdr, "sacc", Type::U64);
        b.switch_to_block(sum_hdr);
        let scond = b.icmp(IcmpOp::Ult, si, n);
        b.br_if(scond, sum_body, vec![], done, vec![sacc]);

        b.switch_to_block(sum_body);
        let soob = b.icmp(IcmpOp::Uge, si, n);
        b.trap_if(soob, "slice index out of bounds");
        let soff = b.mul(si, c8);
        let sptr = b.ptr_add(buf, soff);
        let elem = b.load(Type::U64, sptr);
        let sacc2 = b.add(sacc, elem);
        let snext = b.add(si, one);
        b.br(sum_hdr, vec![snext, sacc2]);

        let total = b.add_block_param(done, "total", Type::U64);
        b.switch_to_block(done);
        b.region_exit(reg);
        let out_i = b.bitcast(Type::I64, total);
        b.ret(out_i);
        let _ = entry;
        b.func_id()
    };

    // Stdlib intrinsic 4: Real Atomic RC object (`{ refcnt: u64, payload: u64 }`) using
    // `atomic_rmw add` (retain) + `atomic_cmpxchg` CAS loop (release-to-zero) + `data tls` + 4 pthreads!
    let fn_rc_worker = {
        let mut b = mb.begin_ir_builder("rc_worker", Type::Ptr);
        let rc_ptr = b.add_param("rc_ptr", Type::Ptr);
        let entry = b.create_and_switch("entry");
        let loop_hdr = b.create_block("loop_hdr");
        let loop_body = b.create_block("loop_body");
        let cas_loop = b.create_block("cas_loop");
        let exit_bb = b.create_block("exit");

        let tls_p = b.data_addr(tls_acc);
        let z = b.iconst(Type::U64, 0);
        let one = b.iconst(Type::U64, 1);
        let iters = b.iconst(Type::U64, 50);
        b.store(Type::U64, tls_p, z);
        // Retain Arc via atomic_rmw add
        let _ = b.atomic_rmw(AtomicRmwOp::Add, rc_ptr, one, MemOrder::Relaxed);
        b.br(loop_hdr, vec![z]);

        let i = b.add_block_param(loop_hdr, "i", Type::U64);
        b.switch_to_block(loop_hdr);
        let cont = b.icmp(IcmpOp::Ult, i, iters);
        b.br_if(cont, loop_body, vec![], cas_loop, vec![]);

        b.switch_to_block(loop_body);
        let cur_tls = b.load(Type::U64, tls_p);
        let nxt_tls = b.add(cur_tls, one);
        b.store(Type::U64, tls_p, nxt_tls);
        let inext = b.add(i, one);
        b.br(loop_hdr, vec![inext]);

        // Release Arc via atomic_cmpxchg CAS loop + contribute TLS count to payload slot (+8)
        b.switch_to_block(cas_loop);
        let payload_p = b.ptr_add_const(rc_ptr, 8);
        let local_sum = b.load(Type::U64, tls_p);
        let _ = b.atomic_rmw(AtomicRmwOp::Add, payload_p, local_sum, MemOrder::AcqRel);
        let cas_retry = b.create_block("cas_retry");
        b.br(cas_retry, vec![]);

        b.switch_to_block(cas_retry);
        let old_rc = b.atomic_load(Type::U64, rc_ptr, MemOrder::Acquire);
        let new_rc = b.sub(old_rc, one);
        let (_, ok) = b.atomic_cmpxchg(rc_ptr, old_rc, new_rc, MemOrder::AcqRel, MemOrder::Acquire);
        b.br_if(ok, exit_bb, vec![], cas_retry, vec![]);

        b.switch_to_block(exit_bb);
        let null_p = b.null_ptr();
        b.ret(null_p);
        let _ = entry;
        b.func_id()
    };

    let fn_atomic_rc_pthreads = {
        let mut b = mb.begin_ir_builder("rt_atomic_rc_pthreads", Type::I64);
        b.create_and_switch("entry");
        let c16 = b.iconst(Type::U64, 16);
        let rc = b.call(ext_malloc, vec![c16]).unwrap();
        let one = b.iconst(Type::U64, 1);
        let z = b.iconst(Type::U64, 0);
        // Initialize Arc { refcnt: 1, payload: 0 }
        b.atomic_store(Type::U64, rc, one, MemOrder::Release);
        let payload_p = b.ptr_add_const(rc, 8);
        b.atomic_store(Type::U64, payload_p, z, MemOrder::Release);

        let tids = b.stack_alloc(32, 8);
        let null_p = b.null_ptr();
        let wfn = b.func_addr(fn_rc_worker);
        for t in 0u64..4 {
            let tp = b.ptr_add_const(tids, t * 8);
            let _ = b.call(ext_pthread_create, vec![tp, null_p, wfn, rc]);
        }
        for t in 0u64..4 {
            let tp = b.ptr_add_const(tids, t * 8);
            let tid = b.load(Type::U64, tp);
            let _ = b.call(ext_pthread_join, vec![tid, null_p]);
        }

        // Main drops its final Arc reference via atomic_cmpxchg -> must hit 0 -> free!
        let (prev_rc, cas_ok) = b.atomic_cmpxchg(rc, one, z, MemOrder::AcqRel, MemOrder::Acquire);
        let bad_cas = b.icmp(IcmpOp::Ne, prev_rc, one);
        b.trap_if(bad_cas, "arc refcnt leak");
        let one_b = b.bool_const(true);
        let cas_failed = b.icmp(IcmpOp::Ne, cas_ok, one_b);
        b.trap_if(cas_failed, "arc final cas failed");
        let total_u = b.atomic_load(Type::U64, payload_p, MemOrder::Acquire);
        let _ = b.call(ext_free, vec![rc]);
        let total = b.bitcast(Type::I64, total_u);
        b.ret(total); // 4 threads * 50 = 200
        b.func_id()
    };

    // Stdlib intrinsic 5: Zero-shim C struct-by-value FFI via `c_abi::emit_c_call`!
    let fn_c_struct_demo = {
        let mut b = mb.begin_ir_builder("rt_c_scale_point_sum", Type::I64);
        let px = b.add_param("px", Type::I64);
        let py = b.add_param("py", Type::I64);
        let k = b.add_param("k", Type::I64);
        b.create_and_switch("entry");
        let pt = b.stack_alloc(16, 8);
        b.store(Type::I64, pt, px);
        let pt_y = b.ptr_add_const(pt, 8);
        b.store(Type::I64, pt_y, py);
        let scaled = emit_c_call(
            &mut b,
            ext_c_scale_point,
            &[point_cty.clone(), CType::I64],
            Some(&point_cty),
            &[CArgValue::AggregatePtr(pt), CArgValue::Scalar(k)],
            None,
            abi,
        )
        .unwrap();
        let sx = b.load(Type::I64, scaled);
        let sy_p = b.ptr_add_const(scaled, 8);
        let sy = b.load(Type::I64, sy_p);
        let sum = b.add(sx, sy);
        b.ret(sum);
        b.func_id()
    };

    // Stdlib intrinsic 6: print formatted result via variadic `snprintf` + `puts`
    let fn_print_result = {
        let mut b = mb.begin_ir_builder("rt_print_result", Type::I64);
        let val = b.add_param("val", Type::I64);
        b.create_and_switch("entry");
        let buf = b.stack_alloc(64, 8);
        let cap = b.iconst(Type::U64, 64);
        let fmt = b.data_addr(fmt_data);
        let _ = b.call(ext_snprintf, vec![buf, cap, fmt, val]);
        let _ = b.call(ext_puts, vec![buf]);
        let z = b.iconst(Type::I64, 0);
        b.ret(z);
        b.func_id()
    };

    // Now compile REAL `main.rl` source text through the `reflang` lexer/parser/lowerer!
    let main_src = format!(
        r#"
fn run_all() -> i64 {{
    let s1 = sum_to(10);
    let s2 = clamp<i64>(120, 0, 100);
    let s3 = point_dot(3, 4, 5, 6);
    let s4 = eval_expr_demo(30, 12);
    let s5 = rt_vtable_dispatch(4, 5);
    let s6 = rt_stream_sum({threshold});
    let s7 = rt_region_sum(200);
    let s8 = rt_atomic_rc_pthreads();
    let s9 = rt_c_scale_point_sum(3, 7, 10);
    let total = s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9;
    let _p = rt_print_result(total);
    return total;
}}

export fn main(argc: i32, argv: ptr) -> i32 {{
    let _res = run_all();
    return 0;
}}
"#
    );

    let main_fid = sources.add_file("main.rl", &main_src);
    let toks = lex_reflang(main_fid, &main_src);
    let mut parser = Parser { toks, pos: 0 };
    let items = parser.parse_file();

    let mut env = CompilerEnv::new(sources);
    env.callables.insert(
        "clamp_i64".into(),
        (
            Callee::Extern(ext_clamp_i64),
            vec![Type::I64, Type::I64, Type::I64],
            Type::I64,
        ),
    );
    env.callables.insert(
        "sum_to".into(),
        (Callee::Extern(ext_sum_to), vec![Type::I64], Type::I64),
    );
    env.callables.insert(
        "point_dot".into(),
        (
            Callee::Extern(ext_point_dot),
            vec![Type::I64, Type::I64, Type::I64, Type::I64],
            Type::I64,
        ),
    );
    env.callables.insert(
        "eval_expr_demo".into(),
        (
            Callee::Extern(ext_eval_expr),
            vec![Type::I64, Type::I64],
            Type::I64,
        ),
    );
    env.callables.insert(
        "rt_vtable_dispatch".into(),
        (
            Callee::Func(fn_vtable_dispatch),
            vec![Type::I64, Type::I64],
            Type::I64,
        ),
    );
    env.callables.insert(
        "rt_stream_sum".into(),
        (Callee::Func(fn_stream_demo), vec![Type::I64], Type::I64),
    );
    env.callables.insert(
        "rt_region_sum".into(),
        (Callee::Func(fn_region_sum), vec![Type::I64], Type::I64),
    );
    env.callables.insert(
        "rt_atomic_rc_pthreads".into(),
        (Callee::Func(fn_atomic_rc_pthreads), vec![], Type::I64),
    );
    env.callables.insert(
        "rt_c_scale_point_sum".into(),
        (
            Callee::Func(fn_c_struct_demo),
            vec![Type::I64, Type::I64, Type::I64],
            Type::I64,
        ),
    );
    env.callables.insert(
        "rt_print_result".into(),
        (Callee::Func(fn_print_result), vec![Type::I64], Type::I64),
    );

    for item in &items {
        if let Item::Fn(f) = item {
            env.lower_fn(&mut mb, f, &f.name, None);
        }
    }

    mb.finish()
}

#[test]
fn reflang_full_stack_reference_language_end_to_end() {
    let out_dir = std::env::temp_dir().join(format!("bedrock-reflang-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).unwrap();
    let cache_dir = out_dir.join("cache");

    // Compile a real C helper object with `Point c_scale_point(Point p, int64_t k)` (zero C shims!).
    let c_src = r#"
#include <stdint.h>
typedef struct { int64_t x; int64_t y; } Point;
Point c_scale_point(Point p, int64_t k) {
    Point out;
    out.x = p.x * k;
    out.y = p.y * k;
    return out;
}
"#;
    let c_path = out_dir.join("c_ffi_helper.c");
    let c_obj = out_dir.join("c_ffi_helper.o");
    fs::write(&c_path, c_src).unwrap();
    let cc = Command::new("clang")
        .args([
            "-O2",
            "-fPIC",
            "-c",
            c_path.to_str().unwrap(),
            "-o",
            c_obj.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(cc.success(), "clang failed compiling c_ffi_helper.c");

    let mut sources = SourceMap::new();
    let math_mod = compile_math_module(&mut sources);
    let main_mod_v1 = compile_main_module(&mut sources, 4);

    // Expected math for threshold = 4:
    // s1 = sum_to(10) = 55
    // s2 = clamp(120, 0, 100) = 100
    // s3 = point_dot(3,4, 5,6) = 15 + 24 = 39
    // s4 = eval_expr_demo(30, 12) = 42
    // s5 = vtable_dispatch(4, 5) = (4+5) + (4*5) = 29
    // s6 = stream_sum(>4 in 0..10, *2) = (5+6+7+8+9)*2 = 70
    // s7 = region_sum(200) = 0+1+...+199 = 19900
    // s8 = atomic_rc_pthreads() = 4*50 = 200
    // s9 = c_scale_point_sum(3, 7, 10) = 30 + 70 = 100
    // Total = 55+100+39+42+29+70+19900+200+100 = 20535
    let expected_v1 = "reflang=20535";

    // Verify `bounds_check_elim` actually eliminates the redundant slice bounds check in `rt_region_sum`!
    let mut trace_mod = main_mod_v1.clone();
    let trace = optimize_module_with_trace(&mut trace_mod, &OptConfig::default());
    let after_bce = &trace
        .iter()
        .find(|s| s.pass == "bounds_check_elim")
        .unwrap()
        .ir;
    assert!(
        !after_bce.contains("slice index out of bounds"),
        "bounds_check_elim must eliminate redundant loop slice trap:\n{after_bce}"
    );

    let extra_link = vec![c_obj.to_str().unwrap().to_string(), "-lpthread".to_string()];

    // 1. Build at -O3 with DWARF debug info (`-g`) and incremental `.o` cache
    let exe_rel = out_dir.join("reflang_rel");
    let cfg_rel = BuildConfig {
        module_name: "reflang".to_string(),
        optimize: true,
        debug_info: true,
        cache_dir: Some(cache_dir.clone()),
        extra_link_args: extra_link.clone(),
        ..BuildConfig::default()
    };
    let s1 = compile_modules_with_stats(
        &[("math", &math_mod), ("main", &main_mod_v1)],
        &exe_rel,
        &cfg_rel,
    )
    .expect("reflang -O3 build failed");
    assert_eq!((s1.compiled, s1.cached), (2, 0));

    let run1 = Command::new(&exe_rel).output().unwrap();
    assert!(
        run1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run1.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run1.stdout).trim(), expected_v1);

    // 2. Rebuild unchanged -> 0 compiled, 2 cached!
    let s2 = compile_modules_with_stats(
        &[("math", &math_mod), ("main", &main_mod_v1)],
        &exe_rel,
        &cfg_rel,
    )
    .unwrap();
    assert_eq!((s2.compiled, s2.cached), (0, 2));

    // 3. Modify only `main.rl` (threshold = 6 -> stream = (7+8+9)*2 = 48, delta = -22 -> 20513) -> 1 compiled, 1 cached!
    let main_mod_v2 = compile_main_module(&mut sources, 6);
    let expected_v2 = "reflang=20513";
    let s3 = compile_modules_with_stats(
        &[("math", &math_mod), ("main", &main_mod_v2)],
        &exe_rel,
        &cfg_rel,
    )
    .unwrap();
    assert_eq!((s3.compiled, s3.cached), (1, 1));
    let run3 = Command::new(&exe_rel).output().unwrap();
    assert!(run3.status.success());
    assert_eq!(String::from_utf8_lossy(&run3.stdout).trim(), expected_v2);

    // 4. Verify -O0 (`optimize: false`) parity + portable Linux/macOS DWARF `.debug_line` & `.debug_info`
    let exe_dev = out_dir.join("reflang_dev");
    let cfg_dev = BuildConfig {
        module_name: "reflang".to_string(),
        optimize: false,
        debug_info: true,
        cache_dir: Some(cache_dir),
        extra_link_args: extra_link.clone(),
        ..BuildConfig::default()
    };
    compile_modules_with_stats(
        &[("math", &math_mod), ("main", &main_mod_v2)],
        &exe_dev,
        &cfg_dev,
    )
    .expect("reflang -O0 build failed");
    let run_dev = Command::new(&exe_dev).output().unwrap();
    assert!(run_dev.status.success());
    assert_eq!(String::from_utf8_lossy(&run_dev.stdout).trim(), expected_v2);

    if cfg!(target_os = "macos") {
        let dsym_dwarf = std::path::PathBuf::from(format!("{}.dSYM", exe_dev.display()))
            .join("Contents/Resources/DWARF")
            .join(exe_dev.file_name().unwrap());
        let target = if dsym_dwarf.exists() {
            &dsym_dwarf
        } else {
            &exe_dev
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
            txt.contains("math.rl") && txt.contains("main.rl"),
            "missing .rl files in DWARF:\n{txt}"
        );
        assert!(
            txt.contains("total"),
            "missing local variable `total` in DWARF:\n{txt}"
        );
    } else {
        let readelf_line = Command::new("readelf")
            .args(["--debug-dump=decodedline", exe_dev.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(readelf_line.status.success());
        let dl = String::from_utf8_lossy(&readelf_line.stdout);
        assert!(dl.contains("math.rl"), "missing math.rl in DWARF:\n{dl}");
        assert!(dl.contains("main.rl"), "missing main.rl in DWARF:\n{dl}");

        let readelf_info = Command::new("readelf")
            .args(["--debug-dump=info", exe_dev.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(readelf_info.status.success());
        let di = String::from_utf8_lossy(&readelf_info.stdout);
        assert!(
            di.contains("total") && di.contains("prod"),
            "missing reflang local vars in .debug_info:\n{di}"
        );
    }

    // 5. ThinLTO bitcode emission (and full ThinLTO link when lld/macOS ld is available)
    let math_lto_obj = out_dir.join("math_lto.o");
    let cfg_lto_obj = BuildConfig {
        module_name: "math".to_string(),
        optimize: true,
        output_kind: OutputKind::Object,
        lto: LtoMode::Thin,
        ..BuildConfig::default()
    };
    compile_modules_with_stats(&[("math", &math_mod)], &math_lto_obj, &cfg_lto_obj)
        .expect("reflang ThinLTO object emission failed");
    let lto_bytes = fs::read(&math_lto_obj).unwrap();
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
        let exe_lto = out_dir.join("reflang_lto");
        let cfg_lto = BuildConfig {
            module_name: "reflang".to_string(),
            optimize: true,
            lto: LtoMode::Thin,
            extra_link_args: extra_link,
            ..BuildConfig::default()
        };
        compile_modules_with_stats(
            &[("math", &math_mod), ("main", &main_mod_v2)],
            &exe_lto,
            &cfg_lto,
        )
        .expect("reflang ThinLTO link failed");
        let run_lto = Command::new(&exe_lto).output().unwrap();
        assert!(run_lto.status.success());
        assert_eq!(String::from_utf8_lossy(&run_lto.stdout).trim(), expected_v2);
    }

    let _ = fs::remove_dir_all(&out_dir);
}
