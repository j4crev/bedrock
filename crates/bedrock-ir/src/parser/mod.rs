mod body;
mod lexer;
mod lower;
mod raw;

use std::collections::HashMap;
use thiserror::Error;

use crate::ir::{
    BlockId, BranchHint, Callee, DataDecl, DataId, DataInit, DataLinkage, DataRelocTarget,
    DebugField, DebugTypeDecl, DebugTypeId, DebugTypeKind, DebugTypeRef, ExternFn, ExternId,
    FastMathFlags, FnAttrs, FnLinkage, FuncId, InlineHint, LoopHint, MemAttrs, MemOrder,
    MemoryEffect, Module, ParamAttr, SoaField, SoaId, SoaSchema, SourceLoc, StreamElem,
    TbaaTypeDecl, TbaaTypeId, Type, UnrollHint,
};

use self::lexer::{lex_recovering, suggest_closest, TokKind, Token, DISCARD_DST, KNOWN_TYPES};
use self::lower::lower_raw_func_recovering;
use self::raw::{ParsedDataRaw, ParsedFuncRaw, RawDataInit, RawRelocKind};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("parse error at {line}:{col}: {message}")]
pub struct ParseError {
    pub line: usize,
    pub col: usize,
    /// Character length of the offending token/span (0 falls back to token-at-position).
    pub len: usize,
    pub message: String,
    pub fix_hint: Option<String>,
}

impl ParseError {
    pub fn new(line: usize, col: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            col,
            len: 0,
            message: message.into(),
            fix_hint: None,
        }
    }

    pub fn with_len(mut self, len: usize) -> Self {
        self.len = len;
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.fix_hint = Some(hint.into());
        self
    }
}

/// 1-based `(line, col)` source location and optional character length within a `.brir` file.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextLoc {
    pub line: usize,
    pub col: usize,
    pub len: usize,
}

impl TextLoc {
    pub const fn new(line: usize, col: usize) -> Self {
        Self { line, col, len: 0 }
    }

    pub const fn with_len(line: usize, col: usize, len: usize) -> Self {
        Self { line, col, len }
    }
}

/// Side-table mapping parsed IR entities back to their 1-based `.brir` source locations so
/// `verify_module_all` errors can carry exact file/line/column spans.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParseSpans {
    pub data: Vec<TextLoc>,
    pub soas: Vec<TextLoc>,
    pub externs: Vec<TextLoc>,
    pub funcs: Vec<TextLoc>,
    pub trap_handler: Option<TextLoc>,
    pub blocks: HashMap<(FuncId, BlockId), TextLoc>,
    pub insts: HashMap<(FuncId, BlockId, usize), TextLoc>,
    pub terms: HashMap<(FuncId, BlockId), TextLoc>,
}

/// Parses `.brir` source text into a `Module`, returning the first `ParseError` if invalid.
pub fn parse_module(src: &str) -> Result<Module, ParseError> {
    parse_module_with_spans(src).map(|(m, _)| m)
}

/// Parses `.brir` source text into a `(Module, ParseSpans)` pair so verifier errors can report
/// exact source lines and columns in the `.brir` file.
pub fn parse_module_with_spans(src: &str) -> Result<(Module, ParseSpans), ParseError> {
    parse_module_with_spans_all(src).map_err(|mut errs| errs.remove(0))
}

/// Parses `.brir` source text with error recovery, returning all lex/syntax/resolution errors
/// collected across the module in a single pass.
pub fn parse_module_with_spans_all(src: &str) -> Result<(Module, ParseSpans), Vec<ParseError>> {
    let (module, spans, errors) = parse_module_recovering(src);
    if errors.is_empty() {
        Ok((module, spans))
    } else {
        Err(errors)
    }
}

/// Parses `.brir` source text with full error recovery, returning a best-effort partial `Module`,
/// aligned `ParseSpans`, and all `ParseError`s encountered so callers (such as `bedrock check`)
/// can report syntax, resolution, and verification errors in a single pass.
pub fn parse_module_recovering(src: &str) -> (Module, ParseSpans, Vec<ParseError>) {
    let src_lines: Vec<&str> = src.lines().collect();
    let (tokens, mut errors) = lex_recovering(src);
    let mut parser = Parser {
        tokens,
        pos: 0,
        soa_names: HashMap::new(),
        data_names: HashMap::new(),
        debug_type_names: HashMap::new(),
        tbaa_type_names: HashMap::new(),
        errors: Vec::new(),
    };
    let (module, spans) = parser.parse_module_recovering(&src_lines);
    errors.extend(parser.errors);
    (module, spans, errors)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    soa_names: HashMap<String, SoaId>,
    data_names: HashMap<String, DataId>,
    debug_type_names: HashMap<String, DebugTypeId>,
    tbaa_type_names: HashMap<String, TbaaTypeId>,
    errors: Vec<ParseError>,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_at(&self, offset: usize) -> &Token {
        let idx = (self.pos + offset).min(self.tokens.len() - 1);
        &self.tokens[idx]
    }

    fn bump(&mut self) -> Token {
        if self.pos + 1 < self.tokens.len() {
            let cur = &mut self.tokens[self.pos];
            // Move `kind` out without cloning owned Strings/Vecs while preserving `line`/`col`/`len`
            // for `span_from()` lookups on `self.tokens[self.pos - 1]`.
            let kind = std::mem::replace(&mut cur.kind, TokKind::Eof);
            let tok = Token {
                kind,
                line: cur.line,
                col: cur.col,
                len: cur.len,
            };
            self.pos += 1;
            tok
        } else {
            self.tokens[self.pos].clone()
        }
    }

    /// Computes a [`TextLoc`] spanning from `(start_line, start_col)` through the end of the
    /// most recently consumed token (when on the same line).
    fn span_from(&self, start_line: usize, start_col: usize) -> TextLoc {
        if self.pos > 0 {
            let prev = &self.tokens[self.pos - 1];
            if prev.line == start_line && prev.col >= start_col {
                let len = (prev.col + prev.len).saturating_sub(start_col);
                return TextLoc::with_len(start_line, start_col, len);
            }
        }
        TextLoc::new(start_line, start_col)
    }

    fn is_top_level_start(&self) -> bool {
        matches!(
            &self.peek().kind,
            TokKind::Ident(s)
                if matches!(
                    s.as_str(),
                    "data"
                        | "soa"
                        | "dbg_type"
                        | "tbaa"
                        | "trap_handler"
                        | "extern"
                        | "export"
                        | "linkonce"
                        | "tail"
                        | "fn"
                )
        )
    }

    fn sync_top_level(&mut self) {
        let mut depth = 0usize;
        while self.peek().kind != TokKind::Eof {
            match self.peek().kind {
                TokKind::LBrace => {
                    depth += 1;
                    self.bump();
                }
                TokKind::RBrace => {
                    self.bump();
                    if depth == 0 {
                        if self.is_top_level_start() {
                            break;
                        }
                    } else {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
                _ => {
                    if depth == 0 && self.is_top_level_start() {
                        break;
                    }
                    self.bump();
                }
            }
        }
    }

    /// Returns `true` if the current token stream begins a basic block label: `ident:` or
    /// `ident(%p: T, ...):`.
    fn is_block_header_ahead(&self) -> bool {
        if !matches!(self.peek().kind, TokKind::Ident(_)) {
            return false;
        }
        match self.peek_at(1).kind {
            TokKind::Colon => true,
            TokKind::LParen => {
                // Scan ahead to matching `)` and check for trailing `:`.
                let mut idx = 2usize;
                let mut depth = 1usize;
                while idx < 128 {
                    match self.peek_at(idx).kind {
                        TokKind::LParen => depth += 1,
                        TokKind::RParen => {
                            depth -= 1;
                            if depth == 0 {
                                return self.peek_at(idx + 1).kind == TokKind::Colon;
                            }
                        }
                        TokKind::Eof | TokKind::LBrace | TokKind::RBrace => return false,
                        _ => {}
                    }
                    idx += 1;
                }
                false
            }
            _ => false,
        }
    }

    /// Advances past the remainder of `err_line` inside a basic block without consuming `}`, `Eof`,
    /// or the next basic block header.
    fn sync_block_line(&mut self, err_line: usize) {
        let mut advanced = false;
        while !matches!(self.peek().kind, TokKind::RBrace | TokKind::Eof) {
            if self.peek().line != err_line {
                break;
            }
            if advanced && self.is_block_header_ahead() {
                break;
            }
            self.bump();
            advanced = true;
        }
        // Guarantee forward progress if the error happened on an earlier token line.
        if !advanced
            && !matches!(self.peek().kind, TokKind::RBrace | TokKind::Eof)
            && !self.is_block_header_ahead()
        {
            let cur_line = self.peek().line;
            while !matches!(self.peek().kind, TokKind::RBrace | TokKind::Eof)
                && self.peek().line == cur_line
            {
                self.bump();
            }
        }
    }

    fn sync_to_next_block_or_rbrace(&mut self) {
        let mut advanced = false;
        while !matches!(self.peek().kind, TokKind::RBrace | TokKind::Eof) {
            if advanced && self.is_block_header_ahead() {
                break;
            }
            self.bump();
            advanced = true;
        }
    }

    fn err(&self, message: impl Into<String>) -> ParseError {
        let tok = self.peek();
        ParseError::new(tok.line, tok.col, message).with_len(tok.len)
    }

    fn expect(&mut self, expected: &TokKind) -> Result<Token, ParseError> {
        let tok = self.peek().clone();
        if &tok.kind == expected {
            self.bump();
            Ok(tok)
        } else {
            Err(ParseError::new(
                tok.line,
                tok.col,
                format!(
                    "expected {}, got {}",
                    expected.describe(),
                    tok.kind.describe()
                ),
            )
            .with_len(tok.len))
        }
    }

    fn expect_ident(&mut self) -> Result<(String, usize, usize), ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Ident(s) => Ok((s, tok.line, tok.col)),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected identifier, got {}", other.describe()),
            )
            .with_len(tok.len)),
        }
    }

    fn expect_global(&mut self) -> Result<(String, usize, usize), ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Global(s) => Ok((s, tok.line, tok.col)),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected `@symbol`, got {}", other.describe()),
            )
            .with_len(tok.len)
            .with_hint("prefix module-level symbols (functions, externs, data, soa) with `@`")),
        }
    }

    fn expect_local(&mut self) -> Result<(String, usize, usize), ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Local(s) => Ok((s, tok.line, tok.col)),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected `%value`, got {}", other.describe()),
            )
            .with_len(tok.len)
            .with_hint("prefix local SSA values with `%` (e.g. `%x`)")),
        }
    }

    fn expect_dst_local(&mut self) -> Result<(String, usize, usize), ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Local(s) => Ok((s, tok.line, tok.col)),
            TokKind::Ident(ref s) if s == "_" => Ok((DISCARD_DST.to_string(), tok.line, tok.col)),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected `%value` or `_`, got {}", other.describe()),
            )
            .with_len(tok.len)
            .with_hint("bind a result to `%name` or discard it with `_`")),
        }
    }

    fn expect_int(&mut self) -> Result<i64, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) if (i64::MIN as i128..=u64::MAX as i128).contains(&v) => Ok(v as i64),
            TokKind::Int(v) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("integer literal `{v}` out of 64-bit range"),
            )),
            TokKind::UInt(u) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("integer literal `{u}` out of 64-bit range"),
            )),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected integer literal, got {}", other.describe()),
            )),
        }
    }

    fn expect_i64_strict(&mut self, what: &str) -> Result<i64, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) if (i64::MIN as i128..=i64::MAX as i128).contains(&v) => Ok(v as i64),
            TokKind::Int(v) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{v}` out of signed i64 range"),
            )),
            TokKind::UInt(u) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{u}` out of signed i64 range"),
            )),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!(
                    "expected integer literal for {what}, got {}",
                    other.describe()
                ),
            )),
        }
    }

    fn expect_i128_strict(&mut self, what: &str) -> Result<i128, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) => Ok(v),
            TokKind::UInt(u) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{u}` out of signed i128 range"),
            )),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!(
                    "expected integer literal for {what}, got {}",
                    other.describe()
                ),
            )),
        }
    }

    fn expect_u128(&mut self, what: &str) -> Result<u128, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) if v >= 0 => Ok(v as u128),
            TokKind::UInt(u) => Ok(u),
            TokKind::Int(v) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{v}` must be non-negative"),
            )),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!(
                    "expected unsigned integer literal for {what}, got {}",
                    other.describe()
                ),
            )),
        }
    }

    fn expect_u64(&mut self, what: &str) -> Result<u64, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) if (0..=u64::MAX as i128).contains(&v) => Ok(v as u64),
            TokKind::Int(v) if v < 0 => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{v}` must be non-negative"),
            )),
            TokKind::Int(v) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{v}` out of u64 range"),
            )),
            TokKind::UInt(u) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{u}` out of u64 range"),
            )),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!(
                    "expected unsigned integer literal for {what}, got {}",
                    other.describe()
                ),
            )),
        }
    }

    fn expect_iconst_lit(&mut self, ty: Type) -> Result<i128, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) => Ok(v),
            TokKind::UInt(u) => Ok(u as i128),
            TokKind::Ident(ref s) if s == "true" && ty == Type::Bool => Ok(1),
            TokKind::Ident(ref s) if s == "false" && ty == Type::Bool => Ok(0),
            TokKind::Ident(ref s) if s == "null" && ty == Type::Ptr => Ok(0),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected integer literal for `iconst {ty}`, got {}", other.describe()),
            )
            .with_hint("use a decimal, `0x` hex, or `0b` binary integer (`true`/`false` for `bool`, `null` for `ptr`)")),
        }
    }

    fn expect_u32(&mut self, what: &str) -> Result<u32, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) if (0..=u32::MAX as i128).contains(&v) => Ok(v as u32),
            TokKind::Int(v) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{v}` out of u32 range"),
            )),
            TokKind::UInt(u) => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("{what} `{u}` out of u32 range"),
            )),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!(
                    "expected integer literal for {what}, got {}",
                    other.describe()
                ),
            )),
        }
    }

    fn expect_f64(&mut self) -> Result<f64, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Float(ref s) => match s.as_str() {
                "-inf" => Ok(f64::NEG_INFINITY),
                "-nan" => Ok(-f64::NAN),
                other => other.parse::<f64>().map_err(|_| {
                    ParseError::new(
                        tok.line,
                        tok.col,
                        format!("invalid float literal `{other}`"),
                    )
                }),
            },
            TokKind::Int(v) => Ok(v as f64),
            TokKind::UInt(u) => Ok(u as f64),
            TokKind::Ident(ref s) if s == "inf" => Ok(f64::INFINITY),
            TokKind::Ident(ref s) if s == "NaN" || s == "nan" => Ok(f64::NAN),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected float literal, got {}", other.describe()),
            )
            .with_hint(
                "use a decimal/scientific float (e.g. `1.5`, `1e-6`), `inf`, `-inf`, or `nan`",
            )),
        }
    }

    fn expect_f32(&mut self) -> Result<f32, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Float(ref s) => match s.as_str() {
                "-inf" => Ok(f32::NEG_INFINITY),
                "-nan" => Ok(-f32::NAN),
                other => other.parse::<f32>().map_err(|_| {
                    ParseError::new(
                        tok.line,
                        tok.col,
                        format!("invalid float literal `{other}`"),
                    )
                }),
            },
            TokKind::Int(v) => Ok(v as f32),
            TokKind::UInt(u) => Ok(u as f32),
            TokKind::Ident(ref s) if s == "inf" => Ok(f32::INFINITY),
            TokKind::Ident(ref s) if s == "NaN" || s == "nan" => Ok(f32::NAN),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected float literal, got {}", other.describe()),
            )
            .with_hint(
                "use a decimal/scientific float (e.g. `1.5`, `1e-6`), `inf`, `-inf`, or `nan`",
            )),
        }
    }

    fn expect_str(&mut self) -> Result<Vec<u8>, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Str(s) => Ok(s),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected string literal, got {}", other.describe()),
            )),
        }
    }

    fn parse_type(&mut self) -> Result<Type, ParseError> {
        self.parse_type_depth(0)
    }

    fn parse_type_depth(&mut self, depth: usize) -> Result<Type, ParseError> {
        if depth > 32 {
            return Err(self.err("type nesting exceeds maximum depth"));
        }
        let (name, line, col) = self.expect_ident()?;
        match name.as_str() {
            "void" => Ok(Type::Void),
            "bool" => Ok(Type::Bool),
            "i8" => Ok(Type::I8),
            "u8" => Ok(Type::U8),
            "i16" => Ok(Type::I16),
            "u16" => Ok(Type::U16),
            "i32" => Ok(Type::I32),
            "u32" => Ok(Type::U32),
            "i64" => Ok(Type::I64),
            "u64" => Ok(Type::U64),
            "i128" => Ok(Type::I128),
            "u128" => Ok(Type::U128),
            "f32" => Ok(Type::F32),
            "f64" => Ok(Type::F64),
            "ptr" => Ok(Type::Ptr),
            "v16u8" => Ok(Type::V16U8),
            "v32u8" => Ok(Type::V32U8),
            "v64u8" => Ok(Type::V64U8),
            "v8i16" => Ok(Type::V8I16),
            "v8u16" => Ok(Type::V8U16),
            "v4i32" => Ok(Type::V4I32),
            "v8i32" => Ok(Type::V8I32),
            "v16i32" => Ok(Type::V16I32),
            "v2i64" => Ok(Type::V2I64),
            "v4i64" => Ok(Type::V4I64),
            "v4f32" => Ok(Type::V4F32),
            "v8f32" => Ok(Type::V8F32),
            "v16f32" => Ok(Type::V16F32),
            "v2f64" => Ok(Type::V2F64),
            "v4f64" => Ok(Type::V4F64),
            "nxv16u8" => Ok(Type::NxV16U8),
            "nxv8i16" => Ok(Type::NxV8I16),
            "nxv8u16" => Ok(Type::NxV8U16),
            "nxv4i32" => Ok(Type::NxV4I32),
            "nxv2i64" => Ok(Type::NxV2I64),
            "nxv4f32" => Ok(Type::NxV4F32),
            "nxv2f64" => Ok(Type::NxV2F64),
            "soa" => {
                self.expect(&TokKind::LAngle)?;
                let (sname, sl, sc) = self.expect_global()?;
                self.expect(&TokKind::RAngle)?;
                let &sid = self.soa_names.get(&sname).ok_or_else(|| {
                    let mut err = ParseError::new(sl, sc, format!("unknown soa schema `@{sname}`"));
                    if let Some(sug) = suggest_closest(&sname, self.soa_names.keys().map(String::as_str)) {
                        err = err.with_hint(format!("did you mean `@{sug}`? (Note: `soa` schemas must be declared before functions referencing `soa<@Schema>`)"));
                    } else {
                        err = err.with_hint("declare `soa @Schema { ... }` at module top-level before referencing `soa<@Schema>`");
                    }
                    err
                })?;
                Ok(Type::Soa(sid))
            }
            "stream" => {
                self.expect(&TokKind::LAngle)?;
                let inner = self.parse_type_depth(depth + 1)?;
                self.expect(&TokKind::RAngle)?;
                let elem = StreamElem::from_type(inner).ok_or_else(|| {
                    ParseError::new(line, col, format!("type `{inner}` cannot be a stream element"))
                        .with_hint("`stream<T>` accepts scalar types (`bool`, `i8`..`u64`, `f32`, `f64`, `ptr`)")
                })?;
                Ok(Type::Stream(elem))
            }
            "region" => Ok(Type::Region),
            _ => {
                let mut err = ParseError::new(line, col, format!("unknown type `{name}`"));
                if matches!(name.as_str(), "f16" | "bf16") {
                    err = err.with_hint("store half/bf16 values as `u16` and convert with `f16_to_f32`/`f32_to_f16`/`bf16_to_f32`/`f32_to_bf16`");
                } else if matches!(name.as_str(), "int" | "uint" | "isize" | "usize") {
                    err = err.with_hint("use explicit bit-width integer types (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`)");
                } else if matches!(name.as_str(), "float" | "double") {
                    err = err.with_hint("use `f32` or `f64`");
                } else if let Some(sug) = suggest_closest(&name, KNOWN_TYPES.iter().copied()) {
                    err = err.with_hint(format!("did you mean `{sug}`?"));
                }
                Err(err)
            }
        }
    }

    fn parse_ret_types(&mut self) -> Result<Vec<Type>, ParseError> {
        if self.peek().kind == TokKind::LParen {
            self.bump();
            let mut rets = Vec::new();
            if self.peek().kind != TokKind::RParen {
                loop {
                    rets.push(self.parse_type()?);
                    if self.peek().kind == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&TokKind::RParen)?;
            Ok(rets)
        } else {
            let ty = self.parse_type()?;
            if ty == Type::Void {
                Ok(Vec::new())
            } else {
                Ok(vec![ty])
            }
        }
    }

    fn parse_opt_loc(&mut self) -> Result<Option<SourceLoc>, ParseError> {
        if matches!(&self.peek().kind, TokKind::Global(s) if s == "loc") {
            self.bump();
            self.expect(&TokKind::LParen)?;
            let file_bytes = self.expect_str()?;
            let file = String::from_utf8(file_bytes)
                .map_err(|_| self.err("invalid UTF-8 in @loc file name"))?;
            self.expect(&TokKind::Colon)?;
            let line = self.expect_u32("@loc line")?;
            self.expect(&TokKind::Colon)?;
            let col = self.expect_u32("@loc col")?;
            self.expect(&TokKind::RParen)?;
            Ok(Some(SourceLoc { file, line, col }))
        } else {
            Ok(None)
        }
    }

    fn parse_opt_fmf(&mut self) -> FastMathFlags {
        let mut fmf = FastMathFlags::NONE;
        while let TokKind::Ident(s) = &self.peek().kind {
            match s.as_str() {
                "fast" => {
                    self.bump();
                    fmf = FastMathFlags::FAST;
                }
                "nnan" => {
                    self.bump();
                    fmf.nnan = true;
                }
                "ninf" => {
                    self.bump();
                    fmf.ninf = true;
                }
                "nsz" => {
                    self.bump();
                    fmf.nsz = true;
                }
                "arcp" => {
                    self.bump();
                    fmf.arcp = true;
                }
                "contract" => {
                    self.bump();
                    fmf.contract = true;
                }
                "afn" => {
                    self.bump();
                    fmf.afn = true;
                }
                "reassoc" => {
                    self.bump();
                    fmf.reassoc = true;
                }
                _ => break,
            }
        }
        fmf
    }

    fn expect_i128_lit(&mut self) -> Result<i128, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) => Ok(v),
            TokKind::UInt(u) => Ok(u as i128),
            other => Err(ParseError::new(
                tok.line,
                tok.col,
                format!("expected integer literal, got {}", other.describe()),
            )),
        }
    }

    fn parse_opt_fn_attrs(&mut self) -> Result<FnAttrs, ParseError> {
        let mut attrs = FnAttrs::new();
        if self.peek().kind != TokKind::LBracket {
            return Ok(attrs);
        }
        self.bump();
        if self.peek().kind != TokKind::RBracket {
            loop {
                let (key, l, c) = self.expect_ident()?;
                match key.as_str() {
                    "pure" => attrs.memory = MemoryEffect::None,
                    "readonly" => attrs.memory = MemoryEffect::Read,
                    "argmem_read" => attrs.memory = MemoryEffect::ArgMemRead,
                    "argmem_readwrite" => attrs.memory = MemoryEffect::ArgMemReadWrite,
                    "willreturn" => attrs.willreturn = true,
                    "speculatable" => attrs.speculatable = true,
                    "noundef" => attrs.ret_noundef = true,
                    "noinline" => {
                        if attrs.inline == InlineHint::AlwaysInline {
                            return Err(ParseError::new(
                                l,
                                c,
                                "contradictory function attributes `noinline` and `alwaysinline`",
                            )
                            .with_hint("specify at most one of `noinline` or `alwaysinline`"));
                        }
                        attrs.inline = InlineHint::NoInline;
                    }
                    "alwaysinline" => {
                        if attrs.inline == InlineHint::NoInline {
                            return Err(ParseError::new(
                                l,
                                c,
                                "contradictory function attributes `noinline` and `alwaysinline`",
                            )
                            .with_hint("specify at most one of `noinline` or `alwaysinline`"));
                        }
                        attrs.inline = InlineHint::AlwaysInline;
                    }
                    "cold" => attrs.cold = true,
                    other => {
                        return Err(ParseError::new(
                            l,
                            c,
                            format!("unknown function attribute `{other}`"),
                        )
                        .with_hint(
                            "valid function attributes are `pure`, `readonly`, `argmem_read`, `argmem_readwrite`, `willreturn`, `speculatable`, `noundef`, `noinline`, `alwaysinline`, and `cold`",
                        ));
                    }
                }
                if self.peek().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RBracket)?;
        Ok(attrs)
    }

    fn parse_opt_branch_attrs(
        &mut self,
        allow_branch_hint: bool,
    ) -> Result<(Option<LoopHint>, Option<BranchHint>), ParseError> {
        let mut loop_hint: Option<LoopHint> = None;
        let mut branch_hint: Option<BranchHint> = None;
        while self.peek().kind == TokKind::LBracket {
            self.bump();
            if self.peek().kind != TokKind::RBracket {
                loop {
                    let (kw, l, c) = self.expect_ident()?;
                    match kw.as_str() {
                        "likely" => {
                            if !allow_branch_hint {
                                return Err(ParseError::new(
                                    l,
                                    c,
                                    "`[likely]` is only valid on `br_if` terminators",
                                ));
                            }
                            branch_hint = Some(BranchHint::Likely);
                        }
                        "unlikely" => {
                            if !allow_branch_hint {
                                return Err(ParseError::new(
                                    l,
                                    c,
                                    "`[unlikely]` is only valid on `br_if` terminators",
                                ));
                            }
                            branch_hint = Some(BranchHint::Unlikely);
                        }
                        "loop" => {
                            self.expect(&TokKind::LParen)?;
                            let mut hint = loop_hint.unwrap_or_default();
                            if self.peek().kind != TokKind::RParen {
                                loop {
                                    let (key, kl, kc) = self.expect_ident()?;
                                    match key.as_str() {
                                        "vectorize" => {
                                            if self.peek().kind == TokKind::Eq {
                                                self.bump();
                                                let (val, vl, vc) = self.expect_ident()?;
                                                match val.as_str() {
                                                    "true" => hint.vectorize = Some(true),
                                                    "false" => hint.vectorize = Some(false),
                                                    other => {
                                                        return Err(ParseError::new(
                                                            vl,
                                                            vc,
                                                            format!("expected `true` or `false` for `vectorize`, got `{other}`"),
                                                        ));
                                                    }
                                                }
                                            } else {
                                                hint.vectorize = Some(true);
                                            }
                                        }
                                        "vectorize_width" => {
                                            self.expect(&TokKind::Eq)?;
                                            let w = self.expect_u32("loop vectorize_width")?;
                                            hint.vectorize_width = Some(w);
                                        }
                                        "interleave" => {
                                            self.expect(&TokKind::Eq)?;
                                            let ic = self.expect_u32("loop interleave count")?;
                                            hint.interleave_count = Some(ic);
                                        }
                                        "unroll" => {
                                            self.expect(&TokKind::Eq)?;
                                            match &self.peek().kind {
                                                TokKind::Ident(s) if s == "disable" => {
                                                    self.bump();
                                                    hint.unroll = Some(UnrollHint::Disable);
                                                }
                                                TokKind::Ident(s) if s == "full" => {
                                                    self.bump();
                                                    hint.unroll = Some(UnrollHint::Full);
                                                }
                                                _ => {
                                                    let n = self.expect_u32("loop unroll count")?;
                                                    hint.unroll = Some(UnrollHint::Count(n));
                                                }
                                            }
                                        }
                                        "parallel" => {
                                            hint.parallel = true;
                                        }
                                        other => {
                                            return Err(ParseError::new(
                                                kl,
                                                kc,
                                                format!("unknown loop hint `{other}`"),
                                            )
                                            .with_hint(
                                                "valid loop hints are `vectorize[=true|false]`, `vectorize_width=N`, `interleave=N`, `unroll=disable|full|N`, and `parallel`",
                                            ));
                                        }
                                    }
                                    if self.peek().kind == TokKind::Comma {
                                        self.bump();
                                    } else {
                                        break;
                                    }
                                }
                            }
                            self.expect(&TokKind::RParen)?;
                            if !hint.is_empty() {
                                loop_hint = Some(hint);
                            }
                        }
                        other => {
                            return Err(ParseError::new(
                                l,
                                c,
                                format!("expected `loop(...)`, `likely`, or `unlikely` attribute on branch, got `{other}`"),
                            )
                            .with_hint(
                                "syntax: `[likely]`, `[unlikely]`, or `[loop(vectorize, vectorize_width=4, interleave=2, unroll=4, parallel)]`",
                            ));
                        }
                    }
                    if self.peek().kind == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }
        Ok((loop_hint, branch_hint))
    }

    fn parse_mem_attrs(&mut self) -> Result<MemAttrs, ParseError> {
        let mut attrs = MemAttrs::new();
        if self.peek().kind != TokKind::LBracket {
            return Ok(attrs);
        }
        self.bump();
        if self.peek().kind != TokKind::RBracket {
            loop {
                let (key, l, c) = self.expect_ident()?;
                match key.as_str() {
                    "region" => {
                        self.expect(&TokKind::Eq)?;
                        let v = self.expect_int()?;
                        if v < 0 || v > u32::MAX as i64 {
                            return Err(ParseError::new(
                                l,
                                c,
                                format!("region id `{v}` out of range"),
                            ));
                        }
                        attrs.alias_region = Some(v as u32);
                    }
                    "readonly" => attrs.readonly = true,
                    "volatile" => attrs.volatile = true,
                    "nonnull" => attrs.nonnull = true,
                    "align" => {
                        self.expect(&TokKind::Eq)?;
                        let v = self.expect_int()?;
                        if v <= 0 || v > u32::MAX as i64 || !(v as u32).is_power_of_two() {
                            return Err(ParseError::new(
                                l,
                                c,
                                format!("align `{v}` must be a positive power of two"),
                            ));
                        }
                        attrs.align = Some(v as u32);
                    }
                    "range" => {
                        self.expect(&TokKind::Eq)?;
                        let lo = self.expect_i128_lit()?;
                        self.expect(&TokKind::DotDot)?;
                        let hi = self.expect_i128_lit()?;
                        attrs.range = Some((lo, hi));
                    }
                    "tbaa" => {
                        self.expect(&TokKind::Eq)?;
                        let (tname, tl, tc) = self.expect_global()?;
                        let &tid = self.tbaa_type_names.get(&tname).ok_or_else(|| {
                            ParseError::new(tl, tc, format!("unknown tbaa type `@{tname}`"))
                                .with_hint(
                                "declare `tbaa @Name` at module top-level before referencing it",
                            )
                        })?;
                        attrs.tbaa = Some(tid);
                    }
                    other => {
                        return Err(ParseError::new(
                            l,
                            c,
                            format!("unknown memory attribute `{other}`"),
                        )
                        .with_hint("valid memory attributes are `region=N`, `readonly`, `volatile`, `align=N`, `nonnull`, `range=LO..HI`, and `tbaa=@Type`"));
                    }
                }
                if self.peek().kind == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RBracket)?;
        Ok(attrs)
    }

    fn parse_mem_order(&mut self) -> Result<MemOrder, ParseError> {
        let (kw, line, col) = self.expect_ident()?;
        match kw.as_str() {
            "relaxed" => Ok(MemOrder::Relaxed),
            "acquire" => Ok(MemOrder::Acquire),
            "release" => Ok(MemOrder::Release),
            "acq_rel" => Ok(MemOrder::AcqRel),
            "seq_cst" => Ok(MemOrder::SeqCst),
            other => {
                let mut err = ParseError::new(
                    line,
                    col,
                    format!("unknown atomic memory ordering `{other}`"),
                );
                if let Some(sug) = suggest_closest(
                    other,
                    ["relaxed", "acquire", "release", "acq_rel", "seq_cst"],
                ) {
                    err = err.with_hint(format!("did you mean `{sug}`?"));
                } else {
                    err = err.with_hint(
                        "valid orderings are `relaxed`, `acquire`, `release`, `acq_rel`, `seq_cst`",
                    );
                }
                Err(err)
            }
        }
    }

    fn parse_opt_param_attr(&mut self) -> Result<Option<ParamAttr>, ParseError> {
        let is_byval = matches!(&self.peek().kind, TokKind::Ident(s) if s == "byval");
        let is_sret = matches!(&self.peek().kind, TokKind::Ident(s) if s == "sret");
        let is_noalias = matches!(&self.peek().kind, TokKind::Ident(s) if s == "noalias");
        let is_nocapture = matches!(&self.peek().kind, TokKind::Ident(s) if s == "nocapture");
        let is_noundef = matches!(&self.peek().kind, TokKind::Ident(s) if s == "noundef");
        if !is_byval && !is_sret && !is_noalias && !is_nocapture && !is_noundef {
            return Ok(None);
        }
        self.bump();
        if is_noundef {
            return Ok(Some(ParamAttr::NoUndef));
        }
        if is_noalias || is_nocapture {
            let mut readonly = false;
            let mut writeonly = false;
            let mut nocapture = is_nocapture;
            let mut nonnull = false;
            let mut dereferenceable = 0u32;
            if self.peek().kind == TokKind::LParen {
                self.bump();
                if self.peek().kind != TokKind::RParen {
                    loop {
                        let (k, l, c) = self.expect_ident()?;
                        match k.as_str() {
                            "readonly" => readonly = true,
                            "writeonly" => writeonly = true,
                            "nocapture" if is_noalias => nocapture = true,
                            "nonnull" => nonnull = true,
                            "deref" => {
                                self.expect(&TokKind::Eq)?;
                                dereferenceable = self.expect_u32("pointer deref size")?;
                            }
                            other => {
                                return Err(ParseError::new(
                                    l,
                                    c,
                                    format!("unknown pointer attribute modifier `{other}`"),
                                )
                                .with_hint(
                                    "valid modifiers are `readonly`, `writeonly`, `nocapture`, `nonnull`, and `deref=N`",
                                ));
                            }
                        }
                        if self.peek().kind == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RParen)?;
            }
            if is_noalias {
                return Ok(Some(ParamAttr::NoAlias {
                    readonly,
                    writeonly,
                    nocapture,
                    nonnull,
                    dereferenceable,
                }));
            }
            return Ok(Some(ParamAttr::NoCapture {
                readonly,
                writeonly,
                nonnull,
                dereferenceable,
            }));
        }
        self.expect(&TokKind::LParen)?;
        let size = self.expect_u32("param attribute size")?;
        self.expect(&TokKind::Comma)?;
        let align = self.expect_u32("param attribute align")?;
        self.expect(&TokKind::RParen)?;
        if is_byval {
            Ok(Some(ParamAttr::ByVal { size, align }))
        } else {
            Ok(Some(ParamAttr::SRet { size, align }))
        }
    }

    fn parse_data_decl(&mut self, linkage: DataLinkage) -> Result<ParsedDataRaw, ParseError> {
        let mut writable = false;
        let mut thread_local = false;
        let mut unnamed_addr = false;
        loop {
            match &self.peek().kind {
                TokKind::Ident(s) if s == "mut" && !writable => {
                    self.bump();
                    writable = true;
                }
                TokKind::Ident(s) if s == "tls" && !thread_local => {
                    self.bump();
                    thread_local = true;
                }
                TokKind::Ident(s) if s == "unnamed_addr" && !unnamed_addr => {
                    self.bump();
                    unnamed_addr = true;
                }
                _ => break,
            }
        }
        let (name, nl, nc) = self.expect_global()?;
        let id = DataId(self.data_names.len() as u32);
        if self.data_names.insert(name.clone(), id).is_some() {
            return Err(ParseError::new(
                nl,
                nc,
                format!("duplicate data symbol `@{name}`"),
            ));
        }
        if linkage == DataLinkage::Extern {
            let symbol = if self.peek().kind == TokKind::Eq {
                self.bump();
                let sym_bytes = self.expect_str()?;
                String::from_utf8(sym_bytes).map_err(|_| self.err("invalid UTF-8 symbol"))?
            } else {
                DataDecl::default_symbol(&name, DataLinkage::Extern)
            };
            return Ok(ParsedDataRaw {
                name: name.clone(),
                symbol,
                linkage,
                writable,
                thread_local,
                unnamed_addr,
                align: 1,
                items: Vec::new(),
                loc: TextLoc::with_len(nl, nc, name.chars().count() + 1),
            });
        }
        let align = if matches!(&self.peek().kind, TokKind::Ident(s) if s == "align") {
            self.bump();
            self.expect_u32("data align")?
        } else {
            1
        };
        self.expect(&TokKind::Eq)?;
        let items = self.parse_data_init_expr()?;
        let symbol = DataDecl::default_symbol(&name, linkage);
        let loc = TextLoc::with_len(nl, nc, name.chars().count() + 1);
        Ok(ParsedDataRaw {
            name,
            symbol,
            linkage,
            writable,
            thread_local,
            unnamed_addr,
            align,
            items,
            loc,
        })
    }

    fn parse_data_init_expr(&mut self) -> Result<Vec<RawDataInit>, ParseError> {
        match self.peek().kind.clone() {
            TokKind::Str(_) => Ok(vec![RawDataInit::Bytes(self.expect_str()?)]),
            TokKind::Ident(ref s) if s == "zero" => {
                self.bump();
                let n = self.expect_u64("`zero` length")?;
                Ok(vec![RawDataInit::Zero(n)])
            }
            TokKind::LBracket => {
                self.bump();
                let mut items = Vec::new();
                while self.peek().kind != TokKind::RBracket {
                    items.push(self.parse_data_init_item()?);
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
                Ok(items)
            }
            other => Err(self.err(format!(
                "expected string literal, `zero <n>`, or `[...]` data initializer, got {}",
                other.describe()
            ))),
        }
    }

    fn parse_opt_addend(&mut self) -> Result<i64, ParseError> {
        match self.peek().kind {
            TokKind::Plus => {
                self.bump();
                self.expect_int()
            }
            TokKind::Minus => {
                self.bump();
                let n = self.expect_int()?;
                Ok(n.wrapping_neg())
            }
            TokKind::Int(v) if v < 0 => {
                self.bump();
                i64::try_from(v).map_err(|_| {
                    self.err(format!("symbol relocation addend `{v}` out of i64 range"))
                })
            }
            _ => Ok(0),
        }
    }

    fn parse_data_init_item(&mut self) -> Result<RawDataInit, ParseError> {
        if matches!(self.peek().kind, TokKind::Str(_)) {
            return Ok(RawDataInit::Bytes(self.expect_str()?));
        }
        let (kw, line, col) = self.expect_ident()?;
        match kw.as_str() {
            "zero" => {
                let n = self.expect_u64("`zero` length")?;
                Ok(RawDataInit::Zero(n))
            }
            "data" | "func" | "tail_func" | "extern" => {
                let kind = match kw.as_str() {
                    "data" => RawRelocKind::Data,
                    "func" => RawRelocKind::Func,
                    "tail_func" => RawRelocKind::TailFunc,
                    "extern" => RawRelocKind::Extern,
                    _ => unreachable!(),
                };
                let (sym, sl, sc) = self.expect_global()?;
                let addend = self.parse_opt_addend()?;
                Ok(RawDataInit::SymAddr {
                    kind,
                    name: sym,
                    addend,
                    line: sl,
                    col: sc,
                })
            }
            "i8" => {
                let v = self.expect_i64_strict("`i8` data item")?;
                let x = i8::try_from(v).map_err(|_| {
                    ParseError::new(line, col, format!("`i8` data item `{v}` out of range"))
                })?;
                Ok(RawDataInit::Bytes(x.to_le_bytes().to_vec()))
            }
            "u8" => {
                let v = self.expect_u64("`u8` data item")?;
                let x = u8::try_from(v).map_err(|_| {
                    ParseError::new(line, col, format!("`u8` data item `{v}` out of range"))
                })?;
                Ok(RawDataInit::Bytes(x.to_le_bytes().to_vec()))
            }
            "i16" => {
                let v = self.expect_i64_strict("`i16` data item")?;
                let x = i16::try_from(v).map_err(|_| {
                    ParseError::new(line, col, format!("`i16` data item `{v}` out of range"))
                })?;
                Ok(RawDataInit::Bytes(x.to_le_bytes().to_vec()))
            }
            "u16" => {
                let v = self.expect_u64("`u16` data item")?;
                let x = u16::try_from(v).map_err(|_| {
                    ParseError::new(line, col, format!("`u16` data item `{v}` out of range"))
                })?;
                Ok(RawDataInit::Bytes(x.to_le_bytes().to_vec()))
            }
            "i32" => {
                let v = self.expect_i64_strict("`i32` data item")?;
                let x = i32::try_from(v).map_err(|_| {
                    ParseError::new(line, col, format!("`i32` data item `{v}` out of range"))
                })?;
                Ok(RawDataInit::Bytes(x.to_le_bytes().to_vec()))
            }
            "u32" => {
                let v = self.expect_u64("`u32` data item")?;
                let x = u32::try_from(v).map_err(|_| {
                    ParseError::new(line, col, format!("`u32` data item `{v}` out of range"))
                })?;
                Ok(RawDataInit::Bytes(x.to_le_bytes().to_vec()))
            }
            "i64" => {
                let v = self.expect_i64_strict("`i64` data item")?;
                Ok(RawDataInit::Bytes(v.to_le_bytes().to_vec()))
            }
            "u64" => {
                let v = self.expect_u64("`u64` data item")?;
                Ok(RawDataInit::Bytes(v.to_le_bytes().to_vec()))
            }
            "i128" => {
                let v = self.expect_i128_strict("`i128` data item")?;
                Ok(RawDataInit::Bytes(v.to_le_bytes().to_vec()))
            }
            "u128" => {
                let v = self.expect_u128("`u128` data item")?;
                Ok(RawDataInit::Bytes(v.to_le_bytes().to_vec()))
            }
            "f32" => Ok(RawDataInit::Bytes(self.expect_f32()?.to_le_bytes().to_vec())),
            "f64" => Ok(RawDataInit::Bytes(self.expect_f64()?.to_le_bytes().to_vec())),
            other => Err(ParseError::new(
                line,
                col,
                format!("unknown data initializer item `{other}`"),
            )
            .with_hint("valid items are string literals, `zero N`, `i8`..`u128`, `f32`, `f64`, `data @s`, `func @f`, `tail_func @tf`, or `extern @e`")),
        }
    }

    fn parse_debug_type_ref(&mut self) -> Result<DebugTypeRef, ParseError> {
        if matches!(self.peek().kind, TokKind::Global(_)) {
            let (name, l, c) = self.expect_global()?;
            let &id = self.debug_type_names.get(&name).ok_or_else(|| {
                ParseError::new(l, c, format!("unknown dbg_type `@{name}`"))
                    .with_hint("declare `dbg_type @Name = ...` before referencing it")
            })?;
            Ok(DebugTypeRef::Named(id))
        } else {
            let ty = self.parse_type()?;
            Ok(DebugTypeRef::Primitive(ty))
        }
    }

    fn parse_debug_type_decl(
        &mut self,
        debug_types: &mut Vec<DebugTypeDecl>,
    ) -> Result<(), ParseError> {
        let (name, nl, nc) = self.expect_global()?;
        self.expect(&TokKind::Eq)?;
        let (kind_kw, kl, kc) = self.expect_ident()?;
        let kind = match kind_kw.as_str() {
            "struct" | "union" => {
                let (sz_kw, sl, sc) = self.expect_ident()?;
                if sz_kw != "size" {
                    return Err(ParseError::new(
                        sl,
                        sc,
                        format!("expected `size`, got `{sz_kw}`"),
                    ));
                }
                let size_bytes = self.expect_u32("dbg_type size")?;
                let (al_kw, al, ac) = self.expect_ident()?;
                if al_kw != "align" {
                    return Err(ParseError::new(
                        al,
                        ac,
                        format!("expected `align`, got `{al_kw}`"),
                    ));
                }
                let align_bytes = self.expect_u32("dbg_type align")?;
                self.expect(&TokKind::LBrace)?;
                let mut fields = Vec::new();
                if self.peek().kind != TokKind::RBrace {
                    loop {
                        let (fname, _, _) = self.expect_ident()?;
                        self.expect(&TokKind::Colon)?;
                        let fty = self.parse_debug_type_ref()?;
                        let (off_kw, ol, oc) = self.expect_ident()?;
                        if off_kw != "offset" {
                            return Err(ParseError::new(
                                ol,
                                oc,
                                format!("expected `offset` for dbg_type field, got `{off_kw}`"),
                            ));
                        }
                        let offset_bytes = self.expect_u32("dbg_type field offset")?;
                        fields.push(DebugField {
                            name: fname,
                            ty: fty,
                            offset_bytes,
                        });
                        if self.peek().kind == TokKind::Comma {
                            self.bump();
                            if self.peek().kind == TokKind::RBrace {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RBrace)?;
                if kind_kw == "struct" {
                    DebugTypeKind::Struct {
                        size_bytes,
                        align_bytes,
                        fields,
                    }
                } else {
                    DebugTypeKind::Union {
                        size_bytes,
                        align_bytes,
                        fields,
                    }
                }
            }
            "array" => {
                let elem = self.parse_debug_type_ref()?;
                self.expect(&TokKind::LBracket)?;
                let count = self.expect_u32("dbg_type array count")?;
                self.expect(&TokKind::RBracket)?;
                let (sz_kw, sl, sc) = self.expect_ident()?;
                if sz_kw != "size" {
                    return Err(ParseError::new(
                        sl,
                        sc,
                        format!("expected `size`, got `{sz_kw}`"),
                    ));
                }
                let size_bytes = self.expect_u32("dbg_type array size")?;
                let (al_kw, al, ac) = self.expect_ident()?;
                if al_kw != "align" {
                    return Err(ParseError::new(
                        al,
                        ac,
                        format!("expected `align`, got `{al_kw}`"),
                    ));
                }
                let align_bytes = self.expect_u32("dbg_type array align")?;
                DebugTypeKind::Array {
                    elem,
                    count,
                    size_bytes,
                    align_bytes,
                }
            }
            "ptr" => {
                let pointee = self.parse_debug_type_ref()?;
                DebugTypeKind::Pointer { pointee }
            }
            other => {
                return Err(ParseError::new(
                    kl,
                    kc,
                    format!("expected `struct`, `union`, `array`, or `ptr` in `dbg_type`, got `{other}`"),
                ));
            }
        };
        let id = DebugTypeId(debug_types.len() as u32);
        let name_len = name.chars().count() + 1;
        if self.debug_type_names.insert(name.clone(), id).is_some() {
            self.errors.push(
                ParseError::new(nl, nc, format!("duplicate dbg_type `@{name}`")).with_len(name_len),
            );
        } else {
            debug_types.push(DebugTypeDecl { name, kind });
        }
        Ok(())
    }

    fn parse_tbaa_decl(&mut self, tbaa_types: &mut Vec<TbaaTypeDecl>) -> Result<(), ParseError> {
        let (name, nl, nc) = self.expect_global()?;
        let parent = if self.peek().kind == TokKind::Colon {
            self.bump();
            let (pname, pl, pc) = self.expect_global()?;
            let &pid = self.tbaa_type_names.get(&pname).ok_or_else(|| {
                ParseError::new(pl, pc, format!("unknown parent tbaa type `@{pname}`"))
                    .with_hint("declare parent `tbaa @Parent` before child `tbaa @Child : @Parent`")
            })?;
            Some(pid)
        } else {
            None
        };
        let id = TbaaTypeId(tbaa_types.len() as u32);
        let name_len = name.chars().count() + 1;
        if self.tbaa_type_names.insert(name.clone(), id).is_some() {
            self.errors.push(
                ParseError::new(nl, nc, format!("duplicate tbaa type `@{name}`"))
                    .with_len(name_len),
            );
        } else {
            tbaa_types.push(TbaaTypeDecl { name, parent });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_top_level_item(
        &mut self,
        raw_data: &mut Vec<ParsedDataRaw>,
        soas: &mut Vec<SoaSchema>,
        debug_types: &mut Vec<DebugTypeDecl>,
        tbaa_types: &mut Vec<TbaaTypeDecl>,
        raw_trap_handler: &mut Option<(String, TextLoc)>,
        externs: &mut Vec<ExternFn>,
        raw_funcs: &mut Vec<ParsedFuncRaw>,
        spans: &mut ParseSpans,
    ) -> Result<(), ParseError> {
        let (kw, line, col) = self.expect_ident()?;
        match kw.as_str() {
            "data" => {
                raw_data.push(self.parse_data_decl(DataLinkage::Local)?);
            }
            "dbg_type" => {
                self.parse_debug_type_decl(debug_types)?;
            }
            "tbaa" => {
                self.parse_tbaa_decl(tbaa_types)?;
            }
            "trap_handler" => {
                let (name, nl, nc) = self.expect_global()?;
                let loc = TextLoc::with_len(nl, nc, name.chars().count() + 1);
                if raw_trap_handler.is_some() {
                    self.errors.push(
                        ParseError::new(
                            nl,
                            nc,
                            "duplicate `trap_handler` declaration (at most one per module)",
                        )
                        .with_len(loc.len),
                    );
                } else {
                    *raw_trap_handler = Some((name, loc));
                }
            }
            "soa" => {
                let (name, nl, nc) = self.expect_global()?;
                self.expect(&TokKind::LBrace)?;
                let mut fields = Vec::new();
                if self.peek().kind != TokKind::RBrace {
                    loop {
                        let (fname, _, _) = self.expect_ident()?;
                        self.expect(&TokKind::Colon)?;
                        let fty = self.parse_type()?;
                        fields.push(SoaField {
                            name: fname,
                            ty: fty,
                        });
                        if self.peek().kind == TokKind::Comma {
                            self.bump();
                            if self.peek().kind == TokKind::RBrace {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RBrace)?;
                let id = SoaId(soas.len() as u32);
                let name_len = name.chars().count() + 1;
                if self.soa_names.insert(name.clone(), id).is_some() {
                    self.errors.push(
                        ParseError::new(nl, nc, format!("duplicate soa schema `@{name}`"))
                            .with_len(name_len),
                    );
                } else {
                    spans.soas.push(TextLoc::with_len(nl, nc, name_len));
                    soas.push(SoaSchema { name, fields });
                }
            }
            "extern" => {
                let (next_kw, l, c) = self.expect_ident()?;
                if next_kw == "data" {
                    raw_data.push(self.parse_data_decl(DataLinkage::Extern)?);
                    return Ok(());
                }
                if next_kw != "fn" {
                    return Err(ParseError::new(
                        l,
                        c,
                        format!("expected `fn` or `data` after `extern`, got `{next_kw}`"),
                    )
                    .with_len(next_kw.chars().count()));
                }
                let (name, el, ec) = self.expect_global()?;
                let symbol = if self.peek().kind == TokKind::Eq {
                    self.bump();
                    let sym_bytes = self.expect_str()?;
                    String::from_utf8(sym_bytes).map_err(|_| self.err("invalid UTF-8 symbol"))?
                } else {
                    Module::default_extern_symbol(&name)
                };
                self.expect(&TokKind::LParen)?;
                let mut params = Vec::new();
                let mut param_attrs = Vec::new();
                let mut variadic = false;
                if self.peek().kind != TokKind::RParen {
                    loop {
                        if self.peek().kind == TokKind::Ellipsis {
                            self.bump();
                            variadic = true;
                            break;
                        }
                        params.push(self.parse_type()?);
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
                let rets = self.parse_ret_types()?;
                let attrs = self.parse_opt_fn_attrs()?;
                let param_attrs = if param_attrs.iter().any(|a| a.is_some()) {
                    param_attrs
                } else {
                    Vec::new()
                };
                let name_len = name.chars().count() + 1;
                spans.externs.push(TextLoc::with_len(el, ec, name_len));
                externs.push(ExternFn {
                    name,
                    symbol,
                    params,
                    param_attrs,
                    variadic,
                    rets,
                    attrs,
                });
            }
            "export" | "linkonce" => {
                let is_linkonce = kw == "linkonce";
                let (next_kw, l, c) = self.expect_ident()?;
                if next_kw == "data" {
                    let dl = if is_linkonce {
                        DataLinkage::LinkOnce
                    } else {
                        DataLinkage::Export
                    };
                    raw_data.push(self.parse_data_decl(dl)?);
                    return Ok(());
                }
                let is_tail = if next_kw == "tail" {
                    let (fn_kw, fl, fc) = self.expect_ident()?;
                    if fn_kw != "fn" {
                        return Err(ParseError::new(
                            fl,
                            fc,
                            format!("expected `fn` after `{kw} tail`, got `{fn_kw}`"),
                        )
                        .with_len(fn_kw.chars().count()));
                    }
                    true
                } else if next_kw == "fn" {
                    false
                } else {
                    return Err(ParseError::new(
                        l,
                        c,
                        format!(
                            "expected `fn`, `tail fn`, or `data` after `{kw}`, got `{next_kw}`"
                        ),
                    )
                    .with_len(next_kw.chars().count()));
                };
                let fl = if is_linkonce {
                    FnLinkage::LinkOnce
                } else {
                    FnLinkage::Export
                };
                raw_funcs.push(self.parse_raw_func(fl, is_tail)?);
            }
            "tail" => {
                let (fn_kw, l, c) = self.expect_ident()?;
                if fn_kw != "fn" {
                    return Err(ParseError::new(
                        l,
                        c,
                        format!("expected `fn` after `tail`, got `{fn_kw}`"),
                    )
                    .with_len(fn_kw.chars().count()));
                }
                raw_funcs.push(self.parse_raw_func(FnLinkage::Local, true)?);
            }
            "fn" => {
                raw_funcs.push(self.parse_raw_func(FnLinkage::Local, false)?);
            }
            other => {
                return Err(ParseError::new(
                    line,
                    col,
                    format!(
                        "expected `data`, `soa`, `dbg_type`, `tbaa`, `trap_handler`, `extern`, `export`, `linkonce`, `tail`, or `fn`, got `{other}`"
                    ),
                )
                .with_len(other.chars().count()));
            }
        }
        Ok(())
    }

    fn parse_module_recovering(&mut self, src_lines: &[&str]) -> (Module, ParseSpans) {
        let mut raw_data = Vec::new();
        let mut soas = Vec::new();
        let mut debug_types = Vec::new();
        let mut tbaa_types = Vec::new();
        let mut raw_trap_handler: Option<(String, TextLoc)> = None;
        let mut externs = Vec::new();
        let mut raw_funcs = Vec::new();
        let mut spans = ParseSpans::default();

        while self.peek().kind != TokKind::Eof {
            let start_pos = self.pos;
            if let Err(err) = self.parse_top_level_item(
                &mut raw_data,
                &mut soas,
                &mut debug_types,
                &mut tbaa_types,
                &mut raw_trap_handler,
                &mut externs,
                &mut raw_funcs,
                &mut spans,
            ) {
                self.errors.push(err);
                if self.pos == start_pos {
                    self.bump();
                }
                self.sync_top_level();
            }
        }

        let mut symbols: HashMap<String, (Callee, Vec<Type>)> = HashMap::new();
        for (i, ext) in externs.iter().enumerate() {
            if symbols
                .insert(
                    ext.name.clone(),
                    (Callee::Extern(ExternId(i as u32)), ext.rets.clone()),
                )
                .is_some()
            {
                let loc = spans.externs[i];
                self.errors.push(
                    ParseError::new(
                        loc.line,
                        loc.col,
                        format!("duplicate symbol `@{}`", ext.name),
                    )
                    .with_len(loc.len),
                );
            }
        }
        for (i, f) in raw_funcs.iter().enumerate() {
            if symbols
                .insert(
                    f.name.clone(),
                    (Callee::Func(FuncId(i as u32)), f.rets.clone()),
                )
                .is_some()
            {
                self.errors.push(
                    ParseError::new(
                        f.loc.line,
                        f.loc.col,
                        format!("duplicate symbol `@{}`", f.name),
                    )
                    .with_len(f.loc.len),
                );
            }
        }

        // Resolve structured static data initializers now that all data/extern/function symbols exist.
        let mut data = Vec::with_capacity(raw_data.len());
        for rd in raw_data {
            spans.data.push(rd.loc);
            let mut items = Vec::with_capacity(rd.items.len());
            for item in rd.items {
                match item {
                    RawDataInit::Bytes(b) => items.push(DataInit::Bytes(b)),
                    RawDataInit::Zero(n) => items.push(DataInit::Zero(n)),
                    RawDataInit::SymAddr {
                        kind,
                        name,
                        addend,
                        line,
                        col,
                    } => {
                        let sym_len = name.chars().count() + 1;
                        let target = match kind {
                            RawRelocKind::Data => match self.data_names.get(&name) {
                                Some(&did) => Some(DataRelocTarget::Data(did)),
                                None => {
                                    let mut err = ParseError::new(
                                        line,
                                        col,
                                        format!("unknown data symbol `@{name}`"),
                                    )
                                    .with_len(sym_len);
                                    if let Some(sug) = suggest_closest(
                                        &name,
                                        self.data_names.keys().map(String::as_str),
                                    ) {
                                        err = err.with_hint(format!("did you mean `@{sug}`?"));
                                    }
                                    self.errors.push(err);
                                    None
                                }
                            },
                            RawRelocKind::Func => match symbols.get(&name) {
                                Some(&(Callee::Func(fid), _)) => Some(DataRelocTarget::Func(fid)),
                                Some(_) => {
                                    self.errors.push(
                                        ParseError::new(
                                            line,
                                            col,
                                            format!(
                                                "`func @{name}` relocation requires a defined function"
                                            ),
                                        )
                                        .with_len(sym_len)
                                        .with_hint(format!(
                                            "use `extern @{name}` for external function relocations"
                                        )),
                                    );
                                    None
                                }
                                None => {
                                    let mut err = ParseError::new(
                                        line,
                                        col,
                                        format!("unknown function `@{name}`"),
                                    )
                                    .with_len(sym_len);
                                    if let Some(sug) =
                                        suggest_closest(&name, symbols.keys().map(String::as_str))
                                    {
                                        err = err.with_hint(format!("did you mean `@{sug}`?"));
                                    }
                                    self.errors.push(err);
                                    None
                                }
                            },
                            RawRelocKind::TailFunc => match symbols.get(&name) {
                                Some(&(Callee::Func(fid), _)) => {
                                    Some(DataRelocTarget::TailFunc(fid))
                                }
                                Some(_) => {
                                    self.errors.push(
                                        ParseError::new(
                                            line,
                                            col,
                                            format!(
                                                "`tail_func @{name}` relocation requires a defined `tail fn`"
                                            ),
                                        )
                                        .with_len(sym_len),
                                    );
                                    None
                                }
                                None => {
                                    self.errors.push(
                                        ParseError::new(
                                            line,
                                            col,
                                            format!("unknown tail function `@{name}`"),
                                        )
                                        .with_len(sym_len),
                                    );
                                    None
                                }
                            },
                            RawRelocKind::Extern => match symbols.get(&name) {
                                Some(&(Callee::Extern(eid), _)) => {
                                    Some(DataRelocTarget::Extern(eid))
                                }
                                Some(_) => {
                                    self.errors.push(
                                        ParseError::new(
                                            line,
                                            col,
                                            format!(
                                                "`extern @{name}` relocation requires an `extern fn`"
                                            ),
                                        )
                                        .with_len(sym_len)
                                        .with_hint(format!(
                                            "use `func @{name}` for module-defined functions"
                                        )),
                                    );
                                    None
                                }
                                None => {
                                    self.errors.push(
                                        ParseError::new(
                                            line,
                                            col,
                                            format!("unknown extern `@{name}`"),
                                        )
                                        .with_len(sym_len),
                                    );
                                    None
                                }
                            },
                        };
                        if let Some(target) = target {
                            items.push(DataInit::SymAddr { target, addend });
                        }
                    }
                }
            }
            data.push(DataDecl {
                name: rd.name,
                symbol: rd.symbol,
                linkage: rd.linkage,
                writable: rd.writable,
                thread_local: rd.thread_local,
                unnamed_addr: rd.unnamed_addr,
                align: rd.align,
                items,
            });
        }

        let mut functions = Vec::with_capacity(raw_funcs.len());
        for (fi, raw) in raw_funcs.into_iter().enumerate() {
            spans.funcs.push(raw.loc);
            let fid = FuncId(fi as u32);
            let func = lower_raw_func_recovering(
                fid,
                raw,
                &symbols,
                &soas,
                &self.soa_names,
                &self.data_names,
                &mut spans,
                src_lines,
                &mut self.errors,
            );
            functions.push(func);
        }

        let trap_handler = if let Some((name, loc)) = raw_trap_handler {
            spans.trap_handler = Some(loc);
            match symbols.get(&name) {
                Some(&(callee, _)) => Some(callee),
                None => {
                    let mut err = ParseError::new(
                        loc.line,
                        loc.col,
                        format!("unknown trap_handler symbol `@{name}`"),
                    )
                    .with_len(loc.len);
                    if let Some(sug) = suggest_closest(&name, symbols.keys().map(String::as_str)) {
                        err = err.with_hint(format!("did you mean `@{sug}`?"));
                    } else {
                        err = err.with_hint(
                            "declare a matching `fn` or `extern fn` with signature `(ptr, u64, ptr, u64, u32, u32) -> void`",
                        );
                    }
                    self.errors.push(err);
                    None
                }
            }
        } else {
            None
        };

        (
            Module {
                data,
                soas,
                debug_types,
                tbaa_types,
                externs,
                functions,
                trap_handler,
            },
            spans,
        )
    }
}
