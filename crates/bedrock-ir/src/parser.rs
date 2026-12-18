use std::collections::{HashMap, HashSet};
use thiserror::Error;

use crate::ir::{
    AtomicRmwOp, Block, BlockId, BranchTarget, Callee, DataDecl, DataId, DataInit, DataLinkage,
    DataRelocTarget, DebugField, DebugTypeDecl, DebugTypeId, DebugTypeKind, DebugTypeRef, DebugVar,
    ExternFn, ExternId, FastMathFlags, FcmpOp, FloatBinOp, FloatUnaryOp, FnAttrs, FnLinkage,
    FuncId, Function, HalfConvertOp, IcmpOp, InlineHint, Inst, IntBinOp, IntFlags, LoopHint,
    MemAttrs, MemOrder, MemoryEffect, Module, OverflowOp, ParamAttr, SoaField, SoaId, SoaSchema,
    SourceLoc, StreamElem, TbaaTypeDecl, TbaaTypeId, Term, Type, UnrollHint, ValueId,
};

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

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut dp: Vec<usize> = (0..=b.len()).collect();
    for (i, &ac) in a.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let next = (dp[j + 1] + 1).min(dp[j] + 1).min(prev + cost);
            prev = dp[j + 1];
            dp[j + 1] = next;
        }
    }
    dp[b.len()]
}

fn suggest_closest<'a>(
    needle: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<&'a str> {
    let nlen = needle.chars().count();
    if nlen > 128 {
        return None;
    }
    let max_dist = if nlen <= 3 { 1 } else { 2 };
    let mut best: Option<(&'a str, usize)> = None;
    for cand in candidates {
        let clen = cand.chars().count();
        if clen > 128 || clen.abs_diff(nlen) > max_dist {
            continue;
        }
        let d = edit_distance(needle, cand);
        if d <= max_dist && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((cand, d));
        }
    }
    best.map(|(s, _)| s)
}

const KNOWN_TYPES: &[&str] = &[
    "void", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f32",
    "f64", "ptr", "v16u8", "v32u8", "v64u8", "v8i16", "v8u16", "v4i32", "v8i32", "v16i32", "v2i64",
    "v4i64", "v4f32", "v8f32", "v16f32", "v2f64", "v4f64", "nxv16u8", "nxv8i16", "nxv8u16",
    "nxv4i32", "nxv2i64", "nxv4f32", "nxv2f64", "soa", "stream", "region",
];

const KNOWN_OPCODES: &[&str] = &[
    "iconst",
    "fconst",
    "add",
    "sub",
    "mul",
    "sdiv",
    "udiv",
    "srem",
    "urem",
    "and",
    "or",
    "xor",
    "shl",
    "ushr",
    "sshr",
    "rotl",
    "rotr",
    "sadd_overflow",
    "uadd_overflow",
    "ssub_overflow",
    "usub_overflow",
    "smul_overflow",
    "umul_overflow",
    "fneg",
    "fabs",
    "fsqrt",
    "fadd",
    "fsub",
    "fmul",
    "fdiv",
    "fmin",
    "fmax",
    "fma",
    "vreduce_add",
    "f16_to_f32",
    "f32_to_f16",
    "bf16_to_f32",
    "f32_to_bf16",
    "icmp",
    "fcmp",
    "select",
    "zext",
    "sext",
    "trunc",
    "sitofp",
    "uitofp",
    "fptosi",
    "fptoui",
    "fpext",
    "fptrunc",
    "bitcast",
    "ptr_to_int",
    "int_to_ptr",
    "bswap",
    "popcnt",
    "ctz",
    "clz",
    "vsplat",
    "vbitmask",
    "vextract",
    "vinsert",
    "vshuffle",
    "vselect",
    "stack_alloc",
    "data_addr",
    "func_addr",
    "tail_func_addr",
    "ptr_add",
    "load",
    "store",
    "memcpy",
    "memmove",
    "memset",
    "atomic_load",
    "atomic_store",
    "atomic_rmw",
    "atomic_cmpxchg",
    "fence",
    "call",
    "call_indirect",
    "trap_if",
    "soa_alloc",
    "soa_free",
    "soa_load",
    "soa_store",
    "stream_slice",
    "stream_soa",
    "stream_range",
    "stream_map",
    "stream_filter",
    "stream_reduce",
    "stream_count_eq",
    "stream_find_eq",
    "region_enter",
    "region_alloc",
    "region_exit",
    "br",
    "br_if",
    "switch",
    "ret",
    "tail_call",
    "tail_call_indirect",
    "trap",
    "unreachable",
];

/// Internal sentinel for a bare discard `_` binding (distinct from a named local `%_`).
const DISCARD_DST: &str = "\0_discard";

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    Global(String), // @foo.bar
    Local(String),  // %x
    Int(i128),
    UInt(u128), // unsigned integer in (i128::MAX as u128 + 1)..=u128::MAX
    Float(String),
    Str(Vec<u8>),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Colon,
    Comma,
    Eq,
    Arrow,
    FatArrow,
    Plus,
    Minus,
    DotDot,
    Ellipsis,
    Eof,
}

impl TokKind {
    fn describe(&self) -> String {
        match self {
            TokKind::Ident(s) => format!("`{s}`"),
            TokKind::Global(s) => format!("`@{s}`"),
            TokKind::Local(s) => format!("`%{s}`"),
            TokKind::Int(v) => format!("integer `{v}`"),
            TokKind::UInt(u) => format!("integer `{u}`"),
            TokKind::Float(s) => format!("float `{s}`"),
            TokKind::Str(_) => "string literal".to_string(),
            TokKind::LParen => "`(`".to_string(),
            TokKind::RParen => "`)`".to_string(),
            TokKind::LBrace => "`{`".to_string(),
            TokKind::RBrace => "`}`".to_string(),
            TokKind::LBracket => "`[`".to_string(),
            TokKind::RBracket => "`]`".to_string(),
            TokKind::LAngle => "`<`".to_string(),
            TokKind::RAngle => "`>`".to_string(),
            TokKind::Colon => "`:`".to_string(),
            TokKind::Comma => "`,`".to_string(),
            TokKind::Eq => "`=`".to_string(),
            TokKind::Arrow => "`->`".to_string(),
            TokKind::FatArrow => "`=>`".to_string(),
            TokKind::Plus => "`+`".to_string(),
            TokKind::Minus => "`-`".to_string(),
            TokKind::DotDot => "`..`".to_string(),
            TokKind::Ellipsis => "`...`".to_string(),
            TokKind::Eof => "end of file".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    line: usize,
    col: usize,
    len: usize,
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn lex_recovering(src: &str) -> (Vec<Token>, Vec<ParseError>) {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();
    let mut errors = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
                col += 1;
            }
            b'\n' => {
                i += 1;
                line += 1;
                col = 1;
            }
            b';' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokKind::LParen,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokKind::RParen,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'{' => {
                tokens.push(Token {
                    kind: TokKind::LBrace,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'}' => {
                tokens.push(Token {
                    kind: TokKind::RBrace,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'[' => {
                tokens.push(Token {
                    kind: TokKind::LBracket,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b']' => {
                tokens.push(Token {
                    kind: TokKind::RBracket,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'<' => {
                tokens.push(Token {
                    kind: TokKind::LAngle,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'>' => {
                tokens.push(Token {
                    kind: TokKind::RAngle,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b':' => {
                tokens.push(Token {
                    kind: TokKind::Colon,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b',' => {
                tokens.push(Token {
                    kind: TokKind::Comma,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'=' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
                tokens.push(Token {
                    kind: TokKind::FatArrow,
                    line,
                    col,
                    len: 2,
                });
                i += 2;
                col += 2;
            }
            b'=' => {
                tokens.push(Token {
                    kind: TokKind::Eq,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'.' if i + 2 < bytes.len() && bytes[i + 1] == b'.' && bytes[i + 2] == b'.' => {
                tokens.push(Token {
                    kind: TokKind::Ellipsis,
                    line,
                    col,
                    len: 3,
                });
                i += 3;
                col += 3;
            }
            b'.' if i + 1 < bytes.len() && bytes[i + 1] == b'.' => {
                tokens.push(Token {
                    kind: TokKind::DotDot,
                    line,
                    col,
                    len: 2,
                });
                i += 2;
                col += 2;
            }
            b'+' => {
                tokens.push(Token {
                    kind: TokKind::Plus,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'-' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
                tokens.push(Token {
                    kind: TokKind::Arrow,
                    line,
                    col,
                    len: 2,
                });
                i += 2;
                col += 2;
            }
            b'-' if {
                let starts_special_float = |kw: &[u8]| {
                    bytes[i + 1..].starts_with(kw)
                        && (i + 1 + kw.len() >= bytes.len()
                            || !(bytes[i + 1 + kw.len()].is_ascii_alphanumeric()
                                || bytes[i + 1 + kw.len()] == b'_'))
                };
                !(i + 1 < bytes.len()
                    && (bytes[i + 1].is_ascii_digit()
                        || starts_special_float(b"inf")
                        || starts_special_float(b"nan")
                        || starts_special_float(b"NaN")))
            } =>
            {
                tokens.push(Token {
                    kind: TokKind::Minus,
                    line,
                    col,
                    len: 1,
                });
                i += 1;
                col += 1;
            }
            b'"' => {
                let start_line = line;
                let start_col = col;
                i += 1;
                col += 1;
                let mut out = Vec::new();
                let mut had_err = false;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        let esc_col = col;
                        i += 1;
                        col += 1;
                        if i >= bytes.len() {
                            errors.push(
                                ParseError::new(
                                    line,
                                    start_col,
                                    "unterminated escape in string literal",
                                )
                                .with_len(1),
                            );
                            had_err = true;
                            break;
                        }
                        match bytes[i] {
                            b'n' => out.push(b'\n'),
                            b'r' => out.push(b'\r'),
                            b't' => out.push(b'\t'),
                            b'\\' => out.push(b'\\'),
                            b'"' => out.push(b'"'),
                            b'0' => out.push(0),
                            b'x' => {
                                if i + 2 >= bytes.len() {
                                    errors.push(
                                        ParseError::new(
                                            line,
                                            esc_col,
                                            "truncated hex escape `\\x`",
                                        )
                                        .with_len(2),
                                    );
                                    had_err = true;
                                } else {
                                    let (Some(hi), Some(lo)) =
                                        (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
                                    else {
                                        errors.push(
                                            ParseError::new(
                                                line,
                                                esc_col,
                                                "invalid hex escape `\\x`",
                                            )
                                            .with_len(4),
                                        );
                                        had_err = true;
                                        i += 1;
                                        col += 1;
                                        continue;
                                    };
                                    out.push((hi << 4) | lo);
                                    i += 2;
                                    col += 2;
                                }
                            }
                            other => {
                                errors.push(
                                    ParseError::new(
                                        line,
                                        esc_col,
                                        format!("unknown escape `\\{}`", other as char),
                                    )
                                    .with_len(2),
                                );
                                had_err = true;
                            }
                        }
                        i += 1;
                        col += 1;
                    } else {
                        out.push(bytes[i]);
                        if bytes[i] == b'\n' {
                            line += 1;
                            col = 1;
                        } else {
                            col += 1;
                        }
                        i += 1;
                    }
                }
                if i >= bytes.len() {
                    if !had_err {
                        errors.push(
                            ParseError::new(start_line, start_col, "unterminated string literal")
                                .with_len(1),
                        );
                    }
                    break;
                }
                i += 1;
                col += 1;
                let tok_len = if line == start_line {
                    col.saturating_sub(start_col)
                } else {
                    1
                };
                tokens.push(Token {
                    kind: TokKind::Str(out),
                    line: start_line,
                    col: start_col,
                    len: tok_len,
                });
            }
            b'@' | b'%' => {
                let start_col = col;
                let prefix = b;
                i += 1;
                col += 1;
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric()
                        || bytes[i] == b'_'
                        || (prefix == b'@' && bytes[i] == b'.'))
                {
                    i += 1;
                    col += 1;
                }
                if i == start {
                    errors.push(
                        ParseError::new(
                            line,
                            start_col,
                            format!("expected identifier after `{}`", prefix as char),
                        )
                        .with_len(1),
                    );
                    continue;
                }
                let name = src[start..i].to_string();
                let tok_len = col - start_col;
                let kind = if prefix == b'@' {
                    TokKind::Global(name)
                } else {
                    TokKind::Local(name)
                };
                tokens.push(Token {
                    kind,
                    line,
                    col: start_col,
                    len: tok_len,
                });
            }
            b'-' if i + 3 < bytes.len()
                && &bytes[i + 1..i + 4] == b"inf"
                && (i + 4 >= bytes.len()
                    || !(bytes[i + 4].is_ascii_alphanumeric() || bytes[i + 4] == b'_')) =>
            {
                tokens.push(Token {
                    kind: TokKind::Float("-inf".to_string()),
                    line,
                    col,
                    len: 4,
                });
                i += 4;
                col += 4;
            }
            b'-' if i + 3 < bytes.len()
                && (&bytes[i + 1..i + 4] == b"nan" || &bytes[i + 1..i + 4] == b"NaN")
                && (i + 4 >= bytes.len()
                    || !(bytes[i + 4].is_ascii_alphanumeric() || bytes[i + 4] == b'_')) =>
            {
                tokens.push(Token {
                    kind: TokKind::Float("-nan".to_string()),
                    line,
                    col,
                    len: 4,
                });
                i += 4;
                col += 4;
            }
            b'-' | b'0'..=b'9' => {
                let start_col = col;
                let start = i;
                let negative = b == b'-';
                if negative {
                    i += 1;
                    col += 1;
                }
                // Support `0x...` hex and `0b...` binary integer literals (with optional `_` separators).
                if i + 1 < bytes.len()
                    && bytes[i] == b'0'
                    && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B')
                {
                    let radix = if matches!(bytes[i + 1], b'x' | b'X') {
                        16
                    } else {
                        2
                    };
                    i += 2;
                    col += 2;
                    let digits_start = i;
                    let mut clean = String::new();
                    while i < bytes.len()
                        && (bytes[i] == b'_'
                            || (radix == 16 && bytes[i].is_ascii_hexdigit())
                            || (radix == 2 && matches!(bytes[i], b'0' | b'1')))
                    {
                        if bytes[i] != b'_' {
                            clean.push(bytes[i] as char);
                        }
                        i += 1;
                        col += 1;
                    }
                    let tok_len = col - start_col;
                    if clean.is_empty() || i == digits_start {
                        errors.push(
                            ParseError::new(
                                line,
                                start_col,
                                format!(
                                    "invalid base-{radix} integer literal `{}`",
                                    &src[start..i]
                                ),
                            )
                            .with_len(tok_len),
                        );
                        continue;
                    }
                    let Ok(u) = u128::from_str_radix(&clean, radix) else {
                        errors.push(
                            ParseError::new(
                                line,
                                start_col,
                                format!(
                                    "integer literal `{}` out of 128-bit range",
                                    &src[start..i]
                                ),
                            )
                            .with_len(tok_len),
                        );
                        continue;
                    };
                    let kind = if negative {
                        if u > (i128::MAX as u128) + 1 {
                            errors.push(
                                ParseError::new(
                                    line,
                                    start_col,
                                    format!(
                                        "negative integer literal `{}` overflows i128",
                                        &src[start..i]
                                    ),
                                )
                                .with_len(tok_len),
                            );
                            continue;
                        }
                        TokKind::Int((u as i128).wrapping_neg())
                    } else if u <= i128::MAX as u128 {
                        TokKind::Int(u as i128)
                    } else {
                        TokKind::UInt(u)
                    };
                    tokens.push(Token {
                        kind,
                        line,
                        col: start_col,
                        len: tok_len,
                    });
                    continue;
                }
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let mut is_float = false;
                if i < bytes.len() && bytes[i] == b'.' && bytes.get(i + 1) != Some(&b'.') {
                    is_float = true;
                    i += 1;
                    col += 1;
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                        col += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    is_float = true;
                    i += 1;
                    col += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                        col += 1;
                    }
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                        col += 1;
                    }
                }
                let tok_len = col - start_col;
                let slice = &src[start..i];
                let clean: String = slice.chars().filter(|&c| c != '_').collect();
                if is_float {
                    if clean.parse::<f64>().is_err() {
                        errors.push(
                            ParseError::new(
                                line,
                                start_col,
                                format!("invalid float literal `{slice}`"),
                            )
                            .with_len(tok_len),
                        );
                        continue;
                    }
                    tokens.push(Token {
                        kind: TokKind::Float(clean),
                        line,
                        col: start_col,
                        len: tok_len,
                    });
                } else {
                    let kind = if let Ok(val) = clean.parse::<i128>() {
                        TokKind::Int(val)
                    } else if !clean.starts_with('-') {
                        let Ok(u) = clean.parse::<u128>() else {
                            errors.push(
                                ParseError::new(
                                    line,
                                    start_col,
                                    format!("invalid integer literal `{slice}`"),
                                )
                                .with_len(tok_len),
                            );
                            continue;
                        };
                        TokKind::UInt(u)
                    } else {
                        errors.push(
                            ParseError::new(
                                line,
                                start_col,
                                format!("invalid integer literal `{slice}`"),
                            )
                            .with_len(tok_len),
                        );
                        continue;
                    };
                    tokens.push(Token {
                        kind,
                        line,
                        col: start_col,
                        len: tok_len,
                    });
                }
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start_col = col;
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                tokens.push(Token {
                    kind: TokKind::Ident(src[start..i].to_string()),
                    line,
                    col: start_col,
                    len: col - start_col,
                });
            }
            other => {
                let ch = src[i..].chars().next().unwrap_or(other as char);
                errors.push(
                    ParseError::new(line, col, format!("unexpected character `{ch}`")).with_len(1),
                );
                i += ch.len_utf8();
                col += 1;
            }
        }
    }

    tokens.push(Token {
        kind: TokKind::Eof,
        line,
        col,
        len: 1,
    });
    (tokens, errors)
}

/// Locates an exact token `needle` (e.g. `%undef`, `@missing`, `bb_name`) on 1-based `line`
/// starting at or after 1-based `start_col`, respecting identifier boundaries.
fn locate_symbol_in_line(
    src_lines: &[&str],
    line: usize,
    start_col: usize,
    needle: &str,
) -> (usize, usize) {
    let fallback_len = needle.chars().count();
    let Some(line_str) = line
        .checked_sub(1)
        .and_then(|idx| src_lines.get(idx))
        .copied()
    else {
        return (start_col, fallback_len);
    };
    let is_ident_char =
        |c: char, allow_dot: bool| c.is_ascii_alphanumeric() || c == '_' || (allow_dot && c == '.');
    let allow_dot = needle.starts_with('@');
    let start_byte = line_str
        .char_indices()
        .nth(start_col.saturating_sub(1))
        .map(|(b, _)| b)
        .unwrap_or(line_str.len());
    let rest = &line_str[start_byte..];
    let mut search_from = 0usize;
    while let Some(rel) = rest[search_from..].find(needle) {
        let abs = start_byte + search_from + rel;
        let end = abs + needle.len();
        let before_ok = line_str[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c, allow_dot) && c != '%' && c != '@');
        let after_ok = line_str[end..]
            .chars()
            .next()
            .is_none_or(|c| !is_ident_char(c, allow_dot));
        if before_ok && after_ok {
            let col = line_str[..abs].chars().count() + 1;
            return (col, fallback_len);
        }
        search_from += rel + needle.len();
    }
    (start_col, fallback_len)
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

enum RawDataInit {
    Bytes(Vec<u8>),
    Zero(u64),
    SymAddr {
        kind: RawRelocKind,
        name: String,
        addend: i64,
        line: usize,
        col: usize,
    },
}

enum RawRelocKind {
    Data,
    Func,
    TailFunc,
    Extern,
}

struct ParsedDataRaw {
    name: String,
    symbol: String,
    linkage: DataLinkage,
    writable: bool,
    thread_local: bool,
    align: u32,
    items: Vec<RawDataInit>,
    loc: TextLoc,
}

struct RawDebugVar {
    name: String,
    value: String,
    dbg_type: Option<DebugTypeId>,
    arg_index: Option<u32>,
    loc: Option<SourceLoc>,
    line: usize,
    col: usize,
}

struct ParsedFuncRaw {
    name: String,
    linkage: FnLinkage,
    is_tail: bool,
    source_loc: Option<SourceLoc>,
    params: Vec<(String, Type)>,
    param_attrs: Vec<Option<ParamAttr>>,
    rets: Vec<Type>,
    attrs: FnAttrs,
    debug_vars: Vec<RawDebugVar>,
    blocks: Vec<RawBlock>,
    loc: TextLoc,
}

struct RawBlock {
    name: String,
    line: usize,
    col: usize,
    params: Vec<(String, Type)>,
    insts: Vec<(RawInst, Option<SourceLoc>, TextLoc)>,
    term: RawTerm,
    term_loc: Option<SourceLoc>,
    loop_hint: Option<LoopHint>,
    term_span: TextLoc,
}

enum RawInst {
    IConst {
        dst: String,
        ty: Type,
        value: i128,
        line: usize,
        col: usize,
    },
    FConst {
        dst: String,
        ty: Type,
        bits: u64,
        line: usize,
        col: usize,
    },
    IntBin {
        dst: String,
        op: IntBinOp,
        lhs: String,
        rhs: String,
        flags: IntFlags,
        line: usize,
        col: usize,
    },
    IntOverflow {
        dsts: [String; 2],
        op: OverflowOp,
        lhs: String,
        rhs: String,
        line: usize,
        col: usize,
    },
    FloatUnary {
        dst: String,
        op: FloatUnaryOp,
        val: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    FloatBin {
        dst: String,
        op: FloatBinOp,
        lhs: String,
        rhs: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    Fma {
        dst: String,
        a: String,
        b: String,
        c: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    VReduceAdd {
        dst: String,
        val: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    HalfConvert {
        dst: String,
        op: HalfConvertOp,
        val: String,
        line: usize,
        col: usize,
    },
    TrapIf {
        cond: String,
        message: String,
        loc: Option<SourceLoc>,
        line: usize,
        col: usize,
    },
    Assume {
        cond: String,
        line: usize,
        col: usize,
    },
    VScale {
        dst: String,
        ty: Type,
        line: usize,
        col: usize,
    },
    InlineAsm {
        dsts: Vec<String>,
        template: String,
        constraints: String,
        args: Vec<String>,
        ret_tys: Vec<Type>,
        side_effects: bool,
        align_stack: bool,
        intel_dialect: bool,
        line: usize,
        col: usize,
    },
    Icmp {
        dst: String,
        op: IcmpOp,
        lhs: String,
        rhs: String,
        line: usize,
        col: usize,
    },
    Fcmp {
        dst: String,
        op: FcmpOp,
        lhs: String,
        rhs: String,
        fmf: FastMathFlags,
        line: usize,
        col: usize,
    },
    Select {
        dst: String,
        cond: String,
        then_val: String,
        else_val: String,
        line: usize,
        col: usize,
    },
    Zext {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    Sext {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    Trunc {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    IntToFloat {
        dst: String,
        ty: Type,
        val: String,
        signed: bool,
        line: usize,
        col: usize,
    },
    FloatToInt {
        dst: String,
        ty: Type,
        val: String,
        signed: bool,
        line: usize,
        col: usize,
    },
    FpExt {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    FpTrunc {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    Bitcast {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    PtrToInt {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    IntToPtr {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    Bswap {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    VSplat {
        dst: String,
        ty: Type,
        val: String,
        line: usize,
        col: usize,
    },
    VBitmask {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    VExtract {
        dst: String,
        vec: String,
        lane: u32,
        line: usize,
        col: usize,
    },
    VInsert {
        dst: String,
        vec: String,
        val: String,
        lane: u32,
        line: usize,
        col: usize,
    },
    VShuffle {
        dst: String,
        a: String,
        b: String,
        lanes: Vec<u32>,
        line: usize,
        col: usize,
    },
    VSelect {
        dst: String,
        mask: String,
        then_val: String,
        else_val: String,
        line: usize,
        col: usize,
    },
    Popcnt {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    Ctz {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    Clz {
        dst: String,
        val: String,
        line: usize,
        col: usize,
    },
    StackAlloc {
        dst: String,
        size: u32,
        align: u32,
        line: usize,
        col: usize,
    },
    DataAddr {
        dst: String,
        data: String,
        line: usize,
        col: usize,
    },
    FuncAddr {
        dst: String,
        func: String,
        line: usize,
        col: usize,
    },
    TailFuncAddr {
        dst: String,
        func: String,
        line: usize,
        col: usize,
    },
    PtrAdd {
        dst: String,
        base: String,
        offset: String,
        inbounds: bool,
        line: usize,
        col: usize,
    },
    Load {
        dst: String,
        ty: Type,
        addr: String,
        attrs: MemAttrs,
        line: usize,
        col: usize,
    },
    Store {
        ty: Type,
        addr: String,
        val: String,
        attrs: MemAttrs,
        line: usize,
        col: usize,
    },
    Memcpy {
        dst: String,
        src: String,
        len: String,
        line: usize,
        col: usize,
    },
    Memmove {
        dst: String,
        src: String,
        len: String,
        line: usize,
        col: usize,
    },
    Memset {
        dst: String,
        val: String,
        len: String,
        line: usize,
        col: usize,
    },
    AtomicLoad {
        dst: String,
        ty: Type,
        addr: String,
        order: MemOrder,
        line: usize,
        col: usize,
    },
    AtomicStore {
        ty: Type,
        addr: String,
        val: String,
        order: MemOrder,
        line: usize,
        col: usize,
    },
    AtomicRmw {
        dst: String,
        op: AtomicRmwOp,
        addr: String,
        val: String,
        order: MemOrder,
        line: usize,
        col: usize,
    },
    AtomicCmpxchg {
        dsts: [String; 2],
        addr: String,
        expected: String,
        desired: String,
        success: MemOrder,
        failure: MemOrder,
        line: usize,
        col: usize,
    },
    Fence {
        order: MemOrder,
    },
    Call {
        dsts: Vec<String>,
        callee: String,
        args: Vec<String>,
        arg_attrs: Vec<Option<ParamAttr>>,
        line: usize,
        col: usize,
    },
    CallIndirect {
        dsts: Vec<String>,
        callee_ptr: String,
        args: Vec<String>,
        param_tys: Vec<Type>,
        param_attrs: Vec<Option<ParamAttr>>,
        ret_tys: Vec<Type>,
        line: usize,
        col: usize,
    },
    SoaAlloc {
        dst: String,
        schema: String,
        count: String,
        allocator: Option<String>,
        line: usize,
        col: usize,
    },
    SoaFree {
        table: String,
        deallocator: Option<String>,
        line: usize,
        col: usize,
    },
    SoaLoad {
        dst: String,
        schema_field: String,
        table: String,
        index: String,
        line: usize,
        col: usize,
    },
    SoaStore {
        schema_field: String,
        table: String,
        index: String,
        val: String,
        line: usize,
        col: usize,
    },
    StreamSlice {
        dst: String,
        elem: StreamElem,
        base: String,
        len: String,
        alias_region: Option<u32>,
        line: usize,
        col: usize,
    },
    StreamSoa {
        dst: String,
        schema_field: String,
        table: String,
        len: String,
        line: usize,
        col: usize,
    },
    StreamRange {
        dst: String,
        start: String,
        end: String,
        line: usize,
        col: usize,
    },
    StreamMap {
        dst: String,
        stream: String,
        func: String,
        env: Vec<String>,
        line: usize,
        col: usize,
    },
    StreamFilter {
        dst: String,
        stream: String,
        pred: String,
        env: Vec<String>,
        line: usize,
        col: usize,
    },
    StreamReduce {
        dst: String,
        stream: String,
        init: String,
        func: String,
        env: Vec<String>,
        line: usize,
        col: usize,
    },
    StreamCountEq {
        dst: String,
        stream: String,
        needle: String,
        line: usize,
        col: usize,
    },
    StreamFindEq {
        dst: String,
        stream: String,
        needle: String,
        line: usize,
        col: usize,
    },
    RegionEnter {
        dst: String,
        allocator: Option<String>,
        deallocator: Option<String>,
        line: usize,
        col: usize,
    },
    RegionAlloc {
        dst: String,
        region: String,
        size: String,
        align: u32,
        line: usize,
        col: usize,
    },
    RegionExit {
        region: String,
        line: usize,
        col: usize,
    },
}

struct RawTarget {
    block: String,
    args: Vec<String>,
    line: usize,
    col: usize,
}

enum RawTerm {
    Br(RawTarget),
    BrIf {
        cond: String,
        then_target: RawTarget,
        else_target: RawTarget,
        line: usize,
        col: usize,
    },
    Switch {
        scrutinee: String,
        default: RawTarget,
        cases: Vec<(i64, RawTarget)>,
        line: usize,
        col: usize,
    },
    Ret {
        vals: Vec<String>,
        line: usize,
        col: usize,
    },
    TailCall {
        callee: String,
        args: Vec<String>,
        line: usize,
        col: usize,
    },
    TailCallIndirect {
        callee_ptr: String,
        args: Vec<String>,
        param_tys: Vec<Type>,
        ret_tys: Vec<Type>,
        line: usize,
        col: usize,
    },
    Trap {
        message: String,
        loc: Option<SourceLoc>,
    },
    Unreachable,
    /// Synthetic terminator injected after syntax error recovery so downstream checks do not
    /// emit bogus "unterminated block" cascades.
    Recovered,
}

impl RawInst {
    fn dst_names(&self) -> Vec<&str> {
        match self {
            RawInst::IConst { dst, .. }
            | RawInst::FConst { dst, .. }
            | RawInst::IntBin { dst, .. }
            | RawInst::FloatUnary { dst, .. }
            | RawInst::FloatBin { dst, .. }
            | RawInst::Fma { dst, .. }
            | RawInst::VReduceAdd { dst, .. }
            | RawInst::HalfConvert { dst, .. }
            | RawInst::Icmp { dst, .. }
            | RawInst::Fcmp { dst, .. }
            | RawInst::Select { dst, .. }
            | RawInst::Zext { dst, .. }
            | RawInst::Sext { dst, .. }
            | RawInst::Trunc { dst, .. }
            | RawInst::IntToFloat { dst, .. }
            | RawInst::FloatToInt { dst, .. }
            | RawInst::FpExt { dst, .. }
            | RawInst::FpTrunc { dst, .. }
            | RawInst::Bitcast { dst, .. }
            | RawInst::PtrToInt { dst, .. }
            | RawInst::IntToPtr { dst, .. }
            | RawInst::Bswap { dst, .. }
            | RawInst::VSplat { dst, .. }
            | RawInst::VBitmask { dst, .. }
            | RawInst::VExtract { dst, .. }
            | RawInst::VInsert { dst, .. }
            | RawInst::VShuffle { dst, .. }
            | RawInst::VSelect { dst, .. }
            | RawInst::Popcnt { dst, .. }
            | RawInst::Ctz { dst, .. }
            | RawInst::Clz { dst, .. }
            | RawInst::StackAlloc { dst, .. }
            | RawInst::DataAddr { dst, .. }
            | RawInst::FuncAddr { dst, .. }
            | RawInst::TailFuncAddr { dst, .. }
            | RawInst::PtrAdd { dst, .. }
            | RawInst::Load { dst, .. }
            | RawInst::AtomicLoad { dst, .. }
            | RawInst::AtomicRmw { dst, .. }
            | RawInst::SoaAlloc { dst, .. }
            | RawInst::SoaLoad { dst, .. }
            | RawInst::StreamSlice { dst, .. }
            | RawInst::StreamSoa { dst, .. }
            | RawInst::StreamRange { dst, .. }
            | RawInst::StreamMap { dst, .. }
            | RawInst::StreamFilter { dst, .. }
            | RawInst::StreamReduce { dst, .. }
            | RawInst::StreamCountEq { dst, .. }
            | RawInst::StreamFindEq { dst, .. }
            | RawInst::RegionEnter { dst, .. }
            | RawInst::RegionAlloc { dst, .. }
            | RawInst::VScale { dst, .. } => vec![dst.as_str()],
            RawInst::IntOverflow { dsts, .. } | RawInst::AtomicCmpxchg { dsts, .. } => {
                vec![dsts[0].as_str(), dsts[1].as_str()]
            }
            RawInst::Call { dsts, .. }
            | RawInst::CallIndirect { dsts, .. }
            | RawInst::InlineAsm { dsts, .. } => dsts.iter().map(String::as_str).collect(),
            RawInst::TrapIf { .. }
            | RawInst::Assume { .. }
            | RawInst::Store { .. }
            | RawInst::Memcpy { .. }
            | RawInst::Memmove { .. }
            | RawInst::Memset { .. }
            | RawInst::AtomicStore { .. }
            | RawInst::Fence { .. }
            | RawInst::SoaFree { .. }
            | RawInst::SoaStore { .. }
            | RawInst::RegionExit { .. } => Vec::new(),
        }
    }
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
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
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
        loop {
            match &self.peek().kind {
                TokKind::Ident(s) => match s.as_str() {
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
                },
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

    fn parse_opt_loop_hint(&mut self) -> Result<Option<LoopHint>, ParseError> {
        if self.peek().kind != TokKind::LBracket {
            return Ok(None);
        }
        self.bump();
        let (kw, l, c) = self.expect_ident()?;
        if kw != "loop" {
            return Err(ParseError::new(
                l,
                c,
                format!("expected `loop(...)` attribute on branch, got `{kw}`"),
            )
            .with_hint(
                "syntax: `[loop(vectorize, vectorize_width=4, interleave=2, unroll=4, parallel)]`",
            ));
        }
        self.expect(&TokKind::LParen)?;
        let mut hint = LoopHint::new();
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
        self.expect(&TokKind::RBracket)?;
        if hint.is_empty() {
            Ok(None)
        } else {
            Ok(Some(hint))
        }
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
        let is_noundef = matches!(&self.peek().kind, TokKind::Ident(s) if s == "noundef");
        if !is_byval && !is_sret && !is_noalias && !is_noundef {
            return Ok(None);
        }
        self.bump();
        if is_noundef {
            return Ok(Some(ParamAttr::NoUndef));
        }
        if is_noalias {
            let mut readonly = false;
            let mut nonnull = false;
            let mut dereferenceable = 0u32;
            if self.peek().kind == TokKind::LParen {
                self.bump();
                if self.peek().kind != TokKind::RParen {
                    loop {
                        let (k, l, c) = self.expect_ident()?;
                        match k.as_str() {
                            "readonly" => readonly = true,
                            "nonnull" => nonnull = true,
                            "deref" => {
                                self.expect(&TokKind::Eq)?;
                                dereferenceable = self.expect_u32("noalias deref size")?;
                            }
                            other => {
                                return Err(ParseError::new(
                                    l,
                                    c,
                                    format!("unknown noalias modifier `{other}`"),
                                )
                                .with_hint(
                                    "valid modifiers are `readonly`, `nonnull`, and `deref=N`",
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
            return Ok(Some(ParamAttr::NoAlias {
                readonly,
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

    fn parse_raw_func(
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
    ) -> Result<Option<(RawTerm, Option<SourceLoc>, Option<LoopHint>, TextLoc)>, ParseError> {
        match self.peek().kind.clone() {
            TokKind::Local(first_dst) => {
                let tok = self.bump();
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
                Ok(None)
            }
            TokKind::Ident(ref kw)
                if kw == "_"
                    && matches!(self.peek_at(1).kind, TokKind::Eq | TokKind::Comma) =>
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
                Ok(None)
            }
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
                        span,
                    )))
                }
                "unreachable" => {
                    let tok = self.bump();
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((RawTerm::Unreachable, term_loc, None, span)))
                }
                "br" => {
                    let tok = self.bump();
                    let target = self.parse_raw_target()?;
                    let loop_hint = self.parse_opt_loop_hint()?;
                    let span = self.span_from(tok.line, tok.col);
                    let term_loc = self.parse_opt_loc()?;
                    Ok(Some((RawTerm::Br(target), term_loc, loop_hint, span)))
                }
                "br_if" => {
                    let tok = self.bump();
                    let (cond, _, _) = self.expect_local()?;
                    self.expect(&TokKind::Comma)?;
                    let then_target = self.parse_raw_target()?;
                    self.expect(&TokKind::Comma)?;
                    let else_target = self.parse_raw_target()?;
                    let loop_hint = self.parse_opt_loop_hint()?;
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
                    term_span: TextLoc::new(line, col),
                });
            }
            let step_line = self.peek().line;
            match self.parse_block_step(&name, &mut insts) {
                Ok(Some((term, term_loc, loop_hint, term_span))) => {
                    return Ok(RawBlock {
                        name,
                        line,
                        col,
                        params,
                        insts,
                        term,
                        term_loc,
                        loop_hint,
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
                let alias_region = if matches!(self.peek().kind, TokKind::LBracket) {
                    let attrs = self.parse_mem_attrs()?;
                    if attrs.readonly || attrs.volatile {
                        return Err(ParseError::new(
                            line,
                            col,
                            "`stream_slice` only accepts `[region=N]` attribute",
                        ));
                    }
                    attrs.alias_region
                } else {
                    None
                };
                Ok(RawInst::StreamSlice {
                    dst,
                    elem,
                    base,
                    len,
                    alias_region,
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

fn resolve_soa_field(
    schema_field: &str,
    soas: &[SoaSchema],
    soa_names: &HashMap<String, SoaId>,
    line: usize,
    col: usize,
) -> Result<(SoaId, u32, Type), ParseError> {
    let Some((sname, fname)) = schema_field.rsplit_once('.') else {
        return Err(ParseError::new(
            line,
            col,
            format!("expected `@Schema.field`, got `@{schema_field}`"),
        ));
    };
    let &sid = soa_names.get(sname).ok_or_else(|| {
        let mut err = ParseError::new(line, col, format!("unknown soa schema `@{sname}`"));
        if let Some(sug) = suggest_closest(sname, soa_names.keys().map(String::as_str)) {
            err = err.with_hint(format!("did you mean `@{sug}`?"));
        }
        err
    })?;
    let schema = &soas[sid.0 as usize];
    let fidx = schema.field_index(fname).ok_or_else(|| {
        let mut err = ParseError::new(
            line,
            col,
            format!("unknown field `{fname}` on soa `@{sname}`"),
        );
        if let Some(sug) = suggest_closest(fname, schema.fields.iter().map(|f| f.name.as_str())) {
            err = err.with_hint(format!("did you mean `{sug}`?"));
        }
        err
    })?;
    Ok((sid, fidx as u32, schema.fields[fidx].ty))
}

enum ResolveErr {
    Poisoned,
    Err(ParseError),
}

impl From<ParseError> for ResolveErr {
    fn from(e: ParseError) -> Self {
        ResolveErr::Err(e)
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_raw_func_recovering(
    fid: FuncId,
    raw: ParsedFuncRaw,
    symbols: &HashMap<String, (Callee, Vec<Type>)>,
    soas: &[SoaSchema],
    soa_names: &HashMap<String, SoaId>,
    data_names: &HashMap<String, DataId>,
    spans: &mut ParseSpans,
    src_lines: &[&str],
    errors: &mut Vec<ParseError>,
) -> Function {
    let mut func = Function::new_multi(raw.name, raw.rets);
    func.linkage = raw.linkage;
    func.is_tail = raw.is_tail;
    func.source_loc = raw.source_loc;
    func.param_attrs = raw.param_attrs;
    func.attrs = raw.attrs;
    let mut vals: HashMap<String, ValueId> = HashMap::new();
    let mut poisoned_vals: HashSet<String> = HashSet::new();
    let mut block_map: HashMap<String, BlockId> = HashMap::new();

    for (bi, b) in raw.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        spans.blocks.insert(
            (fid, bid),
            TextLoc::with_len(b.line, b.col, b.name.chars().count()),
        );
        if block_map.insert(b.name.clone(), bid).is_some() {
            errors.push(
                ParseError::new(b.line, b.col, format!("duplicate block `{}`", b.name))
                    .with_len(b.name.chars().count()),
            );
        }
    }

    for (pname, pty) in raw.params {
        if vals.contains_key(&pname) {
            let (scol, slen) =
                locate_symbol_in_line(src_lines, raw.loc.line, raw.loc.col, &format!("%{pname}"));
            errors.push(
                ParseError::new(
                    raw.loc.line,
                    scol,
                    format!("duplicate parameter SSA value `%{pname}`"),
                )
                .with_len(slen),
            );
            continue;
        }
        let id = func.alloc_value(pty, Some(pname.clone()));
        vals.insert(pname, id);
        func.params.push(id);
    }

    let mut block_params: Vec<Vec<ValueId>> = Vec::with_capacity(raw.blocks.len());
    for b in &raw.blocks {
        let mut ps = Vec::with_capacity(b.params.len());
        for (pname, pty) in &b.params {
            if vals.contains_key(pname) {
                let (scol, slen) =
                    locate_symbol_in_line(src_lines, b.line, b.col, &format!("%{pname}"));
                errors.push(
                    ParseError::new(b.line, scol, format!("duplicate SSA value `%{pname}`"))
                        .with_len(slen),
                );
                continue;
            }
            let id = func.alloc_value(*pty, Some(pname.clone()));
            vals.insert(pname.clone(), id);
            ps.push(id);
        }
        block_params.push(ps);
    }

    // Compute RPO visit order over raw blocks so valid non-RPO SSA defs are lowered before uses.
    let num_blocks = raw.blocks.len();
    let mut visit_order = Vec::with_capacity(num_blocks);
    if num_blocks > 0 {
        let mut visited = vec![false; num_blocks];
        let mut postorder = Vec::with_capacity(num_blocks);
        let mut stack: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((bi, expanded)) = stack.pop() {
            if expanded {
                postorder.push(bi);
                continue;
            }
            if visited[bi] {
                continue;
            }
            visited[bi] = true;
            stack.push((bi, true));
            let mut succs = Vec::new();
            match &raw.blocks[bi].term {
                RawTerm::Br(t) => {
                    if let Some(&id) = block_map.get(&t.block) {
                        succs.push(id.0 as usize);
                    }
                }
                RawTerm::BrIf {
                    then_target,
                    else_target,
                    ..
                } => {
                    if let Some(&id) = block_map.get(&then_target.block) {
                        succs.push(id.0 as usize);
                    }
                    if let Some(&id) = block_map.get(&else_target.block) {
                        succs.push(id.0 as usize);
                    }
                }
                RawTerm::Switch { default, cases, .. } => {
                    if let Some(&id) = block_map.get(&default.block) {
                        succs.push(id.0 as usize);
                    }
                    for (_, t) in cases {
                        if let Some(&id) = block_map.get(&t.block) {
                            succs.push(id.0 as usize);
                        }
                    }
                }
                RawTerm::Ret { .. }
                | RawTerm::TailCall { .. }
                | RawTerm::TailCallIndirect { .. }
                | RawTerm::Trap { .. }
                | RawTerm::Unreachable
                | RawTerm::Recovered => {}
            }
            for s in succs.into_iter().rev() {
                if !visited[s] {
                    stack.push((s, false));
                }
            }
        }
        postorder.reverse();
        visit_order.extend(postorder);
        for (bi, &v) in visited.iter().enumerate() {
            if !v {
                visit_order.push(bi);
            }
        }
    }

    let resolve_val = |vals: &HashMap<String, ValueId>,
                       poisoned: &HashSet<String>,
                       name: &str,
                       line: usize,
                       col: usize|
     -> Result<ValueId, ResolveErr> {
        if let Some(&id) = vals.get(name) {
            return Ok(id);
        }
        if poisoned.contains(name) {
            return Err(ResolveErr::Poisoned);
        }
        let needle = format!("%{name}");
        let (scol, slen) = locate_symbol_in_line(src_lines, line, col, &needle);
        let mut err =
            ParseError::new(line, scol, format!("undefined SSA value `%{name}`")).with_len(slen);
        if let Some(sug) = suggest_closest(name, vals.keys().map(String::as_str)) {
            err = err.with_hint(format!("did you mean `%{sug}`?"));
        }
        Err(ResolveErr::Err(err))
    };

    let mut raw_slots: Vec<Option<RawBlock>> = raw.blocks.into_iter().map(Some).collect();
    let mut lowered_slots: Vec<Option<Block>> = vec![None; num_blocks];
    for bi in visit_order {
        let bid = BlockId(bi as u32);
        let b = raw_slots[bi].take().unwrap();
        let mut block = Block {
            name: b.name,
            params: std::mem::take(&mut block_params[bi]),
            insts: Vec::with_capacity(b.insts.len()),
            inst_locs: Vec::new(),
            term: Term::Unterminated,
            term_loc: b.term_loc,
            loop_hint: b.loop_hint,
        };
        spans.terms.insert((fid, bid), b.term_span);
        for (ri, inst_loc, inst_span) in b.insts {
            let dst_names: Vec<String> = ri
                .dst_names()
                .into_iter()
                .filter(|&d| d != DISCARD_DST)
                .map(str::to_string)
                .collect();
            let pre_len = block.insts.len();
            let insts = &mut block.insts;
            let res: Result<(), ResolveErr> = (|| {
                let resolve_val =
                    |vals: &HashMap<String, ValueId>, name: &str, line: usize, col: usize| {
                        resolve_val(vals, &poisoned_vals, name, line, col)
                    };
                match ri {
                    RawInst::IConst {
                        dst,
                        ty,
                        value,
                        line,
                        col,
                    } => {
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::IConst { dst: id, ty, value });
                    }
                    RawInst::FConst {
                        dst,
                        ty,
                        bits,
                        line,
                        col,
                    } => {
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FConst { dst: id, ty, bits });
                    }
                    RawInst::IntBin {
                        dst,
                        op,
                        lhs,
                        rhs,
                        flags,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let ty = func.value_type(lhs_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::IntBin {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            flags,
                        });
                    }
                    RawInst::IntOverflow {
                        dsts,
                        op,
                        lhs,
                        rhs,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let ty = func.value_type(lhs_id).unwrap();
                        let [d0, d1] = dsts;
                        let r0 = define_val(&mut func, &mut vals, d0, ty, line, col)?;
                        let r1 = define_val(&mut func, &mut vals, d1, Type::Bool, line, col)?;
                        insts.push(Inst::IntOverflow {
                            dsts: [r0, r1],
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                        });
                    }
                    RawInst::FloatUnary {
                        dst,
                        op,
                        val,
                        fmf,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FloatUnary {
                            dst: id,
                            op,
                            val: val_id,
                            fmf,
                        });
                    }
                    RawInst::FloatBin {
                        dst,
                        op,
                        lhs,
                        rhs,
                        fmf,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let ty = func.value_type(lhs_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FloatBin {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            fmf,
                        });
                    }
                    RawInst::Fma {
                        dst,
                        a,
                        b,
                        c,
                        fmf,
                        line,
                        col,
                    } => {
                        let a_id = resolve_val(&vals, &a, line, col)?;
                        let b_id = resolve_val(&vals, &b, line, col)?;
                        let c_id = resolve_val(&vals, &c, line, col)?;
                        let ty = func.value_type(a_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Fma {
                            dst: id,
                            a: a_id,
                            b: b_id,
                            c: c_id,
                            fmf,
                        });
                    }
                    RawInst::VReduceAdd {
                        dst,
                        val,
                        fmf,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let out_ty = func
                            .value_type(val_id)
                            .and_then(Type::vec_elem)
                            .unwrap_or(Type::F32);
                        let id = define_val(&mut func, &mut vals, dst, out_ty, line, col)?;
                        insts.push(Inst::VReduceAdd {
                            dst: id,
                            val: val_id,
                            fmf,
                        });
                    }
                    RawInst::HalfConvert {
                        dst,
                        op,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let vty = func.value_type(val_id).unwrap();
                        let out_ty = match (op, vty) {
                            (HalfConvertOp::Bf16ToF32, Type::V16U8 | Type::V8U16) => Type::V8F32,
                            (HalfConvertOp::Bf16ToF32, Type::V32U8) => Type::V16F32,
                            (HalfConvertOp::F32ToBf16, Type::V8F32) => Type::V8U16,
                            (HalfConvertOp::F32ToBf16, Type::V16F32) => Type::V32U8,
                            (HalfConvertOp::F16ToF32 | HalfConvertOp::Bf16ToF32, _) => Type::F32,
                            (HalfConvertOp::F32ToF16 | HalfConvertOp::F32ToBf16, _) => Type::U16,
                        };
                        let id = define_val(&mut func, &mut vals, dst, out_ty, line, col)?;
                        insts.push(Inst::HalfConvert {
                            dst: id,
                            op,
                            val: val_id,
                        });
                    }
                    RawInst::TrapIf {
                        cond,
                        message,
                        loc,
                        line,
                        col,
                    } => {
                        let cond_id = resolve_val(&vals, &cond, line, col)?;
                        insts.push(Inst::TrapIf {
                            cond: cond_id,
                            message,
                            loc,
                        });
                    }
                    RawInst::Assume { cond, line, col } => {
                        let cond_id = resolve_val(&vals, &cond, line, col)?;
                        insts.push(Inst::Assume { cond: cond_id });
                    }
                    RawInst::VScale { dst, ty, line, col } => {
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::VScale { dst: id, ty });
                    }
                    RawInst::InlineAsm {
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
                    } => {
                        let mut arg_ids = Vec::with_capacity(args.len());
                        for a in args {
                            arg_ids.push(resolve_val(&vals, &a, line, col)?);
                        }
                        if dsts.len() != ret_tys.len() {
                            return Err(ResolveErr::Err(ParseError::new(
                                line,
                                col,
                                format!(
                                    "`asm` returns {} values, but {} bindings were provided",
                                    ret_tys.len(),
                                    dsts.len()
                                ),
                            )));
                        }
                        let mut dst_ids = Vec::with_capacity(dsts.len());
                        for (d, &rt) in dsts.into_iter().zip(ret_tys.iter()) {
                            dst_ids.push(define_val(&mut func, &mut vals, d, rt, line, col)?);
                        }
                        insts.push(Inst::InlineAsm {
                            dsts: dst_ids,
                            template,
                            constraints,
                            args: arg_ids,
                            ret_tys,
                            side_effects,
                            align_stack,
                            intel_dialect,
                        });
                    }
                    RawInst::Icmp {
                        dst,
                        op,
                        lhs,
                        rhs,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let lty = func.value_type(lhs_id).unwrap();
                        let res_ty = if lty.is_vec() { lty } else { Type::Bool };
                        let id = define_val(&mut func, &mut vals, dst, res_ty, line, col)?;
                        insts.push(Inst::Icmp {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                        });
                    }
                    RawInst::Fcmp {
                        dst,
                        op,
                        lhs,
                        rhs,
                        fmf,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let lty = func.value_type(lhs_id).unwrap();
                        let res_ty = lty.float_vec_mask().unwrap_or(Type::Bool);
                        let id = define_val(&mut func, &mut vals, dst, res_ty, line, col)?;
                        insts.push(Inst::Fcmp {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            fmf,
                        });
                    }
                    RawInst::Select {
                        dst,
                        cond,
                        then_val,
                        else_val,
                        line,
                        col,
                    } => {
                        let cond_id = resolve_val(&vals, &cond, line, col)?;
                        let then_id = resolve_val(&vals, &then_val, line, col)?;
                        let else_id = resolve_val(&vals, &else_val, line, col)?;
                        let ty = func.value_type(then_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Select {
                            dst: id,
                            cond: cond_id,
                            then_val: then_id,
                            else_val: else_id,
                        });
                    }
                    RawInst::Zext {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Zext {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::Sext {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Sext {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::Trunc {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Trunc {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::IntToFloat {
                        dst,
                        ty,
                        val,
                        signed,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::IntToFloat {
                            dst: id,
                            ty,
                            val: val_id,
                            signed,
                        });
                    }
                    RawInst::FloatToInt {
                        dst,
                        ty,
                        val,
                        signed,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FloatToInt {
                            dst: id,
                            ty,
                            val: val_id,
                            signed,
                        });
                    }
                    RawInst::FpExt {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FpExt {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::FpTrunc {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FpTrunc {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::Bitcast {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Bitcast {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::PtrToInt {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::PtrToInt {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::IntToPtr {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::IntToPtr {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::Bswap {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Bswap {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::VSplat {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::VSplat {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::VBitmask {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let vty = func.value_type(val_id).unwrap();
                        let mask_ty = vty.bitmask_type().unwrap_or(Type::I32);
                        let id = define_val(&mut func, &mut vals, dst, mask_ty, line, col)?;
                        insts.push(Inst::VBitmask {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::VExtract {
                        dst,
                        vec,
                        lane,
                        line,
                        col,
                    } => {
                        let vec_id = resolve_val(&vals, &vec, line, col)?;
                        let elem_ty = func
                            .value_type(vec_id)
                            .and_then(Type::vec_elem)
                            .unwrap_or(Type::I32);
                        let id = define_val(&mut func, &mut vals, dst, elem_ty, line, col)?;
                        insts.push(Inst::VExtract {
                            dst: id,
                            vec: vec_id,
                            lane,
                        });
                    }
                    RawInst::VInsert {
                        dst,
                        vec,
                        val,
                        lane,
                        line,
                        col,
                    } => {
                        let vec_id = resolve_val(&vals, &vec, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let vty = func.value_type(vec_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, vty, line, col)?;
                        insts.push(Inst::VInsert {
                            dst: id,
                            vec: vec_id,
                            val: val_id,
                            lane,
                        });
                    }
                    RawInst::VShuffle {
                        dst,
                        a,
                        b,
                        lanes,
                        line,
                        col,
                    } => {
                        let a_id = resolve_val(&vals, &a, line, col)?;
                        let b_id = resolve_val(&vals, &b, line, col)?;
                        let vty = func.value_type(a_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, vty, line, col)?;
                        insts.push(Inst::VShuffle {
                            dst: id,
                            a: a_id,
                            b: b_id,
                            lanes,
                        });
                    }
                    RawInst::VSelect {
                        dst,
                        mask,
                        then_val,
                        else_val,
                        line,
                        col,
                    } => {
                        let mask_id = resolve_val(&vals, &mask, line, col)?;
                        let then_id = resolve_val(&vals, &then_val, line, col)?;
                        let else_id = resolve_val(&vals, &else_val, line, col)?;
                        let vty = func.value_type(then_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, vty, line, col)?;
                        insts.push(Inst::VSelect {
                            dst: id,
                            mask: mask_id,
                            then_val: then_id,
                            else_val: else_id,
                        });
                    }
                    RawInst::Popcnt {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Popcnt {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::Ctz {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Ctz {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::Clz {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Clz {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::StackAlloc {
                        dst,
                        size,
                        align,
                        line,
                        col,
                    } => {
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::StackAlloc {
                            dst: id,
                            size,
                            align,
                        });
                    }
                    RawInst::DataAddr {
                        dst,
                        data,
                        line,
                        col,
                    } => {
                        let &did = data_names.get(&data).ok_or_else(|| {
                            let mut err = ParseError::new(
                                line,
                                col,
                                format!("unknown data symbol `@{data}`"),
                            );
                            if let Some(sug) =
                                suggest_closest(&data, data_names.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::DataAddr { dst: id, data: did });
                    }
                    RawInst::FuncAddr {
                        dst,
                        func: fname,
                        line,
                        col,
                    } => {
                        let &(callee_ref, _) = symbols.get(&fname).ok_or_else(|| {
                            let mut err =
                                ParseError::new(line, col, format!("unknown function `@{fname}`"));
                            if let Some(sug) =
                                suggest_closest(&fname, symbols.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::FuncAddr {
                            dst: id,
                            callee: callee_ref,
                        });
                    }
                    RawInst::TailFuncAddr {
                        dst,
                        func: fname,
                        line,
                        col,
                    } => {
                        let &(callee_ref, _) = symbols.get(&fname).ok_or_else(|| {
                            let mut err =
                                ParseError::new(line, col, format!("unknown function `@{fname}`"));
                            if let Some(sug) =
                                suggest_closest(&fname, symbols.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let Callee::Func(fid) = callee_ref else {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!("`tail_func_addr` requires a defined `tail fn`, got extern `@{fname}`"),
                        )
                        .into());
                        };
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::TailFuncAddr { dst: id, func: fid });
                    }
                    RawInst::PtrAdd {
                        dst,
                        base,
                        offset,
                        inbounds,
                        line,
                        col,
                    } => {
                        let base_id = resolve_val(&vals, &base, line, col)?;
                        let offset_id = resolve_val(&vals, &offset, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::PtrAdd {
                            dst: id,
                            base: base_id,
                            offset: offset_id,
                            inbounds,
                        });
                    }
                    RawInst::Load {
                        dst,
                        ty,
                        addr,
                        attrs,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Load {
                            dst: id,
                            ty,
                            addr: addr_id,
                            attrs,
                        });
                    }
                    RawInst::Store {
                        ty,
                        addr,
                        val,
                        attrs,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        insts.push(Inst::Store {
                            ty,
                            addr: addr_id,
                            val: val_id,
                            attrs,
                        });
                    }
                    RawInst::Memcpy {
                        dst,
                        src,
                        len,
                        line,
                        col,
                    } => {
                        let dst_id = resolve_val(&vals, &dst, line, col)?;
                        let src_id = resolve_val(&vals, &src, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        insts.push(Inst::Memcpy {
                            dst: dst_id,
                            src: src_id,
                            len: len_id,
                        });
                    }
                    RawInst::Memmove {
                        dst,
                        src,
                        len,
                        line,
                        col,
                    } => {
                        let dst_id = resolve_val(&vals, &dst, line, col)?;
                        let src_id = resolve_val(&vals, &src, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        insts.push(Inst::Memmove {
                            dst: dst_id,
                            src: src_id,
                            len: len_id,
                        });
                    }
                    RawInst::Memset {
                        dst,
                        val,
                        len,
                        line,
                        col,
                    } => {
                        let dst_id = resolve_val(&vals, &dst, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        insts.push(Inst::Memset {
                            dst: dst_id,
                            val: val_id,
                            len: len_id,
                        });
                    }
                    RawInst::AtomicLoad {
                        dst,
                        ty,
                        addr,
                        order,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::AtomicLoad {
                            dst: id,
                            ty,
                            addr: addr_id,
                            order,
                        });
                    }
                    RawInst::AtomicStore {
                        ty,
                        addr,
                        val,
                        order,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        insts.push(Inst::AtomicStore {
                            ty,
                            addr: addr_id,
                            val: val_id,
                            order,
                        });
                    }
                    RawInst::AtomicRmw {
                        dst,
                        op,
                        addr,
                        val,
                        order,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::AtomicRmw {
                            dst: id,
                            op,
                            addr: addr_id,
                            val: val_id,
                            order,
                        });
                    }
                    RawInst::AtomicCmpxchg {
                        dsts,
                        addr,
                        expected,
                        desired,
                        success,
                        failure,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let expected_id = resolve_val(&vals, &expected, line, col)?;
                        let desired_id = resolve_val(&vals, &desired, line, col)?;
                        let ty = func.value_type(expected_id).unwrap();
                        let [d0, d1] = dsts;
                        let r0 = define_val(&mut func, &mut vals, d0, ty, line, col)?;
                        let r1 = define_val(&mut func, &mut vals, d1, Type::Bool, line, col)?;
                        insts.push(Inst::AtomicCmpxchg {
                            dsts: [r0, r1],
                            addr: addr_id,
                            expected: expected_id,
                            desired: desired_id,
                            success,
                            failure,
                        });
                    }
                    RawInst::Fence { order } => {
                        insts.push(Inst::Fence { order });
                    }
                    RawInst::Call {
                        dsts,
                        callee,
                        args,
                        arg_attrs,
                        line,
                        col,
                    } => {
                        let (callee_ref, ret_tys) = symbols.get(&callee).ok_or_else(|| {
                            let mut err =
                                ParseError::new(line, col, format!("unknown function `@{callee}`"));
                            if let Some(sug) =
                                suggest_closest(&callee, symbols.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let mut arg_ids = Vec::with_capacity(args.len());
                        for a in args {
                            arg_ids.push(resolve_val(&vals, &a, line, col)?);
                        }
                        if dsts.len() != ret_tys.len() {
                            let hint = if dsts.is_empty() && !ret_tys.is_empty() {
                                format!(
                                "bind the return value(s) or discard with `_ = call @{callee}(...)`"
                            )
                            } else {
                                format!(
                                "`@{callee}` returns {} value(s); match the left-hand side bindings",
                                ret_tys.len()
                            )
                            };
                            return Err(ParseError::new(
                                line,
                                col,
                                format!(
                                    "call `@{callee}` returns {} value(s), bound {}",
                                    ret_tys.len(),
                                    dsts.len()
                                ),
                            )
                            .with_hint(hint)
                            .into());
                        }
                        let mut dst_ids = Vec::with_capacity(dsts.len());
                        for (dname, &rty) in dsts.into_iter().zip(ret_tys.iter()) {
                            dst_ids.push(define_val(&mut func, &mut vals, dname, rty, line, col)?);
                        }
                        insts.push(Inst::Call {
                            dsts: dst_ids,
                            callee: *callee_ref,
                            args: arg_ids,
                            arg_attrs,
                        });
                    }
                    RawInst::CallIndirect {
                        dsts,
                        callee_ptr,
                        args,
                        param_tys,
                        param_attrs,
                        ret_tys,
                        line,
                        col,
                    } => {
                        let ptr_id = resolve_val(&vals, &callee_ptr, line, col)?;
                        let mut arg_ids = Vec::with_capacity(args.len());
                        for a in args {
                            arg_ids.push(resolve_val(&vals, &a, line, col)?);
                        }
                        if dsts.len() != ret_tys.len() {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!(
                                "`call_indirect` returns {} value(s), bound {}",
                                ret_tys.len(),
                                dsts.len()
                            ),
                        )
                        .with_hint("match the left-hand side bindings to the `-> RetTy` signature (or use `_` to discard)")
                        .into());
                        }
                        let mut dst_ids = Vec::with_capacity(dsts.len());
                        for (dname, &rty) in dsts.into_iter().zip(ret_tys.iter()) {
                            dst_ids.push(define_val(&mut func, &mut vals, dname, rty, line, col)?);
                        }
                        insts.push(Inst::CallIndirect {
                            dsts: dst_ids,
                            callee_ptr: ptr_id,
                            param_tys,
                            param_attrs,
                            ret_tys,
                            args: arg_ids,
                        });
                    }
                    RawInst::SoaAlloc {
                        dst,
                        schema,
                        count,
                        allocator,
                        line,
                        col,
                    } => {
                        let &sid = soa_names.get(&schema).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown soa schema `@{schema}`"))
                        })?;
                        let count_id = resolve_val(&vals, &count, line, col)?;
                        let alloc_id = match allocator {
                            Some(a) => Some(resolve_val(&vals, &a, line, col)?),
                            None => None,
                        };
                        let id = define_val(&mut func, &mut vals, dst, Type::Soa(sid), line, col)?;
                        insts.push(Inst::SoaAlloc {
                            dst: id,
                            schema: sid,
                            count: count_id,
                            allocator: alloc_id,
                        });
                    }
                    RawInst::SoaFree {
                        table,
                        deallocator,
                        line,
                        col,
                    } => {
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let dealloc_id = match deallocator {
                            Some(d) => Some(resolve_val(&vals, &d, line, col)?),
                            None => None,
                        };
                        insts.push(Inst::SoaFree {
                            table: table_id,
                            deallocator: dealloc_id,
                        });
                    }
                    RawInst::SoaLoad {
                        dst,
                        schema_field,
                        table,
                        index,
                        line,
                        col,
                    } => {
                        let (sid, fidx, fty) =
                            resolve_soa_field(&schema_field, soas, soa_names, line, col)?;
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let index_id = resolve_val(&vals, &index, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, fty, line, col)?;
                        insts.push(Inst::SoaLoad {
                            dst: id,
                            schema: sid,
                            field: fidx,
                            table: table_id,
                            index: index_id,
                        });
                    }
                    RawInst::SoaStore {
                        schema_field,
                        table,
                        index,
                        val,
                        line,
                        col,
                    } => {
                        let (sid, fidx, _) =
                            resolve_soa_field(&schema_field, soas, soa_names, line, col)?;
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let index_id = resolve_val(&vals, &index, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        insts.push(Inst::SoaStore {
                            schema: sid,
                            field: fidx,
                            table: table_id,
                            index: index_id,
                            val: val_id,
                        });
                    }
                    RawInst::StreamSlice {
                        dst,
                        elem,
                        base,
                        len,
                        alias_region,
                        line,
                        col,
                    } => {
                        let base_id = resolve_val(&vals, &base, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        let id =
                            define_val(&mut func, &mut vals, dst, Type::Stream(elem), line, col)?;
                        insts.push(Inst::StreamSlice {
                            dst: id,
                            elem,
                            base: base_id,
                            len: len_id,
                            alias_region,
                        });
                    }
                    RawInst::StreamSoa {
                        dst,
                        schema_field,
                        table,
                        len,
                        line,
                        col,
                    } => {
                        let (sid, fidx, fty) =
                            resolve_soa_field(&schema_field, soas, soa_names, line, col)?;
                        let elem =
                            StreamElem::from_type(fty).ok_or_else(|| {
                                ParseError::new(
                            line,
                            col,
                            format!("soa field `{schema_field}` has non-streamable type `{fty}`"),
                        )
                            })?;
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        let id =
                            define_val(&mut func, &mut vals, dst, Type::Stream(elem), line, col)?;
                        insts.push(Inst::StreamSoa {
                            dst: id,
                            schema: sid,
                            field: fidx,
                            table: table_id,
                            len: len_id,
                        });
                    }
                    RawInst::StreamRange {
                        dst,
                        start,
                        end,
                        line,
                        col,
                    } => {
                        let start_id = resolve_val(&vals, &start, line, col)?;
                        let end_id = resolve_val(&vals, &end, line, col)?;
                        let id = define_val(
                            &mut func,
                            &mut vals,
                            dst,
                            Type::Stream(StreamElem::U64),
                            line,
                            col,
                        )?;
                        insts.push(Inst::StreamRange {
                            dst: id,
                            start: start_id,
                            end: end_id,
                        });
                    }
                    RawInst::StreamMap {
                        dst,
                        stream,
                        func: fn_name,
                        env,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let mut env_ids = Vec::with_capacity(env.len());
                        for e in env {
                            env_ids.push(resolve_val(&vals, &e, line, col)?);
                        }
                        let (callee_ref, ret_tys) = symbols.get(&fn_name).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown function `@{fn_name}`"))
                        })?;
                        let Callee::Func(fid) = *callee_ref else {
                            return Err(ParseError::new(
                                line,
                                col,
                                format!(
                                    "`stream_map` requires a defined `fn`, got extern `@{fn_name}`"
                                ),
                            )
                            .into());
                        };
                        let ret_ty = ret_tys.first().copied().unwrap_or(Type::Void);
                        let out_elem = StreamElem::from_type(ret_ty).ok_or_else(|| {
                        ParseError::new(
                            line,
                            col,
                            format!("`stream_map @{fn_name}` returns non-streamable type `{ret_ty}`"),
                        )
                    })?;
                        let id = define_val(
                            &mut func,
                            &mut vals,
                            dst,
                            Type::Stream(out_elem),
                            line,
                            col,
                        )?;
                        insts.push(Inst::StreamMap {
                            dst: id,
                            stream: stream_id,
                            func: fid,
                            env: env_ids,
                        });
                    }
                    RawInst::StreamFilter {
                        dst,
                        stream,
                        pred: pred_name,
                        env,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let mut env_ids = Vec::with_capacity(env.len());
                        for e in env {
                            env_ids.push(resolve_val(&vals, &e, line, col)?);
                        }
                        let (callee_ref, _) = symbols.get(&pred_name).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown function `@{pred_name}`"))
                        })?;
                        let Callee::Func(fid) = *callee_ref else {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!("`stream_filter` requires a defined `fn`, got extern `@{pred_name}`"),
                        )
                        .into());
                        };
                        let st = func.value_type(stream_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, st, line, col)?;
                        insts.push(Inst::StreamFilter {
                            dst: id,
                            stream: stream_id,
                            pred: fid,
                            env: env_ids,
                        });
                    }
                    RawInst::StreamReduce {
                        dst,
                        stream,
                        init,
                        func: fn_name,
                        env,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let init_id = resolve_val(&vals, &init, line, col)?;
                        let mut env_ids = Vec::with_capacity(env.len());
                        for e in env {
                            env_ids.push(resolve_val(&vals, &e, line, col)?);
                        }
                        let (callee_ref, ret_tys) = symbols.get(&fn_name).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown function `@{fn_name}`"))
                        })?;
                        let Callee::Func(fid) = *callee_ref else {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!("`stream_reduce` requires a defined `fn`, got extern `@{fn_name}`"),
                        )
                        .into());
                        };
                        let ret_ty = ret_tys.first().copied().unwrap_or(Type::Void);
                        let id = define_val(&mut func, &mut vals, dst, ret_ty, line, col)?;
                        insts.push(Inst::StreamReduce {
                            dst: id,
                            stream: stream_id,
                            init: init_id,
                            func: fid,
                            env: env_ids,
                        });
                    }
                    RawInst::StreamCountEq {
                        dst,
                        stream,
                        needle,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let needle_id = resolve_val(&vals, &needle, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::U64, line, col)?;
                        insts.push(Inst::StreamCountEq {
                            dst: id,
                            stream: stream_id,
                            needle: needle_id,
                        });
                    }
                    RawInst::StreamFindEq {
                        dst,
                        stream,
                        needle,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let needle_id = resolve_val(&vals, &needle, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::U64, line, col)?;
                        insts.push(Inst::StreamFindEq {
                            dst: id,
                            stream: stream_id,
                            needle: needle_id,
                        });
                    }
                    RawInst::RegionEnter {
                        dst,
                        allocator,
                        deallocator,
                        line,
                        col,
                    } => {
                        let alloc_id = match allocator {
                            Some(a) => Some(resolve_val(&vals, &a, line, col)?),
                            None => None,
                        };
                        let dealloc_id = match deallocator {
                            Some(d) => Some(resolve_val(&vals, &d, line, col)?),
                            None => None,
                        };
                        let id = define_val(&mut func, &mut vals, dst, Type::Region, line, col)?;
                        insts.push(Inst::RegionEnter {
                            dst: id,
                            allocator: alloc_id,
                            deallocator: dealloc_id,
                        });
                    }
                    RawInst::RegionAlloc {
                        dst,
                        region,
                        size,
                        align,
                        line,
                        col,
                    } => {
                        let reg_id = resolve_val(&vals, &region, line, col)?;
                        let size_id = resolve_val(&vals, &size, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::RegionAlloc {
                            dst: id,
                            region: reg_id,
                            size: size_id,
                            align,
                        });
                    }
                    RawInst::RegionExit { region, line, col } => {
                        let reg_id = resolve_val(&vals, &region, line, col)?;
                        insts.push(Inst::RegionExit { region: reg_id });
                    }
                }
                Ok(())
            })();
            match res {
                Ok(()) => {
                    spans.insts.insert((fid, bid, pre_len), inst_span);
                    if let Some(loc) = inst_loc {
                        block.set_inst_loc(pre_len, loc);
                    }
                }
                Err(ResolveErr::Err(err)) => {
                    errors.push(err);
                    for d in dst_names {
                        poisoned_vals.insert(d);
                    }
                }
                Err(ResolveErr::Poisoned) => {
                    for d in dst_names {
                        poisoned_vals.insert(d);
                    }
                }
            }
        }
        block.normalize_inst_locs();

        let term_res: Result<Term, ResolveErr> = (|| {
            let resolve_val =
                |vals: &HashMap<String, ValueId>, name: &str, line: usize, col: usize| {
                    resolve_val(vals, &poisoned_vals, name, line, col)
                };
            Ok(match b.term {
                RawTerm::Br(t) => Term::Br(lower_target(
                    &block_map,
                    &vals,
                    &poisoned_vals,
                    src_lines,
                    t,
                )?),
                RawTerm::BrIf {
                    cond,
                    then_target,
                    else_target,
                    line,
                    col,
                } => Term::BrIf {
                    cond: resolve_val(&vals, &cond, line, col)?,
                    then_target: lower_target(
                        &block_map,
                        &vals,
                        &poisoned_vals,
                        src_lines,
                        then_target,
                    )?,
                    else_target: lower_target(
                        &block_map,
                        &vals,
                        &poisoned_vals,
                        src_lines,
                        else_target,
                    )?,
                },
                RawTerm::Switch {
                    scrutinee,
                    default,
                    cases,
                    line,
                    col,
                } => {
                    let scrutinee_id = resolve_val(&vals, &scrutinee, line, col)?;
                    let def_t =
                        lower_target(&block_map, &vals, &poisoned_vals, src_lines, default)?;
                    let mut lowered_cases = Vec::with_capacity(cases.len());
                    for (v, t) in cases {
                        lowered_cases.push((
                            v,
                            lower_target(&block_map, &vals, &poisoned_vals, src_lines, t)?,
                        ));
                    }
                    Term::Switch {
                        scrutinee: scrutinee_id,
                        default: def_t,
                        cases: lowered_cases,
                    }
                }
                RawTerm::Ret {
                    vals: rvals,
                    line,
                    col,
                } => {
                    let mut ids = Vec::with_capacity(rvals.len());
                    for name in rvals {
                        ids.push(resolve_val(&vals, &name, line, col)?);
                    }
                    Term::Ret(ids)
                }
                RawTerm::TailCall {
                    callee,
                    args,
                    line,
                    col,
                } => {
                    let (callee_ref, _) = symbols.get(&callee).ok_or_else(|| {
                        let (scol, slen) =
                            locate_symbol_in_line(src_lines, line, col, &format!("@{callee}"));
                        let mut err =
                            ParseError::new(line, scol, format!("unknown function `@{callee}`"))
                                .with_len(slen);
                        if let Some(sug) =
                            suggest_closest(&callee, symbols.keys().map(String::as_str))
                        {
                            err = err.with_hint(format!("did you mean `@{sug}`?"));
                        }
                        err
                    })?;
                    let mut arg_ids = Vec::with_capacity(args.len());
                    for a in args {
                        arg_ids.push(resolve_val(&vals, &a, line, col)?);
                    }
                    Term::TailCall {
                        callee: *callee_ref,
                        args: arg_ids,
                    }
                }
                RawTerm::TailCallIndirect {
                    callee_ptr,
                    args,
                    param_tys,
                    ret_tys,
                    line,
                    col,
                } => {
                    let ptr_id = resolve_val(&vals, &callee_ptr, line, col)?;
                    let mut arg_ids = Vec::with_capacity(args.len());
                    for a in args {
                        arg_ids.push(resolve_val(&vals, &a, line, col)?);
                    }
                    Term::TailCallIndirect {
                        callee_ptr: ptr_id,
                        param_tys,
                        ret_tys,
                        args: arg_ids,
                    }
                }
                RawTerm::Trap { message, loc } => Term::Trap { message, loc },
                RawTerm::Unreachable | RawTerm::Recovered => Term::Unreachable,
            })
        })();

        block.term = match term_res {
            Ok(t) => t,
            Err(ResolveErr::Err(e)) => {
                errors.push(e);
                Term::Unreachable
            }
            Err(ResolveErr::Poisoned) => Term::Unreachable,
        };
        lowered_slots[bi] = Some(block);
    }

    for dv in raw.debug_vars {
        match resolve_val(&vals, &poisoned_vals, &dv.value, dv.line, dv.col) {
            Ok(value) => {
                func.add_debug_var(DebugVar {
                    name: dv.name,
                    value,
                    arg_index: dv.arg_index,
                    loc: dv.loc,
                    dbg_type: dv.dbg_type,
                });
            }
            Err(ResolveErr::Err(e)) => errors.push(e),
            Err(ResolveErr::Poisoned) => {}
        }
    }

    func.blocks = lowered_slots.into_iter().map(Option::unwrap).collect();
    func
}

fn define_val(
    func: &mut Function,
    vals: &mut HashMap<String, ValueId>,
    name: String,
    ty: Type,
    line: usize,
    col: usize,
) -> Result<ValueId, ParseError> {
    if name == DISCARD_DST {
        return Ok(func.alloc_value(ty, None));
    }
    if vals.contains_key(&name) {
        return Err(ParseError::new(
            line,
            col,
            format!("duplicate SSA value `%{name}`"),
        )
        .with_len(name.chars().count() + 1)
        .with_hint("SSA values must be unique within a function; use a fresh `%name` or a block parameter"));
    }
    let id = func.alloc_value(ty, Some(name.clone()));
    vals.insert(name, id);
    Ok(id)
}

fn lower_target(
    block_map: &HashMap<String, BlockId>,
    vals: &HashMap<String, ValueId>,
    poisoned: &HashSet<String>,
    src_lines: &[&str],
    t: RawTarget,
) -> Result<BranchTarget, ResolveErr> {
    let &block = block_map.get(&t.block).ok_or_else(|| {
        let mut err = ParseError::new(t.line, t.col, format!("unknown block `{}`", t.block))
            .with_len(t.block.chars().count());
        if let Some(sug) = suggest_closest(&t.block, block_map.keys().map(String::as_str)) {
            err = err.with_hint(format!("did you mean `{sug}`?"));
        }
        ResolveErr::Err(err)
    })?;
    let mut args = Vec::with_capacity(t.args.len());
    for a in t.args {
        if let Some(&id) = vals.get(&a) {
            args.push(id);
        } else if poisoned.contains(&a) {
            return Err(ResolveErr::Poisoned);
        } else {
            let (scol, slen) = locate_symbol_in_line(src_lines, t.line, t.col, &format!("%{a}"));
            let mut err =
                ParseError::new(t.line, scol, format!("undefined SSA value `%{a}`")).with_len(slen);
            if let Some(sug) = suggest_closest(&a, vals.keys().map(String::as_str)) {
                err = err.with_hint(format!("did you mean `%{sug}`?"));
            }
            return Err(ResolveErr::Err(err));
        }
    }
    Ok(BranchTarget { block, args })
}
