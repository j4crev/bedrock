use super::ParseError;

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

pub(super) fn suggest_closest<'a>(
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

pub(super) const KNOWN_TYPES: &[&str] = &[
    "void", "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "f32",
    "f64", "ptr", "v16u8", "v32u8", "v64u8", "v8i16", "v8u16", "v4i32", "v8i32", "v16i32", "v2i64",
    "v4i64", "v4f32", "v8f32", "v16f32", "v2f64", "v4f64", "nxv16u8", "nxv8i16", "nxv8u16",
    "nxv4i32", "nxv2i64", "nxv4f32", "nxv2f64", "soa", "stream", "region",
];

pub(super) const KNOWN_OPCODES: &[&str] = &[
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
    "memcmp",
    "memeq",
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
    "stream_find_any",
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
pub(super) const DISCARD_DST: &str = "\0_discard";

#[derive(Clone, Debug, PartialEq)]
pub(super) enum TokKind {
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
    pub(super) fn describe(&self) -> String {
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
pub(super) struct Token {
    pub(super) kind: TokKind,
    pub(super) line: usize,
    pub(super) col: usize,
    pub(super) len: usize,
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(super) fn lex_recovering(src: &str) -> (Vec<Token>, Vec<ParseError>) {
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
                let clean_owned: Option<String> = if slice.contains('_') {
                    Some(slice.chars().filter(|&c| c != '_').collect())
                } else {
                    None
                };
                let clean: &str = clean_owned.as_deref().unwrap_or(slice);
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
                        kind: TokKind::Float(clean_owned.unwrap_or_else(|| slice.to_string())),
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
pub(super) fn locate_symbol_in_line(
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
