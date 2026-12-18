use bedrock_sdk::{Diagnostic, Span};

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Struct,
    Enum,
    Match,
    Fn,
    Export,
    Extern,
    Let,
    If,
    Else,
    While,
    Return,
    True,
    False,
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Colon,
    ColonColon,
    Comma,
    Semi,
    Dot,
    Arrow,
    FatArrow,
    Plus,
    Minus,
    Star,
    Slash,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    EqEq,
    BangEq,
    Eof,
}

#[derive(Clone, Debug)]
pub struct SpannedTok {
    pub tok: Tok,
    pub span: Span,
}

pub fn lex(file_id: u32, src: &str) -> Result<Vec<SpannedTok>, Diagnostic> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i as u32;
        if b == b'"' {
            i += 1;
            let mut s = String::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i >= bytes.len() {
                        return Err(Diagnostic::error("unterminated escape sequence")
                            .with_span(Span::new(file_id, start, i as u32)));
                    }
                    match bytes[i] {
                        b'n' => s.push('\n'),
                        b't' => s.push('\t'),
                        b'r' => s.push('\r'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        other => {
                            return Err(Diagnostic::error(format!(
                                "unknown escape `\\{}`",
                                other as char
                            ))
                            .with_span(Span::new(file_id, i as u32 - 1, i as u32 + 1)));
                        }
                    }
                    i += 1;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if i >= bytes.len() {
                return Err(Diagnostic::error("unterminated string literal")
                    .with_span(Span::new(file_id, start, i as u32)));
            }
            i += 1;
            out.push(SpannedTok {
                tok: Tok::Str(s),
                span: Span::new(file_id, start, i as u32),
            });
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let s = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let tok = match &src[s..i] {
                "struct" => Tok::Struct,
                "enum" => Tok::Enum,
                "match" => Tok::Match,
                "fn" => Tok::Fn,
                "export" => Tok::Export,
                "extern" => Tok::Extern,
                "let" => Tok::Let,
                "if" => Tok::If,
                "else" => Tok::Else,
                "while" => Tok::While,
                "return" => Tok::Return,
                "true" => Tok::True,
                "false" => Tok::False,
                word => Tok::Ident(word.to_string()),
            };
            out.push(SpannedTok {
                tok,
                span: Span::new(file_id, start, i as u32),
            });
            continue;
        }
        if b.is_ascii_digit() {
            let s = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            let is_float =
                i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit();
            if is_float {
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                let clean: String = src[s..i].chars().filter(|&c| c != '_').collect();
                let v = clean.parse::<f64>().map_err(|_| {
                    Diagnostic::error("invalid float literal")
                        .with_span(Span::new(file_id, start, i as u32))
                })?;
                out.push(SpannedTok {
                    tok: Tok::Float(v),
                    span: Span::new(file_id, start, i as u32),
                });
            } else {
                let clean: String = src[s..i].chars().filter(|&c| c != '_').collect();
                let v = clean.parse::<i64>().map_err(|_| {
                    Diagnostic::error("integer literal out of i64 range")
                        .with_span(Span::new(file_id, start, i as u32))
                })?;
                out.push(SpannedTok {
                    tok: Tok::Int(v),
                    span: Span::new(file_id, start, i as u32),
                });
            }
            continue;
        }
        let next = bytes.get(i + 1).copied();
        let (tok, len) = match (b, next) {
            (b'(', _) => (Tok::LParen, 1),
            (b')', _) => (Tok::RParen, 1),
            (b'{', _) => (Tok::LBrace, 1),
            (b'}', _) => (Tok::RBrace, 1),
            (b':', Some(b':')) => (Tok::ColonColon, 2),
            (b':', _) => (Tok::Colon, 1),
            (b',', _) => (Tok::Comma, 1),
            (b';', _) => (Tok::Semi, 1),
            (b'.', _) => (Tok::Dot, 1),
            (b'+', _) => (Tok::Plus, 1),
            (b'-', Some(b'>')) => (Tok::Arrow, 2),
            (b'-', _) => (Tok::Minus, 1),
            (b'*', _) => (Tok::Star, 1),
            (b'/', _) => (Tok::Slash, 1),
            (b'<', Some(b'=')) => (Tok::Le, 2),
            (b'<', _) => (Tok::Lt, 1),
            (b'>', Some(b'=')) => (Tok::Ge, 2),
            (b'>', _) => (Tok::Gt, 1),
            (b'=', Some(b'>')) => (Tok::FatArrow, 2),
            (b'=', Some(b'=')) => (Tok::EqEq, 2),
            (b'=', _) => (Tok::Eq, 1),
            (b'!', Some(b'=')) => (Tok::BangEq, 2),
            (ch, _) => {
                return Err(Diagnostic::error(format!(
                    "unexpected character `{}`",
                    ch as char
                ))
                .with_span(Span::new(file_id, start, start + 1)));
            }
        };
        i += len;
        out.push(SpannedTok {
            tok,
            span: Span::new(file_id, start, i as u32),
        });
    }

    let end = bytes.len() as u32;
    out.push(SpannedTok {
        tok: Tok::Eof,
        span: Span::new(file_id, end, end),
    });
    Ok(out)
}
