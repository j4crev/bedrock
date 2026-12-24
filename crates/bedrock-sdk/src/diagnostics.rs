use std::fmt::{self, Write};

/// Byte range in a registered source file.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub file_id: u32,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const fn new(file_id: u32, start: u32, end: u32) -> Self {
        Self {
            file_id,
            start,
            end,
        }
    }

    pub const fn merge(self, other: Span) -> Span {
        if self.file_id != other.file_id {
            return self;
        }
        let start = if self.start < other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end > other.end {
            self.end
        } else {
            other.end
        };
        Span {
            file_id: self.file_id,
            start,
            end,
        }
    }
}

/// A registered source file with precomputed line-start byte offsets for O(log N) line/col lookup.
#[derive(Clone, Debug)]
pub struct SourceFile {
    pub name: String,
    pub src: String,
    line_starts: Vec<u32>,
}

impl SourceFile {
    fn new(name: impl Into<String>, src: impl Into<String>) -> Self {
        let src = src.into();
        let mut line_starts = vec![0u32];
        for (idx, b) in src.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push((idx + 1) as u32);
            }
        }
        Self {
            name: name.into(),
            src,
            line_starts,
        }
    }

    /// Returns 1-based `(line, col)` in Unicode scalar values for a byte offset.
    pub fn line_col(&self, offset: u32) -> (usize, usize) {
        let clamped = (offset as usize).min(self.src.len());
        let line_idx = match self.line_starts.binary_search(&(clamped as u32)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[line_idx] as usize;
        let mut safe_end = clamped;
        while safe_end > line_start && !self.src.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        let col = self.src[line_start..safe_end].chars().count() + 1;
        (line_idx + 1, col)
    }

    /// Converts a 1-based `(line, col)` position into a byte offset inside this file.
    pub fn byte_offset(&self, line_1based: usize, col_1based: usize) -> u32 {
        if line_1based == 0 || self.line_starts.is_empty() {
            return 0;
        }
        let line_idx = (line_1based - 1).min(self.line_starts.len() - 1);
        let line_start = self.line_starts[line_idx] as usize;
        let slice = self.line_text(line_idx + 1);
        let target_col = col_1based.saturating_sub(1);
        let mut rel = 0usize;
        for (i, ch) in slice.chars().enumerate() {
            if i >= target_col {
                break;
            }
            rel += ch.len_utf8();
        }
        (line_start + rel).min(self.src.len()) as u32
    }

    /// Builds a [`Span`] starting at 1-based `(line, col)` covering `char_len` Unicode scalar
    /// values (clamped within the target line). When `char_len == 0`, automatically spans the
    /// single lexical token starting at `(line, col)`.
    pub fn span_at_line_col_len(
        &self,
        file_id: u32,
        line_1based: usize,
        col_1based: usize,
        char_len: usize,
    ) -> Span {
        let clamped_line = line_1based.clamp(1, self.line_starts.len().max(1));
        let start = self.byte_offset(clamped_line, col_1based) as usize;
        let line_text = self.line_text(clamped_line);
        let line_start = self.line_starts.get(clamped_line - 1).copied().unwrap_or(0) as usize;
        let line_end = line_start + line_text.len();
        if start >= line_end {
            return Span::new(file_id, start as u32, start as u32);
        }
        let rest = &self.src[start..line_end];
        let byte_len = if char_len > 0 {
            rest.char_indices()
                .nth(char_len)
                .map(|(b, _)| b)
                .unwrap_or(rest.len())
        } else {
            token_byte_len(rest)
        };
        Span::new(file_id, start as u32, (start + byte_len) as u32)
    }

    /// Builds a [`Span`] starting at 1-based `(line, col)` covering the single token at that
    /// position (clamped within the target line without spilling across `\n`).
    pub fn span_at_line_col(&self, file_id: u32, line_1based: usize, col_1based: usize) -> Span {
        self.span_at_line_col_len(file_id, line_1based, col_1based, 0)
    }

    /// Returns the text of a 1-based line number (without trailing `\n` or `\r\n`).
    pub fn line_text(&self, line_1based: usize) -> &str {
        if line_1based == 0 || line_1based > self.line_starts.len() {
            return "";
        }
        let start = self.line_starts[line_1based - 1] as usize;
        let end = if line_1based < self.line_starts.len() {
            self.line_starts[line_1based] as usize
        } else {
            self.src.len()
        };
        self.src[start..end].trim_end_matches(['\r', '\n'])
    }
}

/// Registry of source files for diagnostics rendering.
#[derive(Default, Debug, Clone)]
pub struct SourceMap {
    files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_file(&mut self, name: impl Into<String>, src: impl Into<String>) -> u32 {
        let id = self.files.len() as u32;
        self.files.push(SourceFile::new(name, src));
        id
    }

    pub fn file(&self, file_id: u32) -> Option<&SourceFile> {
        self.files.get(file_id as usize)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Severity::Error => f.write_str("error"),
            Severity::Warning => f.write_str("warning"),
        }
    }
}

/// Structured compiler diagnostic with source span, optional code, note, and fix hint.
///
/// # Example
///
/// ```
/// use bedrock_sdk::{Diagnostic, SourceMap, Span};
///
/// let mut sm = SourceMap::new();
/// let fid = sm.add_file("app.lang", "let x = 1 + true\n");
/// let span = Span::new(fid, 12, 16);
/// let diag = Diagnostic::error("expected `i64`, found `bool`")
///     .with_code("E0308")
///     .with_span(span)
///     .with_fix_hint("replace `true` with an integer");
///
/// assert!(diag.render(&sm).contains("^^^^"));
/// assert!(diag.to_json(&sm).contains("\"code\":\"E0308\""));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: Option<String>,
    pub message: String,
    pub span: Option<Span>,
    pub note: Option<String>,
    pub fix_hint: Option<String>,
}

impl Diagnostic {
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            code: None,
            message: message.into(),
            span: None,
            note: None,
            fix_hint: None,
        }
    }

    pub fn warning(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            code: None,
            message: message.into(),
            span: None,
            note: None,
            fix_hint: None,
        }
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    pub fn with_span(mut self, span: Span) -> Self {
        self.span = Some(span);
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }

    pub fn with_fix_hint(mut self, fix_hint: impl Into<String>) -> Self {
        self.fix_hint = Some(fix_hint.into());
        self
    }

    /// Renders a human-friendly diagnostic snippet with `file:line:col` and `^^^` underline.
    pub fn render(&self, sources: &SourceMap) -> String {
        let mut out = String::new();
        if let Some(code) = &self.code {
            writeln!(out, "{}[{code}]: {}", self.severity, self.message).unwrap();
        } else {
            writeln!(out, "{}: {}", self.severity, self.message).unwrap();
        }
        if let Some(span) = self.span {
            if let Some(file) = sources.file(span.file_id) {
                let (line, col) = file.line_col(span.start);
                let (end_line, end_col) = file.line_col(span.end);
                let line_str = file.line_text(line);
                let line_num = line.to_string();
                let gutter = " ".repeat(line_num.len());

                writeln!(out, "{gutter}--> {}:{line}:{col}", file.name).unwrap();
                writeln!(out, "{gutter} |").unwrap();
                writeln!(out, "{line_num} | {line_str}").unwrap();

                let caret_offset = col.saturating_sub(1);
                let line_chars = line_str.chars().count();
                let span_chars = if end_line == line {
                    end_col.saturating_sub(col).max(1)
                } else {
                    line_chars.saturating_sub(caret_offset).max(1)
                };
                let max_len = line_chars.saturating_sub(caret_offset).max(1);
                let carets = "^".repeat(span_chars.min(max_len));
                let indent: String = line_str
                    .chars()
                    .take(caret_offset)
                    .map(|c| if c == '\t' { '\t' } else { ' ' })
                    .collect();
                writeln!(out, "{gutter} | {indent}{carets}").unwrap();
            }
        }
        if let Some(note) = &self.note {
            writeln!(out, "note: {note}").unwrap();
        }
        if let Some(hint) = &self.fix_hint {
            writeln!(out, "help: {hint}").unwrap();
        }
        out
    }

    /// Serializes this diagnostic as a compact, machine-readable JSON object for AI agents & IDEs.
    pub fn to_json(&self, sources: &SourceMap) -> String {
        let mut out = String::from("{");
        write!(out, "\"severity\":\"{}\"", self.severity).unwrap();
        if let Some(code) = &self.code {
            write!(out, ",\"code\":{}", json_quote(code)).unwrap();
        }
        write!(out, ",\"message\":{}", json_quote(&self.message)).unwrap();
        if let Some(span) = self.span {
            if let Some(file) = sources.file(span.file_id) {
                let (line, col) = file.line_col(span.start);
                let (end_line, end_col) = file.line_col(span.end);
                write!(
                    out,
                    ",\"span\":{{\"file\":{},\"line\":{line},\"col\":{col},\"end_line\":{end_line},\"end_col\":{end_col},\"start_byte\":{},\"end_byte\":{}}}",
                    json_quote(&file.name),
                    span.start,
                    span.end
                )
                .unwrap();
            }
        }
        if let Some(note) = &self.note {
            write!(out, ",\"note\":{}", json_quote(note)).unwrap();
        }
        if let Some(hint) = &self.fix_hint {
            write!(out, ",\"fix_hint\":{}", json_quote(hint)).unwrap();
        }
        out.push('}');
        out
    }
}

/// Serializes a list of diagnostics as a JSON array (`[...]`).
pub fn diagnostics_to_json(diags: &[Diagnostic], sources: &SourceMap) -> String {
    let mut out = String::from("[");
    for (i, d) in diags.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&d.to_json(sources));
    }
    out.push(']');
    out
}

/// Computes the byte length of the single `.brir` lexical token starting at the beginning of `s`.
fn token_byte_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return 0;
    }
    match bytes[0] {
        b'@' => {
            let mut i = 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            i
        }
        b'%' => {
            let mut i = 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            i
        }
        b'"' => {
            let mut i = 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    return i + 1;
                }
                i += 1;
            }
            bytes.len()
        }
        b if b.is_ascii_alphabetic() || b == b'_' => {
            let mut i = 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            i
        }
        b'-' | b'0'..=b'9' => {
            if bytes.starts_with(b"->") {
                return 2;
            }
            let mut i = 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'.' | b'+' | b'-'))
            {
                i += 1;
            }
            i
        }
        b'=' if bytes.starts_with(b"=>") => 2,
        b'.' if bytes.starts_with(b"...") => 3,
        _ => s.chars().next().map_or(0, char::len_utf8),
    }
}

/// Formats a JSON error envelope `{"ok":false,"diagnostics":[...]}` for CLI/CAPI consumers.
pub fn diagnostics_error_envelope_json(diags: &[Diagnostic], sources: &SourceMap) -> String {
    format!(
        "{{\"ok\":false,\"diagnostics\":{}}}",
        diagnostics_to_json(diags, sources)
    )
}

/// Escapes a Rust string as a valid JSON string literal.
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                write!(out, "\\u{:04x}", c as u32).unwrap();
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
