//! Dependency-free structural outline, symbol lookup and syntax check.
//!
//! Code (Rust, Python, TypeScript/JavaScript, Go) is first masked: comments and string/char
//! literal contents become spaces, keeping byte offsets and line breaks, so declarations and
//! delimiters are found with plain scans. Markdown headings, top-level JSON keys and TOML tables
//! are outlined too. Used for every language without the `syntax` feature, and for
//! Markdown/JSON/TOML with it.

use regex::Regex;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::LazyLock;

const MAX_OUTLINE_DEPTH: usize = 3;
const MAX_OUTLINE_ITEMS: usize = 250;
const MAX_LABEL_CHARS: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Lang {
    Rust,
    Python,
    Js { jsx: bool },
    Go,
    Markdown,
    Json,
    Toml,
}

impl Lang {
    pub(super) fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match ext.as_str() {
            "rs" => Self::Rust,
            "py" | "pyi" => Self::Python,
            "ts" | "js" | "mjs" | "cjs" | "mts" | "cts" => Self::Js { jsx: false },
            "tsx" | "jsx" => Self::Js { jsx: true },
            "go" => Self::Go,
            "md" | "markdown" => Self::Markdown,
            "json" => Self::Json,
            "toml" => Self::Toml,
            _ => return None,
        })
    }

    pub(super) fn is_code(self) -> bool {
        matches!(self, Self::Rust | Self::Python | Self::Js { .. } | Self::Go)
    }
}

/// One outlined declaration, heading, key or table (1-based inclusive lines).
#[derive(Debug)]
struct Item {
    start: usize,
    end: usize,
    name: Option<String>,
    /// Explicit owner for `Parent::leaf` queries (Go receivers); otherwise the enclosing item.
    owner: Option<String>,
    label: String,
}

/// Source text with its masked copy and line index.
struct MaskedSource<'a> {
    src: &'a str,
    masked: Vec<u8>,
    line_starts: Vec<usize>,
    /// Lexer errors (unterminated literals or comments), as byte offsets.
    error_offsets: Vec<usize>,
    /// Lines that begin inside a multi-line literal or comment.
    in_literal_at_start: Vec<bool>,
}

impl<'a> MaskedSource<'a> {
    fn new(src: &'a str, lang: Lang) -> Self {
        let line_starts = line_starts(src);
        let mut lexer = Lexer {
            b: src.as_bytes(),
            out: src.as_bytes().to_vec(),
            errors: Vec::new(),
            spans: Vec::new(),
        };
        lexer.run(lang);
        let mut in_literal_at_start = vec![false; line_starts.len()];
        for (from, to) in lexer.spans {
            let first = line_starts.partition_point(|&s| s <= from);
            for (idx, &start) in line_starts.iter().enumerate().skip(first) {
                if start >= to {
                    break;
                }
                in_literal_at_start[idx] = true;
            }
        }
        Self {
            src,
            masked: lexer.out,
            line_starts,
            error_offsets: lexer.errors,
            in_literal_at_start,
        }
    }

    fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    /// 1-based line holding byte `offset`.
    fn line_of(&self, offset: usize) -> usize {
        self.line_starts.partition_point(|&s| s <= offset).max(1)
    }

    /// Byte range of 1-based `line`, without its line break.
    fn line_span(&self, line: usize) -> (usize, usize) {
        let start = self.line_starts[line - 1];
        let end = memchr::memchr(b'\n', &self.src.as_bytes()[start..])
            .map_or(self.src.len(), |n| start + n);
        (start, end)
    }

    fn masked_line(&self, line: usize) -> &str {
        let (s, e) = self.line_span(line);
        // Masking only rewrites whole literal/comment byte runs bounded by ASCII delimiters.
        std::str::from_utf8(&self.masked[s..e]).unwrap_or("")
    }

    fn src_line(&self, line: usize) -> &'a str {
        let (s, e) = self.line_span(line);
        self.src[s..e].trim_end_matches('\r')
    }
}

fn line_starts(src: &str) -> Vec<usize> {
    let mut starts = vec![0];
    starts.extend(memchr::memchr_iter(b'\n', src.as_bytes()).map(|i| i + 1));
    // `str::lines` yields no empty line after a final newline.
    if starts.len() > 1 && starts.last() == Some(&src.len()) {
        starts.pop();
    }
    starts
}

struct Lexer<'a> {
    b: &'a [u8],
    out: Vec<u8>,
    errors: Vec<usize>,
    spans: Vec<(usize, usize)>,
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80
}

impl Lexer<'_> {
    fn at(&self, i: usize) -> u8 {
        self.b.get(i).copied().unwrap_or(0)
    }

    /// Blanks `from..to` except line breaks, recording multi-line runs.
    fn blank(&mut self, from: usize, to: usize) {
        let to = to.min(self.out.len());
        let mut multi = false;
        for c in &mut self.out[from..to] {
            if *c == b'\n' {
                multi = true;
            } else {
                *c = b' ';
            }
        }
        if multi {
            self.spans.push((from, to));
        }
    }

    fn line_end(&self, i: usize) -> usize {
        memchr::memchr(b'\n', &self.b[i..]).map_or(self.b.len(), |n| i + n)
    }

    /// Scans a quoted literal opened at `open`; returns the offset after the closing quote.
    /// `single_line` literals stop (unterminated) at a line break.
    fn quoted(&mut self, open: usize, quote: u8, escapes: bool, single_line: bool) -> usize {
        let mut i = open + 1;
        while i < self.b.len() {
            match self.b[i] {
                b'\\' if escapes => i += 2,
                b'\n' if single_line => {
                    self.errors.push(open);
                    self.blank(open + 1, i);
                    return i;
                }
                c if c == quote => {
                    self.blank(open + 1, i);
                    return i + 1;
                }
                _ => i += 1,
            }
        }
        self.errors.push(open);
        self.blank(open + 1, self.b.len());
        self.b.len()
    }

    fn line_comment(&mut self, i: usize) -> usize {
        let end = self.line_end(i);
        self.blank(i, end);
        end
    }

    fn block_comment(&mut self, open: usize, nested: bool) -> usize {
        let mut depth = 1usize;
        let mut i = open + 2;
        while i < self.b.len() {
            if self.b[i] == b'*' && self.at(i + 1) == b'/' {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    self.blank(open, i);
                    return i;
                }
            } else if nested && self.b[i] == b'/' && self.at(i + 1) == b'*' {
                depth += 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        self.errors.push(open);
        self.blank(open, self.b.len());
        self.b.len()
    }

    fn run(&mut self, lang: Lang) {
        let mut i = 0;
        while i < self.b.len() {
            i = match lang {
                Lang::Rust => self.step_rust(i),
                Lang::Python => self.step_python(i),
                Lang::Js { jsx } => self.step_js(i, jsx),
                Lang::Go => self.step_go(i),
                Lang::Markdown | Lang::Json | Lang::Toml => self.b.len(),
            };
        }
    }

    fn step_rust(&mut self, i: usize) -> usize {
        let c = self.b[i];
        let prev_ident = i > 0 && is_ident(self.b[i - 1]);
        match c {
            b'/' if self.at(i + 1) == b'/' => self.line_comment(i),
            b'/' if self.at(i + 1) == b'*' => self.block_comment(i, true),
            b'"' => self.quoted(i, b'"', true, false),
            b'r' | b'b' | b'c' if !prev_ident => {
                let r = if c == b'r' {
                    i
                } else if self.at(i + 1) == b'r' {
                    i + 1
                } else {
                    return i + 1;
                };
                let mut hashes = 0;
                while self.at(r + 1 + hashes) == b'#' {
                    hashes += 1;
                }
                if self.at(r + 1 + hashes) != b'"' {
                    return i + 1;
                }
                let body = r + 2 + hashes;
                let mut j = body;
                while j < self.b.len() {
                    if self.b[j] == b'"' && (0..hashes).all(|k| self.at(j + 1 + k) == b'#') {
                        let end = j + 1 + hashes;
                        self.blank(i, end);
                        return end;
                    }
                    j += 1;
                }
                self.errors.push(i);
                self.blank(i, self.b.len());
                self.b.len()
            }
            b'\'' => {
                // Char literal (`'x'`, `'\n'`, `'\u{..}'`); otherwise a lifetime or label.
                if self.at(i + 1) == b'\\' {
                    // Skip the escaped char itself so `'\''` closes on its last quote.
                    let from = (i + 3).min(self.b.len());
                    let limit = (i + 14).min(self.b.len());
                    if let Some(n) = self.b[from..limit].iter().position(|&x| x == b'\'') {
                        let end = from + n + 1;
                        self.blank(i + 1, end - 1);
                        return end;
                    }
                    return i + 1;
                }
                let width = utf8_width(self.at(i + 1));
                if width > 0 && self.at(i + 1) != b'\'' && self.at(i + 1 + width) == b'\'' {
                    self.blank(i + 1, i + 1 + width);
                    return i + 2 + width;
                }
                i + 1
            }
            _ => i + 1,
        }
    }

    fn step_python(&mut self, i: usize) -> usize {
        match self.b[i] {
            b'#' => self.line_comment(i),
            q @ (b'"' | b'\'') => {
                if self.at(i + 1) == q && self.at(i + 2) == q {
                    let mut j = i + 3;
                    while j < self.b.len() {
                        if self.b[j] == b'\\' {
                            j += 2;
                        } else if self.b[j] == q && self.at(j + 1) == q && self.at(j + 2) == q {
                            self.blank(i, j + 3);
                            return j + 3;
                        } else {
                            j += 1;
                        }
                    }
                    self.errors.push(i);
                    self.blank(i, self.b.len());
                    self.b.len()
                } else {
                    self.quoted(i, q, true, true)
                }
            }
            _ => i + 1,
        }
    }

    fn step_go(&mut self, i: usize) -> usize {
        match self.b[i] {
            b'/' if self.at(i + 1) == b'/' => self.line_comment(i),
            b'/' if self.at(i + 1) == b'*' => self.block_comment(i, false),
            b'"' => self.quoted(i, b'"', true, true),
            b'\'' => self.quoted(i, b'\'', true, true),
            b'`' => self.quoted(i, b'`', false, false),
            _ => i + 1,
        }
    }

    fn step_js(&mut self, i: usize, jsx: bool) -> usize {
        match self.b[i] {
            b'/' if self.at(i + 1) == b'/' => self.line_comment(i),
            b'/' if self.at(i + 1) == b'*' => self.block_comment(i, false),
            b'/' if self.regex_allowed(i, jsx) => self.js_regex(i),
            q @ (b'"' | b'\'') => {
                // JSX text (`<p>Don't</p>`) is not a string: end it at the line break silently.
                let errors = self.errors.len();
                let end = self.quoted(i, q, true, true);
                if jsx {
                    self.errors.truncate(errors);
                }
                end
            }
            b'`' => self.js_template(i),
            _ => i + 1,
        }
    }

    /// A `/` starts a regex literal after an operator, an opening delimiter or a keyword.
    fn regex_allowed(&self, i: usize, jsx: bool) -> bool {
        let mut j = i;
        while j > 0 && matches!(self.out[j - 1], b' ' | b'\t' | b'\r' | b'\n') {
            j -= 1;
        }
        if j == 0 {
            return true;
        }
        let prev = self.out[j - 1];
        if is_ident(prev) {
            let mut k = j - 1;
            while k > 0 && is_ident(self.out[k - 1]) {
                k -= 1;
            }
            return matches!(
                &self.out[k..j],
                b"return"
                    | b"typeof"
                    | b"case"
                    | b"do"
                    | b"else"
                    | b"in"
                    | b"of"
                    | b"new"
                    | b"delete"
                    | b"void"
                    | b"throw"
                    | b"yield"
                    | b"await"
            );
        }
        let ops: &[u8] = if jsx {
            b"(,=:[!&|?{};+-*%~^"
        } else {
            b"(,=:[!&|?{};+-*%<>~^"
        };
        ops.contains(&prev)
    }

    fn js_regex(&mut self, open: usize) -> usize {
        let end_of_line = self.line_end(open);
        let mut i = open + 1;
        let mut in_class = false;
        while i < end_of_line {
            match self.b[i] {
                b'\\' => i += 2,
                b'[' => {
                    in_class = true;
                    i += 1;
                }
                b']' => {
                    in_class = false;
                    i += 1;
                }
                b'/' if !in_class => {
                    self.blank(open + 1, i);
                    let mut j = i + 1;
                    while j < self.b.len() && self.b[j].is_ascii_alphabetic() {
                        j += 1;
                    }
                    return j;
                }
                _ => i += 1,
            }
        }
        // No closing `/` on the line: a division after all.
        open + 1
    }

    /// Masks a template literal, including `${...}` substitutions (which may nest templates).
    fn js_template(&mut self, open: usize) -> usize {
        let mut i = open + 1;
        while i < self.b.len() {
            match self.b[i] {
                b'\\' => i += 2,
                b'`' => {
                    self.blank(open + 1, i);
                    return i + 1;
                }
                b'$' if self.at(i + 1) == b'{' => {
                    let mut depth = 1usize;
                    i += 2;
                    while i < self.b.len() && depth > 0 {
                        match self.b[i] {
                            b'{' => depth += 1,
                            b'}' => depth -= 1,
                            b'`' => {
                                i = self.js_template(i);
                                continue;
                            }
                            q @ (b'"' | b'\'') => {
                                i = self.quoted(i, q, true, true);
                                continue;
                            }
                            _ => {}
                        }
                        i += 1;
                    }
                }
                _ => i += 1,
            }
        }
        self.errors.push(open);
        self.blank(open + 1, self.b.len());
        self.b.len()
    }
}

fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 0,
    }
}

fn closing_of(c: u8) -> Option<u8> {
    match c {
        b'(' => Some(b')'),
        b'[' => Some(b']'),
        b'{' => Some(b'}'),
        _ => None,
    }
}

/// 1-based lines of unbalanced delimiters and unterminated literals, sorted and deduplicated.
fn code_error_lines(m: &MaskedSource<'_>) -> Vec<usize> {
    let mut lines: Vec<usize> = m.error_offsets.iter().map(|&o| m.line_of(o)).collect();
    let mut stack: Vec<(u8, usize)> = Vec::new();
    for (i, &c) in m.masked.iter().enumerate() {
        if let Some(close) = closing_of(c) {
            stack.push((close, i));
        } else if matches!(c, b')' | b']' | b'}') {
            match stack.iter().rposition(|&(close, _)| close == c) {
                Some(pos) => {
                    lines.extend(stack[pos + 1..].iter().map(|&(_, at)| m.line_of(at)));
                    stack.truncate(pos);
                }
                None => lines.push(m.line_of(i)),
            }
        }
    }
    lines.extend(stack.iter().map(|&(_, at)| m.line_of(at)));
    lines.sort_unstable();
    lines.dedup();
    lines
}

/// Nesting at a line's first byte.
#[derive(Debug, Clone, Copy, Default)]
struct LineDepth {
    braces: usize,
    /// Depth across `()`, `[]` and `{}`.
    all: usize,
    /// Offset of the innermost unclosed delimiter of any kind.
    innermost_open: Option<usize>,
}

fn depths_at_line_starts(m: &MaskedSource<'_>) -> Vec<LineDepth> {
    let mut out = Vec::with_capacity(m.line_count());
    let mut braces = 0usize;
    let mut open: Vec<usize> = Vec::new();
    let mut next_line = 0usize;
    let current = |braces: usize, open: &Vec<usize>| LineDepth {
        braces,
        all: open.len(),
        innermost_open: open.last().copied(),
    };
    for (i, &c) in m.masked.iter().enumerate() {
        while next_line < m.line_starts.len() && m.line_starts[next_line] == i {
            out.push(current(braces, &open));
            next_line += 1;
        }
        match c {
            b'{' => {
                braces += 1;
                open.push(i);
            }
            b'}' => {
                braces = braces.saturating_sub(1);
                open.pop();
            }
            b'(' | b'[' => open.push(i),
            b')' | b']' => {
                open.pop();
            }
            _ => {}
        }
    }
    out.resize(m.line_count(), current(braces, &open));
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EndRule {
    /// Ends at the `}` matching the first `{` outside parentheses, or at a `;` before it.
    Body,
    /// Like `Body`, but a `{` right after `:`, `<`, `,`, `|`, `&` or `=` opens a TypeScript
    /// object type (`): { a: T } {`), not the body.
    TypedBody,
    /// Ends at the first `;` with every delimiter closed.
    Statement,
}

/// Line where a declaration starting at byte `from` ends. `newline_ends` makes a line break with
/// every delimiter closed end it too (Go, TypeScript), unless the line obviously continues.
fn decl_end(m: &MaskedSource<'_>, from: usize, rule: EndRule, newline_ends: bool) -> usize {
    decl_scan(m, from, rule, newline_ends).0
}

/// `decl_end` plus the offset of the body's opening `{`, if any.
fn decl_scan(
    m: &MaskedSource<'_>,
    from: usize,
    rule: EndRule,
    newline_ends: bool,
) -> (usize, Option<usize>) {
    let b = &m.masked;
    let mut depth = 0usize;
    // TypeScript generics (`<T extends { a: string }>`) in a typed header.
    let mut angle = 0usize;
    let mut i = from;
    while i < b.len() {
        match b[i] {
            b'<' if depth == 0 && rule == EndRule::TypedBody => angle += 1,
            b'>' if depth == 0 && rule == EndRule::TypedBody && i > 0 && b[i - 1] != b'=' => {
                angle = angle.saturating_sub(1);
            }
            b'{' if depth == 0 && angle == 0 && rule != EndRule::Statement => {
                let head = b[from..i].trim_ascii_end();
                // Go `struct{}`/`interface{}` type literals; for `type T struct {` the literal
                // is the whole declaration, which then ends at the line break after it.
                let typed = head.ends_with(b"struct")
                    || head.ends_with(b"interface")
                    || (rule == EndRule::TypedBody
                        && head.last().is_some_and(|c| b":<,|&=".contains(c)));
                if typed {
                    depth += 1;
                } else {
                    return (m.line_of(matching_brace(b, i)), Some(i));
                }
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    return (m.line_of(i), None);
                }
                depth -= 1;
            }
            b';' if depth == 0 => return (m.line_of(i), None),
            b'\n' if depth == 0 && newline_ends && !continues_after(m, i) => {
                return (m.line_of(i), None);
            }
            _ => {}
        }
        i += 1;
    }
    (m.line_count(), None)
}

fn continues_after(m: &MaskedSource<'_>, newline: usize) -> bool {
    let line = m.line_of(newline);
    let cur = m.masked_line(line).trim_end();
    if cur.ends_with("=>")
        || cur
            .as_bytes()
            .last()
            .is_some_and(|c| b"=|&,(<:?+-*/.".contains(c))
    {
        return true;
    }
    let next = (line + 1..=m.line_count())
        .map(|l| m.masked_line(l).trim_start())
        .find(|l| !l.is_empty());
    next.and_then(|l| l.as_bytes().first())
        .is_some_and(|c| b"|&.?:={>".contains(c))
}

fn matching_paren(b: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, &c) in b.iter().enumerate().skip(open) {
        match c {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn matching_brace(b: &[u8], open: usize) -> usize {
    let mut depth = 0usize;
    for (i, &c) in b.iter().enumerate().skip(open) {
        match c {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    b.len().saturating_sub(1)
}

fn leading_ws(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

fn ident_after(text: &str) -> Option<String> {
    let t = text.trim_start();
    let t = t.strip_prefix("r#").unwrap_or(t);
    let end = t
        .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$'))
        .unwrap_or(t.len());
    (end > 0).then(|| t[..end].to_string())
}

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|e| unreachable!("invalid built-in regex: {e}"))
}

static RUST_DECL: LazyLock<Regex> = LazyLock::new(|| {
    regex(
        r#"^(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:default|const|async|unsafe|auto|extern(?:\s+"[^"]*")?)\s+)*(fn|struct|enum|trait|impl|mod)\b"#,
    )
});
static PY_DECL: LazyLock<Regex> =
    LazyLock::new(|| regex(r"^(?:async\s+)?(?:def|class)\s+([^\W\d]\w*)"));
static JS_DECL: LazyLock<Regex> = LazyLock::new(|| {
    regex(
        r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?(?:(function)\b\s*\*?|(class)\b|(interface)\b|(type)\s+([A-Za-z_$][\w$]*)\s*[<=])",
    )
});
/// Class expressions such as `module.exports = class Foo {`.
static JS_CLASS_EXPR: LazyLock<Regex> =
    LazyLock::new(|| regex(r"(?:[=(,:?]|\breturn)\s*class\b(?:\s+([A-Za-z_$][\w$]*))?"));
static JS_METHOD: LazyLock<Regex> = LazyLock::new(|| {
    regex(
        r"^(?:(?:public|private|protected|static|readonly|async|override|abstract|declare|accessor|get|set)\s+)*\*?\s*(#?[A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\(",
    )
});
static GO_FUNC: LazyLock<Regex> = LazyLock::new(|| {
    regex(
        r"^func\s*(?:\(\s*(?:[A-Za-z_]\w*\s+)?\*?\s*([A-Za-z_]\w*)(?:\[[^\]]*\])?\s*\)\s*)?([A-Za-z_]\w*)",
    )
});
static GO_TYPE: LazyLock<Regex> = LazyLock::new(|| regex(r"^type(?:\s+([A-Za-z_]\w*)|\s*\()"));
static MD_HEADING: LazyLock<Regex> =
    LazyLock::new(|| regex(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$"));
static TOML_TABLE: LazyLock<Regex> =
    LazyLock::new(|| regex(r"^\s*\[\[?\s*([^\[\]]+?)\s*\]\]?\s*(?:#.*)?$"));

const JS_NOT_METHODS: &[&str] = &[
    "if", "for", "while", "switch", "catch", "return", "function", "new", "typeof", "await",
    "super", "this", "else", "do", "try", "with", "yield", "throw", "delete", "void",
];

fn label(line: &str) -> String {
    let t = line.trim();
    if t.chars().count() <= MAX_LABEL_CHARS {
        return t.to_string();
    }
    let mut s: String = t.chars().take(MAX_LABEL_CHARS).collect();
    s.push('…');
    s
}

/// `impl<T> Trait for Type<T> where ...` → `Type<T>` (last path segment, generics kept).
fn rust_impl_name(after_kw: &str) -> Option<String> {
    let mut t = after_kw.trim_start();
    if t.starts_with('<') {
        let mut depth = 0usize;
        let mut cut = t.len();
        for (i, c) in t.char_indices() {
            match c {
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth == 0 {
                        cut = i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        t = t[cut..].trim_start();
    }
    let t = t.split('{').next().unwrap_or(t);
    let t = t.split(" where").next().unwrap_or(t);
    let t = t.rsplit(" for ").next().unwrap_or(t).trim();
    let mut depth = 0usize;
    let mut seg_start = 0;
    let bytes = t.as_bytes();
    for (i, &c) in bytes.iter().enumerate() {
        match c {
            b'<' => depth += 1,
            b'>' => depth = depth.saturating_sub(1),
            b':' if depth == 0 && bytes.get(i + 1) == Some(&b':') => seg_start = i + 2,
            _ => {}
        }
    }
    let name = t[seg_start..].trim();
    (!name.is_empty()).then(|| name.to_string())
}

fn code_items(m: &MaskedSource<'_>, lang: Lang) -> Vec<Item> {
    let depths = depths_at_line_starts(m);
    let mut items = Vec::new();
    // Opening braces of JS class bodies, whose direct members are methods.
    let mut class_bodies: Vec<usize> = Vec::new();
    for line in 1..=m.line_count() {
        if m.in_literal_at_start[line - 1] {
            continue;
        }
        let masked = m.masked_line(line);
        let trimmed = masked.trim_start();
        let kw_at = m.line_span(line).0 + leading_ws(masked);
        let item = |end: usize, name: Option<String>, owner: Option<String>| Item {
            start: line,
            end: end.max(line),
            name,
            owner,
            label: label(m.src_line(line)),
        };
        match lang {
            Lang::Rust => {
                let Some(caps) = RUST_DECL.captures(trimmed) else {
                    continue;
                };
                let kw = caps.get(1).map_or("", |k| k.as_str());
                let rest = &trimmed[caps.get(0).map_or(0, |c| c.end())..];
                let name = if kw == "impl" {
                    rust_impl_name(rest)
                } else {
                    let Some(n) = ident_after(rest) else {
                        continue;
                    };
                    Some(n)
                };
                items.push(item(decl_end(m, kw_at, EndRule::Body, false), name, None));
            }
            Lang::Python => {
                if depths[line - 1].all > 0 {
                    continue;
                }
                let Some(caps) = PY_DECL.captures(trimmed) else {
                    continue;
                };
                let name = caps.get(1).map(|n| n.as_str().to_string());
                items.push(item(python_end(m, &depths, line, kw_at), name, None));
            }
            Lang::Js { .. } => {
                let Some(caps) = JS_DECL.captures(trimmed) else {
                    if let Some(caps) = JS_CLASS_EXPR.captures(trimmed) {
                        let name = caps
                            .get(1)
                            .map(|n| n.as_str().to_string())
                            .filter(|n| !matches!(n.as_str(), "extends" | "implements"));
                        let at = kw_at + caps.get(0).map_or(0, |c| c.start());
                        let (end, body) = decl_scan(m, at, EndRule::TypedBody, false);
                        class_bodies.extend(body);
                        items.push(item(end, name, None));
                    }
                    continue;
                };
                let rest = &trimmed[caps.get(0).map_or(0, |c| c.end())..];
                let is_function = caps.get(1).is_some();
                let is_class = caps.get(2).is_some();
                // `class: "x"` is an object key, not a declaration.
                if is_class
                    && rest
                        .trim_start()
                        .starts_with([':', '=', ',', ')', ';', '.'])
                {
                    continue;
                }
                let (name, rule) = if let Some(n) = caps.get(5) {
                    (Some(n.as_str().to_string()), EndRule::Statement)
                } else {
                    let name = ident_after(rest)
                        .filter(|n| !matches!(n.as_str(), "extends" | "implements"));
                    // Anonymous functions are expressions (`function* () {` passed as an
                    // argument), except `export default function () {}`.
                    if name.is_none() && !(is_class || trimmed.starts_with("export")) {
                        continue;
                    }
                    (name, EndRule::TypedBody)
                };
                // Only functions may lack a body (overloads, `declare function f(): T`).
                let newline_ends = is_function || rule == EndRule::Statement;
                let (end, body) = decl_scan(m, kw_at, rule, newline_ends);
                if is_class {
                    class_bodies.extend(body);
                }
                items.push(item(end, name, None));
            }
            Lang::Go => {
                let d = depths[line - 1];
                // Functions are top-level only; types may also be declared inside functions.
                if d.all > d.braces {
                    continue;
                }
                if d.all == 0
                    && let Some(caps) = GO_FUNC.captures(trimmed)
                {
                    let owner = caps.get(1).map(|r| r.as_str().to_string());
                    let name = caps.get(2).map(|n| n.as_str().to_string());
                    items.push(item(decl_end(m, kw_at, EndRule::Body, true), name, owner));
                } else if let Some(caps) = GO_TYPE.captures(trimmed) {
                    let name = caps.get(1).map(|n| n.as_str().to_string());
                    items.push(item(decl_end(m, kw_at, EndRule::Body, true), name, None));
                }
            }
            Lang::Markdown | Lang::Json | Lang::Toml => {}
        }
    }
    if matches!(lang, Lang::Js { .. }) {
        js_methods(m, &depths, &class_bodies, &mut items);
    }
    items
}

/// Methods of class bodies and object literals (`name(args) {` directly inside them).
fn js_methods(
    m: &MaskedSource<'_>,
    depths: &[LineDepth],
    class_bodies: &[usize],
    items: &mut Vec<Item>,
) {
    for line in 1..=m.line_count() {
        let Some(open) = depths[line - 1].innermost_open else {
            continue;
        };
        let in_class = class_bodies.contains(&open);
        if m.in_literal_at_start[line - 1]
            || m.masked[open] != b'{'
            || !(in_class || is_object_literal(m, open))
        {
            continue;
        }
        let masked = m.masked_line(line);
        let Some(caps) = JS_METHOD.captures(masked.trim_start()) else {
            continue;
        };
        let Some(name) = caps.get(1).map(|n| n.as_str()) else {
            continue;
        };
        if JS_NOT_METHODS.contains(&name) {
            continue;
        }
        let kw_at = m.line_span(line).0 + leading_ws(masked);
        // A method's parameter list is followed by its body or a return type, not `.x` or `,`.
        let params_open = kw_at + caps.get(0).map_or(1, |c| c.end()) - 1;
        let after_params = matching_paren(&m.masked, params_open).and_then(|close| {
            m.masked[close + 1..]
                .iter()
                .find(|c| !c.is_ascii_whitespace())
        });
        if !after_params.is_some_and(|c| matches!(c, b'{' | b':' | b';')) {
            continue;
        }
        let (end, body) = decl_scan(m, kw_at, EndRule::TypedBody, true);
        // In an object literal, `name(args)` without a body is a call, not a method.
        if body.is_none() && !in_class {
            continue;
        }
        items.push(Item {
            start: line,
            end: end.max(line),
            name: Some(name.to_string()),
            owner: None,
            label: label(m.src_line(line)),
        });
    }
}

/// Whether the `{` at `open` starts an object literal rather than a code block.
fn is_object_literal(m: &MaskedSource<'_>, open: usize) -> bool {
    let before = &m.masked[..open];
    let Some(prev_at) = before.iter().rposition(|c| !c.is_ascii_whitespace()) else {
        return false;
    };
    b"=(,:[?".contains(&before[prev_at]) || before[..=prev_at].ends_with(b"return")
}

/// A Python block ends at the last line indented deeper than its `def`/`class` line.
fn python_end(m: &MaskedSource<'_>, depths: &[LineDepth], line: usize, kw_at: usize) -> usize {
    let indent = leading_ws(m.masked_line(line));
    let mut depth = 0usize;
    let mut header_end = line;
    for (i, &c) in m.masked.iter().enumerate().skip(kw_at) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b':' if depth == 0 => {
                header_end = m.line_of(i);
                break;
            }
            _ => {}
        }
    }
    let mut end = header_end;
    for next in header_end + 1..=m.line_count() {
        let masked = m.masked_line(next);
        if m.in_literal_at_start[next - 1] || depths[next - 1].all > 0 {
            if !masked.trim().is_empty() || m.in_literal_at_start[next - 1] {
                end = next;
            }
            continue;
        }
        if masked.trim().is_empty() {
            // A comment indented into the block belongs to it.
            let src = m.src_line(next);
            if !src.trim().is_empty() && leading_ws(src) > indent {
                end = next;
            }
            continue;
        }
        if leading_ws(masked) <= indent {
            break;
        }
        end = next;
    }
    end
}

fn markdown_items(src: &str) -> Vec<Item> {
    let lines: Vec<&str> = src.lines().collect();
    let mut heads: Vec<(usize, usize, Option<String>)> = Vec::new();
    let mut fence: Option<char> = None;
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        if leading_ws(line) <= 3 && (t.starts_with("```") || t.starts_with("~~~")) {
            let ch = t.chars().next().unwrap_or('`');
            fence = match fence {
                Some(open) if open == ch => None,
                Some(open) => Some(open),
                None => Some(ch),
            };
            continue;
        }
        if fence.is_some() {
            continue;
        }
        if let Some(caps) = MD_HEADING.captures(line) {
            let level = caps.get(1).map_or(1, |h| h.as_str().len());
            let name = caps
                .get(2)
                .map(|n| n.as_str().trim().to_string())
                .filter(|n| !n.is_empty());
            heads.push((idx + 1, level, name));
        }
    }
    let mut items = Vec::with_capacity(heads.len());
    for (k, &(start, level, ref name)) in heads.iter().enumerate() {
        let mut end = heads[k + 1..]
            .iter()
            .find(|&&(_, l, _)| l <= level)
            .map_or(lines.len(), |&(s, _, _)| s - 1);
        while end > start && lines[end - 1].trim().is_empty() {
            end -= 1;
        }
        items.push(Item {
            start,
            end,
            name: name.clone(),
            owner: None,
            label: label(lines[start - 1]),
        });
    }
    items
}

/// Top-level keys of a JSON object, each spanning its value.
fn json_items(src: &str) -> Vec<Item> {
    let b = src.as_bytes();
    let starts = line_starts(src);
    let line_of = |off: usize| starts.partition_point(|&s| s <= off).max(1);
    let mut items: Vec<Item> = Vec::new();
    let mut depth = 0usize;
    let mut last_sig = 0usize;
    let mut pending_key: Option<(usize, String)> = None;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'"' => {
                let open = i;
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                let close = i.min(b.len());
                if depth == 1 {
                    let mut j = close + 1;
                    while j < b.len() && b[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if b.get(j) == Some(&b':') {
                        if let Some(prev) = items.last_mut()
                            && prev.end == 0
                        {
                            prev.end = line_of(last_sig);
                        }
                        let key = src.get(open + 1..close).unwrap_or("").to_string();
                        pending_key = Some((line_of(open), key));
                    }
                }
                last_sig = close;
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                i = memchr::memchr(b'\n', &b[i..]).map_or(b.len(), |n| i + n);
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i = src[i + 2..].find("*/").map_or(b.len(), |n| i + 2 + n + 2);
                continue;
            }
            b'{' | b'[' => {
                if depth == 0 && b[i] == b'[' {
                    return Vec::new();
                }
                depth += 1;
                last_sig = i;
            }
            b'}' | b']' => {
                if depth == 1 {
                    if let Some(prev) = items.last_mut()
                        && prev.end == 0
                    {
                        prev.end = line_of(last_sig);
                    }
                    break;
                }
                depth = depth.saturating_sub(1);
                last_sig = i;
            }
            b',' => {}
            c if !c.is_ascii_whitespace() => last_sig = i,
            _ => {}
        }
        if let Some((start, key)) = pending_key.take() {
            items.push(Item {
                start,
                end: 0,
                label: format!("\"{key}\""),
                name: Some(key),
                owner: None,
            });
        }
        i += 1;
    }
    let total = starts.len();
    for item in &mut items {
        if item.end == 0 {
            item.end = total;
        }
        item.end = item.end.max(item.start);
    }
    items
}

/// `[table]` / `[[array]]` headers, each spanning up to the next header.
fn toml_items(src: &str) -> Vec<Item> {
    let lines: Vec<&str> = src.lines().collect();
    let mut heads: Vec<(usize, String)> = Vec::new();
    let mut depth = 0usize;
    let mut multiline: Option<&str> = None;
    for (idx, line) in lines.iter().enumerate() {
        if let Some(delim) = multiline {
            if line.matches(delim).count() % 2 == 1 {
                multiline = None;
            }
            continue;
        }
        if depth == 0
            && let Some(caps) = TOML_TABLE.captures(line)
        {
            let name = caps.get(1).map_or("", |n| n.as_str()).to_string();
            heads.push((idx + 1, name));
            continue;
        }
        let mut quote: Option<char> = None;
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            match (quote, c) {
                (Some('"'), '\\') => {
                    chars.next();
                }
                (Some(q), c) if c == q => quote = None,
                (None, '#') => break,
                (None, '"' | '\'') => quote = Some(c),
                (None, '[' | '{') => depth += 1,
                (None, ']' | '}') => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        for delim in ["\"\"\"", "'''"] {
            if line.matches(delim).count() % 2 == 1 {
                multiline = Some(delim);
            }
        }
    }
    let mut items = Vec::with_capacity(heads.len());
    for (k, (start, name)) in heads.iter().enumerate() {
        let mut end = heads.get(k + 1).map_or(lines.len(), |(s, _)| s - 1);
        while end > *start && lines[end - 1].trim().is_empty() {
            end -= 1;
        }
        items.push(Item {
            start: *start,
            end,
            name: Some(name.clone()),
            owner: None,
            label: label(lines[start - 1]),
        });
    }
    items
}

fn items_for(lang: Lang, src: &str) -> Vec<Item> {
    let mut items = match lang {
        Lang::Markdown => markdown_items(src),
        Lang::Json => json_items(src),
        Lang::Toml => toml_items(src),
        _ => code_items(&MaskedSource::new(src, lang), lang),
    };
    items.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)));
    items
}

/// Nesting depth and enclosing item name of each (sorted) item.
fn nesting(items: &[Item]) -> Vec<(usize, Option<&str>)> {
    let mut stack: Vec<&Item> = Vec::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        while stack.last().is_some_and(|top| top.end < item.start) {
            stack.pop();
        }
        let parent = stack.iter().rev().find_map(|p| p.name.as_deref());
        out.push((stack.len(), parent));
        stack.push(item);
    }
    out
}

pub(super) fn structural_outline(path: &Path, src: &str) -> Option<String> {
    let lang = Lang::from_path(path)?;
    let items = items_for(lang, src);
    if items.is_empty() {
        return None;
    }
    let mut out = format!(
        "[outline: {} ({} lines) — pass offset & limit to Read exact ranges]\n",
        path.display(),
        src.lines().count()
    );
    let mut shown = 0;
    for (item, (depth, _)) in items.iter().zip(nesting(&items)) {
        if depth > MAX_OUTLINE_DEPTH {
            continue;
        }
        if shown >= MAX_OUTLINE_ITEMS {
            break;
        }
        shown += 1;
        let _ = writeln!(
            out,
            "{}L{}-{}: {}",
            "  ".repeat(depth),
            item.start,
            item.end,
            item.label
        );
    }
    Some(out)
}

pub(super) fn find_symbol_ranges(path: &Path, src: &str, query: &str) -> Vec<(usize, usize)> {
    let Some(lang) = Lang::from_path(path) else {
        return Vec::new();
    };
    let items = items_for(lang, src);
    let query = query.trim();
    if !lang.is_code() {
        return items
            .iter()
            .filter(|i| i.name.as_deref() == Some(query))
            .map(|i| (i.start, i.end))
            .collect();
    }
    let (want_parent, want_leaf) = super::split_symbol_query(query);
    if want_leaf.is_empty() {
        return Vec::new();
    }
    items
        .iter()
        .zip(nesting(&items))
        .filter(|(item, (_, enclosing))| {
            item.name.as_deref() == Some(want_leaf)
                && want_parent.is_none_or(|wp| {
                    item.owner
                        .as_deref()
                        .or(*enclosing)
                        .is_some_and(|pn| pn == wp || pn.starts_with(&format!("{wp}<")))
                })
        })
        .map(|(item, _)| (item.start, item.end))
        .collect()
}

pub(super) fn parse_error_lines(path: &Path, src: &str) -> Option<Vec<usize>> {
    let lang = Lang::from_path(path)?;
    match lang {
        Lang::Json => {
            if super::is_jsonc_config_path(path) {
                return Some(Vec::new());
            }
            Some(
                serde_json::from_str::<serde_json::Value>(src)
                    .err()
                    .map(|e| vec![e.line().max(1)])
                    .unwrap_or_default(),
            )
        }
        Lang::Toml => Some(
            toml::from_str::<toml::Value>(src)
                .err()
                .map(|e| {
                    vec![
                        e.span()
                            .map_or(1, |s| super::byte_offset_to_line_col(src, s.start).0),
                    ]
                })
                .unwrap_or_default(),
        ),
        Lang::Markdown => None,
        _ => Some(code_error_lines(&MaskedSource::new(src, lang))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outline(name: &str, src: &str) -> String {
        structural_outline(Path::new(name), src).unwrap_or_default()
    }

    fn errors(name: &str, src: &str) -> Vec<usize> {
        parse_error_lines(Path::new(name), src).unwrap_or_default()
    }

    #[test]
    fn rust_literals_do_not_unbalance_delimiters() {
        let src = "fn a<'a>(x: &'a str) -> char {\n    let _ = r#\"{ \"}\"#;\n    let _ = \"(\\\"\";\n    let _ = b'{';\n    // }\n    /* { /* } */ */\n    '\\''\n}\n";
        assert_eq!(errors("a.rs", src), Vec::<usize>::new(), "clean Rust");
        assert_eq!(
            errors("a.rs", "fn a() {\n    if x {\n}\n"),
            vec![1],
            "unclosed fn"
        );
        // The open string swallows the closing brace, so line 1 is unbalanced too.
        let unterminated = errors("a.rs", "fn a() {\n    let s = \"open;\n}\n");
        assert_eq!(unterminated, vec![1, 2], "unterminated string");
    }

    #[test]
    fn python_outline_and_dotted_symbol() {
        let src = "class Engine:\n    \"\"\"Doc with { and (.\n\nstill doc\n\"\"\"\n\n    def run(self, a,\n            b):\n        return {\n'k': 1}\n        # trailing comment\n\n@decorator\nasync def main():\n    pass\n";
        let out = outline("m.py", src);
        assert!(out.contains("L1-11: class Engine:"), "got: {out}");
        assert!(out.contains("  L7-11: def run(self, a,"), "got: {out}");
        assert!(out.contains("L14-15: async def main():"), "got: {out}");
        let path = Path::new("m.py");
        assert_eq!(
            find_symbol_ranges(path, src, "Engine.run"),
            vec![(7, 11)],
            "method"
        );
        assert_eq!(errors("m.py", src), Vec::<usize>::new(), "clean Python");
        assert_eq!(
            errors("m.py", "def f(:\n    pass\n"),
            vec![1],
            "unclosed paren"
        );
    }

    #[test]
    fn typescript_outline_handles_types_templates_and_regexes() {
        let src = "export interface Opts {\n  a: string;\n}\n\
export type Mode =\n  | \"a\"\n  | \"b\";\n\
export function size(o: { w: number }): { h: number } {\n  const re = /[{(]/g;\n  return { h: `${o.w + `}`}` .length };\n}\n\
export class Store<T extends { id: string }> {\n  private items = new Map();\n  async load(id: string): Promise<T> {\n    return this.items.get(id);\n  }\n  get count(): number {\n    return 0;\n  }\n}\n\
const plugin = {\n  transform(code) {\n    return code;\n  },\n  run: () => helper(1),\n};\n";
        let out = outline("s.ts", src);
        for want in [
            "L1-3: export interface Opts {",
            "L4-6: export type Mode =",
            "L7-10: export function size(o: { w: number }): { h: number } {",
            "L11-19: export class Store<T extends { id: string }> {",
            "  L13-15: async load(id: string): Promise<T> {",
            "  L16-18: get count(): number {",
            "L21-23: transform(code) {",
        ] {
            assert!(out.contains(want), "missing `{want}` in: {out}");
        }
        assert!(!out.contains("helper"), "calls are not methods: {out}");
        let path = Path::new("s.ts");
        assert_eq!(
            find_symbol_ranges(path, src, "Store.load"),
            vec![(13, 15)],
            "method"
        );
        assert_eq!(errors("s.ts", src), Vec::<usize>::new(), "clean TypeScript");
        assert_eq!(
            errors("v.tsx", "export const V = () => <p>Don't {x}</p>;\n"),
            Vec::<usize>::new(),
            "JSX apostrophe is text"
        );
    }

    #[test]
    fn go_outline_uses_receivers_and_type_literals() {
        let src = "package p\n\ntype Server struct {\n\tm map[string]interface{}\n}\n\n\
func (s *Server) Handle(w io.Writer) map[string]struct{} {\n\treturn nil\n}\n\n\
func New() *Server { return &Server{} }\n\ntype ID int\n";
        let out = outline("s.go", src);
        for want in [
            "L3-5: type Server struct {",
            "L7-9: func (s *Server) Handle(w io.Writer) map[string]struct{} {",
            "L11-11: func New() *Server { return &Server{} }",
            "L13-13: type ID int",
        ] {
            assert!(out.contains(want), "missing `{want}` in: {out}");
        }
        let path = Path::new("s.go");
        assert_eq!(
            find_symbol_ranges(path, src, "Server.Handle"),
            vec![(7, 9)],
            "method"
        );
        assert_eq!(errors("s.go", src), Vec::<usize>::new(), "clean Go");
    }

    #[test]
    fn markdown_json_and_toml_outlines() {
        let md = "# Title\n\nintro\n\n## Setup\n\n```sh\n# not a heading\n```\n\n## Usage\ntext\n";
        let out = outline("README.md", md);
        assert!(out.contains("L1-12: # Title"), "got: {out}");
        assert!(out.contains("  L5-9: ## Setup"), "got: {out}");
        assert!(!out.contains("not a heading"), "fenced code: {out}");
        let path = Path::new("README.md");
        assert_eq!(
            find_symbol_ranges(path, md, "Usage"),
            vec![(11, 12)],
            "heading"
        );

        let json = "{\n  \"name\": \"x\",\n  \"scripts\": {\n    \"b\": \"}\"\n  },\n  \"list\": [1, 2]\n}\n";
        let out = outline("package.json", json);
        assert!(out.contains("L2-2: \"name\""), "got: {out}");
        assert!(out.contains("L3-5: \"scripts\""), "got: {out}");
        assert!(out.contains("L6-6: \"list\""), "got: {out}");
        let path = Path::new("package.json");
        assert_eq!(
            find_symbol_ranges(path, json, "scripts"),
            vec![(3, 5)],
            "key"
        );
        assert_eq!(
            errors("package.json", "{\n  \"a\": 1,\n}\n"),
            vec![3],
            "JSON error"
        );

        let toml =
            "[package]\nname = \"x\"\nlist = [\n  [1, 2]\n]\n\n[workspace.dependencies]\na = 1\n";
        let out = outline("Cargo.toml", toml);
        assert!(out.contains("L1-5: [package]"), "got: {out}");
        assert!(out.contains("L7-8: [workspace.dependencies]"), "got: {out}");
        assert!(
            !out.contains("[1, 2]"),
            "nested array is not a table: {out}"
        );
        let path = Path::new("Cargo.toml");
        let found = find_symbol_ranges(path, toml, "workspace.dependencies");
        assert_eq!(found, vec![(7, 8)], "table");
    }
}
