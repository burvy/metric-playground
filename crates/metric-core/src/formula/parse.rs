//! Lexer, line grammar, and recursive-descent expression parser.
//!
//! source format (one definition per line, `//` comments):
//!
//! ```text
//! p = 3                          // parameters (scalar sliders), any number
//! f(t) = t * tanh(norm(t)/2)     // helper functions: point -> point
//! d(x, y) = norm(x - y)          // the metric itself, exactly one, last
//! ```
//!
//! Expressions: numbers, `pi`, `x`, `y`, components `x1..x3`, `y1..y3`,
//! parameters by name, calls of built-ins and helpers, `+ - * / ^`,
//! comparisons (`=` also compares two points), `and`/`or`/`not`,
//! `if(condition, then, else)`. Precedence, loosest to tightest:
//! `or`, `and`, `not`, comparisons, `+ -`, `* /`, unary `-`, `^`
//! (right-associative and binding tighter than unary minus: `-x^2 = -(x^2)`).

use super::ast::{
    BinOp, Builtin, CmpOp, Diagnostic, Expr, FuncDef, LogicOp, Metric, Param, PointArg, Span,
};

pub fn parse(source: &str) -> Result<Metric, Vec<Diagnostic>> {
    let lines = lex_lines(source)?;
    let mut p = LineParser { lines };
    let (metric, diagnostics) = p.parse_source();
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    let type_errors = super::typecheck::check(&metric);
    if type_errors.is_empty() {
        Ok(metric)
    } else {
        Err(type_errors)
    }
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok {
    Num,
    Ident,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Eq, // `=` or `==`
    Ne, // !=
    Lt,
    Le,
    Gt,
    Ge,
    KwIf,
    KwAnd,
    KwOr,
    KwNot,
    Eol,
}

#[derive(Debug, Clone)]
struct Token {
    kind: Tok,
    span: Span,
    /// Identifier text (Tok::Ident).
    name: String,
    /// Numeric value (Tok::Num).
    value: f64,
}

fn lex_lines(source: &str) -> Result<Vec<Vec<Token>>, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let bytes = source.as_bytes();
    let mut i = 0usize;
    let mut lines: Vec<Vec<Token>> = vec![Vec::new()];
    let n = bytes.len();

    while i < n {
        let start = i;
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => i += 1,
            b'\n' => {
                i += 1;
                lines.push(Vec::new());
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'0'..=b'9' | b'.'
                if matches!(bytes.get(i + 1), Some(b'0'..=b'9')) || b.is_ascii_digit() =>
            {
                let mut saw_digit = b.is_ascii_digit();
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < n && bytes[i] == b'.' {
                    i += 1;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                        saw_digit = true;
                    }
                }
                if !saw_digit {
                    diagnostics.push(Diagnostic::new(
                        Span::new(start as u32, i as u32),
                        "a number needs at least one digit",
                    ));
                    continue;
                }
                if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let mut j = i + 1;
                    if j < n && (bytes[j] == b'+' || bytes[j] == b'-') {
                        j += 1;
                    }
                    if j < n && bytes[j].is_ascii_digit() {
                        i = j;
                        while i < n && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                }
                let text = &source[start..i];
                let last = lines.last_mut().unwrap();
                last.push(Token {
                    kind: Tok::Num,
                    span: Span::new(start as u32, i as u32),
                    name: String::new(),
                    value: text.parse().unwrap_or(f64::NAN),
                });
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let text = &source[start..i];
                let kind = match text {
                    "if" => Tok::KwIf,
                    "and" => Tok::KwAnd,
                    "or" => Tok::KwOr,
                    "not" => Tok::KwNot,
                    _ => Tok::Ident,
                };
                let last = lines.last_mut().unwrap();
                last.push(Token {
                    kind,
                    span: Span::new(start as u32, i as u32),
                    name: text.to_string(),
                    value: 0.0,
                });
            }
            _ => {
                let (kind, len) = match b {
                    b'+' => (Tok::Plus, 1),
                    b'-' => (Tok::Minus, 1),
                    b'*' => (Tok::Star, 1),
                    b'/' => (Tok::Slash, 1),
                    b'^' => (Tok::Caret, 1),
                    b'(' => (Tok::LParen, 1),
                    b')' => (Tok::RParen, 1),
                    b',' => (Tok::Comma, 1),
                    b'=' => (Tok::Eq, 1),
                    b'!' if bytes.get(i + 1) == Some(&b'=') => (Tok::Ne, 2),
                    b'<' if bytes.get(i + 1) == Some(&b'=') => (Tok::Le, 2),
                    b'<' => (Tok::Lt, 1),
                    b'>' if bytes.get(i + 1) == Some(&b'=') => (Tok::Ge, 2),
                    b'>' => (Tok::Gt, 1),
                    _ => {
                        diagnostics.push(Diagnostic::new(
                            Span::new(start as u32, start as u32 + 1),
                            format!(
                                "unexpected character '{}'",
                                source[start..].chars().next().unwrap_or('?')
                            ),
                        ));
                        i += 1;
                        continue;
                    }
                };
                // `==` is accepted as a synonym for `=`.
                let kind = if b == b'=' && bytes.get(i + 1) == Some(&b'=') {
                    Tok::Eq
                } else {
                    kind
                };
                let len = if b == b'=' && bytes.get(i + 1) == Some(&b'=') {
                    2
                } else {
                    len
                };
                i += len;
                let last = lines.last_mut().unwrap();
                last.push(Token {
                    kind,
                    span: Span::new(start as u32, i as u32),
                    name: String::new(),
                    value: 0.0,
                });
            }
        }
    }

    if diagnostics.is_empty() {
        Ok(lines)
    } else {
        Err(diagnostics)
    }
}

// ---------------------------------------------------------------------------
// Line grammar: `p = 1`, `f(t) = ...`, `d(x, y) = ...`
// ---------------------------------------------------------------------------

struct LineParser {
    lines: Vec<Vec<Token>>,
}

const RESERVED: &[&str] = &[
    "d", "x", "y", "x1", "x2", "x3", "y1", "y2", "y3", "pi", "if", "and", "or", "not",
];

impl LineParser {
    fn parse_source(&mut self) -> (Metric, Vec<Diagnostic>) {
        let mut diagnostics = Vec::new();
        let mut params: Vec<Param> = Vec::new();
        let mut funcs: Vec<FuncDef> = Vec::new();
        let mut body: Option<Expr> = None;
        let mut seen_d = false;

        for line in self.lines.drain(..) {
            let mut cursor = Cursor::new(line);
            if cursor.peek().kind == Tok::Eol {
                continue;
            }
            if seen_d {
                diagnostics.push(Diagnostic::new(
                    cursor.peek().span,
                    "nothing may follow the d(x, y) = ... line",
                ));
                continue;
            }

            // `d(x, y) =`
            if try_metric_header(&mut cursor).is_some() {
                match parse_expr_rest(&mut cursor) {
                    Ok(expr) => body = Some(expr),
                    Err(d) => diagnostics.push(d),
                }
                seen_d = true;
                continue;
            }

            let first = cursor.peek().clone();
            if first.kind == Tok::Ident {
                let second = cursor.peek_nth(1);

                // `name = number` (parameter)
                if second.kind == Tok::Eq {
                    if let Some(d) = check_not_reserved(&first) {
                        diagnostics.push(d);
                        continue;
                    }
                    if let Some(d) = check_not_duplicate(&first, &params, &funcs) {
                        diagnostics.push(d);
                        continue;
                    }
                    cursor.bump(); // name
                    cursor.bump(); // =
                    match parse_param_default(&mut cursor) {
                        Ok(value) => {
                            params.push(Param {
                                name: first.name.clone(),
                                default: value,
                                span: first.span,
                            });
                        }
                        Err(d) => diagnostics.push(d),
                    }
                    continue;
                }

                // `name(arg) =` (helper function)
                if second.kind == Tok::LParen
                    && cursor.peek_nth(2).kind == Tok::Ident
                    && cursor.peek_nth(3).kind == Tok::RParen
                    && cursor.peek_nth(4).kind == Tok::Eq
                {
                    if let Some(d) = check_not_reserved(&first) {
                        diagnostics.push(d);
                        continue;
                    }
                    if let Some(d) = check_not_duplicate(&first, &params, &funcs) {
                        diagnostics.push(d);
                        continue;
                    }
                    let param_token = cursor.peek_nth(2).clone();
                    if let Some(d) = check_not_reserved(&param_token) {
                        diagnostics.push(d);
                        continue;
                    }
                    for _ in 0..5 {
                        cursor.bump();
                    }
                    match parse_expr_rest(&mut cursor) {
                        Ok(expr) => {
                            funcs.push(FuncDef {
                                name: first.name.clone(),
                                param: param_token.name.clone(),
                                body: Box::new(expr),
                                span: first.span,
                            });
                        }
                        Err(d) => diagnostics.push(d),
                    }
                    continue;
                }

                diagnostics.push(Diagnostic::new(
                    first.span,
                    format!(
                        "expected a definition: 'd(x, y) = ...', a function 'f(t) = ...', \
                         or a parameter 'p = 1'; found '{}'",
                        first.name
                    ),
                ));
                continue;
            }

            diagnostics.push(Diagnostic::new(
                first.span,
                "expected a definition: 'd(x, y) = ...', a function 'f(t) = ...', or a parameter 'p = 1'",
            ));
        }

        match body {
            Some(body) => (
                Metric {
                    params,
                    funcs,
                    body,
                },
                diagnostics,
            ),
            None => {
                diagnostics.push(Diagnostic::new(
                    Span::new(0, 0),
                    "missing the metric line: d(x, y) = ...",
                ));
                (
                    Metric {
                        params,
                        funcs,
                        body: Expr::Num {
                            value: 0.0,
                            span: Span::new(0, 0),
                        },
                    },
                    diagnostics,
                )
            }
        }
    }
}

fn check_not_reserved(tok: &Token) -> Option<Diagnostic> {
    if RESERVED.contains(&tok.name.as_str()) {
        Some(Diagnostic::new(
            tok.span,
            format!("'{}' is reserved and cannot be (re)defined here", tok.name),
        ))
    } else if Builtin::from_name(&tok.name).is_some() {
        Some(Diagnostic::new(
            tok.span,
            format!(
                "'{}' is a built-in function and cannot be redefined",
                tok.name
            ),
        ))
    } else {
        None
    }
}

fn check_not_duplicate(tok: &Token, params: &[Param], funcs: &[FuncDef]) -> Option<Diagnostic> {
    let clash =
        params.iter().any(|p| p.name == tok.name) || funcs.iter().any(|f| f.name == tok.name);
    if clash {
        Some(Diagnostic::new(
            tok.span,
            format!(
                "'{}' is already defined above; each name may be defined once",
                tok.name
            ),
        ))
    } else {
        None
    }
}

/// `d ( x , y ) =` -- consumes it if present.
fn try_metric_header(cursor: &mut Cursor) -> Option<()> {
    let is_d = cursor.peek().kind == Tok::Ident
        && cursor.peek().name == "d"
        && cursor.peek_nth(1).kind == Tok::LParen
        && cursor.peek_nth(2).kind == Tok::Ident
        && cursor.peek_nth(2).name == "x"
        && cursor.peek_nth(3).kind == Tok::Comma
        && cursor.peek_nth(4).kind == Tok::Ident
        && cursor.peek_nth(4).name == "y"
        && cursor.peek_nth(5).kind == Tok::RParen
        && cursor.peek_nth(6).kind == Tok::Eq;
    if !is_d {
        return None;
    }
    for _ in 0..7 {
        cursor.bump();
    }
    Some(())
}

fn parse_param_default(cursor: &mut Cursor) -> Result<f64, Diagnostic> {
    let negative = cursor.peek().kind == Tok::Minus;
    if negative {
        cursor.bump();
    }
    let tok = cursor.peek().clone();
    if tok.kind != Tok::Num {
        return Err(Diagnostic::new(
            tok.span,
            "a parameter default is a single number, e.g. p = 2.5",
        ));
    }
    cursor.bump();
    let end = cursor.peek();
    if end.kind != Tok::Eol {
        return Err(Diagnostic::new(
            end.span,
            "a parameter default is a single number (write any math on the d line instead)",
        ));
    }
    Ok(if negative { -tok.value } else { tok.value })
}

/// Parses the expression after `=` and requires the line to end there.
fn parse_expr_rest(cursor: &mut Cursor) -> Result<Expr, Diagnostic> {
    let expr = parse_or(cursor)?;
    let end = cursor.peek();
    if end.kind != Tok::Eol {
        let hint = match end.kind {
            Tok::Ident | Tok::Num => " (implicit multiplication is not supported; write 2 * x)",
            _ => "",
        };
        return Err(Diagnostic::new(
            end.span,
            format!(
                "unexpected '{}' after the formula{}",
                describe(&end.name, end.kind),
                hint
            ),
        ));
    }
    Ok(expr)
}

fn describe(name: &str, kind: Tok) -> String {
    match kind {
        Tok::Ident => format!("'{}'", name),
        Tok::Eol => "end of line".to_string(),
        _ => format!("'{}'", token_text(kind)),
    }
}

fn token_text(kind: Tok) -> &'static str {
    match kind {
        Tok::Num => "number",
        Tok::Ident => "name",
        Tok::Plus => "+",
        Tok::Minus => "-",
        Tok::Star => "*",
        Tok::Slash => "/",
        Tok::Caret => "^",
        Tok::LParen => "(",
        Tok::RParen => ")",
        Tok::Comma => ",",
        Tok::Eq => "=",
        Tok::Ne => "!=",
        Tok::Lt => "<",
        Tok::Le => "<=",
        Tok::Gt => ">",
        Tok::Ge => ">=",
        Tok::KwIf => "if",
        Tok::KwAnd => "and",
        Tok::KwOr => "or",
        Tok::KwNot => "not",
        Tok::Eol => "end of line",
    }
}

// ---------------------------------------------------------------------------
// Expression parser
// ---------------------------------------------------------------------------

/// Parser nesting limit. Every parenthesized subexpression, call/if argument,
/// `^` step, and `-`/`not` prefix enters one level; past this limit parsing
/// fails instead of recursing to a stack overflow -- and so does evaluation
/// later, which recurses over the same tree. Formula text may come from
/// other players, and wasm stacks are small.
const MAX_DEPTH: usize = 256;

struct Cursor {
    toks: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Cursor {
    fn new(toks: Vec<Token>) -> Cursor {
        let mut toks = toks;
        if toks.last().map(|t| t.kind) != Some(Tok::Eol) {
            let end = toks.last().map(|t| t.span.end).unwrap_or(0);
            toks.push(Token {
                kind: Tok::Eol,
                span: Span::new(end, end),
                name: String::new(),
                value: 0.0,
            });
        }
        Cursor {
            toks,
            pos: 0,
            depth: 0,
        }
    }

    /// Enters one nesting level, or reports the depth diagnostic. There is no
    /// matching leave on the error path: an error abandons the whole line and
    /// its cursor, so the counter never matters again. Depth is per line (a
    /// fresh cursor each).
    fn enter(&mut self) -> Result<(), Diagnostic> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            Err(Diagnostic::new(
                self.peek().span,
                format!(
                    "the formula nests deeper than {MAX_DEPTH} levels; \
                     break it up, e.g. with a helper function"
                ),
            ))
        } else {
            Ok(())
        }
    }

    fn peek(&self) -> &Token {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn peek_nth(&self, n: usize) -> &Token {
        &self.toks[(self.pos + n).min(self.toks.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let tok = self.toks[self.pos.min(self.toks.len() - 1)].clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        tok
    }
}

fn parse_or(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    c.enter()?;
    let mut lhs = parse_and(c)?;
    while c.peek().kind == Tok::KwOr {
        let op_span = c.bump().span;
        let rhs = parse_and(c)?;
        let span = Span::new(lhs.span().start, rhs.span().end);
        lhs = Expr::Logic {
            op: LogicOp::Or,
            op_span,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            span,
        };
    }
    c.depth -= 1;
    Ok(lhs)
}

fn parse_and(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let mut lhs = parse_not(c)?;
    while c.peek().kind == Tok::KwAnd {
        let op_span = c.bump().span;
        let rhs = parse_not(c)?;
        let span = Span::new(lhs.span().start, rhs.span().end);
        lhs = Expr::Logic {
            op: LogicOp::And,
            op_span,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            span,
        };
    }
    Ok(lhs)
}

fn parse_not(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    if c.peek().kind == Tok::KwNot {
        c.enter()?;
        let start = c.bump().span.start;
        let operand = parse_not(c)?;
        let span = Span::new(start, operand.span().end);
        c.depth -= 1;
        Ok(Expr::Not {
            operand: Box::new(operand),
            span,
        })
    } else {
        parse_comparison(c)
    }
}

fn parse_comparison(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let lhs = parse_additive(c)?;
    let op = match c.peek().kind {
        Tok::Eq => Some(CmpOp::Eq),
        Tok::Ne => Some(CmpOp::Ne),
        Tok::Lt => Some(CmpOp::Lt),
        Tok::Le => Some(CmpOp::Le),
        Tok::Gt => Some(CmpOp::Gt),
        Tok::Ge => Some(CmpOp::Ge),
        _ => None,
    };
    let Some(op) = op else { return Ok(lhs) };
    let op_span = c.bump().span;
    let rhs = parse_additive(c)?;
    let span = Span::new(lhs.span().start, rhs.span().end);
    // Reject chained comparisons: a < b < c.
    if matches!(
        c.peek().kind,
        Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge
    ) {
        return Err(Diagnostic::new(
            c.peek().span,
            "chained comparisons are not allowed; write (a < b) and (b < c)",
        ));
    }
    Ok(Expr::Cmp {
        op,
        op_span,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        span,
    })
}

fn parse_additive(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let mut lhs = parse_multiplicative(c)?;
    loop {
        let op = match c.peek().kind {
            Tok::Plus => BinOp::Add,
            Tok::Minus => BinOp::Sub,
            _ => return Ok(lhs),
        };
        let op_span = c.bump().span;
        let rhs = parse_multiplicative(c)?;
        let span = Span::new(lhs.span().start, rhs.span().end);
        lhs = Expr::Bin {
            op,
            op_span,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            span,
        };
    }
}

fn parse_multiplicative(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let mut lhs = parse_unary(c)?;
    loop {
        let op = match c.peek().kind {
            Tok::Star => BinOp::Mul,
            Tok::Slash => BinOp::Div,
            _ => return Ok(lhs),
        };
        let op_span = c.bump().span;
        let rhs = parse_unary(c)?;
        let span = Span::new(lhs.span().start, rhs.span().end);
        lhs = Expr::Bin {
            op,
            op_span,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            span,
        };
    }
}

fn parse_unary(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    if c.peek().kind == Tok::Minus {
        c.enter()?;
        let start = c.bump().span.start;
        let operand = parse_unary(c)?;
        let span = Span::new(start, operand.span().end);
        c.depth -= 1;
        return Ok(Expr::Neg {
            operand: Box::new(operand),
            span,
        });
    }
    parse_power(c)
}

fn parse_power(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let lhs = parse_atom(c)?;
    if c.peek().kind == Tok::Caret {
        let op_span = c.bump().span;
        c.enter()?;
        // The right side is a unary expression, so `^` is right-associative
        // and `x^-2` parses.
        let rhs = parse_unary(c)?;
        c.depth -= 1;
        let span = Span::new(lhs.span().start, rhs.span().end);
        return Ok(Expr::Bin {
            op: BinOp::Pow,
            op_span,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            span,
        });
    }
    Ok(lhs)
}

fn parse_atom(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let tok = c.peek().clone();
    match tok.kind {
        Tok::Num => {
            c.bump();
            Ok(Expr::Num {
                value: tok.value,
                span: tok.span,
            })
        }
        Tok::Ident => {
            if tok.name == "pi" {
                c.bump();
                return Ok(Expr::Num {
                    value: std::f64::consts::PI,
                    span: tok.span,
                });
            }
            if c.peek_nth(1).kind == Tok::LParen {
                return parse_call(c);
            }
            c.bump();
            Ok(name_expr(&tok))
        }
        Tok::KwIf => parse_if(c),
        Tok::LParen => {
            c.bump();
            let inner = parse_or(c)?;
            let close = c.peek().clone();
            if close.kind != Tok::RParen {
                return Err(Diagnostic::new(
                    close.span,
                    "expected ')' to close the parenthesized expression",
                ));
            }
            c.bump();
            Ok(inner)
        }
        Tok::KwAnd | Tok::KwOr | Tok::KwNot => Err(Diagnostic::new(
            tok.span,
            format!(
                "'{}' connects comparisons; an expression is expected here",
                tok.name
            ),
        )),
        _ => Err(Diagnostic::new(
            tok.span,
            format!(
                "expected an expression, found {}{}",
                describe(&tok.name, tok.kind),
                end_hint(c)
            ),
        )),
    }
}

fn end_hint(c: &Cursor) -> &'static str {
    if c.peek().kind == Tok::Eol {
        " (the formula seems to be cut off)"
    } else {
        ""
    }
}

/// A bare identifier in expression position: `x`, `y`, `x1`..`x3`, `y1`..`y3`,
/// a parameter, or (after typechecking) an unknown name.
fn name_expr(tok: &Token) -> Expr {
    match tok.name.as_str() {
        "x" => Expr::Point {
            arg: PointArg::X,
            span: tok.span,
        },
        "y" => Expr::Point {
            arg: PointArg::Y,
            span: tok.span,
        },
        "x1" => Expr::Comp {
            arg: PointArg::X,
            index: 1,
            span: tok.span,
        },
        "x2" => Expr::Comp {
            arg: PointArg::X,
            index: 2,
            span: tok.span,
        },
        "x3" => Expr::Comp {
            arg: PointArg::X,
            index: 3,
            span: tok.span,
        },
        "y1" => Expr::Comp {
            arg: PointArg::Y,
            index: 1,
            span: tok.span,
        },
        "y2" => Expr::Comp {
            arg: PointArg::Y,
            index: 2,
            span: tok.span,
        },
        "y3" => Expr::Comp {
            arg: PointArg::Y,
            index: 3,
            span: tok.span,
        },
        _ => Expr::Param {
            name: tok.name.clone(),
            span: tok.span,
        },
    }
}

fn parse_call(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let name_tok = c.bump(); // identifier
    c.bump(); // '('
    let mut args = Vec::new();
    if c.peek().kind != Tok::RParen {
        loop {
            args.push(parse_or(c)?);
            if c.peek().kind == Tok::Comma {
                c.bump();
            } else {
                break;
            }
        }
    }
    let close = c.peek().clone();
    if close.kind != Tok::RParen {
        return Err(Diagnostic::new(
            close.span,
            format!(
                "expected ',' or ')' in the arguments of '{}'",
                name_tok.name
            ),
        ));
    }
    c.bump();
    let span = Span::new(name_tok.span.start, close.span.end);
    if let Some(func) = Builtin::from_name(&name_tok.name) {
        Ok(Expr::Call { func, args, span })
    } else {
        if args.len() != 1 {
            return Err(Diagnostic::new(
                span,
                format!(
                    "'{}' is not a built-in function; a helper takes exactly one point, e.g. f(x)",
                    name_tok.name
                ),
            ));
        }
        Ok(Expr::UserFn {
            name: name_tok.name.clone(),
            arg: Box::new(args.pop().unwrap()),
            span,
        })
    }
}

fn parse_if(c: &mut Cursor) -> Result<Expr, Diagnostic> {
    let kw = c.bump(); // 'if'
    let lparen = c.peek().clone();
    if lparen.kind != Tok::LParen {
        return Err(Diagnostic::new(lparen.span, "expected '(' after 'if'"));
    }
    c.bump();
    let cond = parse_or(c)?;
    let comma = c.peek().clone();
    if comma.kind != Tok::Comma {
        return Err(Diagnostic::new(
            comma.span,
            "if takes exactly three arguments: if(condition, then, else)",
        ));
    }
    c.bump();
    let then = parse_or(c)?;
    let comma = c.peek().clone();
    if comma.kind != Tok::Comma {
        return Err(Diagnostic::new(
            comma.span,
            "if takes exactly three arguments: if(condition, then, else)",
        ));
    }
    c.bump();
    let els = parse_or(c)?;
    let close = c.peek().clone();
    if close.kind != Tok::RParen {
        return Err(Diagnostic::new(
            close.span,
            "if takes exactly three arguments: if(condition, then, else)",
        ));
    }
    c.bump();
    let span = Span::new(kw.span.start, close.span.end);
    Ok(Expr::If {
        cond: Box::new(cond),
        then: Box::new(then),
        els: Box::new(els),
        span,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn err(source: &str) -> Vec<Diagnostic> {
        parse(source).expect_err("expected parse errors")
    }

    fn first_message(source: &str) -> String {
        let diags = err(source);
        diags[0].message.clone()
    }

    #[test]
    fn parses_the_lp_metric_from_the_task() {
        let m = parse("p = 3\nd(x, y) = (abs(x1-y1)^p + abs(x2-y2)^p + abs(x3-y3)^p)^(1/p)")
            .expect("parses");
        assert_eq!(m.params.len(), 1);
        assert_eq!(m.params[0].name, "p");
        assert_eq!(m.params[0].default, 3.0);
    }

    #[test]
    fn comments_and_blank_lines_are_ignored() {
        let m = parse("// a comment\n\n   \np = 2 // trailing\n\n\nd(x, y) = p\n").expect("parses");
        assert_eq!(m.params.len(), 1);
        assert_eq!(m.eval([0.0; 3], [0.0; 3]), 2.0);
    }

    #[test]
    fn power_is_right_associative_and_binds_tighter_than_unary_minus() {
        let m = parse("d(x, y) = 2^3^2").expect("parses"); // 2^(3^2) = 512
        assert_eq!(m.eval([0.0; 3], [0.0; 3]), 512.0);
        let m = parse("d(x, y) = -x1^2").expect("parses"); // -(x1^2)
        assert_eq!(m.eval([3.0, 0.0, 0.0], [0.0; 3]), -9.0);
        let m = parse("d(x, y) = x1^-2").expect("parses");
        assert_eq!(m.eval([2.0, 0.0, 0.0], [0.0; 3]), 0.25);
    }

    #[test]
    fn pi_becomes_the_number() {
        let m = parse("d(x, y) = pi").expect("parses");
        assert_eq!(m.eval([0.0; 3], [0.0; 3]), std::f64::consts::PI);
    }

    #[test]
    fn eqeq_is_a_synonym_for_equality() {
        parse("d(x, y) = if(x == y, 0, 1)").expect("parses");
    }

    #[test]
    fn chained_comparison_is_rejected() {
        let msg = first_message("d(x, y) = 1 < 2 < 3");
        assert!(msg.contains("chained comparisons"), "{msg}");
    }

    #[test]
    fn missing_metric_line() {
        let msg = first_message("p = 2");
        assert!(msg.contains("missing"), "{msg}");
    }

    #[test]
    fn duplicate_names_are_rejected() {
        let msg = first_message("p = 1\np = 2\nd(x, y) = p");
        assert!(msg.contains("already defined"), "{msg}");
        let msg = first_message("f(t) = t\nf(t) = t\nd(x, y) = norm(f(x))");
        assert!(msg.contains("already defined"), "{msg}");
    }

    #[test]
    fn two_metric_lines_are_rejected() {
        let msg = first_message("d(x, y) = 1\nd(x, y) = 2");
        assert!(msg.contains("nothing may follow"), "{msg}");
    }

    #[test]
    fn reserved_names_are_rejected_as_definitions() {
        let msg = first_message("x = 1\nd(x, y) = 1");
        assert!(msg.contains("reserved"), "{msg}");
        let msg = first_message("norm(t) = t\nd(x, y) = norm(x)");
        assert!(msg.contains("built-in"), "{msg}");
    }

    #[test]
    fn param_default_must_be_a_single_number() {
        let msg = first_message("p = 2 * 3\nd(x, y) = p");
        assert!(msg.contains("single number"), "{msg}");
    }

    #[test]
    fn function_header_must_take_one_name() {
        let msg = first_message("f(t, u) = t\nd(x, y) = 1");
        assert!(
            msg.contains("expected a definition") || msg.contains("function"),
            "{msg}"
        );
    }

    #[test]
    fn truncated_expression_reports_cut_off() {
        let msg = first_message("d(x, y) = x +");
        assert!(msg.contains("expected an expression"), "{msg}");
        assert!(msg.contains("cut off"), "{msg}");
    }

    #[test]
    fn unclosed_paren() {
        let msg = first_message("d(x, y) = norm(x");
        assert!(msg.contains("')'"), "{msg}");
    }

    #[test]
    fn implicit_multiplication_hint() {
        let msg = first_message("d(x, y) = 2x1");
        assert!(msg.contains("implicit multiplication"), "{msg}");
    }

    #[test]
    fn helper_with_two_args_is_rejected() {
        let msg = first_message("f(x, y) = x\nd(x, y) = 1");
        assert!(!msg.is_empty());
    }

    #[test]
    fn errors_accumulate_across_lines() {
        let diags = err("q = abc\nd(x, y) = x +\nd(x, y) = 1");
        assert!(diags.len() >= 2, "{diags:?}");
    }

    #[test]
    fn diagnostic_render_shows_caret() {
        let diags = err("d(x, y) = q + 1");
        let text = diags[0].render("d(x, y) = q + 1");
        assert!(text.contains("d(x, y) = q + 1"), "{text}");
        assert!(text.contains('^'), "{text}");
        assert!(text.contains("line 1"), "{text}");
    }

    #[test]
    fn unexpected_character() {
        let msg = first_message("d(x, y) = x $ y");
        assert!(msg.contains("unexpected character"), "{msg}");
    }

    #[test]
    fn negative_param_default() {
        let m = parse("p = -2.5\nd(x, y) = p").expect("parses");
        assert_eq!(m.params[0].default, -2.5);
    }

    #[test]
    fn malformed_lone_dot() {
        assert!(!err("d(x, y) = .").is_empty());
    }

    #[test]
    fn nesting_deeper_than_the_limit_is_rejected() {
        let deep = format!("d(x, y) = {}x1{}", "(".repeat(300), ")".repeat(300));
        let msg = first_message(&deep);
        assert!(msg.contains("nests deeper than 256"), "{msg}");
    }

    #[test]
    fn nesting_just_under_the_limit_parses() {
        let ok = format!("d(x, y) = {}x1{}", "(".repeat(200), ")".repeat(200));
        parse(&ok).expect("200 levels of parens parse");
    }

    #[test]
    fn unary_chains_count_towards_the_depth_limit() {
        // `-` prefixes recurse like parens do, one level each.
        let source = format!("d(x, y) = {}x1", "-".repeat(300));
        let msg = first_message(&source);
        assert!(msg.contains("nests deeper"), "{msg}");
    }

    #[test]
    fn depth_counter_resets_per_line() {
        // 200 levels on each of two lines: the second must not inherit the
        // first line's depth (the cursor is per line).
        let helper = format!("f(t) = {}t{}", "(".repeat(200), ")".repeat(200));
        let metric = format!("d(x, y) = {}norm(x-y){}", "(".repeat(200), ")".repeat(200));
        parse(&format!("{helper}\n{metric}")).expect("parses");
    }
}
