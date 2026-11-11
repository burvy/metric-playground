//! Abstract Syntax Tree of the formula language

use serde::{Deserialize, Serialize};

/// 3 dimensional points
pub type Vec3 = [f64; 3];

/// byte range into the source text the AST uses
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub fn new(start: u32, end: u32) -> Span {
        Span { start, end }
    }
}

/// types for our language
/// e.g. the distance function must return a scalar
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Type {
    Scalar,
    Vec3,
    Bool,
}

impl Type {
    /// maps the enum to a string
    /// the users are probably smart enough to understand
    /// what a scalar, vec3, and bool are.
    pub fn name(self) -> &'static str {
        match self {
            Type::Scalar => "scalar",
            Type::Vec3 => "vec3",
            Type::Bool => "boolean",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogicOp {
    And,
    Or,
}

/// enum to point at which point
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointArg {
    X,
    Y,
}

/// Built-in functions.
/// The names and arities mirror WGSL's built-in functions.
/// This mirroring makes code generation a simple syntax map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Builtin {
    Abs,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Floor,
    Ceil,
    Sign,
    Pow,
    Atan2,
    Min,
    Max,
    Norm,
    Dot,
    Cross,
}

impl Builtin {
    pub fn from_name(name: &str) -> Option<Builtin> {
        Some(match name {
            "abs" => Builtin::Abs,
            "sqrt" => Builtin::Sqrt,
            "exp" => Builtin::Exp,
            "log" => Builtin::Log,
            "sin" => Builtin::Sin,
            "cos" => Builtin::Cos,
            "tan" => Builtin::Tan,
            "asin" => Builtin::Asin,
            "acos" => Builtin::Acos,
            "atan" => Builtin::Atan,
            "sinh" => Builtin::Sinh,
            "cosh" => Builtin::Cosh,
            "tanh" => Builtin::Tanh,
            "asinh" => Builtin::Asinh,
            "acosh" => Builtin::Acosh,
            "atanh" => Builtin::Atanh,
            "floor" => Builtin::Floor,
            "ceil" => Builtin::Ceil,
            "sign" => Builtin::Sign,
            "pow" => Builtin::Pow,
            "atan2" => Builtin::Atan2,
            "min" => Builtin::Min,
            "max" => Builtin::Max,
            "norm" => Builtin::Norm,
            "dot" => Builtin::Dot,
            "cross" => Builtin::Cross,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Builtin::Abs => "abs",
            Builtin::Sqrt => "sqrt",
            Builtin::Exp => "exp",
            Builtin::Log => "log",
            Builtin::Sin => "sin",
            Builtin::Cos => "cos",
            Builtin::Tan => "tan",
            Builtin::Asin => "asin",
            Builtin::Acos => "acos",
            Builtin::Atan => "atan",
            Builtin::Sinh => "sinh",
            Builtin::Cosh => "cosh",
            Builtin::Tanh => "tanh",
            Builtin::Asinh => "asinh",
            Builtin::Acosh => "acosh",
            Builtin::Atanh => "atanh",
            Builtin::Floor => "floor",
            Builtin::Ceil => "ceil",
            Builtin::Sign => "sign",
            Builtin::Pow => "pow",
            Builtin::Atan2 => "atan2",
            Builtin::Min => "min",
            Builtin::Max => "max",
            Builtin::Norm => "norm",
            Builtin::Dot => "dot",
            Builtin::Cross => "cross",
        }
    }
}

/// A typed expression. After [`crate::formula::Metric::parse`] succeeded, the
/// invariant holds: every expression is well typed for the scope it appears in
/// (e.g. the body of `d` has type `Scalar`), and every `Param` name is
/// declared. A deserialized `Metric` cannot violate this (it is typechecked
/// on the way in), but manually constructed ASTs can; the evaluator panics
/// on those.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    /// A number literal. `pi` is desugared to this in the parser.
    Num {
        value: f64,
        span: Span,
    },
    /// The whole point `x` (resp. `y`) as a vec3.
    Point {
        arg: PointArg,
        span: Span,
    },
    /// A component of a point: `x1`..`x3`, `y1`..`y3`.
    Comp {
        arg: PointArg,
        index: u8,
        span: Span,
    },
    /// A reference to a declared parameter; resolved by name at evaluation.
    Param {
        name: String,
        span: Span,
    },
    /// A call of a user-defined helper `f(t) = ...`; helpers are points to
    /// points (vec3 to vec3) and may only call helpers defined above them.
    UserFn {
        name: String,
        arg: Box<Expr>,
        span: Span,
    },
    /// A call of a built-in function.
    Call {
        func: Builtin,
        args: Vec<Expr>,
        span: Span,
    },
    Neg {
        operand: Box<Expr>,
        span: Span,
    },
    Bin {
        op: BinOp,
        op_span: Span,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    Cmp {
        op: CmpOp,
        op_span: Span,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    Logic {
        op: LogicOp,
        op_span: Span,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    Not {
        operand: Box<Expr>,
        span: Span,
    },
    /// `if(condition, then, else)`. Branches may be scalar or vec3 (both the
    /// same); compiles to WGSL `select`.
    If {
        cond: Box<Expr>,
        then: Box<Expr>,
        els: Box<Expr>,
        span: Span,
    },
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::Num { span, .. }
            | Expr::Point { span, .. }
            | Expr::Comp { span, .. }
            | Expr::Param { span, .. }
            | Expr::UserFn { span, .. }
            | Expr::Call { span, .. }
            | Expr::Neg { span, .. }
            | Expr::Bin { span, .. }
            | Expr::Cmp { span, .. }
            | Expr::Logic { span, .. }
            | Expr::Not { span, .. }
            | Expr::If { span, .. } => *span,
        }
    }

    /// Number of AST nodes in this expression (itself included). The seed of
    /// the "a heavy formula must not freeze someone's tab" budget: WGSL
    /// codegen can reject metrics whose op count is too large.
    pub fn op_count(&self) -> usize {
        1 + match self {
            Expr::Num { .. } | Expr::Point { .. } | Expr::Comp { .. } | Expr::Param { .. } => 0,
            Expr::UserFn { arg, .. } => arg.op_count(),
            Expr::Call { args, .. } => args.iter().map(Expr::op_count).sum(),
            Expr::Neg { operand, .. } | Expr::Not { operand, .. } => operand.op_count(),
            Expr::Bin { lhs, rhs, .. }
            | Expr::Cmp { lhs, rhs, .. }
            | Expr::Logic { lhs, rhs, .. } => lhs.op_count() + rhs.op_count(),
            Expr::If {
                cond, then, els, ..
            } => cond.op_count() + then.op_count() + els.op_count(),
        }
    }
}

/// A scalar parameter with a default value; the UI turns these into sliders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub default: f64,
    pub span: Span,
}

/// A user-defined helper `f(t) = body`. The parameter is always a vec3 (a
/// point); helpers map points to points, which is exactly the pullback
/// combinator from the lessons (`f(x) = tanh(|x|/2) x/|x|`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FuncDef {
    pub name: String,
    pub param: String,
    pub body: Box<Expr>,
    pub span: Span,
}

/// One metric: parameters, helpers, and the body of `d(x, y) = ...`.
/// Deserializing runs the typechecker (via
/// [`crate::formula::typecheck::RawMetric`]), so however a `Metric` is
/// obtained it is well typed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "super::typecheck::RawMetric")]
pub struct Metric {
    pub params: Vec<Param>,
    pub funcs: Vec<FuncDef>,
    pub body: Expr,
}

/// An error with a span: everything a formula author needs to fix it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub span: Span,
    pub message: String,
}

impl Diagnostic {
    pub fn new(span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic {
            span,
            message: message.into(),
        }
    }

    /// Multi-line human rendering: message, the offending source line, and a
    /// caret run under the span.
    pub fn render(&self, source: &str) -> String {
        let len = source.len() as u32;
        let start = self.span.start.min(len) as usize;
        let end = self.span.end.clamp(self.span.start, len) as usize;
        let line_start = source[..start].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let line_end = source[end..]
            .find('\n')
            .map(|i| end + i)
            .unwrap_or(source.len());
        let line_no = source[..line_start].matches('\n').count() + 1;
        let line = &source[line_start..line_end];
        let gutter = format!("{line_no} | ");
        let col = source[line_start..start].chars().count();
        let width = source[start..end].chars().count().max(1);
        format!(
            "line {line_no}: {msg}\n{gutter}{line}\n{blank}{caret}",
            msg = self.message,
            blank = " ".repeat(gutter.len() + col),
            caret = "^".repeat(width),
        )
    }
}
