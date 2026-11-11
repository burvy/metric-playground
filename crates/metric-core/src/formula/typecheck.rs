//! Name resolution and type checking.
//!
//! three types: scalar (number), vec3 (point), bool, and one
//! scope rule: the body of `d` sees `x`, `y`, their components, the
//! parameters, and every helper; a helper body sees only the parameters, the
//! helpers defined *above* it, and its own parameter (a point). That rule is
//! what makes recursion impossible by construction, which is what makes the
//! language safe to compile for other people's GPUs.

use std::fmt;

use serde::Deserialize;

use super::ast::{BinOp, Builtin, CmpOp, Diagnostic, Expr, FuncDef, Metric, Param, Type};

/// Checks a parsed metric; empty result = well typed.
pub fn check(metric: &Metric) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let mut checker = Checker {
        params: &metric.params,
        funcs: &metric.funcs,
        diags: &mut diags,
    };

    for (i, func) in metric.funcs.iter().enumerate() {
        let scope = Scope {
            visible_funcs: i,
            current: Some(func),
        };
        if let Some(Type::Scalar | Type::Bool) = checker.expr(&func.body, &scope) {
            checker.diags.push(Diagnostic::new(
                func.body.span(),
                format!(
                    "the function {} must return a point (vec3) -- helpers map points to points",
                    func.name
                ),
            ));
        }
    }

    let scope = Scope {
        visible_funcs: metric.funcs.len(),
        current: None,
    };
    if let Some(t @ (Type::Vec3 | Type::Bool)) = checker.expr(&metric.body, &scope) {
        checker.diags.push(Diagnostic::new(
            metric.body.span(),
            format!("d must return a number (scalar), found {}", t.name()),
        ));
    }

    diags
}

struct Scope<'a> {
    /// Helpers with an index below this are in scope.
    visible_funcs: usize,
    /// The helper whose body is being checked, if any.
    current: Option<&'a FuncDef>,
}

struct Checker<'a> {
    params: &'a [Param],
    funcs: &'a [FuncDef],
    diags: &'a mut Vec<Diagnostic>,
}

/// `Some(t)` = expression has type `t`; `None` = an error was already
/// reported inside it (silently propagated to avoid error cascades).
type Checked = Option<Type>;

impl<'a> Checker<'a> {
    fn expr(&mut self, e: &Expr, scope: &Scope) -> Checked {
        match e {
            Expr::Num { .. } => Some(Type::Scalar),
            Expr::Point { .. } | Expr::Comp { .. } => {
                if scope.current.is_some() {
                    let what = match e {
                        Expr::Point { .. } => "'x' and 'y' are the metric's two points",
                        _ => "'x1'..'y3' are components of the metric's points",
                    };
                    self.diags.push(Diagnostic::new(
                        e.span(),
                        format!(
                            "{what} and are not in scope inside a function; use the function's parameter"
                        ),
                    ));
                    None
                } else {
                    Some(match e {
                        Expr::Point { .. } => Type::Vec3,
                        _ => Type::Scalar,
                    })
                }
            }
            Expr::Param { name, span } => {
                // Inside a helper body its own parameter (a point) shadows
                // everything else; that binding is what makes helpers usable.
                if scope.current.is_some_and(|f| &f.param == name) {
                    return Some(Type::Vec3);
                }
                if self.params.iter().any(|p| &p.name == name) {
                    Some(Type::Scalar)
                } else {
                    self.diags.push(Diagnostic::new(
                        *span,
                        format!(
                            "unknown name '{name}'; if it is a parameter, declare it on its own line: {name} = 1"
                        ),
                    ));
                    None
                }
            }
            Expr::UserFn { name, arg, span } => self.user_fn(name, arg, *span, scope),
            Expr::Call { func, args, span } => self.call(*func, args, *span, scope),
            Expr::Neg { operand, .. } => match self.expr(operand, scope) {
                Some(Type::Scalar) => Some(Type::Scalar),
                Some(Type::Vec3) => Some(Type::Vec3),
                Some(Type::Bool) => {
                    self.diags.push(Diagnostic::new(
                        operand.span(),
                        "cannot negate a true/false value",
                    ));
                    None
                }
                None => None,
            },
            Expr::Not { operand, .. } => match self.expr(operand, scope) {
                Some(Type::Bool) => Some(Type::Bool),
                Some(t) => {
                    self.diags.push(Diagnostic::new(
                        operand.span(),
                        format!(
                            "'not' negates a comparison, e.g. not (x = y); found {}",
                            t.name()
                        ),
                    ));
                    None
                }
                None => None,
            },
            Expr::Bin {
                op,
                op_span,
                lhs,
                rhs,
                ..
            } => self.bin(*op, *op_span, lhs, rhs, scope),
            Expr::Cmp {
                op,
                op_span,
                lhs,
                rhs,
                ..
            } => self.cmp(*op, *op_span, lhs, rhs, scope),
            Expr::Logic {
                op,
                op_span,
                lhs,
                rhs,
                ..
            } => {
                let tl = self.expr(lhs, scope);
                let tr = self.expr(rhs, scope);
                match (tl, tr) {
                    (Some(Type::Bool), Some(Type::Bool)) => Some(Type::Bool),
                    (None, _) | (_, None) => None,
                    (tl, tr) => {
                        let name = match op {
                            super::ast::LogicOp::And => "and",
                            super::ast::LogicOp::Or => "or",
                        };
                        self.diags.push(Diagnostic::new(
                            *op_span,
                            format!(
                                "'{name}' connects comparisons, e.g. (x = y) {name} (x1 < 2); found {} and {}",
                                tl.map(Type::name).unwrap_or("?"),
                                tr.map(Type::name).unwrap_or("?"),
                            ),
                        ));
                        None
                    }
                }
            }
            Expr::If {
                cond, then, els, ..
            } => {
                let tc = self.expr(cond, scope);
                if let Some(Type::Bool) = tc {
                    // fine
                } else if let Some(t) = tc {
                    self.diags.push(Diagnostic::new(
                        cond.span(),
                        format!(
                            "the condition of if must be a comparison (true/false), found {}",
                            t.name()
                        ),
                    ));
                }
                let tt = self.expr(then, scope);
                let te = self.expr(els, scope);
                match (tt, te) {
                    (Some(a), Some(b)) if a == b => Some(a),
                    (None, _) | (_, None) => None,
                    (a, b) => {
                        self.diags.push(Diagnostic::new(
                            e.span(),
                            format!(
                                "the two branches of if must have the same type: then is {}, else is {}",
                                a.map(Type::name).unwrap_or("?"),
                                b.map(Type::name).unwrap_or("?"),
                            ),
                        ));
                        None
                    }
                }
            }
        }
    }

    fn user_fn(
        &mut self,
        name: &str,
        arg: &Expr,
        span: super::ast::Span,
        scope: &Scope,
    ) -> Checked {
        let arg_t = self.expr(arg, scope);
        if let Some(t) = arg_t
            && t != Type::Vec3
        {
            self.diags.push(Diagnostic::new(
                arg.span(),
                format!(
                    "the argument of {}(...) must be a point (vec3), found {}",
                    name,
                    t.name()
                ),
            ));
        }
        if let Some(current) = scope.current
            && current.name == name
        {
            self.diags.push(Diagnostic::new(
                span,
                format!("recursion is not allowed: '{name}' cannot call itself"),
            ));
            return None;
        }
        if self.funcs[..scope.visible_funcs]
            .iter()
            .any(|f| f.name == name)
        {
            Some(Type::Vec3)
        } else if self.funcs[scope.visible_funcs..]
            .iter()
            .any(|f| f.name == name)
        {
            self.diags.push(Diagnostic::new(
                span,
                format!("'{name}' is used before it is defined: define it on a line above"),
            ));
            None
        } else if self.params.iter().any(|p| p.name == name) {
            self.diags.push(Diagnostic::new(
                span,
                format!("'{name}' is a parameter (a number), not a function"),
            ));
            None
        } else {
            self.diags.push(Diagnostic::new(
                span,
                format!(
                    "unknown name '{name}'; if it is a parameter, declare it on its own line: {name} = 1"
                ),
            ));
            None
        }
    }

    fn call(
        &mut self,
        func: Builtin,
        args: &[Expr],
        span: super::ast::Span,
        scope: &Scope,
    ) -> Checked {
        use Builtin::*;
        use Type::{Scalar, Vec3};

        // (builtin, fixed arity, argument kind, result kind); min/max are variadic.
        let (fixed_arity, arg_kind, result): (Option<usize>, Type, Type) = match func {
            Abs | Sqrt | Exp | Log | Sin | Cos | Tan | Asin | Acos | Atan | Sinh | Cosh | Tanh
            | Asinh | Acosh | Atanh | Floor | Ceil | Sign => (Some(1), Scalar, Scalar),
            Pow | Atan2 => (Some(2), Scalar, Scalar),
            Min | Max => (None, Scalar, Scalar), // 2 or more
            Norm => (Some(1), Vec3, Scalar),
            Dot => (Some(2), Vec3, Scalar),
            Cross => (Some(2), Vec3, Vec3),
        };

        if let Some(n) = fixed_arity {
            if args.len() != n {
                self.diags.push(Diagnostic::new(
                    span,
                    format!(
                        "{} takes {} argument{}, found {}",
                        func.name(),
                        n,
                        if n == 1 { "" } else { "s" },
                        args.len()
                    ),
                ));
                return None;
            }
        } else if args.len() < 2 {
            self.diags.push(Diagnostic::new(
                span,
                format!(
                    "{} takes at least 2 arguments, found {}",
                    func.name(),
                    args.len()
                ),
            ));
            return None;
        }

        let mut ok = true;
        for arg in args {
            match self.expr(arg, scope) {
                Some(t) if t == arg_kind => {}
                Some(t) => {
                    let hint = match (func, t) {
                        (Abs, Type::Vec3) => " (for the length of a point write norm(x))",
                        (Norm, Type::Scalar) => {
                            " (for the absolute value of a number write abs(x))"
                        }
                        _ => "",
                    };
                    self.diags.push(Diagnostic::new(
                        arg.span(),
                        format!(
                            "the argument of {} must be {}, found {}{}",
                            func.name(),
                            arg_kind.name(),
                            t.name(),
                            hint
                        ),
                    ));
                    ok = false;
                }
                None => ok = false,
            }
        }
        if ok { Some(result) } else { None }
    }

    fn bin(
        &mut self,
        op: BinOp,
        op_span: super::ast::Span,
        lhs: &Expr,
        rhs: &Expr,
        scope: &Scope,
    ) -> Checked {
        use BinOp::*;
        use Type::{Bool, Scalar, Vec3};

        let tl = self.expr(lhs, scope);
        let tr = self.expr(rhs, scope);
        let (tl, tr) = match (tl, tr) {
            (None, _) | (_, None) => return None,
            (Some(a), Some(b)) => (a, b),
        };
        if tl == Bool || tr == Bool {
            self.diags.push(Diagnostic::new(
                op_span,
                "arithmetic works on numbers and points, not true/false values ('and'/'or' connect comparisons)",
            ));
            return None;
        }
        let symbol = match op {
            Add => "+",
            Sub => "-",
            Mul => "*",
            Div => "/",
            Pow => "^",
        };
        match (op, tl, tr) {
            (Add | Sub, Scalar, Scalar) => Some(Scalar),
            (Add | Sub, Vec3, Vec3) => Some(Vec3),
            (Mul, Scalar, Scalar) => Some(Scalar),
            (Mul, Vec3, Scalar) | (Mul, Scalar, Vec3) => Some(Vec3),
            (Div, Scalar, Scalar) => Some(Scalar),
            (Div, Vec3, Scalar) => Some(Vec3),
            (Pow, Scalar, Scalar) => Some(Scalar),
            (_, a, b) => {
                let hint = match (op, a, b) {
                    (Mul, Vec3, Vec3) => {
                        " (for the dot product write dot(x, y), for the cross product cross(x, y))"
                    }
                    (Pow, Vec3, _) => " (for a length to a power write norm(x)^2)",
                    (Div, Scalar, Vec3) => " (a point cannot divide a number)",
                    _ => "",
                };
                self.diags.push(Diagnostic::new(
                    op_span,
                    format!(
                        "cannot apply '{symbol}' to {} and {}{hint}",
                        a.name(),
                        b.name()
                    ),
                ));
                None
            }
        }
    }

    fn cmp(
        &mut self,
        op: CmpOp,
        op_span: super::ast::Span,
        lhs: &Expr,
        rhs: &Expr,
        scope: &Scope,
    ) -> Checked {
        use CmpOp::*;
        use Type::{Bool, Scalar, Vec3};

        let tl = self.expr(lhs, scope);
        let tr = self.expr(rhs, scope);
        let (tl, tr) = match (tl, tr) {
            (None, _) | (_, None) => return None,
            (Some(a), Some(b)) => (a, b),
        };
        match (op, tl, tr) {
            (Eq | Ne, Scalar, Scalar) | (Eq | Ne, Vec3, Vec3) => Some(Bool),
            (Lt | Le | Gt | Ge, Scalar, Scalar) => Some(Bool),
            (Eq | Ne, Bool, _) | (Eq | Ne, _, Bool) => {
                self.diags.push(Diagnostic::new(
                    op_span,
                    "'=' compares numbers or points, not true/false values",
                ));
                None
            }
            (Lt | Le | Gt | Ge, Vec3, _) | (Lt | Le | Gt | Ge, _, Vec3) => {
                self.diags.push(Diagnostic::new(
                    op_span,
                    "ordering comparisons need numbers; compare norms (norm(x) < norm(y)) or components (x1 < y1)",
                ));
                None
            }
            (_, a, b) => {
                self.diags.push(Diagnostic::new(
                    op_span,
                    format!("cannot compare {} with {}", a.name(), b.name()),
                ));
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deserializing validates
// ---------------------------------------------------------------------------

/// The wire shape of [`Metric`]: what serde reads before any validation
/// exists. Deserializing a `Metric` goes through the `TryFrom` below, which
/// runs the typechecker, so a hand-written JSON AST can never reach the
/// evaluator (whose typing assumptions would otherwise panic).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RawMetric {
    pub params: Vec<Param>,
    pub funcs: Vec<FuncDef>,
    pub body: Expr,
}

/// A `RawMetric` the typechecker rejected while deserializing.
#[derive(Debug, Clone, PartialEq)]
pub struct InvalidMetric(pub Vec<Diagnostic>);

impl fmt::Display for InvalidMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not a well-typed metric: ")?;
        let mut first = true;
        for d in &self.0 {
            if !first {
                write!(f, "; ")?;
            }
            first = false;
            write!(f, "{}", d.message)?;
        }
        Ok(())
    }
}

impl std::error::Error for InvalidMetric {}

impl TryFrom<RawMetric> for Metric {
    type Error = InvalidMetric;

    fn try_from(raw: RawMetric) -> Result<Metric, InvalidMetric> {
        let metric = Metric {
            params: raw.params,
            funcs: raw.funcs,
            body: raw.body,
        };
        let diagnostics = check(&metric);
        if diagnostics.is_empty() {
            Ok(metric)
        } else {
            Err(InvalidMetric(diagnostics))
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::ast::{Expr, Metric, PointArg, Span};
    use super::super::parse::parse;

    fn message(source: &str) -> String {
        let diags = parse(source).expect_err("expected an error");
        diags[0].message.clone()
    }

    #[test]
    fn unknown_identifier() {
        let msg = message("d(x, y) = q + 1");
        assert!(msg.contains("unknown name 'q'"), "{msg}");
        assert!(msg.contains("q = 1"), "{msg}");
    }

    #[test]
    fn add_point_and_number() {
        let msg = message("d(x, y) = x + 1");
        assert!(msg.contains("cannot apply '+'"), "{msg}");
    }

    #[test]
    fn multiply_two_points_suggests_dot_and_cross() {
        let msg = message("d(x, y) = x * y");
        assert!(msg.contains("dot(x, y)"), "{msg}");
        assert!(msg.contains("cross(x, y)"), "{msg}");
    }

    #[test]
    fn abs_of_point_suggests_norm() {
        let msg = message("d(x, y) = abs(x)");
        assert!(msg.contains("norm(x)"), "{msg}");
    }

    #[test]
    fn norm_of_number_suggests_abs() {
        let msg = message("d(x, y) = norm(3)");
        assert!(msg.contains("abs(x)"), "{msg}");
    }

    #[test]
    fn wrong_arity() {
        let msg = message("d(x, y) = dot(x)");
        assert!(msg.contains("takes 2 arguments"), "{msg}");
        let msg = message("d(x, y) = min(x1)");
        assert!(msg.contains("at least 2"), "{msg}");
    }

    #[test]
    fn vector_ordering_comparison() {
        let msg = message("d(x, y) = x < y");
        assert!(msg.contains("norm(x) < norm(y)"), "{msg}");
    }

    #[test]
    fn condition_must_be_bool() {
        let msg = message("d(x, y) = if(x1, 1, 2)");
        assert!(msg.contains("condition of if"), "{msg}");
    }

    #[test]
    fn if_branches_must_agree() {
        let msg = message("d(x, y) = if(x = y, 1, x)");
        assert!(msg.contains("same type"), "{msg}");
    }

    #[test]
    fn d_must_return_a_number() {
        let msg = message("d(x, y) = x - y");
        assert!(msg.contains("d must return a number"), "{msg}");
        let msg = message("d(x, y) = x = y");
        assert!(msg.contains("d must return a number"), "{msg}");
    }

    #[test]
    fn function_must_return_a_point() {
        let msg = message("f(t) = norm(t)\nd(x, y) = norm(f(x))");
        assert!(msg.contains("must return a point"), "{msg}");
    }

    #[test]
    fn function_parameter_is_a_point() {
        let msg = message("f(t) = t^2\nd(x, y) = norm(f(x))");
        assert!(msg.contains("'^'"), "{msg}");
    }

    #[test]
    fn helpers_compose() {
        parse("f(t) = t + t\ng(t) = f(t) * 2\nd(x, y) = norm(g(f(x)))").expect("parses");
    }

    #[test]
    fn recursion_is_rejected() {
        let msg = message("f(t) = f(t)\nd(x, y) = norm(f(x))");
        assert!(msg.contains("recursion"), "{msg}");
    }

    #[test]
    fn forward_reference_is_rejected() {
        let msg = message("g(t) = f(t)\nf(t) = t\nd(x, y) = norm(f(x))");
        assert!(msg.contains("used before it is defined"), "{msg}");
    }

    #[test]
    fn calling_a_parameter() {
        let msg = message("p = 1\nd(x, y) = norm(p(x))");
        assert!(msg.contains("not a function"), "{msg}");
    }

    #[test]
    fn points_not_in_scope_inside_functions() {
        let msg = message("f(t) = norm(x)\nd(x, y) = norm(f(x))");
        assert!(msg.contains("not in scope inside a function"), "{msg}");
        let msg = message("f(t) = t + y1\nd(x, y) = norm(f(x))");
        assert!(msg.contains("not in scope inside a function"), "{msg}");
    }

    #[test]
    fn bool_arithmetic() {
        let msg = message("d(x, y) = 1 + (x = y)");
        assert!(msg.contains("true/false"), "{msg}");
        let msg = message("d(x, y) = 1 and 2");
        assert!(msg.contains("'and' connects"), "{msg}");
    }

    #[test]
    fn comparing_point_with_number() {
        let msg = message("d(x, y) = x = 1");
        assert!(msg.contains("cannot compare"), "{msg}");
    }

    #[test]
    fn deserializing_a_metric_runs_the_typechecker() {
        // d returns a point: parsing would reject it, and before the
        // validating deserializer this JSON reached the evaluator and hit
        // its unreachable!() instead.
        let bad = Metric {
            params: vec![],
            funcs: vec![],
            body: Expr::Point {
                arg: PointArg::X,
                span: Span::new(0, 1),
            },
        };
        let json = serde_json::to_string(&bad).expect("serializes");
        let err = serde_json::from_str::<Metric>(&json).expect_err("must be rejected");
        assert!(err.to_string().contains("d must return a number"), "{err}");
    }
}
