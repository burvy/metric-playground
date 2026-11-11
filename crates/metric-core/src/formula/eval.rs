//! f64 tree-walking evaluator.
//!
//! CPU evaluation is the reference semantics. `acos`/`asin`/`atanh`
//! clamp their argument to [-1, 1] and `acosh` clamps to >= 1: a dot-product
//! argument that rounding pushes a hair past the domain gives 0, not NaN (the
//! curved presets avoid the issue altogether with half-chord forms; user
//! formulas may not). WGSL codegen must apply the same guards. Everything
//! else follows IEEE f64: out-of-domain inputs (sqrt of a negative, log of 0)
//! produce NaN/-inf, matching what the GPU's f32 versions do.

use std::fmt;

use super::ast::{BinOp, Builtin, CmpOp, Expr, Metric, PointArg, Vec3};

/// Runtime evaluation error. A parsed metric cannot hit these; they catch
/// callers passing parameter names the metric does not declare.
#[derive(Debug, Clone, PartialEq)]
pub enum EvalError {
    UnknownParam(String),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::UnknownParam(name) => {
                write!(f, "the metric has no parameter named '{name}'")
            }
        }
    }
}

impl std::error::Error for EvalError {}

#[derive(Debug, Clone, Copy)]
enum Value {
    Scalar(f64),
    Vector(Vec3),
    Bool(bool),
}

impl Value {
    /// The scalar value; only valid where typechecking guarantees a scalar.
    fn num(self) -> f64 {
        match self {
            Value::Scalar(v) => v,
            _ => unreachable!("typechecked expressions produce scalars only where required"),
        }
    }

    fn vec(self) -> Vec3 {
        match self {
            Value::Vector(v) => v,
            _ => unreachable!("typechecked expressions produce points only where required"),
        }
    }

    fn boolean(self) -> bool {
        match self {
            Value::Bool(b) => b,
            _ => unreachable!("typechecked conditions are booleans"),
        }
    }
}

fn vadd(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn vsub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vscale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn vdot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vcross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vnorm(a: Vec3) -> f64 {
    vdot(a, a).sqrt()
}

/// The point a helper is currently being applied to. Helpers cannot nest
/// their parameters (only the innermost body is being evaluated at a time),
/// so one slot is enough.
type FuncArg<'a> = Option<(&'a str, Vec3)>;

impl Metric {
    /// Evaluates `d(x, y)` with every parameter at its default value.
    pub fn eval(&self, x: Vec3, y: Vec3) -> f64 {
        self.eval_expr(&self.body, x, y, None, None).num()
    }

    /// Evaluates `d(x, y)` overriding some parameters by name (slider
    /// values); parameters not named keep their defaults.
    pub fn eval_with(&self, x: Vec3, y: Vec3, overrides: &[(&str, f64)]) -> Result<f64, EvalError> {
        for (name, _) in overrides {
            if !self.params.iter().any(|p| p.name == *name) {
                return Err(EvalError::UnknownParam((*name).to_string()));
            }
        }
        Ok(self
            .eval_expr(&self.body, x, y, None, Some(overrides))
            .num())
    }

    /// Total node count of the formula (d body plus helper bodies): a cheap
    /// proxy for evaluation cost, for later per-GPU budgets.
    pub fn op_count(&self) -> usize {
        self.body.op_count() + self.funcs.iter().map(|f| f.body.op_count()).sum::<usize>()
    }

    fn param_value(&self, name: &str, overrides: Option<&[(&str, f64)]>) -> f64 {
        if let Some(overrides) = overrides
            && let Some((_, v)) = overrides.iter().find(|(n, _)| *n == name)
        {
            return *v;
        }
        match self.params.iter().find(|p| p.name == name) {
            Some(p) => p.default,
            // Typechecking rejects unknown names; hand-built ASTs get NaN.
            None => f64::NAN,
        }
    }

    fn eval_expr(
        &self,
        e: &Expr,
        x: Vec3,
        y: Vec3,
        arg: FuncArg<'_>,
        overrides: Option<&[(&str, f64)]>,
    ) -> Value {
        match e {
            Expr::Num { value, .. } => Value::Scalar(*value),
            Expr::Point { arg: pa, .. } => Value::Vector(match pa {
                PointArg::X => x,
                PointArg::Y => y,
            }),
            Expr::Comp { arg: pa, index, .. } => {
                let v = match pa {
                    PointArg::X => x,
                    PointArg::Y => y,
                };
                Value::Scalar(v[(*index as usize) - 1])
            }
            Expr::Param { name, .. } => match arg {
                Some((arg_name, value)) if arg_name == name => Value::Vector(value),
                _ => Value::Scalar(self.param_value(name, overrides)),
            },
            Expr::UserFn {
                name, arg: inner, ..
            } => {
                let point = self.eval_expr(inner, x, y, arg, overrides).vec();
                let func = self
                    .funcs
                    .iter()
                    .find(|f| f.name == *name)
                    .expect("typechecking resolves helper names");
                self.eval_expr(&func.body, x, y, Some((&func.param, point)), overrides)
            }
            Expr::Call { func, args, .. } => self.eval_builtin(*func, args, x, y, arg, overrides),
            Expr::Neg { operand, .. } => match self.eval_expr(operand, x, y, arg, overrides) {
                Value::Scalar(v) => Value::Scalar(-v),
                Value::Vector(v) => Value::Vector(vscale(v, -1.0)),
                Value::Bool(_) => unreachable!("typecheck rejects negating booleans"),
            },
            Expr::Bin { op, lhs, rhs, .. } => {
                let l = self.eval_expr(lhs, x, y, arg, overrides);
                let r = self.eval_expr(rhs, x, y, arg, overrides);
                self.eval_bin(*op, l, r)
            }
            Expr::Cmp { op, lhs, rhs, .. } => {
                let l = self.eval_expr(lhs, x, y, arg, overrides);
                let r = self.eval_expr(rhs, x, y, arg, overrides);
                Value::Bool(self.eval_cmp(*op, l, r))
            }
            Expr::Logic { op, lhs, rhs, .. } => {
                let l = self.eval_expr(lhs, x, y, arg, overrides).boolean();
                // Short-circuit, like WGSL's && and ||.
                let r = || self.eval_expr(rhs, x, y, arg, overrides).boolean();
                let b = match op {
                    super::ast::LogicOp::And => l && r(),
                    super::ast::LogicOp::Or => l || r(),
                };
                Value::Bool(b)
            }
            Expr::Not { operand, .. } => {
                Value::Bool(!self.eval_expr(operand, x, y, arg, overrides).boolean())
            }
            Expr::If {
                cond, then, els, ..
            } => {
                if self.eval_expr(cond, x, y, arg, overrides).boolean() {
                    self.eval_expr(then, x, y, arg, overrides)
                } else {
                    self.eval_expr(els, x, y, arg, overrides)
                }
            }
        }
    }

    fn eval_bin(&self, op: BinOp, l: Value, r: Value) -> Value {
        use BinOp::*;
        match (op, l, r) {
            (Add, Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(a + b),
            (Add, Value::Vector(a), Value::Vector(b)) => Value::Vector(vadd(a, b)),
            (Sub, Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(a - b),
            (Sub, Value::Vector(a), Value::Vector(b)) => Value::Vector(vsub(a, b)),
            (Mul, Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(a * b),
            (Mul, Value::Vector(a), Value::Scalar(b)) => Value::Vector(vscale(a, b)),
            (Mul, Value::Scalar(a), Value::Vector(b)) => Value::Vector(vscale(b, a)),
            (Div, Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(a / b),
            (Div, Value::Vector(a), Value::Scalar(b)) => Value::Vector(vscale(a, 1.0 / b)),
            (Pow, Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(a.powf(b)),
            _ => unreachable!("typechecking rejects ill-typed arithmetic"),
        }
    }

    fn eval_cmp(&self, op: CmpOp, l: Value, r: Value) -> bool {
        use CmpOp::*;
        let (num_eq, num_ord) = match (l, r) {
            (Value::Scalar(a), Value::Scalar(b)) => (a == b, (a, b)),
            (Value::Vector(a), Value::Vector(b)) => (a == b, (f64::NAN, f64::NAN)),
            _ => unreachable!("typechecking rejects ill-typed comparisons"),
        };
        match op {
            Eq => num_eq,
            Ne => !num_eq,
            Lt => num_ord.0 < num_ord.1,
            Le => num_ord.0 <= num_ord.1,
            Gt => num_ord.0 > num_ord.1,
            Ge => num_ord.0 >= num_ord.1,
        }
    }

    fn eval_builtin(
        &self,
        func: Builtin,
        args: &[Expr],
        x: Vec3,
        y: Vec3,
        arg: FuncArg<'_>,
        overrides: Option<&[(&str, f64)]>,
    ) -> Value {
        use Builtin::*;
        let scalar = |i: usize| self.eval_expr(&args[i], x, y, arg, overrides).num();
        let point = |i: usize| self.eval_expr(&args[i], x, y, arg, overrides).vec();
        let s = |v: f64| Value::Scalar(v);
        match func {
            Abs => s(scalar(0).abs()),
            Sqrt => s(scalar(0).sqrt()),
            Exp => s(scalar(0).exp()),
            Log => s(scalar(0).ln()),
            Sin => s(scalar(0).sin()),
            Cos => s(scalar(0).cos()),
            Tan => s(scalar(0).tan()),
            Asin => s(scalar(0).clamp(-1.0, 1.0).asin()),
            Acos => s(scalar(0).clamp(-1.0, 1.0).acos()),
            Atan => s(scalar(0).atan()),
            Sinh => s(scalar(0).sinh()),
            Cosh => s(scalar(0).cosh()),
            Tanh => s(scalar(0).tanh()),
            Asinh => s(scalar(0).asinh()),
            Acosh => s(scalar(0).max(1.0).acosh()),
            Atanh => s(scalar(0).clamp(-1.0, 1.0).atanh()),
            Floor => s(scalar(0).floor()),
            Ceil => s(scalar(0).ceil()),
            Sign => s(scalar(0).signum()),
            Pow => s(scalar(0).powf(scalar(1))),
            Atan2 => s(scalar(0).atan2(scalar(1))),
            Min => {
                let mut v = scalar(0);
                for i in 1..args.len() {
                    v = v.min(scalar(i));
                }
                s(v)
            }
            Max => {
                let mut v = scalar(0);
                for i in 1..args.len() {
                    v = v.max(scalar(i));
                }
                s(v)
            }
            Norm => s(vnorm(point(0))),
            Dot => s(vdot(point(0), point(1))),
            Cross => Value::Vector(vcross(point(0), point(1))),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::parse::parse;

    fn d(source: &str, x: [f64; 3], y: [f64; 3]) -> f64 {
        parse(source).expect("parses").eval(x, y)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * b.abs().max(1.0)
    }

    #[test]
    fn arithmetic_precedence() {
        let m = parse("d(x, y) = 1 + 2 * 3").unwrap();
        assert_eq!(m.eval([0.0; 3], [0.0; 3]), 7.0);
        let m = parse("d(x, y) = (1 + 2) * 3").unwrap();
        assert_eq!(m.eval([0.0; 3], [0.0; 3]), 9.0);
    }

    #[test]
    fn point_arithmetic() {
        // x*2 - x = x, then scaled by 1/2 through division by a scalar
        let v = d("d(x, y) = norm(x * 2 - x)", [1.0, 2.0, 3.0], [0.0; 3]);
        assert!(close(v, 14.0_f64.sqrt()));
        let v = d(
            "d(x, y) = norm(x - y) / 2",
            [3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
        );
        assert!(close(v, 2.5));
    }

    #[test]
    fn dot_and_cross_values() {
        // cross((1,0,0),(0,1,0)) = (0,0,1)
        let v = d(
            "d(x, y) = dot(cross(x, y), cross(x, y))",
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        assert_eq!(v, 1.0);
        let v = d("d(x, y) = dot(x, y)", [1.0, 2.0, 3.0], [4.0, -5.0, 6.0]);
        assert_eq!(v, 12.0);
    }

    #[test]
    fn builtin_values() {
        assert!(close(
            d("d(x, y) = atan2(1, 1)", [0.0; 3], [0.0; 3]),
            std::f64::consts::FRAC_PI_4
        ));
        assert!(close(
            d("d(x, y) = acosh(cosh(2))", [0.0; 3], [0.0; 3]),
            2.0
        ));
        assert!(close(d("d(x, y) = abs(-3.5)", [0.0; 3], [0.0; 3]), 3.5));
        assert!(close(d("d(x, y) = log(exp(2))", [0.0; 3], [0.0; 3]), 2.0));
        assert!(close(
            d("d(x, y) = max(1, 2, 3, 2.5)", [0.0; 3], [0.0; 3]),
            3.0
        ));
        assert!(close(d("d(x, y) = min(4, 2, 3)", [0.0; 3], [0.0; 3]), 2.0));
        assert!(close(d("d(x, y) = pow(2, 10)", [0.0; 3], [0.0; 3]), 1024.0));
        assert!(close(d("d(x, y) = sign(-9)", [0.0; 3], [0.0; 3]), -1.0));
        assert!(close(d("d(x, y) = floor(2.7)", [0.0; 3], [0.0; 3]), 2.0));
        assert!(close(d("d(x, y) = ceil(2.1)", [0.0; 3], [0.0; 3]), 3.0));
        assert!(close(d("d(x, y) = tanh(0)", [0.0; 3], [0.0; 3]), 0.0));
    }

    #[test]
    fn acos_clamps_rounding_outside_the_domain() {
        // 2*atan2(1, 1)/pi is 1 up to rounding; acos of slightly more would be NaN.
        let v = d("d(x, y) = acos(x1/x1)", [1.0, 0.0, 0.0], [0.0; 3]);
        assert_eq!(v, 0.0);
    }

    #[test]
    fn acosh_clamps_at_one() {
        let v = d("d(x, y) = acosh(1)", [0.0; 3], [0.0; 3]);
        assert_eq!(v, 0.0);
    }

    #[test]
    fn conditionals_evaluate_lazily() {
        // The post office metric needs x = y to take the first branch.
        let source = "d(x, y) = if(x = y, 0, norm(x) + norm(y))";
        let m = parse(source).unwrap();
        assert_eq!(m.eval([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 0.0);
        assert_eq!(m.eval([3.0, 0.0, 0.0], [0.0, 4.0, 0.0]), 7.0);
    }

    #[test]
    fn logic_operators() {
        let source = "d(x, y) = if(x1 > 0 and y1 > 0 or x = y, 1, 0)";
        let m = parse(source).unwrap();
        assert_eq!(m.eval([1.0, 0.0, 0.0], [0.5, 0.0, 0.0]), 1.0); // both positive
        assert_eq!(m.eval([1.0, 0.0, 0.0], [-0.5, 0.0, 0.0]), 0.0); // y1 negative
        assert_eq!(m.eval([2.0, 0.0, 0.0], [2.0, 0.0, 0.0]), 1.0); // x = y
        let source = "d(x, y) = if(not (x = y), 2, 3)";
        let m = parse(source).unwrap();
        assert_eq!(m.eval([0.0; 3], [1.0, 0.0, 0.0]), 2.0);
        assert_eq!(m.eval([0.0; 3], [0.0; 3]), 3.0);
    }

    #[test]
    fn parameters_default_and_override() {
        let source = "p = 2\nq = 10\nd(x, y) = p * x1 + q * y1";
        let m = parse(source).unwrap();
        assert_eq!(m.eval([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 12.0);
        assert_eq!(
            m.eval_with([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], &[("p", 3.0), ("q", 1.0)])
                .unwrap(),
            4.0
        );
        // Unnamed parameters keep their defaults.
        assert_eq!(
            m.eval_with([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], &[("p", 3.0)])
                .unwrap(),
            13.0
        );
    }

    #[test]
    fn unknown_override_is_an_error() {
        let m = parse("d(x, y) = 1").unwrap();
        assert_eq!(
            m.eval_with([0.0; 3], [0.0; 3], &[("nope", 1.0)]),
            Err(super::EvalError::UnknownParam("nope".to_string()))
        );
    }

    #[test]
    fn helpers_apply_pointwise() {
        let source = "f(t) = t * 2 - t\nd(x, y) = norm(f(x))";
        let m = parse(source).unwrap();
        assert!(close(m.eval([1.0, 2.0, 3.0], [0.0; 3]), 14.0_f64.sqrt()));
    }

    #[test]
    fn op_count_counts_all_nodes() {
        let m = parse("f(t) = t + t\nd(x, y) = norm(f(x))").unwrap();
        assert_eq!(m.op_count(), 6); // (t + t) = 3 nodes; norm(f(x)) = 3 nodes
    }
}
