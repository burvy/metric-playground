//! the formula language
//!
//! The set is fixed (R^3); a metric is text, `d(x, y) = ...`, plus optional
//! scalar parameter lines (`p = 3`, which become sliders) and helper function
//! lines (`f(t) = ...`, points to points, so pullbacks like the Poincare ball
//! squeeze are expressible). [`Metric::parse`] turns that text into a typed,
//! serde-serializable AST, the single source of truth for the metric; the CPU
//! evaluates it with [`Metric::eval`], and WGSL code generation later maps the
//! same AST to shader code. The language is deliberately closed (no loops,
//! no recursion, no free names) so any formula is cheap to run and safe on
//! other people's GPUs.
//!
//! ```
//! use metric_core::formula::Metric;
//! let m = Metric::parse("d(x, y) = norm(x - y)").unwrap();
//! assert_eq!(m.eval([0.0; 3], [3.0, 4.0, 0.0]), 5.0);
//! ```

pub mod ast;
pub mod eval;
pub mod parse;
pub mod presets;
pub mod typecheck;

pub use ast::{Diagnostic, Expr, Metric, Span, Type, Vec3};
pub use eval::EvalError;
pub use presets::{PRESETS, Preset};

impl Metric {
    /// Parses and typechecks formula source; errors carry spans and
    /// human-readable messages ([`Diagnostic::render`] shows a caret).
    pub fn parse(source: &str) -> Result<Metric, Vec<Diagnostic>> {
        parse::parse(source)
    }
}
