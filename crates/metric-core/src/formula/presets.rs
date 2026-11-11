//! The preset library: source text for the metrics the lessons teach.
//!
//! every preset is plain source text. the app never special
//! cases a metric; presets are just what the text box would contain. The
//! hyperbolic preset pulls back the Poincare ball with f(t) = tanh(|t|/2) t/|t|,
//! which maps R^3 *onto* the whole open ball, so (R^3, d) is exactly H^3
//! (research/symmetry.md sec. 4), and with this f the distance from 0 to x is
//! |x|. The spherical preset pulls back S^3 by inverse stereographic
//! projection; the north pole is missing, so it is bounded and incomplete.
//! The curved presets state d in half-chord form (2*asinh / 2*asin of a chord)
//! rather than acos/acosh of a dot product: on the diagonal those compute
//! acos(1 +- rounding), which is ~1.5e-8 in f64 and ~3e-4 in f32, while the
//! half-chord numerator is exactly 0 -- the axiom checker's d(x, x) = 0
//! needs that. Limit: tanh rounds to 1 for arguments beyond ~8 (f32) / ~18
//! (f64), so with |f(t)| = tanh(|t|/2) every point beyond |t| ~ 16 / 36
//! lands on the boundary sphere and this d returns inf (NaN on the
//! diagonal); WGSL codegen (task 004) must clamp the radius.

use super::ast::Metric;
use super::parse::parse;

/// A named metric ready to drop into a formula editor.
pub struct Preset {
    pub name: &'static str,
    pub source: &'static str,
}

impl Preset {
    /// Parses the preset; preset sources are unit-tested to always parse.
    pub fn metric(&self) -> Metric {
        parse(self.source).expect("preset sources parse")
    }
}

pub const PRESETS: &[Preset] = &[
    Preset {
        name: "Taxicab (L1)",
        source: "d(x, y) = abs(x1-y1) + abs(x2-y2) + abs(x3-y3)",
    },
    Preset {
        name: "Euclidean (L2)",
        source: "d(x, y) = norm(x-y)",
    },
    Preset {
        name: "Chebyshev (Linf)",
        source: "d(x, y) = max(abs(x1-y1), abs(x2-y2), abs(x3-y3))",
    },
    Preset {
        name: "Lp family",
        source: "p = 3\nd(x, y) = (abs(x1-y1)^p + abs(x2-y2)^p + abs(x3-y3)^p)^(1/p)",
    },
    Preset {
        name: "Discrete",
        source: "d(x, y) = if(x = y, 0, 1)",
    },
    Preset {
        name: "Post office",
        source: "d(x, y) = if(x = y, 0, norm(x) + norm(y))",
    },
    Preset {
        name: "French railway",
        source: "d(x, y) = if(norm(cross(x, y)) = 0, norm(x-y), norm(x) + norm(y))",
    },
    Preset {
        name: "Snowflake",
        source: "alpha = 0.5\nd(x, y) = norm(x-y)^alpha",
    },
    Preset {
        name: "Truncated",
        source: "d(x, y) = min(norm(x-y), 1)",
    },
    Preset {
        name: "Hyperbolic",
        source: concat!(
            "f(t) = if(norm(t) = 0, t, t * tanh(norm(t)/2) / norm(t))\n",
            "d(x, y) = 2*asinh(norm(f(x)-f(y)) / sqrt((1 - norm(f(x))^2) * (1 - norm(f(y))^2)))",
        ),
    },
    Preset {
        name: "Spherical",
        source: "d(x, y) = 2*asin(min(norm(x-y) / sqrt((1 + norm(x)^2) * (1 + norm(y)^2)), 1))",
    },
];

pub fn by_name(name: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.name == name)
}

// ---------------------------------------------------------------------------
// Tests: every value below is computed by hand (or by an identity that makes
// it exact)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::ast::Vec3;
    use super::*;

    fn preset(name: &str) -> Metric {
        by_name(name).expect("preset exists").metric()
    }

    fn eval(name: &str, x: Vec3, y: Vec3) -> f64 {
        preset(name).eval(x, y)
    }

    fn assert_close(name: &str, x: Vec3, y: Vec3, expected: f64) {
        let got = eval(name, x, y);
        assert!(
            (got - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "{name}: d({x:?}, {y:?}) = {got}, expected {expected}"
        );
    }

    #[test]
    fn every_preset_parses() {
        assert!(PRESETS.len() >= 11);
        for p in PRESETS {
            p.metric(); // panics (fails the test) if any preset stops parsing
        }
    }

    #[test]
    fn l1() {
        assert_close("Taxicab (L1)", [0.0; 3], [1.0, 2.0, 3.0], 6.0);
        assert_close("Taxicab (L1)", [1.0, -2.0, 0.5], [3.0, 1.0, 2.5], 7.0);
    }

    #[test]
    fn l2() {
        assert_close("Euclidean (L2)", [0.0; 3], [1.0, 2.0, 3.0], 14.0_f64.sqrt());
        assert_close("Euclidean (L2)", [1.0, 1.0, 1.0], [4.0, 5.0, 13.0], 13.0);
    }

    #[test]
    fn linf() {
        assert_close("Chebyshev (Linf)", [0.0; 3], [1.0, 2.0, 3.0], 3.0);
    }

    #[test]
    fn lp() {
        // p = 3 default: (1 + 8 + 27)^(1/3)
        assert_close(
            "Lp family",
            [0.0; 3],
            [1.0, 2.0, 3.0],
            36.0_f64.powf(1.0 / 3.0),
        );
        // p = 1 is the taxicab metric
        let m = preset("Lp family");
        assert!(
            (m.eval_with([0.0; 3], [1.0, 2.0, 3.0], &[("p", 1.0)])
                .unwrap()
                - 6.0)
                .abs()
                < 1e-12
        );
        // p -> inf approaches the max
        let far = m
            .eval_with([0.0; 3], [1.0, 2.0, 3.0], &[("p", 100.0)])
            .unwrap();
        assert!((far - 3.0).abs() < 1e-9, "p=100 gave {far}");
    }

    #[test]
    fn discrete() {
        assert_close("Discrete", [0.0; 3], [0.0; 3], 0.0);
        assert_close("Discrete", [0.0; 3], [1e-10, 0.0, 0.0], 1.0); // any two distinct points: 1
    }

    #[test]
    fn post_office() {
        assert_close("Post office", [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], 7.0);
        assert_close("Post office", [0.0; 3], [5.0, 0.0, 0.0], 5.0); // via the office at 0
        assert_close("Post office", [1.0, 2.0, 2.0], [1.0, 2.0, 2.0], 0.0);
    }

    #[test]
    fn french_railway() {
        // Same ray from Paris: direct distance.
        assert_close("French railway", [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], 2.0);
        // Same line through 0, opposite rays: still direct (|x-y| = 4).
        assert_close("French railway", [1.0, 0.0, 0.0], [-3.0, 0.0, 0.0], 4.0);
        // Diagonal line through 0: direct distance sqrt(2).
        assert_close(
            "French railway",
            [2.0, 2.0, 0.0],
            [3.0, 3.0, 0.0],
            2.0_f64.sqrt(),
        );
        // Different lines: through Paris.
        assert_close("French railway", [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 2.0);
        // Paris itself: cross = 0, direct distance.
        assert_close("French railway", [1.0, 0.0, 0.0], [0.0; 3], 1.0);
    }

    #[test]
    fn snowflake() {
        assert_close("Snowflake", [0.0; 3], [4.0, 0.0, 0.0], 2.0);
        assert_close("Snowflake", [0.0; 3], [9.0, 0.0, 0.0], 3.0);
        // alpha = 1/3: 8^(1/3) = 2
        let m = preset("Snowflake");
        let v = m
            .eval_with([0.0; 3], [8.0, 0.0, 0.0], &[("alpha", 1.0 / 3.0)])
            .unwrap();
        assert!((v - 2.0).abs() < 1e-12);
    }

    #[test]
    fn truncated() {
        assert_close("Truncated", [0.0; 3], [0.5, 0.0, 0.0], 0.5);
        assert_close("Truncated", [0.0; 3], [5.0, 0.0, 0.0], 1.0);
    }

    #[test]
    fn hyperbolic_poincare_pullback() {
        // The pullback map sends 0 to 0 with d(0, x) = |x| exactly
        // (learn/01 sec. 5: "With this f, the distance from 0 to x is exactly |x|").
        assert_close("Hyperbolic", [0.0; 3], [3.0, 0.0, 0.0], 3.0);
        // At |x| = 12 the half-chord denominator 1 - tanh(|x|/2)^2 is ~2.5e-5
        // and loses ~11 digits to cancellation, so the identity only holds to
        // ~1e-11 there; the moderate radii above keep the tight tolerance.
        let got = eval("Hyperbolic", [0.0; 3], [0.0, 12.0, 0.0]);
        assert!((got - 12.0).abs() < 1e-10, "d(0, x) = {got}, expected ~12");
        // The line through 0 is a geodesic, so d(x, -x) = d(x, 0) + d(0, -x) = 2|x|.
        assert_close("Hyperbolic", [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 2.0);
        // Two points at distance 1 from 0 in perpendicular directions:
        // hyperbolic law of cosines, cosh d = cosh(1) cosh(1) (the angle is 90
        // degrees, so the sinh sinh cos(theta) term vanishes). Independent of
        // the pullback formula above.
        let m = preset("Hyperbolic");
        let a = [1.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0];
        let d_ab = m.eval(a, b);
        let expected = (1.0f64.cosh() * 1.0f64.cosh()).acosh();
        assert!(
            (d_ab - expected).abs() < 1e-12,
            "d(a,b) = {d_ab}, law of cosines says {expected}"
        );
        let (d_0a, d_0b) = (m.eval([0.0; 3], a), m.eval([0.0; 3], b));
        assert!(
            d_ab > 0.0 && d_ab < d_0a + d_0b,
            "triangle: {d_ab} vs {d_0a} + {d_0b}"
        );
        // Half-chord form: f(x) - f(x) cancels bitwise, so the diagonal is
        // exactly 0 (the old acosh form gave ~1.5e-8 from rounding).
        assert_eq!(eval("Hyperbolic", [2.0, 1.0, 3.0], [2.0, 1.0, 3.0]), 0.0);
    }

    /// acosh of the Poincare-ball Gram matrix -- the algebraically equivalent
    /// form the preset used before the switch to half-chord; kept as a test
    /// oracle, away from the diagonal where the two agree.
    fn hyperbolic_oracle(x: Vec3, y: Vec3) -> f64 {
        let f = |t: &Vec3| {
            let n = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            if n == 0.0 {
                *t
            } else {
                let s = (n / 2.0).tanh() / n;
                [t[0] * s, t[1] * s, t[2] * s]
            }
        };
        let (u, v) = (f(&x), f(&y));
        let chord = {
            let d = [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        let nu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        let nv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        (1.0 + 2.0 * chord / ((1.0 - nu) * (1.0 - nv))).acosh()
    }

    #[test]
    fn hyperbolic_matches_the_acosh_oracle() {
        let m = preset("Hyperbolic");
        for (x, y) in [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([2.0, 1.0, 3.0], [-1.0, 0.5, 0.0]),
            ([0.0; 3], [5.0, 0.0, 0.0]),
            ([4.0, -4.0, 1.0], [1.0, 2.0, 2.0]),
        ] {
            let (got, want) = (m.eval(x, y), hyperbolic_oracle(x, y));
            assert!(
                (got - want).abs() <= 1e-10 * want.abs().max(1.0),
                "half-chord {got} vs acosh oracle {want} for {x:?}, {y:?}"
            );
        }
    }

    #[test]
    fn spherical_stereographic_pullback() {
        // learn/01 exercise: d_S((0,0,0), (1,0,0)) = pi/2.
        assert_close(
            "Spherical",
            [0.0; 3],
            [1.0, 0.0, 0.0],
            std::f64::consts::FRAC_PI_2,
        );
        // sigma(+-1,0,0) are antipodal on S^3, so d_S = pi (the maximum).
        assert_close(
            "Spherical",
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            std::f64::consts::PI,
        );
        // Orthonormal images: pi/2.
        assert_close(
            "Spherical",
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            std::f64::consts::FRAC_PI_2,
        );
        // Half-chord form: the numerator |x - x| is exactly 0, so the
        // diagonal is exactly 0 (the old acos form gave ~1.5e-8 from
        // acos(1 - 1ulp)). The min guards near-antipodal pairs, where
        // rounding can push the ratio a hair above asin's domain of 1.
        assert_eq!(eval("Spherical", [0.3, 0.7, 1.1], [0.3, 0.7, 1.1]), 0.0);
        assert_eq!(eval("Spherical", [10.0, -3.0, 0.1], [10.0, -3.0, 0.1]), 0.0);
        // Far away points approach the missing north pole: distance to a fixed
        // point tends to pi - d(0, fixed) = pi/2 as |x| -> inf (north pole limit).
        let m = preset("Spherical");
        let v = m.eval([1e6, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!(
            (v - std::f64::consts::FRAC_PI_2).abs() < 1e-4,
            "near the pole: {v}"
        );
    }

    /// acos of sigma(x) . sigma(y) in R^4 (inverse stereographic projection)
    /// -- the form the preset used before the switch to half-chord; kept as a
    /// test oracle.
    fn spherical_oracle(x: Vec3, y: Vec3) -> f64 {
        let sigma = |t: &Vec3| {
            let n2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
            let d = n2 + 1.0;
            [
                2.0 * t[0] / d,
                2.0 * t[1] / d,
                2.0 * t[2] / d,
                (n2 - 1.0) / d,
            ]
        };
        let (a, b) = (sigma(&x), sigma(&y));
        let dot4 = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        dot4.clamp(-1.0, 1.0).acos()
    }

    #[test]
    fn spherical_matches_the_acos_oracle() {
        let m = preset("Spherical");
        for (x, y) in [
            ([0.0; 3], [1.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
            ([2.0, 1.0, 3.0], [-1.0, 0.5, 0.0]),
            ([0.5, 0.5, 0.5], [1.5, -0.5, 2.0]),
        ] {
            let (got, want) = (m.eval(x, y), spherical_oracle(x, y));
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "half-chord {got} vs acos oracle {want} for {x:?}, {y:?}"
            );
        }
    }

    #[test]
    fn presets_survive_serde_round_trip() {
        for p in PRESETS {
            let m = p.metric();
            let json = serde_json::to_string(&m).expect("serializes");
            let back: Metric = serde_json::from_str(&json).expect("deserializes");
            assert_eq!(m, back, "{} did not round-trip", p.name);
            let x = [0.3, 1.2, -0.7];
            let y = [1.5, -0.4, 2.2];
            assert_eq!(m.eval(x, y), back.eval(x, y));
        }
    }
}
