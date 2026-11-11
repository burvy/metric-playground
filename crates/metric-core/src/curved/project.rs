use glam::{DVec3, DVec4};

use super::Space;

/// the two standard ways to draw a curved space in ordinary R^3.
/// - `Klein` (gnomonic in S3): `xyz / w`. Geodesics become straight lines, angles are distorted.
/// - `Poincare` (stereographic in S3): `xyz / (1 + w)`. Angles are kept, geodesics become
///   circular arcs.
///
/// H3 lands in the open unit ball in both. In E3 both are the identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Model {
    Klein,
    Poincare,
}

/// Model coordinates of `p`. `None` where the map is undefined: S3 gnomonic for `w <= 0` (the
/// far hemisphere) and S3 stereographic at the south pole `(0, 0, 0, -1)`.
pub fn project(space: Space, model: Model, p: DVec4) -> Option<DVec3> {
    let xyz = p.truncate();
    match (space, model) {
        (Space::Euclidean, _) => Some(xyz / p.w),
        (_, Model::Klein) => (p.w > 0.0).then(|| xyz / p.w),
        (_, Model::Poincare) => (1.0 + p.w > 0.0).then(|| xyz / (1.0 + p.w)),
    }
}

/// Inverse of [`project`]. `None` for H3 outside the unit ball. S3 gnomonic always returns
/// the near hemisphere (w > 0).
pub fn unproject(space: Space, model: Model, x: DVec3) -> Option<DVec4> {
    let r2 = x.length_squared();
    match (space, model) {
        (Space::Euclidean, _) => Some(x.extend(1.0)),
        (Space::Hyperbolic, Model::Klein) => (r2 < 1.0).then(|| x.extend(1.0) / (1.0 - r2).sqrt()),
        (Space::Spherical, Model::Klein) => Some(x.extend(1.0) / (1.0 + r2).sqrt()),
        (Space::Hyperbolic, Model::Poincare) => {
            (r2 < 1.0).then(|| (2.0 * x).extend(1.0 + r2) / (1.0 - r2))
        }
        (Space::Spherical, Model::Poincare) => Some((2.0 * x).extend(1.0 - r2) / (1.0 + r2)),
    }
}

/// Distance between two points given in model coordinates, using the textbook closed form for
/// each model (e.g. Poincaré: `arcosh(1 + 2|a-b|^2 / ((1-|a|^2)(1-|b|^2)))`). Agrees with
/// [`Space::distance`]; less accurate for very close points.
pub fn model_distance(space: Space, model: Model, a: DVec3, b: DVec3) -> f64 {
    let (a2, b2) = (a.length_squared(), b.length_squared());
    match (space, model) {
        (Space::Euclidean, _) => (a - b).length(),
        (Space::Hyperbolic, Model::Poincare) => {
            (1.0 + 2.0 * (a - b).length_squared() / ((1.0 - a2) * (1.0 - b2))).acosh()
        }
        (Space::Hyperbolic, Model::Klein) => {
            ((1.0 - a.dot(b)) / ((1.0 - a2) * (1.0 - b2)).sqrt()).acosh()
        }
        (Space::Spherical, Model::Poincare) => {
            let chord = 2.0 * (a - b).length() / ((1.0 + a2) * (1.0 + b2)).sqrt();
            2.0 * (chord / 2.0).clamp(-1.0, 1.0).asin()
        }
        (Space::Spherical, Model::Klein) => ((1.0 + a.dot(b)) / ((1.0 + a2) * (1.0 + b2)).sqrt())
            .clamp(-1.0, 1.0)
            .acos(),
    }
}
