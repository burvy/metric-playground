//! The three constant-curvature spaces: flat E3, hyperbolic H3 and spherical S3.
//!
//! every space is a 3D surface inside R^4 and a point is a `DVec4 (x, y, z, w)`:
//! S3 is the unit sphere, H3 is the hyperboloid `x^2 + y^2 + z^2 - w^2 = -1` (w > 0), and E3 is
//! the slice `w = 1`. All three share the origin `(0, 0, 0, 1)`, and their motions are 4x4
//! matrices, so one renderer can handle all three spaces. Curvature is fixed at -1, 0, +1;
//! a different curvature radius R is a length unit the caller applies (divide lengths by R).
//!
//! Used by the inside view (camera, movement, mesh placement) and the projection panel.

mod ground;
mod isometry;
mod project;
mod space;

#[cfg(test)]
mod tests;

pub use ground::Walker;
pub use isometry::Isometry;
pub use project::{Model, model_distance, project, unproject};
pub use space::Space;
