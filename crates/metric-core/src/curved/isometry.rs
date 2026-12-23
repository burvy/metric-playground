use std::ops::Mul;

use glam::{DMat3, DMat4, DQuat, DVec3, DVec4, Mat4};

use super::Space;

/// a distance-preserving motion of a space, stored as a 4x4 matrix acting on points
/// (column vectors). In S3 these are rotations of R^4, in H3 Lorentz transformations, in E3
/// rigid motions in homogeneous coordinates. A camera pose is one of these, and composing
/// motions is matrix multiplication.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Isometry {
    space: Space,
    matrix: DMat4,
}

fn outer(a: DVec4, b: DVec4) -> DMat4 {
    DMat4::from_cols(a * b.x, a * b.y, a * b.z, a * b.w)
}

impl Isometry {
    pub fn identity(space: Space) -> Self {
        Self {
            space,
            matrix: DMat4::IDENTITY,
        }
    }

    /// Wraps a matrix without checking it is an isometry; call [`Isometry::renormalize`] if
    /// unsure.
    pub fn from_matrix_unchecked(space: Space, matrix: DMat4) -> Self {
        Self { space, matrix }
    }

    /// slide everything a distance `|v|` along the geodesic through the origin in direction
    /// `v`. It mixes the direction axis u with the w axis by `[[cs, -k*sn], [sn, cs]]`: a
    /// rotation of R^4 in S3, a Lorentz boost (cosh/sinh) in H3, an ordinary translation in E3.
    /// It sends the origin to `exp_origin(v)`.
    pub fn translation(space: Space, v: DVec3) -> Self {
        let t = v.length();
        if t == 0.0 {
            return Self::identity(space);
        }
        let u = (v / t).extend(0.0);
        let e = DVec4::W;
        let sn = space.sn(t);
        let cs = space.cs(t);
        let k = space.curvature();
        let matrix = DMat4::IDENTITY + (outer(u, u) + outer(e, e)) * (cs - 1.0) + outer(u, e) * sn
            - outer(e, u) * (k * sn);
        Self { space, matrix }
    }

    /// Rotation about the origin; the same 3x3 block in every space.
    pub fn rotation(space: Space, rotation: DQuat) -> Self {
        Self {
            space,
            matrix: DMat4::from_quat(rotation),
        }
    }

    pub fn space(&self) -> Space {
        self.space
    }

    pub fn matrix(&self) -> DMat4 {
        self.matrix
    }

    /// f32 copy for GPU uniforms.
    pub fn as_mat4(&self) -> Mat4 {
        self.matrix.as_mat4()
    }

    /// Where the origin goes (the last column).
    pub fn position(&self) -> DVec4 {
        self.matrix.col(3)
    }

    pub fn apply(&self, p: DVec4) -> DVec4 {
        self.matrix * p
    }

    /// `self` then `other` in `self`'s local frame (`self * other`). First-person movement
    /// is `pose = pose.then(&step)`: the step is taken relative to where you face.
    pub fn then(&self, other: &Isometry) -> Isometry {
        debug_assert_eq!(self.space, other.space);
        Isometry {
            space: self.space,
            matrix: self.matrix * other.matrix,
        }
    }

    /// the inverse motion, computed from the structure instead of a general matrix
    /// inverse: `M^T` in S3, `J M^T J` with `J = diag(1, 1, 1, -1)` in H3, `[R^T | -R^Tt]` in E3.
    /// The camera's view matrix is `pose.inverse()`.
    pub fn inverse(&self) -> Isometry {
        let m = self.matrix;
        let matrix = match self.space {
            Space::Spherical => m.transpose(),
            Space::Hyperbolic => {
                let j = DMat4::from_diagonal(DVec4::new(1.0, 1.0, 1.0, -1.0));
                j * m.transpose() * j
            }
            Space::Euclidean => {
                let r_t = DMat3::from_mat4(m).transpose();
                let t = -(r_t * m.col(3).truncate());
                DMat4::from_cols(
                    r_t.x_axis.extend(0.0),
                    r_t.y_axis.extend(0.0),
                    r_t.z_axis.extend(0.0),
                    t.extend(1.0),
                )
            }
        };
        Isometry {
            space: self.space,
            matrix,
        }
    }

    /// How far rounding has pushed the matrix from a true isometry: the largest entry of
    /// `M^TGM - G` (G is the inner product's matrix), relative to the size of M's entries.
    pub fn defect(&self) -> f64 {
        let m = self.matrix;
        let mut worst: f64 = 0.0;
        if self.space == Space::Euclidean {
            let r = DMat3::from_mat4(m);
            let rtr = r.transpose() * r;
            for i in 0..3 {
                for j in 0..3 {
                    let target = if i == j { 1.0 } else { 0.0 };
                    worst = worst.max((rtr.col(i)[j] - target).abs());
                }
            }
            let row3 = m.row(3);
            return worst.max((row3 - DVec4::W).abs().max_element());
        }
        let scale = m
            .abs()
            .to_cols_array()
            .iter()
            .fold(1.0f64, |a, &b| a.max(b))
            .powi(2);
        let g_w = if self.space == Space::Hyperbolic {
            -1.0
        } else {
            1.0
        };
        for i in 0..4 {
            for j in 0..4 {
                let target = match (i == j, i) {
                    (true, 3) => g_w,
                    (true, _) => 1.0,
                    _ => 0.0,
                };
                let gram = self.space.inner(m.col(i), m.col(j));
                worst = worst.max((gram - target).abs() / scale);
            }
        }
        worst
    }

    /// snaps a drifted matrix back to an isometry with Gram-Schmidt in the space's inner
    /// product: first the position column onto the model, then the three axis columns
    /// orthonormal to it and to each other. Call it every frame on the camera. It can't undo
    /// precision already lost far out in H3, where coordinates grow like cosh(distance).
    pub fn renormalize(&self) -> Isometry {
        let space = self.space;
        let m = self.matrix;
        let matrix = if space == Space::Euclidean {
            let x = m.col(0).truncate().normalize();
            let y = (m.col(1).truncate() - x * x.dot(m.col(1).truncate())).normalize();
            let z = x.cross(y);
            let z = if z.dot(m.col(2).truncate()) < 0.0 {
                -z
            } else {
                z
            };
            DMat4::from_cols(
                x.extend(0.0),
                y.extend(0.0),
                z.extend(0.0),
                (m.col(3).truncate() / m.col(3).w).extend(1.0),
            )
        } else {
            let p = space.normalize_point(m.col(3));
            let mut cols = [m.col(0), m.col(1), m.col(2)];
            for i in 0..3 {
                let mut c = space.tangent_at(p, cols[i]);
                for prev in &cols[..i] {
                    c -= *prev * space.inner(c, *prev);
                }
                cols[i] = c / space.tangent_norm(c);
            }
            DMat4::from_cols(cols[0], cols[1], cols[2], p)
        };
        Isometry { space, matrix }
    }
}

impl Mul for Isometry {
    type Output = Isometry;
    fn mul(self, rhs: Isometry) -> Isometry {
        self.then(&rhs)
    }
}

impl Mul<DVec4> for Isometry {
    type Output = DVec4;
    fn mul(self, rhs: DVec4) -> DVec4 {
        self.apply(rhs)
    }
}

pub(crate) fn rotation_y(space: Space, angle: f64) -> Isometry {
    Isometry::rotation(space, DQuat::from_rotation_y(angle))
}

pub(crate) fn rotation_x(space: Space, angle: f64) -> Isometry {
    Isometry::rotation(space, DQuat::from_rotation_x(angle))
}

pub(crate) fn translation_y(space: Space, h: f64) -> Isometry {
    Isometry::translation(space, DVec3::Y * h)
}
