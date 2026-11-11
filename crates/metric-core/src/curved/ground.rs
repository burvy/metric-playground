use glam::{DVec2, DVec3, DVec4};

use super::isometry::{rotation_x, rotation_y, translation_y};
use super::{Isometry, Space};

/// a body that walks on the ground plane y = 0. That plane is totally geodesic in all
/// three spaces (it is the mirror of the isometry y -> -y), so walking on it is walking in a
/// 2D space of the same curvature (H2, E2, S2). Steps and turns only move within the plane,
/// and the y row and column are reset after each step, so rounding can never lift the body
/// off the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walker {
    body: Isometry,
}

impl Walker {
    pub fn new(space: Space) -> Self {
        Self {
            body: Isometry::identity(space),
        }
    }

    pub fn space(&self) -> Space {
        self.body.space()
    }

    /// The body pose: feet on the ground, facing -z in its local frame.
    pub fn body(&self) -> Isometry {
        self.body
    }

    /// Step along the ground by `local = (right, back)` (local x and z) in the body's frame.
    pub fn step(&mut self, local: DVec2) {
        let space = self.space();
        let step = Isometry::translation(space, DVec3::new(local.x, 0.0, local.y));
        self.body = restore_ground(self.body.then(&step));
    }

    /// Turn about the vertical axis (radians, right-handed about +y).
    pub fn turn(&mut self, yaw: f64) {
        self.body = restore_ground(self.body.then(&rotation_y(self.space(), yaw)));
    }

    /// Camera pose: lifted `height` above the feet along the vertical geodesic, then tilted by
    /// `pitch` (radians about the local x axis).
    pub fn eye(&self, height: f64, pitch: f64) -> Isometry {
        let space = self.space();
        self.body
            .then(&translation_y(space, height))
            .then(&rotation_x(space, pitch))
    }

    /// How far the body's y row and column are from untouched (always 0 after a step).
    pub fn ground_defect(&self) -> f64 {
        let m = self.body.matrix();
        (m.row(1) - DVec4::Y)
            .abs()
            .max_element()
            .max((m.col(1) - DVec4::Y).abs().max_element())
    }
}

fn restore_ground(body: Isometry) -> Isometry {
    let mut m = body.matrix();
    m.y_axis = DVec4::Y;
    m.x_axis.y = 0.0;
    m.z_axis.y = 0.0;
    m.w_axis.y = 0.0;
    Isometry::from_matrix_unchecked(body.space(), m).renormalize()
}

impl Space {
    /// Signed geodesic distance from `p` to the ground plane y = 0: `asinh(y)` in H3, `asin(y)`
    /// in S3, `y` in E3.
    pub fn height_above_ground(self, p: DVec4) -> f64 {
        match self {
            Space::Euclidean => p.y,
            Space::Hyperbolic => p.y.asinh(),
            Space::Spherical => p.y.clamp(-1.0, 1.0).asin(),
        }
    }
}
