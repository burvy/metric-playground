//! The reference world as plain vertex data (no Bevy): floor tiles with a grout border and a
//! checker, and a cube standing on every tile. Vertices are R^4 points with R^4 normals.
//!
//! DOC: everything is built in the Klein chart of the central tile, where geodesic planes are
//! flat planes, and then copied to every tile by the tile's isometry. So every face is exactly
//! a piece of a geodesic plane, and the renderer draws it exactly with no subdivision.
//! The decoration must look the same under the recentring snap, and a snap can land a tile in
//! any of its four rotations, so every pattern on a tile is symmetric under 90 deg turns.

use glam::{DVec3, DVec4};
use metric_core::curved::{Isometry, Space};

use super::tiling::{Tiling, klein_radius, klein_to_point};

/// Vertex data ready for a mesh: R^4 points and normals, linear RGBA colours, triangles.
#[derive(Default)]
pub struct MeshData {
    pub points: Vec<[f32; 4]>,
    pub normals: Vec<[f32; 4]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

pub struct WorldStyle {
    pub grout: [f32; 4],
    pub light: [f32; 4],
    pub dark: [f32; 4],
    pub cube_side: [f32; 4],
    pub cube_top: [f32; 4],
    /// Cube half-size as a fraction of the tile's Klein half-size.
    pub cube_scale: f64,
}

impl Default for WorldStyle {
    fn default() -> Self {
        Self {
            grout: [0.05, 0.05, 0.06, 1.0],
            light: [0.75, 0.72, 0.65, 1.0],
            dark: [0.45, 0.43, 0.40, 1.0],
            cube_side: [0.80, 0.25, 0.15, 1.0],
            cube_top: [0.95, 0.75, 0.30, 1.0],
            cube_scale: 0.3,
        }
    }
}

/// Builds the floor and cubes for every tile in `tiling`.
pub fn build_world(tiling: &Tiling, style: &WorldStyle) -> MeshData {
    let space = tiling.space;
    let mut local = MeshData::default();
    add_floor_tile(&mut local, space, tiling.klein_corner(), style);
    add_cube(
        &mut local,
        space,
        tiling.klein_corner() * style.cube_scale,
        style,
    );

    let mut out = MeshData::default();
    for g in &tiling.tiles {
        append_transformed(&mut out, &local, g);
    }
    out
}

/// DOC: S3 only: the half-turn in the x-w plane, `(x, y, z, w) -> (-x, y, z, -w)`. It is a
/// rotation of R^4 (so an isometry of S3) that takes the origin to its antipode `-origin` and
/// fixes the y and z axes, so it maps the ground (y = 0) to itself and keeps "up" up.
/// `spawn * antipode_turn()` is therefore a pose standing on the ground exactly opposite you.
pub fn antipode_turn() -> Isometry {
    Isometry::from_matrix_unchecked(
        Space::Spherical,
        glam::DMat4::from_diagonal(DVec4::new(-1.0, 1.0, 1.0, -1.0)),
    )
}

/// A tall box (a landmark) standing on the ground at `pose`: the Klein box `[-b, b] x [0, top]
/// x [-b, b]`, whose six faces are pieces of geodesic planes.
pub fn add_tower(mesh: &mut MeshData, space: Space, b: f64, height: f64, pose: &Isometry) {
    let top = klein_radius(space, height);
    let side = [0.15, 0.55, 0.60, 1.0];
    let cap = [0.85, 0.95, 0.95, 1.0];
    let at = |x: f64, y: f64, z: f64| klein_to_point(space, DVec3::new(x, y, z));
    let mut t = MeshData::default();
    // Corners counter-clockwise seen from outside; normals from the plane a*xyz = c*w.
    let faces: [([DVec4; 4], DVec3, f64, [f32; 4]); 6] = [
        (
            [at(b, 0.0, -b), at(b, top, -b), at(b, top, b), at(b, 0.0, b)],
            DVec3::X,
            b,
            side,
        ),
        (
            [
                at(-b, 0.0, b),
                at(-b, top, b),
                at(-b, top, -b),
                at(-b, 0.0, -b),
            ],
            -DVec3::X,
            b,
            side,
        ),
        (
            [at(b, 0.0, b), at(b, top, b), at(-b, top, b), at(-b, 0.0, b)],
            DVec3::Z,
            b,
            side,
        ),
        (
            [
                at(-b, 0.0, -b),
                at(-b, top, -b),
                at(b, top, -b),
                at(b, 0.0, -b),
            ],
            -DVec3::Z,
            b,
            side,
        ),
        (
            [
                at(-b, top, -b),
                at(-b, top, b),
                at(b, top, b),
                at(b, top, -b),
            ],
            DVec3::Y,
            top,
            cap,
        ),
        (
            [
                at(-b, 0.0, -b),
                at(b, 0.0, -b),
                at(b, 0.0, b),
                at(-b, 0.0, b),
            ],
            -DVec3::Y,
            0.0,
            side,
        ),
    ];
    for (corners, a, c, color) in faces {
        push_quad(&mut t, corners, plane_normal(space, a, c), color);
    }
    append_transformed(mesh, &t, pose);
}

/// The normal of the geodesic plane `a*xyz = c*w` (a flat plane in the Klein chart), as an R^4
/// vector orthogonal to the plane's points in the space's inner product: `(a, -c/k)`, or
/// `(a, 0)` in E3. Already tangent at every point of the plane.
fn plane_normal(space: Space, a: DVec3, c: f64) -> DVec4 {
    let k = space.curvature();
    if k == 0.0 {
        a.extend(0.0)
    } else {
        a.extend(-c / k)
    }
}

/// One floor tile: a 7x7 grid in Klein coordinates, outer ring = grout, inner 5x5 checker.
///
/// DOC: the checker must have an odd size. The recentring snap may leave you on a copy of the
/// tile turned by 90 deg. An odd checker has the same colour in all four corners, so the turned
/// tile looks identical and the snap is invisible. An even one would swap light and dark, and
/// the floor would visibly flip each time you snap. The same rule applies to any tile decoration.
fn add_floor_tile(mesh: &mut MeshData, space: Space, c: f64, style: &WorldStyle) {
    let g = 0.04 * c;
    let inner: Vec<f64> = (0..=5)
        .map(|i| -c + g + (2.0 * (c - g)) * i as f64 / 5.0)
        .collect();
    let mut lines = vec![-c];
    lines.extend(inner);
    lines.push(c);
    let normal = plane_normal(space, DVec3::Y, 0.0);
    for i in 0..7 {
        for j in 0..7 {
            let ring = i.min(j).min(6 - i).min(6 - j);
            let color = if ring == 0 {
                style.grout
            } else if (i + j) % 2 == 0 {
                style.light
            } else {
                style.dark
            };
            let (x0, x1, z0, z1) = (lines[i], lines[i + 1], lines[j], lines[j + 1]);
            let quad = [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]
                .map(|(x, z)| klein_to_point(space, DVec3::new(x, 0.0, z)));
            push_quad(mesh, quad, normal, color);
        }
    }
}

/// A cube with geodesic faces: the Klein cube `[-b, b]^3` (flat faces = geodesic planes), slid
/// up along the vertical geodesic until its bottom face lies on the floor.
fn add_cube(mesh: &mut MeshData, space: Space, b: f64, style: &WorldStyle) {
    let lift = Isometry::translation(space, DVec3::Y * klein_distance(space, b));
    let mut cube = MeshData::default();
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let a = DVec3::AXES[axis] * sign;
            let (u, v) = (DVec3::AXES[(axis + 1) % 3], DVec3::AXES[(axis + 2) % 3]);
            // Counter-clockwise seen from outside.
            let (u, v) = if sign > 0.0 { (u, v) } else { (v, u) };
            let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(s, t)| klein_to_point(space, (a + u * s + v * t) * b));
            let color = if axis == 1 && sign > 0.0 {
                style.cube_top
            } else {
                style.cube_side
            };
            push_quad(&mut cube, corners, plane_normal(space, a, b), color);
        }
    }
    append_transformed(mesh, &cube, &lift);
}

/// Distance from the origin of a point with Klein coordinate `b`: the inverse of
/// [`klein_radius`].
fn klein_distance(space: Space, b: f64) -> f64 {
    let d = match space {
        Space::Euclidean => b,
        Space::Hyperbolic => b.atanh(),
        Space::Spherical => b.atan(),
    };
    debug_assert!((klein_radius(space, d) - b).abs() < 1e-12);
    d
}

fn push_quad(mesh: &mut MeshData, corners: [DVec4; 4], normal: DVec4, color: [f32; 4]) {
    let base = mesh.points.len() as u32;
    for p in corners {
        mesh.points.push(p.as_vec4().to_array());
        mesh.normals.push(normal.as_vec4().to_array());
        mesh.colors.push(color);
    }
    mesh.indices
        .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Appends `src` moved by the isometry `g` (points and normals both transform by the matrix).
fn append_transformed(dst: &mut MeshData, src: &MeshData, g: &Isometry) {
    let base = dst.points.len() as u32;
    let m = g.matrix();
    let tf = |v: &[f32; 4]| {
        (m * glam::Vec4::from_array(*v).as_dvec4())
            .as_vec4()
            .to_array()
    };
    dst.points.extend(src.points.iter().map(tf));
    dst.normals.extend(src.normals.iter().map(tf));
    dst.colors.extend_from_slice(&src.colors);
    dst.indices.extend(src.indices.iter().map(|i| i + base));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_vertex_is_on_the_model_with_a_tangent_unit_normal() {
        for (space, r) in [
            (Space::Euclidean, 5.0),
            (Space::Hyperbolic, 4.0),
            (Space::Spherical, 0.0),
        ] {
            let t = Tiling::new(space, r);
            let mesh = build_world(&t, &WorldStyle::default());
            assert_eq!(mesh.points.len(), mesh.normals.len());
            for (p, n) in mesh.points.iter().zip(&mesh.normals) {
                let p = glam::Vec4::from_array(*p).as_dvec4();
                let n = glam::Vec4::from_array(*n).as_dvec4();
                let scale = p.abs().max_element().max(1.0);
                assert!(
                    space.model_error(p) < 1e-5,
                    "{space:?} off the model: {p:?}"
                );
                // Tangent at p: <p, n> = 0 (in E3, where points have w = 1, that means n.w = 0).
                let off = if space == Space::Euclidean {
                    n.w.abs()
                } else {
                    space.inner(p, n).abs()
                };
                assert!(off < 1e-5 * scale * scale, "{space:?} normal not tangent");
                assert!(space.inner(n, n) > 0.0);
            }
            println!(
                "{space:?}: {} tiles, {} vertices",
                t.tiles.len(),
                mesh.points.len()
            );
        }
    }

    #[test]
    fn antipode_tower_stands_opposite_the_spawn() {
        let space = Space::Spherical;
        let spawn = crate::inside::InsideView::new(space).walker.body();
        let pose = spawn.then(&antipode_turn());
        assert!(pose.defect() < 1e-12);
        // Base centre at distance pi from the spawn feet, on the ground.
        let base = pose.position();
        assert!((space.distance(spawn.position(), base) - std::f64::consts::PI).abs() < 1e-9);
        assert!(base.y.abs() < 1e-12);
        // Its up direction is the ground normal there (y in R^4, like at the spawn).
        let up = pose.apply(space.exp_origin(DVec3::Y * 0.1)) - base;
        assert!(up.y > 0.09);
        let mut mesh = MeshData::default();
        add_tower(&mut mesh, space, 0.06, 1.0, &pose);
        for (p, n) in mesh.points.iter().zip(&mesh.normals) {
            let p = DVec4::from_array(p.map(f64::from));
            let n = DVec4::from_array(n.map(f64::from));
            assert!(space.model_error(p) < 1e-6);
            assert!(space.inner(p, n).abs() < 1e-6);
            assert!(p.y > -1e-6, "tower dips under the floor");
        }
    }

    #[test]
    fn cubes_stand_on_the_floor() {
        for space in Space::ALL {
            let t = Tiling::new(space, 2.0);
            let style = WorldStyle::default();
            let mut m = MeshData::default();
            add_cube(&mut m, space, t.klein_corner() * style.cube_scale, &style);
            let lowest = m
                .points
                .iter()
                .map(|p| space.height_above_ground(glam::Vec4::from_array(*p).as_dvec4()))
                .fold(f64::INFINITY, f64::min);
            assert!(
                lowest.abs() < 1e-6,
                "{space:?}: lowest corner at height {lowest}"
            );
        }
    }

    #[test]
    fn cube_face_normals_point_outward() {
        // The normal at a face's centre points away from the cube's centre point.
        for space in Space::ALL {
            let mut m = MeshData::default();
            add_cube(&mut m, space, 0.2, &WorldStyle::default());
            let pts: Vec<DVec4> = m
                .points
                .iter()
                .map(|p| glam::Vec4::from_array(*p).as_dvec4())
                .collect();
            let centre = space.normalize_point(pts.iter().copied().sum::<DVec4>());
            for f in 0..6 {
                let face =
                    space.normalize_point(pts[4 * f..4 * f + 4].iter().copied().sum::<DVec4>());
                let n = glam::Vec4::from_array(m.normals[4 * f]).as_dvec4();
                let outward = space.log(face, centre) * -1.0;
                assert!(
                    space.inner(n, outward) > 0.0,
                    "{space:?} face {f} normal points inward"
                );
            }
        }
    }
}
