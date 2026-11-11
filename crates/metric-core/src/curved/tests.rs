use std::f64::consts::{FRAC_PI_2, PI, TAU};

use glam::{DMat4, DQuat, DVec2, DVec3, DVec4};

use super::*;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn direction(&mut self) -> DVec3 {
        loop {
            let v = DVec3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            let l = v.length();
            if l > 1e-3 && l <= 1.0 {
                return v / l;
            }
        }
    }

    fn vector(&mut self, max_len: f64) -> DVec3 {
        self.direction() * self.range(0.0, max_len)
    }

    fn rotation(&mut self, max_angle: f64) -> DQuat {
        DQuat::from_axis_angle(self.direction(), self.range(-max_angle, max_angle))
    }

    fn point(&mut self, space: Space) -> DVec4 {
        space.exp_origin(self.vector(reach(space)))
    }

    fn tangent(&mut self, space: Space, p: DVec4, max_len: f64) -> DVec4 {
        let raw = DVec4::new(
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
            self.range(-1.0, 1.0),
        );
        let v = space.tangent_at(p, raw);
        v * (self.range(0.0, max_len) / space.tangent_norm(v))
    }

    fn isometry(&mut self, space: Space) -> Isometry {
        Isometry::translation(space, self.vector(reach(space)))
            * Isometry::rotation(space, self.rotation(PI))
            * Isometry::translation(space, self.vector(reach(space)))
    }
}

fn reach(space: Space) -> f64 {
    match space {
        Space::Spherical => 1.5,
        _ => 2.5,
    }
}

const SAMPLES: usize = 500;

trait MaxEntry {
    fn max_element_of_cols(&self) -> f64;
}

impl MaxEntry for DMat4 {
    fn max_element_of_cols(&self) -> f64 {
        self.to_cols_array()
            .iter()
            .fold(0.0, |a, &b| a.max(b.abs()))
    }
}

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol * (1.0 + b.abs()),
        "{what}: {a} vs {b} (tol {tol})"
    );
}

fn close4(a: DVec4, b: DVec4, tol: f64, what: &str) {
    let scale = 1.0 + b.abs().max_element();
    assert!(
        (a - b).abs().max_element() <= tol * scale,
        "{what}: {a} vs {b}"
    );
}

fn close_mat(a: DMat4, b: DMat4, tol: f64, what: &str) {
    for i in 0..4 {
        close4(a.col(i), b.col(i), tol, what);
    }
}

#[test]
fn exp_origin_lands_on_the_model() {
    let mut rng = Rng::new(1);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let p = space.exp_origin(rng.vector(3.0));
            assert!(space.model_error(p) < 1e-13, "{space:?} {p}");
            close4(
                space.normalize_point(p),
                p,
                1e-13,
                "normalize is idempotent",
            );
        }
    }
}

#[test]
fn log_origin_inverts_exp_origin() {
    let mut rng = Rng::new(2);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let v = rng.vector(3.0);
            let back = space.log_origin(space.exp_origin(v));
            assert!((back - v).length() < 1e-12, "{space:?} {v} -> {back}");
        }
    }
}

#[test]
fn exp_origin_walks_the_right_distance() {
    let mut rng = Rng::new(3);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let v = rng.vector(3.0);
            let p = space.exp_origin(v);
            close(
                space.distance(space.origin(), p),
                v.length(),
                1e-12,
                "d(o, exp v)",
            );
            close(
                space.distance_from_origin(p),
                v.length(),
                1e-12,
                "distance_from_origin",
            );
        }
    }
}

#[test]
fn exp_anywhere_walks_the_right_distance() {
    let mut rng = Rng::new(4);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let p = rng.point(space);
            let v = rng.tangent(space, p, 3.0);
            let q = space.exp(p, v);
            assert!(
                space.model_error(q) < 1e-12,
                "{space:?} exp leaves the model"
            );
            close(
                space.distance(p, q),
                space.tangent_norm(v),
                1e-10,
                "d(p, exp_p v)",
            );
            close4(space.log(p, q), v, 1e-9, "log_p exp_p v");
        }
    }
}

#[test]
fn exp_curves_are_shortest_paths_of_the_right_length() {
    let mut rng = Rng::new(5);
    let steps = 2000;
    for space in Space::ALL {
        for _ in 0..20 {
            let p = rng.point(space);
            let v = rng.tangent(space, p, 3.0);
            let mut length = 0.0;
            let mut prev = p;
            for i in 1..=steps {
                let next = space.exp(p, v * (i as f64 / steps as f64));
                length += space.distance(prev, next);
                prev = next;
            }
            close(length, space.tangent_norm(v), 1e-9, "polyline length");
            close(
                space.distance(p, prev),
                space.tangent_norm(v),
                1e-10,
                "endpoint distance",
            );
        }
    }
}

#[test]
fn geodesic_splits_distance_proportionally() {
    let mut rng = Rng::new(6);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let (p, q) = (rng.point(space), rng.point(space));
            let t = rng.unit();
            let g = space.geodesic(p, q, t);
            let d = space.distance(p, q);
            close(space.distance(p, g), t * d, 1e-9, "d(p, g(t))");
            close(space.distance(g, q), (1.0 - t) * d, 1e-9, "d(g(t), q)");
        }
    }
}

#[test]
fn constructors_are_isometries() {
    let mut rng = Rng::new(7);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let t = Isometry::translation(space, rng.vector(3.0));
            let r = Isometry::rotation(space, rng.rotation(PI));
            assert!(t.defect() < 1e-13, "{space:?} translation {}", t.defect());
            assert!(r.defect() < 1e-13, "{space:?} rotation {}", r.defect());
            assert!((t * r * t).defect() < 1e-12, "{space:?} composition");
        }
    }
}

#[test]
fn isometries_preserve_distance() {
    let mut rng = Rng::new(8);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let m = rng.isometry(space);
            let (p, q) = (rng.point(space), rng.point(space));
            close(
                space.distance(m * p, m * q),
                space.distance(p, q),
                1e-9,
                "distance",
            );
            assert!(
                space.model_error(m * p) < 1e-10,
                "{space:?} image off the model"
            );
        }
    }
}

#[test]
fn isometries_commute_with_exp() {
    let mut rng = Rng::new(9);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let m = rng.isometry(space);
            let p = rng.point(space);
            let v = rng.tangent(space, p, 2.0);
            close4(
                m * space.exp(p, v),
                space.exp(m * p, m.apply(v)),
                1e-9,
                "M exp_p v",
            );
        }
    }
}

#[test]
fn translation_moves_the_origin_along_exp() {
    let mut rng = Rng::new(10);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let v = rng.vector(3.0);
            close4(
                Isometry::translation(space, v).position(),
                space.exp_origin(v),
                1e-13,
                "T(v) o",
            );
        }
    }
}

#[test]
fn translations_along_one_line_add() {
    let mut rng = Rng::new(11);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let u = rng.direction();
            let (a, b) = (rng.range(-2.0, 2.0), rng.range(-2.0, 2.0));
            let composed =
                Isometry::translation(space, u * a) * Isometry::translation(space, u * b);
            close_mat(
                composed.matrix(),
                Isometry::translation(space, u * (a + b)).matrix(),
                1e-12,
                "T(au) T(bu) = T((a+b)u)",
            );
        }
    }
}

#[test]
fn structured_inverse_matches_matrix_inverse() {
    let mut rng = Rng::new(12);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let m = rng.isometry(space);
            close_mat(m.inverse().matrix(), m.matrix().inverse(), 1e-9, "inverse");
            close_mat((m * m.inverse()).matrix(), DMat4::IDENTITY, 1e-9, "M M^-1");
        }
    }
}

fn random_walk(space: Space, steps: usize, renormalize: bool, seed: u64) -> Isometry {
    let mut rng = Rng::new(seed);
    let mut pose = Isometry::identity(space);
    for _ in 0..steps {
        let step = Isometry::translation(space, rng.vector(0.01))
            * Isometry::rotation(space, rng.rotation(0.02));
        pose = pose * step;
        if renormalize {
            pose = pose.renormalize();
        }
    }
    pose
}

#[test]
fn renormalization_keeps_a_long_walk_on_the_model() {
    for space in Space::ALL {
        let pose = random_walk(space, 100_000, true, 13);
        let raw = random_walk(space, 100_000, false, 13);
        eprintln!(
            "{space:?}: renormalized defect {:.2e}, raw defect {:.2e}, distance from origin {:.3}",
            pose.defect(),
            raw.defect(),
            space.distance_from_origin(pose.position()),
        );
        assert!(pose.defect() < 1e-12, "{space:?} defect {}", pose.defect());
        assert!(
            space.model_error(pose.position()) < 1e-12,
            "{space:?} position off the model"
        );
    }
}

#[test]
fn renormalize_is_nearly_the_identity_on_an_isometry() {
    let mut rng = Rng::new(14);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let m = rng.isometry(space);
            close_mat(
                m.renormalize().matrix(),
                m.matrix(),
                1e-10,
                "renormalize(M) = M",
            );
        }
    }
}

#[test]
fn walker_stays_on_the_ground_for_a_long_walk() {
    let mut rng = Rng::new(15);
    for space in Space::ALL {
        let mut walker = Walker::new(space);
        for _ in 0..100_000 {
            walker.step(DVec2::new(rng.range(-0.02, 0.02), rng.range(-0.02, 0.02)));
            walker.turn(rng.range(-0.05, 0.05));
        }
        assert!(
            walker.ground_defect() == 0.0,
            "{space:?} ground defect {}",
            walker.ground_defect()
        );
        assert!(walker.body().defect() < 1e-12, "{space:?} body defect");
        let feet = walker.body().position();
        assert!(
            space.height_above_ground(feet).abs() < 1e-15,
            "{space:?} feet off the ground"
        );
        let eye = walker.eye(0.3, 0.4).position();
        close(space.height_above_ground(eye), 0.3, 1e-12, "eye height");
    }
}

fn equilateral_angle(space: Space, side: f64) -> f64 {
    let c = space.cs(side);
    (c / (1.0 + c)).acos()
}

#[test]
fn carrying_a_frame_around_a_triangle_rotates_it_by_the_curvature_inside() {
    for space in Space::ALL {
        let side = 0.8;
        let angle = equilateral_angle(space, side);
        let mut walker = Walker::new(space);
        for i in 0..3 {
            let heading =
                DQuat::from_rotation_y(i as f64 * (PI - angle)) * DVec3::new(0.0, 0.0, -side);
            walker.step(DVec2::new(heading.x, heading.z));
        }
        let end = walker.body();
        close4(end.position(), space.origin(), 1e-12, "the triangle closes");
        let m = end.matrix();
        let rotated = m.col(2).x.atan2(m.col(2).z);
        let wrap = |a: f64| (a + PI).rem_euclid(TAU) - PI;
        eprintln!(
            "{space:?}: corner angle {angle:.6}, frame rotated by {rotated:.6}, 3A - pi = {:.6}",
            3.0 * angle - PI
        );
        close(
            rotated,
            wrap(-3.0 * (PI - angle)),
            1e-10,
            "holonomy = angle excess 3A - pi",
        );
    }
}

fn angle_at(space: Space, at: DVec4, p: DVec4, q: DVec4) -> f64 {
    let (u, v) = (space.log(at, p), space.log(at, q));
    (space.inner(u, v) / (space.tangent_norm(u) * space.tangent_norm(v)))
        .clamp(-1.0, 1.0)
        .acos()
}

#[test]
fn triangle_angle_sums_show_the_sign_of_curvature() {
    let mut rng = Rng::new(16);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let (a, b, c) = (rng.point(space), rng.point(space), rng.point(space));
            let sum =
                angle_at(space, a, b, c) + angle_at(space, b, c, a) + angle_at(space, c, a, b);
            match space {
                Space::Euclidean => close(sum, PI, 1e-9, "E3 angle sum"),
                Space::Hyperbolic => assert!(sum < PI, "H3 angle sum {sum}"),
                Space::Spherical => assert!(sum > PI, "S3 angle sum {sum}"),
            }
        }
    }
}

#[test]
fn circle_circumference_is_two_pi_sn_r() {
    let n = 20_000;
    for space in Space::ALL {
        for r in [0.1, 0.7, 1.5, 2.5] {
            let at = |i: usize| {
                let th = TAU * i as f64 / n as f64;
                space.exp_origin(DVec3::new(th.cos(), 0.0, th.sin()) * r)
            };
            let length: f64 = (0..n).map(|i| space.distance(at(i), at(i + 1))).sum();
            close(length, space.circle_circumference(r), 1e-6, "circumference");
        }
    }
}

#[test]
fn small_triangles_are_nearly_euclidean() {
    for space in [Space::Hyperbolic, Space::Spherical] {
        let mut last = f64::INFINITY;
        for side in [0.4, 0.2, 0.1, 0.05] {
            let excess = (3.0 * equilateral_angle(space, side) - PI).abs();
            assert!(
                excess < last / 3.5,
                "{space:?} excess {excess} should shrink like side^2"
            );
            last = excess;
        }
    }
}

fn collinearity(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    (b - a).cross(c - a).length() / ((b - a).length() * (c - a).length())
}

#[test]
fn klein_and_gnomonic_straighten_geodesics() {
    let mut rng = Rng::new(17);
    for space in Space::ALL {
        for _ in 0..200 {
            let (p, q) = (rng.point(space), rng.point(space));
            let pts: Vec<DVec3> = (0..=16)
                .map(|i| space.geodesic(p, q, i as f64 / 16.0))
                .filter_map(|g| project(space, Model::Klein, g))
                .filter(|x| x.length() < 1e6)
                .collect();
            if pts.len() < 3 || (pts[pts.len() - 1] - pts[0]).length() < 1e-6 {
                continue;
            }
            let (a, b) = (pts[0], pts[pts.len() - 1]);
            for &c in &pts[1..pts.len() - 1] {
                if (c - a).length() > 1e-9 {
                    assert!(
                        collinearity(a, b, c) < 1e-9,
                        "{space:?} bends: {}",
                        collinearity(a, b, c)
                    );
                }
            }
        }
    }
}

fn circumcenter(a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let (u, v) = (b - a, c - a);
    let w = u.cross(v);
    a + (v.cross(w) * u.length_squared() + w.cross(u) * v.length_squared())
        / (2.0 * w.length_squared())
}

#[test]
fn poincare_and_stereographic_turn_geodesics_into_circles() {
    let mut rng = Rng::new(18);
    for space in [Space::Hyperbolic, Space::Spherical] {
        let mut checked = 0;
        for _ in 0..200 {
            let (p, q) = (rng.point(space), rng.point(space));
            let pts: Vec<DVec3> = (0..=16)
                .map(|i| {
                    project(
                        space,
                        Model::Poincare,
                        space.geodesic(p, q, i as f64 / 16.0),
                    )
                    .unwrap()
                })
                .collect();
            let (a, b, c) = (pts[0], pts[8], pts[16]);
            if collinearity(a, b, c) < 1e-3 {
                continue;
            }
            let center = circumcenter(a, b, c);
            let radius = (a - center).length();
            for &x in &pts {
                close((x - center).length(), radius, 1e-9, "on the circle");
            }
            close(
                center.length_squared() - radius * radius,
                -space.curvature(),
                1e-8,
                "|C|^2 - r^2",
            );
            checked += 1;
        }
        assert!(
            checked > 150,
            "{space:?} too few non-degenerate samples: {checked}"
        );
    }
}

#[test]
fn hyperbolic_distance_agrees_with_every_closed_form() {
    let mut rng = Rng::new(19);
    let space = Space::Hyperbolic;
    for _ in 0..SAMPLES {
        let (p, q) = (rng.point(space), rng.point(space));
        let d = space.distance(p, q);
        close(
            (-space.inner(p, q)).max(1.0).acosh(),
            d,
            1e-9,
            "arcosh(-<p,q>)",
        );
        for model in [Model::Klein, Model::Poincare] {
            let (a, b) = (
                project(space, model, p).unwrap(),
                project(space, model, q).unwrap(),
            );
            close(
                model_distance(space, model, a, b),
                d,
                1e-7,
                "model closed form",
            );
        }
    }
}

#[test]
fn spherical_distance_agrees_with_every_closed_form() {
    let mut rng = Rng::new(20);
    let space = Space::Spherical;
    for _ in 0..SAMPLES {
        let (p, q) = (rng.point(space), rng.point(space));
        let d = space.distance(p, q);
        close(p.dot(q).clamp(-1.0, 1.0).acos(), d, 1e-7, "arccos(p.q)");
        for model in [Model::Klein, Model::Poincare] {
            if let (Some(a), Some(b)) = (project(space, model, p), project(space, model, q)) {
                close(
                    model_distance(space, model, a, b),
                    d,
                    1e-7,
                    "model closed form",
                );
            }
        }
    }
}

#[test]
fn projections_round_trip() {
    let mut rng = Rng::new(21);
    for space in Space::ALL {
        for model in [Model::Klein, Model::Poincare] {
            for _ in 0..SAMPLES {
                let p = rng.point(space);
                let Some(x) = project(space, model, p) else {
                    continue;
                };
                close4(
                    unproject(space, model, x).unwrap(),
                    p,
                    1e-10,
                    "unproject(project(p))",
                );
            }
        }
    }
}

#[test]
fn spherical_projections_are_undefined_where_they_should_be() {
    let s = Space::Spherical;
    assert!(project(s, Model::Klein, DVec4::new(1.0, 0.0, 0.0, 0.0)).is_none());
    assert!(project(s, Model::Klein, DVec4::new(0.0, 0.6, 0.0, -0.8)).is_none());
    assert!(project(s, Model::Poincare, -DVec4::W).is_none());
    assert!(project(s, Model::Poincare, DVec4::new(0.0, 0.6, 0.0, -0.8)).is_some());
    assert!(unproject(Space::Hyperbolic, Model::Klein, DVec3::X).is_none());
}

#[test]
fn euclidean_is_ordinary_geometry() {
    let mut rng = Rng::new(22);
    let e = Space::Euclidean;
    for _ in 0..SAMPLES {
        let (a, v) = (rng.vector(3.0), rng.vector(3.0));
        let p = a.extend(1.0);
        close4(
            Isometry::translation(e, v) * p,
            (a + v).extend(1.0),
            1e-14,
            "translation adds",
        );
        close(
            e.distance(p, v.extend(1.0)),
            (a - v).length(),
            1e-14,
            "distance is |a - v|",
        );
        close4(
            e.geodesic(p, v.extend(1.0), 0.5),
            ((a + v) / 2.0).extend(1.0),
            1e-13,
            "midpoint",
        );
    }
}

#[test]
fn spherical_depth_covers_both_hemispheres() {
    let s = Space::Spherical;
    for t in [0.1, FRAC_PI_2, 2.5, 3.1] {
        let p = s.exp_origin(DVec3::Z * t);
        close(
            s.distance_from_origin(p),
            t,
            1e-13,
            "depth past the equator",
        );
    }
}

#[test]
fn renormalize_repairs_a_visibly_drifted_matrix() {
    let mut rng = Rng::new(23);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let m = rng.isometry(space);
            let noise = DMat4::from_cols_array(&std::array::from_fn(|_| rng.range(-1e-4, 1e-4)));
            let mut drifted = m.matrix() + noise;
            if space == Space::Euclidean {
                drifted.x_axis.w = 0.0;
                drifted.y_axis.w = 0.0;
                drifted.z_axis.w = 0.0;
            }
            let drifted = Isometry::from_matrix_unchecked(space, drifted);
            assert!(
                drifted.defect() > 1e-7,
                "{space:?} noise too small to matter"
            );
            let fixed = drifted.renormalize();
            assert!(
                fixed.defect() < 1e-13,
                "{space:?} defect after repair {}",
                fixed.defect()
            );
            let scale = m.matrix().abs().max_element_of_cols();
            let moved = space.distance(fixed.position(), m.position());
            assert!(
                moved < 1e-3 * scale,
                "{space:?} repair moved the point by {moved}"
            );
            let residual = (fixed.inverse() * m).matrix() - DMat4::IDENTITY;
            let residual = residual.abs().max_element_of_cols();
            assert!(
                residual < 1e-3 * scale * scale,
                "{space:?} repair turned the frame by {residual}"
            );
        }
    }
}

#[test]
fn edges_draw_as_straight_screen_segments_seen_from_the_origin() {
    let mut rng = Rng::new(24);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let (p, q) = match space {
                Space::Spherical => (
                    space.exp_origin(rng.vector(3.1)),
                    space.exp_origin(rng.vector(3.1)),
                ),
                _ => (rng.point(space), rng.point(space)),
            };
            if space == Space::Spherical && space.distance(p, q) > 3.1 {
                continue;
            }
            let normal = p.truncate().cross(q.truncate()).normalize();
            for i in 0..=16 {
                let g = space.geodesic(p, q, i as f64 / 16.0).truncate();
                assert!(
                    normal.dot(g).abs() < 1e-9 * (1.0 + g.length()),
                    "{space:?} leaves the plane"
                );
            }
        }
    }
}

#[test]
fn a_point_is_seen_in_the_direction_of_its_xyz() {
    let mut rng = Rng::new(25);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let v = rng.vector(3.1);
            let p = space.exp_origin(v);
            assert!(
                p.truncate().normalize().dot(v.normalize()) > 1.0 - 1e-12,
                "{space:?}"
            );
        }
    }
}

#[test]
fn ray_distance_gives_exact_depth_for_mixed_vertices() {
    let mut rng = Rng::new(26);
    for space in Space::ALL {
        for _ in 0..SAMPLES {
            let (p, q, r) = (rng.point(space), rng.point(space), rng.point(space));
            let (a, b) = (rng.unit(), rng.unit());
            let c = (1.0 - a - b).abs();
            let mixed = p * a + q * b + r * c;
            let on_model = space.normalize_point(mixed);
            let scale = rng.range(0.1, 10.0);
            close(
                space.ray_distance(mixed * scale),
                space.distance_from_origin(on_model),
                1e-9,
                "ray depth",
            );
        }
    }
}
