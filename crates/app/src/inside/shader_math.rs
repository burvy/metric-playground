//! An f32 copy of the maths in `inside.wesl`, line for line, so it can be tested against the
//! f64 reference in `metric_core::curved`. If you change one, change the other.
//!
//! `k` is the curvature (+1 S3, 0 E3, -1 H3). Points and vectors are `Vec4` in R^4.

use glam::{Vec3, Vec4, Vec4Swizzles};
use std::f32::consts::PI;

/// `<a, b>` for curvature k: xyz*xyz + k*w*w (R^4 dot for S3, Minkowski for H3, xyz for E3).
pub fn inner_k(a: Vec4, b: Vec4, k: f32) -> f32 {
    a.xyz().dot(b.xyz()) + k * a.w * b.w
}

/// Distance from the eye (origin) to the model point in direction `v`, where `v` is any
/// positive multiple of that point. Same as `Space::ray_distance`.
pub fn ray_distance(v: Vec4, k: f32) -> f32 {
    let r = v.xyz().length();
    if k > 0.0 {
        r.atan2(v.w)
    } else if k < 0.0 {
        (r / v.w).min(1.0 - 1e-7).atanh()
    } else {
        r / v.w
    }
}

/// What the vertex shader hands on: the clip-space input position (view-space xyz, before the
/// perspective matrix) and the ray_point `s*q`.
pub struct VertexResult {
    pub position: Vec3,
    pub ray_point: Vec4,
    pub distance: f32,
}

/// DOC: the vertex step. `q = view*point` is the vertex as seen from the eye; in the antipodal
/// pass (S3 only) we draw `-q`, the light that went the long way round, at distance `2*pi - theta`.
/// Then scale by `s = D/|q.xyz|`: the screen position only depends on the direction of
/// `q.xyz`, so any positive scale draws the same triangle, and this one puts the vertex at its
/// true distance, so the near plane clips by true distance (without it, S3 objects near the
/// antipode, where |q.xyz| = sin theta -> 0, would be clipped away). Exact per-pixel depth survives
/// because the ray_point is scaled by the same s.
pub fn vertex(view: glam::Mat4, point: Vec4, k: f32, antipodal: bool) -> VertexResult {
    let mut q = view * point;
    let mut offset = 0.0;
    if antipodal {
        q = -q;
        offset = PI;
    }
    let distance = ray_distance(q, k) + offset;
    let r = q.xyz().length();
    let s = if r > 1e-6 { distance / r } else { 1.0 };
    VertexResult {
        position: q.xyz() * s,
        ray_point: q * s,
        distance,
    }
}

/// DOC: per-pixel depth: the interpolated ray_point is a positive multiple of the true surface
/// point on the pixel's ray, so its ray distance is the exact distance. Written as
/// `1 / (1 + D)`: 1 at the eye, falling to 0 at infinity, which suits Bevy's reverse-Z depth
/// buffer (GreaterEqual) without needing a far distance.
pub fn frag_depth(ray_point: Vec4, k: f32, antipodal: bool) -> f32 {
    let d = ray_distance(ray_point, k) + if antipodal { PI } else { 0.0 };
    1.0 / (1.0 + d)
}

/// The fragment's true distance, recovered from its depth (inverse of [`frag_depth`]).
pub fn distance_from_depth(depth: f32) -> f32 {
    1.0 / depth - 1.0
}

/// Generalized sine for curvature k.
pub fn sn(t: f32, k: f32) -> f32 {
    if k > 0.0 {
        t.sin()
    } else if k < 0.0 {
        t.sinh()
    } else {
        t
    }
}

/// Scale `v` onto the model: `<p, p> = k` for S3/H3, `w = 1` for E3.
pub fn normalize_point(v: Vec4, k: f32) -> Vec4 {
    if k == 0.0 {
        v / v.w
    } else {
        v / inner_k(v, v, k).abs().sqrt()
    }
}

/// The part of `v` tangent to the space at the model point `p`.
pub fn tangent_at(p: Vec4, v: Vec4, k: f32) -> Vec4 {
    if k == 0.0 {
        v.xyz().extend(0.0)
    } else {
        v - p * (inner_k(p, v, k) / k)
    }
}

/// Headlight brightness factor, `sn(L)^2 / (sn(L)^2 + sn(D)^2)`: 1 at the lamp, then the
/// inverse-sphere-area law `1/sn(D)^2` (light spreads over a sphere of area 4*pi*sn(D)^2).
/// Exponential in H3, 1/D^2 in E3, and in S3 it comes back to 1 at the antipode, where the
/// light refocuses.
pub fn falloff(d: f32, k: f32, l: f32) -> f32 {
    let a = sn(l, k).powi(2);
    a / (a + sn(d, k).powi(2))
}

/// DOC: lighting, all in the curved space. `p` is the true surface point (the ray_point,
/// normalized onto the model; sign-flipped back in the antipodal pass), `n` the interpolated
/// normal made tangent at p. The lamp is at the eye; the direction toward it is the part of
/// the origin `o` tangent at `p`. Two-sided Lambert, so the long-way light in S3 needs no
/// special case. Returns the light intensity before fog.
pub fn headlight(
    ray_point: Vec4,
    normal: Vec4,
    k: f32,
    antipodal: bool,
    distance: f32,
    l: f32,
) -> f32 {
    let sign = if antipodal { -1.0 } else { 1.0 };
    let p = normalize_point(ray_point, k) * sign;
    let n = tangent_at(p, normal, k);
    // o - p*p.w is the tangent part of o at p in all three spaces (in E3, p.w = 1 and this is
    // the plain difference o - p).
    let to_eye = Vec4::W - p * p.w;
    let nn = inner_k(n, n, k).max(1e-12).sqrt();
    let ne = inner_k(to_eye, to_eye, k).max(1e-12).sqrt();
    let lambert = (inner_k(n, to_eye, k) / (nn * ne)).abs();
    lambert * falloff(distance, k, l)
}

/// Fog amount by true distance, `1 - exp(-(D/f)^2)`: clear up close, then closing in fast.
pub fn fog_amount(d: f32, f: f32) -> f32 {
    let x = d / f;
    1.0 - (-x * x).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DQuat, DVec3, DVec4};
    use metric_core::curved::{Isometry, Space};

    fn k_of(space: Space) -> f32 {
        space.curvature() as f32
    }

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn unit(&mut self) -> DVec3 {
            loop {
                let v = DVec3::new(self.f(), self.f(), self.f()) * 2.0 - 1.0;
                let l = v.length();
                if l > 0.1 && l < 1.0 {
                    return v / l;
                }
            }
        }
        fn camera(&mut self, space: Space) -> Isometry {
            // A camera somewhere on the central tile, as the snap guarantees.
            let t = Isometry::translation(space, self.unit() * self.f() * 0.9);
            let r = Isometry::rotation(space, DQuat::from_axis_angle(self.unit(), self.f() * 6.0));
            t.then(&r)
        }
    }

    fn max_distance(space: Space) -> f64 {
        match space {
            Space::Spherical => 3.1,
            _ => 7.0,
        }
    }

    #[test]
    fn vertex_distance_matches_f64_and_keeps_the_direction() {
        let mut rng = Rng(7);
        for space in Space::ALL {
            let k = k_of(space);
            let mut worst = 0.0f64;
            let mut bins = [0.0f64; 8];
            for _ in 0..20_000 {
                let cam = rng.camera(space);
                let d = rng.f() * max_distance(space);
                let p = cam.apply(space.exp_origin(rng.unit() * d));
                let view = cam.inverse().renormalize();
                let q64 = view.apply(p);
                let reference = space.distance_from_origin(q64);
                let out = vertex(view.as_mat4(), p.as_vec4(), k, false);
                let err = (out.distance as f64 - reference).abs();
                let bin = (reference as usize).min(7);
                bins[bin] = bins[bin].max(err);
                // f32 cancellation in H3: w - |xyz| ~ e^{-d} is computed from coordinates of
                // size e^d, so the depth error grows like e^{2d} (measured: about 1e-3 at d = 5).
                let tol = if space == Space::Hyperbolic {
                    2e-5 + 1e-6 * (2.0 * reference).exp()
                } else {
                    2e-5
                };
                worst = worst.max(err / tol);
                assert!(
                    err < tol,
                    "{space:?}: d = {reference}, f32 {}",
                    out.distance
                );
                // Same screen direction as the unscaled q. The angle error is about the f32
                // rounding over |q.xyz|, which gets large only at the S3 antipode (sin theta -> 0).
                let dir32 = out.position.as_dvec3().normalize();
                let dir64 = q64.truncate().normalize();
                let angle = dir32.cross(dir64).length();
                assert!(
                    angle < 1e-6 * (1.0 + 1.0 / q64.truncate().length()),
                    "{space:?}: angle {angle}"
                );
            }
            println!(
                "{space:?}: worst vertex error = {worst:.2} of tolerance; max error per unit of distance: {:?}",
                bins.map(|b| format!("{b:.1e}"))
            );
        }
    }

    #[test]
    fn interpolated_varying_gives_exact_depth() {
        // Simulate the rasterizer: perspective-correct interpolation of the ray_point s*q with
        // barycentrics b of the flat triangle through the scaled vertex positions. The result
        // must be the true distance to the geodesic triangle along the pixel's ray.
        let mut rng = Rng(11);
        for space in Space::ALL {
            let k = k_of(space);
            for _ in 0..5_000 {
                let cam = rng.camera(space);
                let view = cam.inverse().renormalize();
                let centre = rng.unit() * rng.f() * max_distance(space).min(4.0);
                let pts: Vec<DVec4> = (0..3)
                    .map(|_| cam.apply(space.exp_origin(centre + rng.unit() * 0.4)))
                    .collect();
                let outs: Vec<VertexResult> = pts
                    .iter()
                    .map(|p| vertex(view.as_mat4(), p.as_vec4(), k, false))
                    .collect();
                let (a, b) = (rng.f(), rng.f());
                let (a, b) = if a + b > 1.0 {
                    (1.0 - a, 1.0 - b)
                } else {
                    (a, b)
                };
                let w = [1.0 - a - b, a, b];
                let v: Vec4 = (0..3).map(|i| outs[i].ray_point * w[i] as f32).sum();
                // Reference in f64: the geodesic triangle is the model-normalized span of the
                // three view-space points; the point on the pixel's ray is the normalized v.
                let v64: DVec4 = (0..3)
                    .map(|i| {
                        let q = view.apply(pts[i]);
                        let s = space.distance_from_origin(q) / q.truncate().length();
                        q * (s * w[i])
                    })
                    .sum();
                let surface = space.normalize_point(v64);
                let reference = space.distance_from_origin(surface);
                let got = distance_from_depth(frag_depth(v, k, false)) as f64;
                assert!(
                    (got - reference).abs() < 1e-3 * (1.0 + reference),
                    "{space:?}: {got} vs {reference}"
                );
                // And the ray really points at the surface point (straight screen edges).
                let ray = v.xyz().as_dvec3().normalize();
                assert!(ray.dot(surface.truncate().normalize()) > 1.0 - 1e-6);
            }
        }
    }

    #[test]
    fn antipodal_pass_sees_the_long_way_round() {
        let mut rng = Rng(13);
        let space = Space::Spherical;
        for _ in 0..5_000 {
            let theta = rng.f() * 3.1;
            let p = space.exp_origin(rng.unit() * theta);
            let out = vertex(glam::Mat4::IDENTITY, p.as_vec4(), 1.0, true);
            let long = std::f64::consts::TAU - theta;
            assert!((out.distance as f64 - long).abs() < 1e-5);
            // Drawn in the opposite direction.
            assert!(
                out.position
                    .as_dvec3()
                    .normalize()
                    .dot(-p.truncate().normalize())
                    > 1.0 - 1e-6
            );
            let got = distance_from_depth(frag_depth(out.ray_point, 1.0, true)) as f64;
            assert!((got - long).abs() < 1e-4, "{got} vs {long}");
            // Pass-2 depth is always behind pass-1 depth, so one depth buffer composes them.
            let near = vertex(glam::Mat4::IDENTITY, p.as_vec4(), 1.0, false);
            assert!(frag_depth(near.ray_point, 1.0, false) > frag_depth(out.ray_point, 1.0, true));
        }
    }

    #[test]
    fn s3_vertices_near_the_antipode_are_not_near_clipped() {
        // |q.xyz| = sin theta is tiny near theta = pi; after scaling, the view-space position has length
        // theta (the true distance), so the near plane (0.02) doesn't eat it.
        let p = Space::Spherical.exp_origin(DVec3::new(0.0, 0.0, -1.0) * 3.13);
        let out = vertex(glam::Mat4::IDENTITY, p.as_vec4(), 1.0, false);
        assert!((out.position.length() - 3.13).abs() < 1e-4);
        assert!(-out.position.z > 3.0);
    }

    #[test]
    fn headlight_matches_curved_space_lighting() {
        // A wall facing the eye straight on at distance d: Lambert = 1, so the result is the
        // falloff alone; in S3 the light refocuses at the antipode.
        for space in Space::ALL {
            let k = k_of(space);
            for d in [0.5f64, 1.0, 2.0, 3.0] {
                let p = space.exp_origin(DVec3::new(0.0, 0.0, -d));
                // Normal: the tangent direction back toward the eye, i.e. -d/dt exp(t*(-z)).
                let n = DVec4::new(0.0, 0.0, space.cs(d), space.curvature() * space.sn(d));
                let i = headlight(p.as_vec4(), n.as_vec4(), k, false, d as f32, 1.0);
                let expected = falloff(d as f32, k, 1.0);
                assert!(
                    (i - expected).abs() < 1e-5,
                    "{space:?} d={d}: {i} vs {expected}"
                );
            }
        }
        assert!(falloff(std::f32::consts::PI, 1.0, 1.0) > 0.999);
        assert!(falloff(5.0, -1.0, 1.0) < 0.01);
    }

    #[test]
    fn fog_hides_the_world_edge_but_not_the_near_field() {
        use crate::inside::SpaceStyle;
        for space in [Space::Euclidean, Space::Hyperbolic] {
            let style = SpaceStyle::of(space);
            // The nearest edge of the built disk is about radius - circumradius away.
            let edge = (style.radius - 1.0) as f32;
            assert!(fog_amount(edge, style.fog) > 0.95, "{space:?} edge visible");
            assert!(
                fog_amount(1.0, style.fog) < 0.15,
                "{space:?} near field fogged"
            );
        }
        // S3: the far side of the world (distance up to 2*pi) stays visible.
        let s3 = SpaceStyle::of(Space::Spherical);
        assert!(fog_amount(std::f32::consts::PI, s3.fog) < 0.2);
    }
}
