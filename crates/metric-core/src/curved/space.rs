use glam::{DVec3, DVec4};

/// Which constant-curvature space we are in. Points are `DVec4`s on that space's model in R^4.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    /// E3, curvature 0: points `(x, y, z, 1)`.
    Euclidean,
    /// H3, curvature -1: the hyperboloid `<p, p> = -1`, `w > 0`, with the Minkowski form.
    Hyperbolic,
    /// S3, curvature +1: the unit sphere `|p| = 1`.
    Spherical,
}

impl Space {
    pub const ALL: [Space; 3] = [Space::Euclidean, Space::Hyperbolic, Space::Spherical];

    /// The sectional curvature k: 0, -1 or +1.
    pub fn curvature(self) -> f64 {
        match self {
            Space::Euclidean => 0.0,
            Space::Hyperbolic => -1.0,
            Space::Spherical => 1.0,
        }
    }

    /// The point `(0, 0, 0, 1)`, the same in all three spaces.
    pub fn origin(self) -> DVec4 {
        DVec4::W
    }

    /// generalized sine: `sin t`, `t`, `sinh t` for k = +1, 0, -1. With [`Space::cs`] it
    /// lets one formula serve all three spaces (`cs^2 + k*sn^2 = 1`).
    pub fn sn(self, t: f64) -> f64 {
        match self {
            Space::Euclidean => t,
            Space::Hyperbolic => t.sinh(),
            Space::Spherical => t.sin(),
        }
    }

    /// Generalized cosine: `cos t`, `1`, `cosh t` for k = +1, 0, -1.
    pub fn cs(self, t: f64) -> f64 {
        match self {
            Space::Euclidean => 1.0,
            Space::Hyperbolic => t.cosh(),
            Space::Spherical => t.cos(),
        }
    }

    // Taylor series near 0 so that exp(0) has no 0/0.
    fn sn_over_t(self, t: f64) -> f64 {
        if t.abs() < 1e-4 {
            let t2 = t * t;
            let k = self.curvature();
            1.0 - k * t2 / 6.0 + k * k * t2 * t2 / 120.0
        } else {
            self.sn(t) / t
        }
    }

    /// the inner product that defines lengths: the dot product of R^4 for S3, the
    /// Minkowski form `xyz*xyz - w*w` for H3, and the xyz dot product for E3. The E3 one is
    /// only meaningful for tangent vectors (w = 0), not for points.
    pub fn inner(self, a: DVec4, b: DVec4) -> f64 {
        match self {
            Space::Euclidean => a.truncate().dot(b.truncate()),
            Space::Hyperbolic => a.truncate().dot(b.truncate()) - a.w * b.w,
            Space::Spherical => a.dot(b),
        }
    }

    /// How far `p` is from lying on the model (0 means exactly on it). For H3 this is relative
    /// to the size of the coordinates.
    pub fn model_error(self, p: DVec4) -> f64 {
        match self {
            Space::Euclidean => (p.w - 1.0).abs(),
            Space::Hyperbolic => (self.inner(p, p) + 1.0).abs() / p.w.abs().max(1.0).powi(2),
            Space::Spherical => (p.length_squared() - 1.0).abs(),
        }
    }

    /// Pushes a slightly-off point back onto the model by rescaling it.
    pub fn normalize_point(self, p: DVec4) -> DVec4 {
        match self {
            Space::Euclidean => (p.truncate() / p.w).extend(1.0),
            Space::Hyperbolic => {
                let s = (-self.inner(p, p)).sqrt();
                if p.w < 0.0 { -p / s } else { p / s }
            }
            Space::Spherical => p.normalize(),
        }
    }

    /// The part of `v` tangent to the space at `p` (removes the component along `p`).
    pub fn tangent_at(self, p: DVec4, v: DVec4) -> DVec4 {
        match self {
            Space::Euclidean => v.truncate().extend(0.0),
            _ => v - p * (self.inner(p, v) / self.inner(p, p)),
        }
    }

    /// Length of a tangent vector.
    pub fn tangent_norm(self, v: DVec4) -> f64 {
        self.inner(v, v).max(0.0).sqrt()
    }

    /// geodesic distance. S3: `arccos(p*q)`, H3: `arcosh(-<p,q>)`, E3: `|p - q|`.
    /// Computed with equivalent chord formulas (`2*atan2(|p-q|, |p+q|)` and
    /// `2*asinh(|p-q|/2)`) because arccos and arcosh lose precision for nearby points.
    pub fn distance(self, p: DVec4, q: DVec4) -> f64 {
        match self {
            Space::Euclidean => (p.truncate() - q.truncate()).length(),
            Space::Hyperbolic => {
                let c = -self.inner(p, q);
                if c < 2.0 {
                    let d = p - q;
                    2.0 * (self.inner(d, d).max(0.0).sqrt() / 2.0).asinh()
                } else {
                    c.acosh()
                }
            }
            Space::Spherical => 2.0 * (p - q).length().atan2((p + q).length()),
        }
    }

    /// distance from the origin. In S3 this is `atan2(|xyz|, w)` in `[0, pi]`, which stays
    /// correct past the equator (w < 0), so the S3 renderer can use it as depth. In S3 every
    /// point is also seen a second time, in direction `-xyz` at distance `2pi - theta` (light going
    /// the long way round), so the renderer draws S3 twice.
    pub fn distance_from_origin(self, p: DVec4) -> f64 {
        let r = p.truncate().length();
        match self {
            Space::Euclidean => r,
            Space::Hyperbolic => r.asinh(),
            Space::Spherical => r.atan2(p.w),
        }
    }

    /// distance from the origin to the model point in the direction of `q`, where `q` may be
    /// any positive multiple of that point: `atanh(|xyz|/w)` in H3, `atan2(|xyz|, w)` in S3,
    /// `|xyz|/w` in E3. The renderer needs this scale-free form for per-pixel depth: a varying
    /// that linearly mixes the vertices' R^4 points gives a positive multiple of the true
    /// surface point, not a point on the model.
    pub fn ray_distance(self, q: DVec4) -> f64 {
        let r = q.truncate().length();
        match self {
            Space::Euclidean => r / q.w,
            Space::Hyperbolic => (r / q.w).atanh(),
            Space::Spherical => r.atan2(q.w),
        }
    }

    /// exponential map at the origin: walk `|v|` along the geodesic leaving the origin in
    /// direction `v`. Result `(sn|v| * v/|v|, cs|v|)`. Mesh-local coordinates go through this,
    /// so small meshes look normal and big ones bend. In S3 it wraps around once `|v| > pi`.
    pub fn exp_origin(self, v: DVec3) -> DVec4 {
        let t = v.length();
        (v * self.sn_over_t(t)).extend(self.cs(t))
    }

    /// Inverse of [`Space::exp_origin`]: the vector at the origin that reaches `p`. At the S3
    /// antipode (every direction works) it returns zero.
    pub fn log_origin(self, p: DVec4) -> DVec3 {
        let xyz = p.truncate();
        let r = xyz.length();
        if r == 0.0 {
            return DVec3::ZERO;
        }
        xyz * (self.distance_from_origin(p) / r)
    }

    /// exponential map at any point: `cs(|v|)*p + sn(|v|)*v/|v|`, where `v` is tangent at
    /// `p` (`<p, v> = 0`). This is the great-circle formula `cos t*p + sin t*u`, with
    /// cosh/sinh in H3.
    pub fn exp(self, p: DVec4, v: DVec4) -> DVec4 {
        let t = self.tangent_norm(v);
        p * self.cs(t) + v * self.sn_over_t(t)
    }

    /// Inverse of [`Space::exp`]: the tangent vector at `p` pointing at `q`, with length
    /// `d(p, q)`. Useful for light directions. Zero when `q` is `p` or the S3 antipode.
    pub fn log(self, p: DVec4, q: DVec4) -> DVec4 {
        let u = match self {
            Space::Euclidean => (q.truncate() - p.truncate()).extend(0.0),
            _ => self.tangent_at(p, q),
        };
        let n = self.tangent_norm(u);
        if n == 0.0 {
            return DVec4::ZERO;
        }
        u * (self.distance(p, q) / n)
    }

    /// The point a fraction `t` of the way along the shortest geodesic from `p` to `q`.
    pub fn geodesic(self, p: DVec4, q: DVec4, t: f64) -> DVec4 {
        self.exp(p, self.log(p, q) * t)
    }

    /// circumference of a circle of radius r: `2pi*sn(r)`. It grows exponentially in H3,
    /// and in S3 it shrinks back to 0 at the antipode.
    pub fn circle_circumference(self, r: f64) -> f64 {
        std::f64::consts::TAU * self.sn(r)
    }

    /// Area of a sphere of radius r: `4pi*sn(r)^2`. Light from a lamp falls off as its inverse.
    pub fn sphere_area(self, r: f64) -> f64 {
        2.0 * std::f64::consts::TAU * self.sn(r).powi(2)
    }
}
