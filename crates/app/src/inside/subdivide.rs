//! Bending a flat (Euclidean) mesh into curved space: the exponential map, plus just enough
//! subdivision that the bent edges look smooth. Bevy-free, so it is unit-tested on its own.
//!
//! DOC: the mapping. A mesh vertex `v` (in mesh units, base centre at 0) becomes the curved
//! point `exp_origin(size * v)`: walk `size * |v|` along the geodesic that leaves the origin in
//! direction `v`. Straight lines through the base centre stay geodesics; every other straight
//! line bends, by an amount that grows like `k * size^2`. Then the object's placement (an
//! isometry) moves it to where it stands, which bends nothing further.
//!
//! DOC: why subdivide. The GPU draws each triangle as the geodesic triangle between its three
//! bent corners. The true bent surface is curved between them, so a long edge would come out
//! as a straight (geodesic) chord. We split an edge when the bent midpoint `exp(size * (a+b)/2)`
//! is more than `tol` away from the geodesic midpoint of the bent endpoints.

use std::collections::HashMap;

use glam::{DVec3, DVec4};
use metric_core::curved::Space;

use super::world::MeshData;

/// A triangle mesh in flat mesh units: base centre at the origin, largest extent 1.
#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub positions: Vec<DVec3>,
    /// Linear RGBA per vertex.
    pub colors: Vec<[f32; 4]>,
    pub triangles: Vec<[u32; 3]>,
}

impl Shape {
    /// Moves and scales the mesh so its bounding box's bottom-centre is at the origin and its
    /// largest side is 1. Returns `None` for an empty or zero-size mesh.
    pub fn normalized(mut self) -> Option<Self> {
        let (lo, hi) = self.positions.iter().fold(
            (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(*p), hi.max(*p)),
        );
        let extent = (hi - lo).max_element();
        if !extent.is_finite() || extent <= 0.0 {
            return None;
        }
        let base = DVec3::new((lo.x + hi.x) / 2.0, lo.y, (lo.z + hi.z) / 2.0);
        for p in &mut self.positions {
            *p = (*p - base) / extent;
        }
        Some(self)
    }

    /// The largest distance of a vertex from the base centre, in mesh units (at most about
    /// 1.22 after [`Shape::normalized`]: half a side in x and z, a whole side in y).
    pub fn max_radius(&self) -> f64 {
        self.positions
            .iter()
            .map(|p| p.length())
            .fold(0.0, f64::max)
    }
}

/// Subdivision settings.
#[derive(Clone, Copy, Debug)]
pub struct BendOptions {
    /// Largest allowed gap between a bent edge and its geodesic chord, in curvature radii.
    pub tol: f64,
    /// Edges shorter than this (flat mesh units, before scaling) are never split.
    pub min_edge: f64,
    /// Edges at this level are never split (an original edge is level 0, its halves level 1,
    /// ...). This is what guarantees the splitting ends; see [`Bender::should_split`].
    pub max_level: u8,
    /// If the result has more triangles than this, `tol` is doubled and we try again.
    pub budget: usize,
}

impl Default for BendOptions {
    fn default() -> Self {
        Self {
            tol: 0.002,
            min_edge: 1.0 / 256.0,
            max_level: 12,
            budget: 300_000,
        }
    }
}

/// The bent mesh, ready for [`super::material::to_mesh`], plus what it cost.
pub struct Bent {
    pub mesh: MeshData,
    /// The tolerance actually used (larger than asked if the budget forced it).
    pub tol: f64,
    pub triangles: usize,
    /// The triangles with shared vertex numbers (before creases split vertices), for
    /// checking the mesh is closed.
    #[cfg(test)]
    pub shared: Vec<[u32; 3]>,
}

/// Bends `shape` at the given `size` (curvature radii per mesh unit) into `space`, in the
/// object's own frame (base centre at the origin, standing on the ground plane y = 0).
pub fn bend(space: Space, shape: &Shape, size: f64, opts: &BendOptions) -> Bent {
    let mut tol = opts.tol;
    loop {
        let mut b = Bender::new(space, shape, size, tol, opts);
        let over = b.run(opts.budget);
        if !over || tol > 1.0 {
            let triangles = b.out.len();
            let (mesh, _shared) = b.finish();
            return Bent {
                mesh,
                tol,
                triangles,
                #[cfg(test)]
                shared: _shared,
            };
        }
        tol = (tol * 2.0).max(1e-4);
    }
}

struct Bender<'a> {
    space: Space,
    size: f64,
    tol: f64,
    min_edge: f64,
    max_level: u8,
    shape: &'a Shape,
    /// Flat positions (mesh units) of all vertices, original ones first.
    flat: Vec<DVec3>,
    colors: Vec<[f32; 4]>,
    /// Bent positions, same indices.
    bent: Vec<DVec4>,
    /// Edge (low index, high index) -> its midpoint vertex, once split.
    mids: HashMap<(u32, u32), u32>,
    /// Edge -> level, for every edge made by splitting (original edges are level 0).
    levels: HashMap<(u32, u32), u8>,
    out: Vec<[u32; 3]>,
}

impl<'a> Bender<'a> {
    fn new(space: Space, shape: &'a Shape, size: f64, tol: f64, opts: &BendOptions) -> Self {
        let flat = shape.positions.clone();
        let bent = flat.iter().map(|v| space.exp_origin(*v * size)).collect();
        Self {
            space,
            size,
            tol,
            min_edge: opts.min_edge,
            max_level: opts.max_level,
            shape,
            flat,
            colors: shape.colors.clone(),
            bent,
            mids: HashMap::new(),
            levels: HashMap::new(),
            out: Vec::new(),
        }
    }

    fn level(&self, a: u32, b: u32) -> u8 {
        self.levels.get(&(a.min(b), a.max(b))).copied().unwrap_or(0)
    }

    fn set_level(&mut self, a: u32, b: u32, level: u8) {
        self.levels.entry((a.min(b), a.max(b))).or_insert(level);
    }

    /// DOC: the split rule depends only on the edge (its two endpoints and its level), so the
    /// two triangles that share an edge always agree on it and the mesh never cracks.
    /// - The endpoints are put in a fixed order first: geodesic(a, b, 1/2) and
    ///   geodesic(b, a, 1/2) differ by rounding, enough to make the two sides disagree on an
    ///   edge whose error is right at `tol`.
    /// - The level cap is what makes it stop. An edge that is long but straight enough stays
    ///   whole while its neighbours split; the triangle next to it is then cut again and again
    ///   from its far corner, and without a cap that can go on forever. Each cut makes edges
    ///   one level higher, so a cap on the level ends it. (A cap on the recursion depth of
    ///   triangles would not do: the two sides of an edge can reach it at different depths.)
    fn should_split(&self, a: u32, b: u32) -> bool {
        let (a, b) = (a.min(b), a.max(b));
        let (fa, fb) = (self.flat[a as usize], self.flat[b as usize]);
        if self.level(a, b) >= self.max_level || (fa - fb).length() < self.min_edge {
            return false;
        }
        let curved_mid = self.space.exp_origin((fa + fb) * (0.5 * self.size));
        let chord_mid = self
            .space
            .geodesic(self.bent[a as usize], self.bent[b as usize], 0.5);
        self.space.distance(curved_mid, chord_mid) > self.tol
    }

    fn midpoint(&mut self, a: u32, b: u32) -> u32 {
        let key = (a.min(b), a.max(b));
        if let Some(&m) = self.mids.get(&key) {
            return m;
        }
        let half = self.level(a, b) + 1;
        let f = (self.flat[a as usize] + self.flat[b as usize]) * 0.5;
        let (ca, cb) = (self.colors[a as usize], self.colors[b as usize]);
        let m = self.flat.len() as u32;
        self.flat.push(f);
        self.colors
            .push(std::array::from_fn(|i| (ca[i] + cb[i]) * 0.5));
        self.bent.push(self.space.exp_origin(f * self.size));
        self.mids.insert(key, m);
        self.set_level(a, m, half);
        self.set_level(m, b, half);
        m
    }

    /// Records the level of the new edges inside a split triangle: one more than the
    /// triangle's highest edge level. These edges belong to this triangle's children only, so
    /// no other triangle can disagree about them.
    fn set_inner(&mut self, parent: [u32; 3], inner: &[(u32, u32)]) {
        let [a, b, c] = parent;
        let level = self.level(a, b).max(self.level(b, c)).max(self.level(c, a)) + 1;
        for &(x, y) in inner {
            self.set_level(x, y, level);
        }
    }

    /// Splits every triangle until no edge needs it (red-green refinement: a triangle with
    /// 1, 2 or 3 split edges becomes 2, 3 or 4 triangles). Returns true if it went over budget.
    fn run(&mut self, budget: usize) -> bool {
        let mut stack: Vec<[u32; 3]> = self.shape.triangles.iter().rev().copied().collect();
        while let Some(t) = stack.pop() {
            if self.out.len() + stack.len() > budget {
                return true;
            }
            let [a, b, c] = t;
            let split = [
                self.should_split(a, b),
                self.should_split(b, c),
                self.should_split(c, a),
            ];
            match split.iter().filter(|s| **s).count() {
                0 => self.out.push(t),
                3 => {
                    let (ab, bc, ca) = (
                        self.midpoint(a, b),
                        self.midpoint(b, c),
                        self.midpoint(c, a),
                    );
                    self.set_inner(t, &[(ab, bc), (bc, ca), (ca, ab)]);
                    stack.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
                }
                n => {
                    // Rotate so the first split edge is (p, q) and r is the third corner.
                    let k = split.iter().position(|s| *s).unwrap();
                    let (p, q, r) = [(a, b, c), (b, c, a), (c, a, b)][k];
                    let pq = self.midpoint(p, q);
                    if n == 1 {
                        self.set_inner(t, &[(pq, r)]);
                        stack.extend([[p, pq, r], [pq, q, r]]);
                    } else if split[(k + 1) % 3] {
                        // Edges pq and qr split.
                        let qr = self.midpoint(q, r);
                        self.set_inner(t, &[(pq, qr), (p, qr)]);
                        stack.extend([[pq, q, qr], [p, pq, qr], [p, qr, r]]);
                    } else {
                        // Edges pq and rp split.
                        let rp = self.midpoint(r, p);
                        self.set_inner(t, &[(pq, rp), (pq, r)]);
                        stack.extend([[p, pq, rp], [pq, q, r], [pq, r, rp]]);
                    }
                }
            }
        }
        false
    }

    /// DOC: normals. Each triangle's normal is the normal of its geodesic plane. At each
    /// corner we average the normals of the triangles around that vertex whose normal is
    /// within 40 deg of this triangle's, so curved surfaces (and the pieces subdivision made)
    /// shade smoothly, while real creases like the edges of a box stay sharp. A vertex used
    /// with different averages is duplicated. Comparing two normals at a shared vertex is
    /// fair: both are tangent vectors there, measured with the space's own inner product.
    fn finish(self) -> (MeshData, Vec<[u32; 3]>) {
        const CREASE_COS: f64 = 0.766; // cos(40 deg)
        let space = self.space;
        let face: Vec<DVec4> = self.out.iter().map(|t| self.face_normal(*t)).collect();
        let mut around: Vec<Vec<u32>> = vec![Vec::new(); self.bent.len()];
        for (f, t) in self.out.iter().enumerate() {
            for &v in t {
                around[v as usize].push(f as u32);
            }
        }
        let mut mesh = MeshData::default();
        let mut index: HashMap<(u32, [u32; 4]), u32> = HashMap::new();
        for (f, t) in self.out.iter().enumerate() {
            for &v in t {
                let p = self.bent[v as usize];
                let mut n = DVec4::ZERO;
                for &g in &around[v as usize] {
                    let ng = face[g as usize];
                    if g as usize == f || space.inner(ng, face[f]) >= CREASE_COS {
                        n += ng;
                    }
                }
                let n = space.tangent_at(p, n);
                let len = space.tangent_norm(n);
                let n = if len > 0.0 { n / len } else { n };
                let n32 = n.as_vec4().to_array();
                let key = (v, n32.map(f32::to_bits));
                let i = *index.entry(key).or_insert_with(|| {
                    mesh.points.push(p.as_vec4().to_array());
                    mesh.normals.push(n32);
                    mesh.colors.push(self.colors[v as usize]);
                    mesh.points.len() as u32 - 1
                });
                mesh.indices.push(i);
            }
        }
        (mesh, self.out)
    }

    /// DOC: the unit normal of the geodesic plane through a triangle's three bent corners: the
    /// tangent vector orthogonal (in the space's own inner product) to all three points. In
    /// S3/H3 that is the 4D cross product with its w divided by k; in E3 the usual 3D cross
    /// product. Its sign is chosen to agree with the flat mesh's face normal (winding order).
    fn face_normal(&self, [a, b, c]: [u32; 3]) -> DVec4 {
        let space = self.space;
        let (pa, pb, pc) = (
            self.bent[a as usize],
            self.bent[b as usize],
            self.bent[c as usize],
        );
        let n = match space {
            Space::Euclidean => (pb - pa).truncate().cross((pc - pa).truncate()).extend(0.0),
            _ => {
                let x = cross4(pa, pb - pa, pc - pa);
                x.truncate().extend(x.w / space.curvature())
            }
        };
        let len = space.tangent_norm(n);
        if len == 0.0 || !len.is_finite() {
            return DVec4::ZERO;
        }
        // Orientation: push the flat normal at the centroid forward through exp.
        let (fa, fb, fc) = (
            self.flat[a as usize],
            self.flat[b as usize],
            self.flat[c as usize],
        );
        let flat_n = (fb - fa).cross(fc - fa);
        let centre = (fa + fb + fc) / 3.0;
        let step = flat_n.normalize_or_zero() * 1e-5;
        let dir = space.exp_origin((centre + step) * self.size)
            - space.exp_origin((centre - step) * self.size);
        let n = n / len;
        if space.inner(n, dir) < 0.0 { -n } else { n }
    }
}

/// The vector `x` with `x . v = det[v; a; b; c]` for every v: orthogonal (dot product of R^4)
/// to a, b and c.
fn cross4(a: DVec4, b: DVec4, c: DVec4) -> DVec4 {
    let det3 = |r0: [f64; 3], r1: [f64; 3], r2: [f64; 3]| {
        DVec3::from(r0).dot(DVec3::from(r1).cross(DVec3::from(r2)))
    };
    let pick = |v: DVec4, skip: usize| {
        let a = v.to_array();
        let mut out = [0.0; 3];
        let mut j = 0;
        for (i, x) in a.iter().enumerate() {
            if i != skip {
                out[j] = *x;
                j += 1;
            }
        }
        out
    };
    let m = |skip| det3(pick(a, skip), pick(b, skip), pick(c, skip));
    DVec4::new(m(0), -m(1), m(2), -m(3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A flat n x n grid on the ground, 1 x 1, made of 2 n^2 triangles.
    fn grid(n: u32) -> Shape {
        let mut s = Shape::default();
        for j in 0..=n {
            for i in 0..=n {
                s.positions.push(DVec3::new(
                    i as f64 / n as f64 - 0.5,
                    0.0,
                    j as f64 / n as f64 - 0.5,
                ));
                s.colors.push([1.0; 4]);
            }
        }
        let at = |i: u32, j: u32| j * (n + 1) + i;
        for j in 0..n {
            for i in 0..n {
                s.triangles.push([at(i, j), at(i, j + 1), at(i + 1, j + 1)]);
                s.triangles.push([at(i, j), at(i + 1, j + 1), at(i + 1, j)]);
            }
        }
        s
    }

    /// A unit box standing on the ground (12 triangles).
    fn tower() -> Shape {
        let mut s = Shape::default();
        for k in 0..8 {
            let x = if k & 1 == 0 { -0.25 } else { 0.25 };
            let y = if k & 2 == 0 { 0.0 } else { 1.0 };
            let z = if k & 4 == 0 { -0.25 } else { 0.25 };
            s.positions.push(DVec3::new(x, y, z));
            s.colors.push([1.0; 4]);
        }
        // Outward-facing (counter-clockwise from outside).
        s.triangles = vec![
            [0, 2, 3],
            [0, 3, 1], // z = -0.25
            [4, 5, 7],
            [4, 7, 6], // z = +0.25
            [0, 4, 6],
            [0, 6, 2], // x = -0.25
            [1, 3, 7],
            [1, 7, 5], // x = +0.25
            [0, 1, 5],
            [0, 5, 4], // y = 0
            [2, 6, 7],
            [2, 7, 3], // y = 1
        ];
        s
    }

    /// Every edge of a closed or open mesh is used by at most two triangles, and with
    /// opposite directions wherever it is used twice; T-junctions (an edge whose midpoint is
    /// a vertex of its neighbour) show up as edges used once inside the mesh. So: the edges
    /// used exactly once must be exactly the subdivided boundary of the original mesh.
    fn boundary_edges(tris: &[[u32; 3]]) -> HashMap<(u32, u32), i32> {
        let mut count: HashMap<(u32, u32), i32> = HashMap::new();
        for t in tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        count.retain(|_, c| *c == 1);
        count
    }

    fn bent_tris(b: &Bent) -> Vec<[u32; 3]> {
        b.mesh
            .indices
            .chunks(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect()
    }

    fn shared_tris(b: &Bent) -> Vec<[u32; 3]> {
        b.shared.clone()
    }

    #[test]
    fn euclidean_never_splits() {
        let g = grid(4);
        let b = bend(Space::Euclidean, &g, 5.0, &BendOptions::default());
        assert_eq!(b.triangles, g.triangles.len());
    }

    #[test]
    fn a_closed_box_stays_closed_while_the_caps_trigger() {
        // tol = 0 forces every edge to split until a cap stops it, so the caps are what end
        // the recursion everywhere. (This exact case, S3 with only the length cap, used to run
        // forever.) A closed mesh must still have no open edges.
        let opts = BendOptions {
            tol: 0.0,
            min_edge: 1.0 / 16.0,
            max_level: 6,
            budget: 1_000_000,
        };
        for space in [Space::Hyperbolic, Space::Spherical] {
            let b = bend(space, &tower(), 2.0, &opts);
            assert_eq!(b.tol, 0.0, "{space:?}: went over budget");
            assert!(b.triangles > 12 * 16, "{space:?}: {}", b.triangles);
            assert!(
                boundary_edges(&shared_tris(&b)).is_empty(),
                "{space:?}: crack"
            );
        }
    }

    #[test]
    fn the_level_cap_alone_ends_the_splitting() {
        // No tolerance and no length cap: only the level cap can stop it.
        let opts = BendOptions {
            tol: 0.0,
            min_edge: 0.0,
            max_level: 5,
            budget: 1_000_000,
        };
        for space in [Space::Hyperbolic, Space::Spherical] {
            let b = bend(space, &tower(), 2.0, &opts);
            assert_eq!(b.tol, 0.0, "{space:?}: went over budget");
            assert!(
                boundary_edges(&shared_tris(&b)).is_empty(),
                "{space:?}: crack"
            );
        }
    }

    #[test]
    fn grid_boundary_is_only_the_outer_square() {
        // Mixed split levels (fine near the edges, coarse in the middle) must not open cracks
        // inside: every open edge lies on the outer border of the grid.
        let g = grid(3);
        let b = bend(Space::Hyperbolic, &g, 3.0, &BendOptions::default());
        assert!(b.triangles > g.triangles.len());
        let flat_of = |i: u32| {
            // Flat position from the bent one: log at the origin, divided by size.
            let p = DVec4::from_array(b.mesh.points[i as usize].map(f64::from));
            Space::Hyperbolic.log_origin(p) / 3.0
        };
        for (a, c) in boundary_edges(&bent_tris(&b)).keys() {
            let (pa, pc) = (flat_of(*a), flat_of(*c));
            let on_border = |p: DVec3| p.x.abs().max(p.z.abs()) > 0.5 - 1e-4;
            assert!(on_border(pa) && on_border(pc), "inner crack at {pa} {pc}");
        }
    }

    #[test]
    fn bigger_means_more_bending_means_more_triangles() {
        let g = grid(2);
        let small = bend(Space::Hyperbolic, &g, 0.3, &BendOptions::default()).triangles;
        let big = bend(Space::Hyperbolic, &g, 3.0, &BendOptions::default()).triangles;
        assert!(big > 4 * small, "{small} vs {big}");
    }

    #[test]
    fn edges_end_up_within_tolerance() {
        let opts = BendOptions::default();
        for space in [Space::Hyperbolic, Space::Spherical] {
            let b = bend(space, &grid(2), 2.0, &opts);
            let pt = |i: u32| DVec4::from_array(b.mesh.points[i as usize].map(f64::from));
            let mut worst: f64 = 0.0;
            for t in bent_tris(&b) {
                for k in 0..3 {
                    let (p, q) = (pt(t[k]), pt(t[(k + 1) % 3]));
                    let flat_mid = (space.log_origin(p) + space.log_origin(q)) * 0.5;
                    let d = space.distance(space.exp_origin(flat_mid), space.geodesic(p, q, 0.5));
                    worst = worst.max(d);
                }
            }
            // f32 storage adds ~1e-6.
            assert!(worst < opts.tol + 1e-5, "{space:?}: {worst}");
        }
    }

    #[test]
    fn budget_is_respected() {
        let opts = BendOptions {
            budget: 2_000,
            ..default_opts()
        };
        let b = bend(Space::Hyperbolic, &grid(8), 3.0, &opts);
        assert!(b.triangles <= 2_000, "{}", b.triangles);
        assert!(b.tol > opts.tol);
    }

    fn default_opts() -> BendOptions {
        BendOptions::default()
    }

    #[test]
    fn points_lie_on_the_model_and_normals_are_unit_tangents() {
        for space in Space::ALL {
            let b = bend(space, &tower(), 1.5, &BendOptions::default());
            for (p, n) in b.mesh.points.iter().zip(&b.mesh.normals) {
                let p = DVec4::from_array(p.map(f64::from));
                let n = DVec4::from_array(n.map(f64::from));
                assert!(space.model_error(p) < 1e-5, "{space:?}");
                // E3 tangent vectors have w = 0 (its `inner` ignores w, so it can't test this).
                let along = if space == Space::Euclidean {
                    n.w
                } else {
                    space.inner(p, n)
                };
                assert!(along.abs() < 1e-4, "{space:?}: not tangent");
                assert!((space.tangent_norm(n) - 1.0).abs() < 1e-4, "{space:?}");
            }
        }
    }

    #[test]
    fn top_normals_point_up_and_side_normals_out() {
        // Winding decides the sign: the box's top should face +y, its +x side +x.
        for space in Space::ALL {
            let b = bend(
                space,
                &tower(),
                0.5,
                &BendOptions {
                    tol: 1.0,
                    ..default_opts()
                },
            );
            let shape = tower();
            let s = Bender::new(space, &shape, 0.5, 1.0, &default_opts());
            let top = s.face_normal([2, 6, 7]);
            let side = s.face_normal([1, 3, 7]);
            assert!(top.y > 0.5, "{space:?} top {top}");
            assert!(side.x > 0.5, "{space:?} side {side}");
            assert_eq!(b.triangles, 12);
        }
    }

    #[test]
    fn box_edges_stay_sharp() {
        // No subdivision (huge tol): each of the 8 corners is used by 3 faces at right
        // angles, so it needs 3 different normals.
        let opts = BendOptions {
            tol: 10.0,
            ..default_opts()
        };
        for space in Space::ALL {
            let b = bend(space, &tower(), 0.5, &opts);
            assert_eq!(b.mesh.points.len(), 24, "{space:?}");
        }
    }

    #[test]
    fn the_base_lies_on_the_ground() {
        // y = 0 in the mesh maps onto the ground plane (y = 0 in R^4) in every space.
        for space in Space::ALL {
            let b = bend(space, &grid(2), 2.5, &BendOptions::default());
            for p in &b.mesh.points {
                assert!(p[1].abs() < 1e-6, "{space:?}");
            }
        }
    }

    #[test]
    fn normalized_puts_the_base_centre_at_the_origin() {
        let mut s = tower();
        for p in &mut s.positions {
            *p = *p * 3.0 + DVec3::new(5.0, 2.0, -1.0);
        }
        let s = s.normalized().unwrap();
        let lo = s.positions.iter().fold(DVec3::splat(9.0), |a, p| a.min(*p));
        let hi = s
            .positions
            .iter()
            .fold(DVec3::splat(-9.0), |a, p| a.max(*p));
        assert!((lo - DVec3::new(-0.25, 0.0, -0.25)).length() < 1e-12);
        assert!((hi - DVec3::new(0.25, 1.0, 0.25)).length() < 1e-12);
        assert!((s.max_radius() - (1.0f64 + 0.125).sqrt()).abs() < 1e-12);
    }
}
