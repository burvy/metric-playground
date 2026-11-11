//! DOC: the reference world's floor: a regular tiling of the ground plane y = 0 by squares,
//! `q` squares around each corner. {4,4} is the ordinary grid (E2), {4,5} tiles the hyperbolic
//! plane (H2), {4,3} is the surface of a cube (S2, 6 tiles). These are the floors of the cube
//! honeycombs {4,3,4}, {4,3,5}, {4,3,3}, and their edges come out almost the same length
//! (1.254, 1.254, 1.231), so the three worlds have comparable scale.
//!
//! Pure f64 maths, no Bevy: the mesh builder turns this into vertex data.

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use glam::{DQuat, DVec3, DVec4};
use metric_core::curved::{Isometry, Space};

/// Edge length used for the flat grid, chosen equal to the {4,5} edge so E3 and H3 match.
pub const EUCLIDEAN_EDGE: f64 = 1.2537;

/// The square tiling for one space, with its tiles listed as isometries that carry the central
/// tile (centred at the origin, edges parallel to x and z) onto each tile.
pub struct Tiling {
    pub space: Space,
    /// Squares around each corner: 3 (S2), 4 (E2), 5 (H2).
    pub q: u32,
    /// Distance from a tile's centre to the middle of an edge.
    pub inradius: f64,
    /// Distance from a tile's centre to a corner.
    pub circumradius: f64,
    /// Edge length.
    pub edge: f64,
    /// One isometry per tile; `tiles[0]` is the identity (the central tile).
    pub tiles: Vec<Isometry>,
    /// The four moves to the neighbouring tiles across the central tile's edges.
    pub neighbours: [Isometry; 4],
}

impl Tiling {
    /// The {4,q} tiling for `space`, out to tiles whose centres lie within `radius` of the
    /// origin (S3 ignores the radius: its 6 tiles close up on their own).
    pub fn new(space: Space, radius: f64) -> Self {
        let q = match space {
            Space::Euclidean => 4,
            Space::Hyperbolic => 5,
            Space::Spherical => 3,
        };
        let (inradius, circumradius, edge) = square_sizes(space, q);
        let step = Isometry::translation(space, DVec3::X * (2.0 * inradius));
        let neighbours = std::array::from_fn(|i| {
            let r = Isometry::rotation(space, DQuat::from_rotation_y(i as f64 * FRAC_PI_2));
            r.then(&step).then(&r.inverse())
        });

        // Breadth-first search over tiles, deduplicated by centre position.
        let origin = space.origin();
        let mut tiles = vec![Isometry::identity(space)];
        let mut seen = CentreSet::new(space, inradius);
        seen.insert(origin);
        let mut frontier = 0;
        while frontier < tiles.len() {
            let g = tiles[frontier];
            frontier += 1;
            for n in &neighbours {
                let h = g.then(n).renormalize();
                let c = h.position();
                if space != Space::Spherical && space.distance_from_origin(c) > radius {
                    continue;
                }
                if seen.insert(c) {
                    tiles.push(h);
                }
            }
        }
        Self {
            space,
            q,
            inradius,
            circumradius,
            edge,
            tiles,
            neighbours,
        }
    }

    /// DOC: the recentring snap. The world is unchanged by every neighbour move, so when the
    /// body has wandered closer to a neighbouring tile's centre than to the origin, moving
    /// the body back by that move (`body <- move^-1 * body`) changes nothing you can see but keeps
    /// the camera on the central tile. That keeps the camera matrix small, which is what keeps
    /// f32 accurate (Coulon et al. sec. 2.4), and makes the tiled world endless. Returns the
    /// isometry to left-multiply the body by, or `None` if it is already on the central tile.
    pub fn snap(&self, body_position: DVec4) -> Option<Isometry> {
        let space = self.space;
        let mut total: Option<Isometry> = None;
        let mut p = body_position;
        // One move per crossed edge; a corner crossing takes two. The loop bound is a safety net.
        for _ in 0..4 {
            let here = space.distance_from_origin(p);
            let best = self
                .neighbours
                .iter()
                .map(|n| (n, space.distance(p, n.position())))
                .min_by(|a, b| a.1.total_cmp(&b.1))?;
            if best.1 >= here - 1e-12 {
                break;
            }
            let back = best.0.inverse();
            p = back.apply(p);
            total = Some(match total {
                None => back,
                Some(t) => back.then(&t),
            });
        }
        total
    }

    #[cfg(test)]
    /// Corner points of tile `i` (in the order (+,+), (+,-), (-,-), (-,+) of local (x, z)).
    pub fn corners(&self, i: usize) -> [DVec4; 4] {
        let k = self.klein_corner();
        let g = self.tiles[i];
        [(k, k), (k, -k), (-k, -k), (-k, k)]
            .map(|(x, z)| g.apply(klein_to_point(self.space, DVec3::new(x, 0.0, z))))
    }

    /// Klein coordinate of the central tile's corners along each axis. Edges are straight lines
    /// in the Klein chart (geodesics), so the central tile is the square `[-c, c]^2` there.
    pub fn klein_corner(&self) -> f64 {
        klein_radius(self.space, self.inradius)
    }
}

/// `(inradius, circumradius, edge)` of the regular square in a {4,q} tiling. From the right
/// triangle (centre, edge midpoint, corner) with angles pi/4 at the centre and pi/q at the
/// corner: `cs(inradius) = cos(pi/q) / sin(pi/4)`, `cs(edge/2) = cos(pi/4) / sin(pi/q)`,
/// `cs(circumradius) = cot(pi/4)*cot(pi/q)`.
pub fn square_sizes(space: Space, q: u32) -> (f64, f64, f64) {
    let a = PI / q as f64;
    match space {
        Space::Euclidean => {
            let e = EUCLIDEAN_EDGE;
            (e / 2.0, e / 2.0 * 2f64.sqrt(), e)
        }
        Space::Hyperbolic => (
            (a.cos() / FRAC_PI_4.sin()).acosh(),
            (1.0 / a.tan()).acosh(),
            2.0 * (FRAC_PI_4.cos() / a.sin()).acosh(),
        ),
        Space::Spherical => (
            (a.cos() / FRAC_PI_4.sin()).acos(),
            (1.0 / a.tan()).acos(),
            2.0 * (FRAC_PI_4.cos() / a.sin()).acos(),
        ),
    }
}

/// Klein (gnomonic) coordinate of a point at distance `d` from the origin: `tanh d`, `d`, `tan d`.
pub fn klein_radius(space: Space, d: f64) -> f64 {
    match space {
        Space::Euclidean => d,
        Space::Hyperbolic => d.tanh(),
        Space::Spherical => d.tan(),
    }
}

/// Lift Klein coordinates to the model point (near hemisphere in S3).
pub fn klein_to_point(space: Space, x: DVec3) -> DVec4 {
    metric_core::curved::unproject(space, metric_core::curved::Model::Klein, x)
        .expect("Klein point inside the model")
}

/// Spatial hash of tile centres in Poincare-disk coordinates (bounded, so one grid fits all).
struct CentreSet {
    space: Space,
    cell: f64,
    min_dist: f64,
    cells: HashMap<(i64, i64, i64), Vec<DVec4>>,
}

impl CentreSet {
    fn new(space: Space, inradius: f64) -> Self {
        Self {
            space,
            cell: 1e-3,
            min_dist: inradius,
            cells: HashMap::new(),
        }
    }

    fn key(&self, c: DVec4) -> (i64, i64, i64) {
        // Poincare ball / stereographic coordinates; for S3 also split by the sign of w so the
        // far hemisphere doesn't alias. Lookups check both halves, since w ~ 0 can round either way.
        let x = match self.space {
            Space::Euclidean => c.truncate() / 100.0,
            _ => c.truncate() / (1.0 + c.w.abs()),
        };
        let s = if c.w < 0.0 { 1 } else { 0 };
        (
            (x.x / self.cell).floor() as i64,
            (x.z / self.cell).floor() as i64,
            s,
        )
    }

    /// Inserts `c` unless a centre closer than the inradius is already there.
    fn insert(&mut self, c: DVec4) -> bool {
        let key = self.key(c);
        let (kx, kz, _) = key;
        for dx in -1..=1 {
            for dz in -1..=1 {
                for s in 0..=1 {
                    if let Some(v) = self.cells.get(&(kx + dx, kz + dz, s))
                        && v.iter().any(|&o| self.space.distance(o, c) < self.min_dist)
                    {
                        return false;
                    }
                }
            }
        }
        self.cells.entry(key).or_default().push(c);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_the_known_values() {
        let (_, _, e) = square_sizes(Space::Hyperbolic, 5);
        assert!((e - 1.2537).abs() < 1e-3, "{e}");
        let (r, _, e) = square_sizes(Space::Spherical, 3);
        // A cube's face seen from the centre of the sphere: centre-to-edge 45 deg, edge ~70.5 deg.
        assert!((r - FRAC_PI_4).abs() < 1e-12);
        assert!((e - 1.2310).abs() < 1e-3, "{e}");
    }

    #[test]
    fn klein_square_has_the_right_corners() {
        for space in Space::ALL {
            let t = Tiling::new(space, 3.0);
            let c = t.corners(0);
            for p in c {
                assert!((space.distance_from_origin(p) - t.circumradius).abs() < 1e-12);
            }
            assert!(
                (space.distance(c[0], c[1]) - t.edge).abs() < 1e-12,
                "{space:?}"
            );
        }
    }

    #[test]
    fn spherical_tiling_is_a_cube() {
        let t = Tiling::new(Space::Spherical, 0.0);
        assert_eq!(t.tiles.len(), 6);
    }

    #[test]
    fn q_tiles_meet_at_every_inner_corner() {
        for (space, radius) in [
            (Space::Euclidean, 6.0),
            (Space::Hyperbolic, 4.0),
            (Space::Spherical, 0.0),
        ] {
            let t = Tiling::new(space, radius);
            let mut corners: Vec<(DVec4, u32)> = Vec::new();
            for i in 0..t.tiles.len() {
                for c in t.corners(i) {
                    match corners
                        .iter_mut()
                        .find(|(o, _)| space.distance(*o, c) < 1e-6)
                    {
                        Some(entry) => entry.1 += 1,
                        None => corners.push((c, 1)),
                    }
                }
            }
            // Corners well inside the generated disk are complete.
            let inner = radius - 2.0 * t.circumradius;
            for (c, n) in corners {
                if space == Space::Spherical || space.distance_from_origin(c) < inner {
                    assert_eq!(n, t.q, "{space:?} corner at {:?}", c);
                }
            }
        }
    }

    #[test]
    fn neighbour_moves_are_symmetries_of_the_tiling() {
        for (space, radius) in [
            (Space::Euclidean, 6.0),
            (Space::Hyperbolic, 4.5),
            (Space::Spherical, 0.0),
        ] {
            let t = Tiling::new(space, radius);
            let centres: Vec<DVec4> = t.tiles.iter().map(|g| g.position()).collect();
            for n in &t.neighbours {
                for &c in &centres {
                    let moved = n.apply(c);
                    if space != Space::Spherical
                        && space.distance_from_origin(moved) > radius - 0.01
                    {
                        continue;
                    }
                    assert!(
                        centres.iter().any(|&o| space.distance(o, moved) < 1e-6),
                        "{space:?}: move sends a tile centre off the tiling"
                    );
                }
            }
        }
    }

    #[test]
    fn hyperbolic_tile_count_matches_the_area() {
        // Disk area 2*pi(cosh r - 1) over tile area (2*pi - 4*2*pi/5 = 0.4*pi, by Gauss-Bonnet).
        let r = 6.0;
        let t = Tiling::new(Space::Hyperbolic, r);
        let estimate = 2.0 * PI * (r.cosh() - 1.0) / (0.4 * PI);
        let n = t.tiles.len() as f64;
        // Centres within r, so the count trails the area a bit (tiles straddle the rim).
        assert!(
            n > 0.5 * estimate && n < 1.1 * estimate,
            "n = {n}, estimate = {estimate}"
        );
        println!("H3 tiles within {r}: {n} (area estimate {estimate:.0})");
    }

    #[test]
    fn snapping_keeps_a_long_walk_on_the_central_tile() {
        // A 10^5-step random walk on the ground, snapped after every step: the body never
        // leaves the central tile and stays an isometry. (In the app, Walker does the steps.)
        let mut seed = 12345u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for space in Space::ALL {
            let t = Tiling::new(space, 3.0);
            let mut body = Isometry::identity(space);
            let mut snaps = 0;
            for _ in 0..100_000 {
                let turn = Isometry::rotation(space, DQuat::from_rotation_y((rnd() - 0.5) * 0.5));
                let step = Isometry::translation(space, DVec3::new(0.0, 0.0, -0.05 * rnd()));
                body = body.then(&turn).then(&step).renormalize();
                if let Some(g) = t.snap(body.position()) {
                    body = g.then(&body).renormalize();
                    snaps += 1;
                }
                let d = space.distance_from_origin(body.position());
                assert!(
                    d <= t.circumradius + 1e-9,
                    "{space:?}: left the central tile, d = {d}"
                );
            }
            assert!(body.defect() < 1e-12, "{space:?} defect {}", body.defect());
            assert!(snaps > 100, "{space:?} only {snaps} snaps");
            println!(
                "{space:?}: {snaps} snaps, final defect {:.1e}",
                body.defect()
            );
        }
    }
}
