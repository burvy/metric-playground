//! The inside view: walk around inside S3, H3 or E3 and see the world as someone living there
//! would. The world is a tiling of the ground with a cube on every tile; the vertex shader
//! bends straight lines of sight the way the space does (see `inside.wesl`).
//!
//! DOC: how a frame is made. The camera pose is an f64 [`Isometry`] (from the [`Walker`], or a
//! free pose in fly mode). Each frame its inverse is rounded once to an f32 matrix and handed
//! to the shader, which moves every R^4 vertex into the eye's frame and draws it at its true
//! distance in its true direction. Bevy's own camera never moves: it only supplies the
//! perspective matrix.

mod controls;
mod import;
mod material;
#[cfg(test)]
mod shader_math;
#[cfg(not(target_family = "wasm"))]
mod shots;
mod subdivide;
mod tiling;
mod world;

use bevy::{asset::embedded_asset, camera::visibility::NoFrustumCulling, prelude::*};
use glam::DVec4;
use metric_core::curved::{Isometry, Space, Walker};

use crate::AppView;
use import::{ObjectEntity, Objects};
use material::{InsideMaterial, InsideUniform};
use tiling::Tiling;

/// Eye height above the floor, in units of the curvature radius (cubes are about 0.3-0.6 tall).
const EYE_HEIGHT: f64 = 0.2;

pub struct InsidePlugin;

impl Plugin for InsidePlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "inside.wesl");
        app.add_plugins(MaterialPlugin::<InsideMaterial>::default())
            .insert_resource(InsideView::new(starting_space()))
            .init_resource::<Objects>()
            .add_systems(Startup, create_materials)
            .add_systems(OnEnter(AppView::Inside), enter)
            .add_systems(OnExit(AppView::Inside), exit)
            .add_systems(
                Update,
                (
                    inside_camera,
                    controls::grab_cursor,
                    controls::switch_space,
                    controls::move_camera,
                    import::load_objects,
                    import::edit_objects,
                    recenter,
                    rebuild_world,
                    import::build_objects,
                    import::cull_objects,
                    update_uniforms,
                    controls::show_status,
                )
                    .chain()
                    .run_if(in_state(AppView::Inside)),
            );
        #[cfg(not(target_family = "wasm"))]
        shots::add(app);
        #[cfg(target_family = "wasm")]
        app.add_systems(Startup, import::web::install);
    }
}

/// H3, unless the page URL (web) or `METRIC_SPACE` (native) says `e3` or `s3`.
fn starting_space() -> Space {
    #[cfg(target_family = "wasm")]
    let choice = web_sys::window()
        .and_then(|w| w.location().search().ok())
        .unwrap_or_default();
    #[cfg(not(target_family = "wasm"))]
    let choice = std::env::var("METRIC_SPACE").unwrap_or_default();
    if choice.contains("s3") {
        Space::Spherical
    } else if choice.contains("e3") {
        Space::Euclidean
    } else {
        Space::Hyperbolic
    }
}

/// Everything about where you are in the curved world.
#[derive(Resource)]
pub struct InsideView {
    pub space: Space,
    pub tiling: Tiling,
    /// Feet on the ground; also where you land when leaving fly mode.
    pub walker: Walker,
    /// Looking up (+) or down (-), radians.
    pub pitch: f64,
    /// `Some(eye pose)` in fly mode.
    pub fly: Option<Isometry>,
    /// Where you started (your feet), recentred along with everything else. Only used to
    /// report the distance from the start.
    pub start: FarPoint,
    pub snaps: u64,
}

impl InsideView {
    /// Starts in an open corner of the central tile (its cube stands in the middle), with the
    /// cube behind you, looking out diagonally over the neighbouring tiles.
    pub fn new(space: Space) -> Self {
        let tiling = Tiling::new(space, SpaceStyle::of(space).radius);
        let mut walker = Walker::new(space);
        let corner = 0.6 * tiling.inradius;
        walker.step(glam::DVec2::new(corner, corner));
        walker.turn(-3.0 * std::f64::consts::FRAC_PI_4);
        let start = FarPoint::new(space, walker.body().position());
        Self {
            space,
            tiling,
            walker,
            pitch: 0.0,
            fly: None,
            start,
            snaps: 0,
        }
    }

    /// The camera pose in the (recentred) world.
    pub fn eye(&self) -> Isometry {
        self.fly
            .unwrap_or_else(|| self.walker.eye(EYE_HEIGHT, self.pitch))
    }

    /// How far you are from the starting point (your feet, or the eye when flying), undoing
    /// the recentring.
    pub fn distance_from_start(&self) -> f64 {
        let here = match self.fly {
            Some(pose) => pose.position(),
            None => self.walker.body().position(),
        };
        self.start.distance_from(here)
    }

    /// Applies the tiling's recentring snap, if you have walked (or flown) onto another tile,
    /// and returns the move so other things in the world can follow it.
    ///
    /// DOC: no snap in S3. S3 coordinates are bounded (|x| <= 1), so f32 never runs out there,
    /// and without the snap the S3 world may hold unique things (the antipode tower) that
    /// would break the snap's rule that every tile looks the same.
    pub fn recenter(&mut self) -> Option<Isometry> {
        if self.space == Space::Spherical {
            return None;
        }
        let here = self.eye().position();
        let g = self.tiling.snap(here)?;
        self.walker.recenter(&g);
        if let Some(pose) = self.fly {
            self.fly = Some(g.then(&pose).renormalize());
        }
        self.start.apply(&g);
        self.snaps += 1;
        Some(g)
    }
}

/// Look and size settings per space.
pub struct SpaceStyle {
    /// Tiles whose centres are within this distance are built (S3 always has all 6).
    pub radius: f64,
    /// Fog distance: things this far away are 63% fogged.
    pub fog: f32,
    /// Headlight reach: the distance where it is at half strength.
    pub reach: f32,
    pub ambient: f32,
    /// Cube half-size as a fraction of the tile's half-size in the Klein chart. S3's is
    /// smaller so its cubes come out about as tall as H3's (about 0.3).
    pub cube_scale: f64,
    /// Sky / fog colour (linear RGB).
    pub sky: [f32; 3],
}

impl SpaceStyle {
    /// DOC: H3 is cut at radius 6 with fog: f32 depth loses precision like e^{2d} there (about
    /// 1e-2 at d = 5.5), and a disk of radius 6 already holds about 1000 tiles. Beyond that,
    /// tiles are below a pixel anyway. S3 gets only light fog so the far side of the world
    /// (and the back of your own head, at distance 2*pi) stays visible.
    pub fn of(space: Space) -> Self {
        match space {
            Space::Hyperbolic => Self {
                radius: 6.0,
                fog: 2.8,
                reach: 1.5,
                ambient: 0.3,
                cube_scale: 0.3,
                sky: [0.55, 0.62, 0.75],
            },
            Space::Euclidean => Self {
                radius: 16.0,
                fog: 7.0,
                reach: 3.0,
                ambient: 0.3,
                cube_scale: 0.3,
                sky: [0.62, 0.66, 0.70],
            },
            Space::Spherical => Self {
                radius: 0.0,
                fog: 9.0,
                reach: 1.5,
                ambient: 0.3,
                cube_scale: 0.15,
                sky: [0.50, 0.42, 0.55],
            },
        }
    }

    fn clear_color(&self) -> Color {
        Color::linear_rgb(self.sky[0], self.sky[1], self.sky[2])
    }
}

/// The two shared materials: normal, and the S3 antipodal pass.
#[derive(Resource)]
struct InsideMaterials {
    normal: Handle<InsideMaterial>,
    antipodal: Handle<InsideMaterial>,
}

/// Marks every entity of the inside world, so it can be hidden or rebuilt.
#[derive(Component)]
struct InsideEntity;

/// The space the current world meshes were built for.
#[derive(Resource, PartialEq)]
struct BuiltFor(Space);

fn create_materials(mut commands: Commands, mut materials: ResMut<Assets<InsideMaterial>>) {
    commands.insert_resource(InsideMaterials {
        normal: materials.add(InsideMaterial::default()),
        antipodal: materials.add(InsideMaterial::default()),
    });
}

/// The inside view's lens: wide, with the near plane close to the eye (positions reach the
/// shader at true distance, so `near` is a true distance too).
fn inside_projection() -> PerspectiveProjection {
    PerspectiveProjection {
        fov: 75f32.to_radians(),
        near: 0.01,
        ..default()
    }
}

/// Puts the inside lens on Bevy's camera, and its transform back to the identity (the shader
/// ignores it, but the lab view moves it). Checked every frame rather than once in `OnEnter`,
/// because the first `OnEnter` can run before the camera has been spawned.
fn inside_camera(mut cameras: Query<(&mut Transform, &mut Projection), With<Camera3d>>) {
    let lens = inside_projection();
    for (mut transform, mut projection) in &mut cameras {
        let ok = matches!(&*projection, Projection::Perspective(p) if p.fov == lens.fov && p.near == lens.near);
        if !ok {
            *projection = Projection::Perspective(lens.clone());
        }
        if *transform != Transform::IDENTITY {
            *transform = Transform::IDENTITY;
        }
    }
}

/// Shows the inside world.
fn enter(
    mut entities: Query<&mut Visibility, With<InsideEntity>>,
    view: Res<InsideView>,
    mut clear: ResMut<ClearColor>,
) {
    for mut v in &mut entities {
        *v = Visibility::Visible;
    }
    clear.0 = SpaceStyle::of(view.space).clear_color();
}

fn exit(
    mut cameras: Query<&mut Projection, With<Camera3d>>,
    mut entities: Query<&mut Visibility, With<InsideEntity>>,
    mut clear: ResMut<ClearColor>,
    mut cursor: Query<&mut bevy::window::CursorOptions>,
) {
    for mut projection in &mut cameras {
        *projection = Projection::Perspective(PerspectiveProjection::default());
    }
    for mut v in &mut entities {
        *v = Visibility::Hidden;
    }
    *clear = ClearColor::default();
    for mut c in &mut cursor {
        controls::release(&mut c);
    }
}

fn recenter(mut view: ResMut<InsideView>, mut objects: ResMut<Objects>) {
    if let Some(g) = view.recenter() {
        import::recenter_objects(&mut objects, &g);
    }
}

/// DOC: a point that may be very far away in H3, stored as `p = e^L * hat` with `|hat| = 1`
/// (in R^4). A plain H3 point at distance d has coordinates about e^d, which overflow f64 at
/// d ~ 710; here the size goes into `L` instead, so walking any distance is fine. Recentring
/// applies `g` to `hat` and moves its length into `L`. S3 and E3 points never get large, so
/// they keep `L = 0` and the plain point.
pub struct FarPoint {
    space: Space,
    hat: DVec4,
    log_scale: f64,
}

impl FarPoint {
    pub fn new(space: Space, p: DVec4) -> Self {
        let mut f = Self {
            space,
            hat: p,
            log_scale: 0.0,
        };
        f.rescale();
        f
    }

    fn rescale(&mut self) {
        if self.space == Space::Hyperbolic {
            let n = self.hat.length();
            self.hat /= n;
            self.log_scale += n.ln();
        }
    }

    /// `p <- g * p`.
    pub fn apply(&mut self, g: &Isometry) {
        self.hat = g.apply(self.hat);
        self.rescale();
    }

    /// Distance from a nearby (ordinary-sized) point `here`.
    /// DOC: H3: cosh d = -<here, p> = e^L * c with c = -<here, hat>. Once that is huge,
    /// acosh(x) = ln(2x) to within e^-2d, so d = L + ln(2c), with no overflow.
    pub fn distance_from(&self, here: DVec4) -> f64 {
        let space = self.space;
        if space != Space::Hyperbolic {
            return space.distance(here, self.hat);
        }
        let c = -space.inner(here, self.hat);
        let log_x = self.log_scale + c.ln();
        if log_x < 20.0 {
            space.distance(here, self.hat * self.log_scale.exp())
        } else {
            log_x + std::f64::consts::LN_2
        }
    }
}

/// (Re)builds the world meshes whenever the space changes. In S3 every mesh is spawned twice,
/// once per pass, sharing one mesh asset.
fn rebuild_world(
    mut commands: Commands,
    view: Res<InsideView>,
    built: Option<Res<BuiltFor>>,
    old: Query<Entity, (With<InsideEntity>, Without<ObjectEntity>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    materials: Res<InsideMaterials>,
    mut clear: ResMut<ClearColor>,
) {
    if built.is_some_and(|b| b.0 == view.space) {
        return;
    }
    for e in &old {
        commands.entity(e).despawn();
    }
    let style = world::WorldStyle {
        cube_scale: SpaceStyle::of(view.space).cube_scale,
        ..default()
    };
    let mut data = world::build_world(&view.tiling, &style);
    if view.space == Space::Spherical {
        // The landmark at the antipode of the spawn point (see `world::antipode_turn`).
        let spawn = InsideView::new(Space::Spherical).walker.body();
        world::add_tower(
            &mut data,
            Space::Spherical,
            0.06,
            1.0,
            &spawn.then(&world::antipode_turn()),
        );
    }
    info!(
        "inside view: built {:?}, {{4,{}}} tiling, edge {:.4}, circumradius {:.4}, {} tiles, {} vertices",
        view.space,
        view.tiling.q,
        view.tiling.edge,
        view.tiling.circumradius,
        view.tiling.tiles.len(),
        data.points.len()
    );
    let mesh = meshes.add(material::to_mesh(data));
    let mut passes = vec![materials.normal.clone()];
    if view.space == Space::Spherical {
        passes.push(materials.antipodal.clone());
    }
    for m in passes {
        commands.spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(m),
            NoFrustumCulling,
            InsideEntity,
        ));
    }
    commands.insert_resource(BuiltFor(view.space));
    clear.0 = SpaceStyle::of(view.space).clear_color();
}

/// Uploads this frame's camera to the world materials, and camera^-1 * pose to each object's.
fn update_uniforms(
    view: Res<InsideView>,
    objects: Res<Objects>,
    camera: Single<&Camera, With<Camera3d>>,
    handles: Res<InsideMaterials>,
    mut materials: ResMut<Assets<InsideMaterial>>,
) {
    let style = SpaceStyle::of(view.space);
    let view_from_world = view.eye().inverse().renormalize();
    let base = InsideUniform {
        clip_from_view: camera.clip_from_view(),
        view_from_model: view_from_world.as_mat4(),
        params: Vec4::new(view.space.curvature() as f32, 0.0, style.fog, style.reach),
        sky: Vec4::new(style.sky[0], style.sky[1], style.sky[2], style.ambient),
    };
    for (handle, antipodal) in [(&handles.normal, 0.0), (&handles.antipodal, 1.0)] {
        if let Some(mut m) = materials.get_mut(handle) {
            m.u = base;
            m.u.params.y = antipodal;
        }
    }
    for o in &objects.list {
        let view_from_model = view_from_world.then(&o.pose).as_mat4();
        for (i, handle) in o.materials.iter().enumerate() {
            if let Some(mut m) = materials.get_mut(handle) {
                m.u = base;
                m.u.view_from_model = view_from_model;
                m.u.params.y = i as f32;
            }
        }
    }
}

#[cfg(test)]
mod far_point_tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn start_distance_survives_a_very_long_h3_walk() {
        // Moving the start point back by 1 each step is what walking forward 1 does to it.
        let space = Space::Hyperbolic;
        let g = Isometry::translation(space, DVec3::new(0.0, 0.0, 1.0));
        let mut start = FarPoint::new(space, space.origin());
        for n in 1..=2000 {
            start.apply(&g);
            let d = start.distance_from(space.origin());
            assert!((d - n as f64).abs() < 1e-6 * n as f64, "step {n}: {d}");
        }
    }

    #[test]
    fn start_distance_is_plain_in_s3_and_e3() {
        for space in [Space::Spherical, Space::Euclidean] {
            let g = Isometry::translation(space, DVec3::new(0.3, 0.0, 0.4));
            let mut start = FarPoint::new(space, space.origin());
            start.apply(&g);
            assert!((start.distance_from(space.origin()) - 0.5).abs() < 1e-12);
        }
    }
}

#[cfg(test)]
mod shader_validates {
    /// Parse and validate the shader with naga (what wgpu uses), with Bevy's material bind
    /// group index (3) put in for the WESL constant.
    #[test]
    fn inside_wesl_validates() {
        let src = include_str!("inside.wesl").replace("constants::MATERIAL_BIND_GROUP", "3");
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
