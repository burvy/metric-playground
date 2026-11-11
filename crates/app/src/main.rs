//! metric playground. Two views, Tab switches between them:
//! - the inside view (default): walk around inside H3, S3 or E3 (see `inside`);
//! - the lab: an orbit camera and a grid for R^3.

mod inside;

use bevy::{
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    prelude::*,
};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "metric playground".into(),
                // On the web, draw into the page's <canvas id="bevy"> and follow its size.
                canvas: Some("#bevy".into()),
                fit_canvas_to_parent: true,
                ..default()
            }),
            ..default()
        }))
        .init_state::<AppView>()
        .add_plugins(inside::InsidePlugin)
        .init_resource::<OrbitCamera>()
        // PreStartup, so the camera exists when the first view's OnEnter runs.
        .add_systems(PreStartup, spawn_camera)
        .add_systems(Update, switch_view)
        .add_systems(
            Update,
            (update_orbit, draw_reference_frame)
                .chain()
                .run_if(in_state(AppView::Lab)),
        )
        .add_systems(OnEnter(AppView::Lab), reset_title)
        .run();
}

/// Which view is showing.
#[derive(States, Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppView {
    /// First-person, inside a curved space.
    #[default]
    Inside,
    /// Orbit camera over a flat grid.
    Lab,
}

fn switch_view(
    keys: Res<ButtonInput<KeyCode>>,
    view: Res<State<AppView>>,
    mut next: ResMut<NextState<AppView>>,
) {
    if keys.just_pressed(KeyCode::Tab) {
        next.set(match view.get() {
            AppView::Inside => AppView::Lab,
            AppView::Lab => AppView::Inside,
        });
    }
}

fn reset_title(mut window: Single<&mut Window, With<bevy::window::PrimaryWindow>>) {
    window.title = "metric playground | lab | Tab: inside view".into();
}

#[derive(Component)]
struct MainCamera;

fn spawn_camera(mut commands: Commands) {
    commands.spawn((Camera3d::default(), Camera::default(), MainCamera));
}

/// The camera is at:
/// `target + distance * (cos(yaw) cos(pitch), sin(pitch), sin(yaw) cos(pitch))`
/// It looks at `target`, Y is upwards
/// Pitch is locked to +/- FRAC_PI_2
#[derive(Resource)]
struct OrbitCamera {
    target: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

const MIN_PITCH: f32 = -1.5;
const MAX_PITCH: f32 = 1.5;
const MIN_DISTANCE: f32 = 2.0;
const MAX_DISTANCE: f32 = 60.0;

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: FRAC_PI_4,
            pitch: FRAC_PI_4 * 0.7,
            distance: 12.0,
        }
    }
}

/// Radians per pixel of mouse drag.
const ROTATE_SPEED: f32 = 0.005;
/// Fraction of distance zoomed per scroll step.
const ZOOM_SPEED: f32 = 0.1;

/// Left-drag orbits, scroll zooms, zoom multiplies distance
/// Each scroll step feels the same no matter the distance
fn update_orbit(
    mut camera: Single<&mut Transform, With<MainCamera>>,
    mut orbit: ResMut<OrbitCamera>,
    buttons: Res<ButtonInput<MouseButton>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    mouse_scroll: Res<AccumulatedMouseScroll>,
) {
    if buttons.pressed(MouseButton::Left) {
        orbit.yaw -= mouse_motion.delta.x * ROTATE_SPEED;
        orbit.pitch =
            (orbit.pitch + mouse_motion.delta.y * ROTATE_SPEED).clamp(MIN_PITCH, MAX_PITCH);
    }
    orbit.distance = (orbit.distance * (1.0 - mouse_scroll.delta.y * ZOOM_SPEED))
        .clamp(MIN_DISTANCE, MAX_DISTANCE);

    let (sin_yaw, cos_yaw) = orbit.yaw.sin_cos();
    let (sin_pitch, cos_pitch) = orbit.pitch.sin_cos();
    let offset = Vec3::new(cos_yaw * cos_pitch, sin_pitch, sin_yaw * cos_pitch);
    **camera = Transform::from_translation(orbit.target + offset * orbit.distance)
        .looking_at(orbit.target, Vec3::Y);
}

/// 10x10 grid of cells and unit length axis arrows
fn draw_reference_frame(mut gizmos: Gizmos) {
    // `grid` draws in XY, so you have to rotate it -FRAC_PI_2 to draw on XZ (ground)
    gizmos.grid(
        Isometry3d::new(Vec3::ZERO, Quat::from_rotation_x(-FRAC_PI_2)),
        UVec2::splat(10),
        Vec2::splat(1.0),
        LinearRgba::gray(0.4),
    );
    gizmos.axes(Transform::IDENTITY, 1.0);
}
