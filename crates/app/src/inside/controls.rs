//! Keyboard and mouse for the inside view.
//!
//! Click: capture the mouse (Esc releases; dragging with the left button also looks around).
//! WASD: walk, Shift: faster. Arrow keys: turn and look. 1/2/3: E3/H3/S3. F: fly mode, where
//! E/Q go up/down and the mouse turns freely. R: back to the start.

use bevy::{
    input::mouse::AccumulatedMouseMotion,
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};
use glam::{DQuat, DVec2, DVec3};
use metric_core::curved::{Isometry, Space};

use super::{InsideView, import::Objects};

/// Radians per pixel of mouse movement.
const LOOK_SPEED: f64 = 0.0025;
/// Radians per second for the arrow keys.
const KEY_TURN_SPEED: f64 = 1.5;
/// Walking speed in curvature radii per second (E3: in tile-edge-sized units).
const WALK_SPEED: f64 = 0.8;
const FAST: f64 = 3.0;
/// Pitch stays a bit short of straight up/down.
const MAX_PITCH: f64 = 1.5;

pub fn release(cursor: &mut CursorOptions) {
    cursor.grab_mode = CursorGrabMode::None;
    cursor.visible = true;
}

pub fn grab_cursor(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cursor: Single<&mut CursorOptions, With<PrimaryWindow>>,
) {
    if buttons.just_pressed(MouseButton::Left) {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
    if keys.just_pressed(KeyCode::Escape) {
        release(&mut cursor);
    }
}

pub fn switch_space(keys: Res<ButtonInput<KeyCode>>, mut view: ResMut<InsideView>) {
    let pick = [
        (KeyCode::Digit1, Space::Euclidean),
        (KeyCode::Digit2, Space::Hyperbolic),
        (KeyCode::Digit3, Space::Spherical),
    ];
    for (key, space) in pick {
        if keys.just_pressed(key) && view.space != space {
            *view = InsideView::new(space);
        }
    }
    if keys.just_pressed(KeyCode::KeyR) {
        *view = InsideView::new(view.space);
    }
    if keys.just_pressed(KeyCode::KeyF) {
        view.fly = match view.fly {
            None => Some(view.eye()),
            Some(_) => None,
        };
    }
}

/// Mouse and keys move the camera. Walking goes through the [`Walker`](metric_core::curved::Walker)
/// (feet stay on the floor); flying composes small moves onto the eye pose:
/// `pose <- pose * turn * step`, renormalized every frame so rounding never builds up.
pub fn move_camera(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    cursor: Single<&CursorOptions, With<PrimaryWindow>>,
    mut view: ResMut<InsideView>,
) {
    let dt = time.delta_secs_f64();
    let looking = cursor.grab_mode != CursorGrabMode::None || buttons.pressed(MouseButton::Left);
    let mouse = if looking {
        motion.delta.as_dvec2() * LOOK_SPEED
    } else {
        DVec2::ZERO
    };
    let axis =
        |neg: KeyCode, pos: KeyCode| (keys.pressed(pos) as i32 - keys.pressed(neg) as i32) as f64;
    let yaw = -mouse.x + axis(KeyCode::ArrowRight, KeyCode::ArrowLeft) * KEY_TURN_SPEED * dt;
    let pitch = -mouse.y + axis(KeyCode::ArrowDown, KeyCode::ArrowUp) * KEY_TURN_SPEED * dt;
    let fast = if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight) {
        FAST
    } else {
        1.0
    };
    let speed = WALK_SPEED * fast * dt;
    let right = axis(KeyCode::KeyA, KeyCode::KeyD);
    let back = axis(KeyCode::KeyW, KeyCode::KeyS);
    let up = axis(KeyCode::KeyQ, KeyCode::KeyE);
    let space = view.space;

    if let Some(pose) = view.fly {
        let turn = Isometry::rotation(
            space,
            DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(pitch),
        );
        let mut v = DVec3::new(right, up, back);
        if v != DVec3::ZERO {
            v = v.normalize() * speed;
        }
        let step = Isometry::translation(space, v);
        view.fly = Some(pose.then(&turn).then(&step).renormalize());
    } else {
        view.pitch = (view.pitch + pitch).clamp(-MAX_PITCH, MAX_PITCH);
        view.walker.turn(yaw);
        let mut v = DVec2::new(right, back);
        if v != DVec2::ZERO {
            v = v.normalize() * speed;
            view.walker.step(v);
        }
    }
}

/// A one-line status in the window title (the app has no UI/text features yet).
pub fn show_status(
    time: Res<Time>,
    view: Res<InsideView>,
    objects: Res<Objects>,
    mut window: Single<&mut Window, With<PrimaryWindow>>,
    mut last: Local<f64>,
    mut fps: Local<f64>,
) {
    let dt = time.delta_secs_f64();
    if dt > 0.0 {
        *fps = if *fps == 0.0 {
            1.0 / dt
        } else {
            0.95 * *fps + 0.05 / dt
        };
    }
    let now = time.elapsed_secs_f64();
    if now - *last < 0.25 {
        return;
    }
    *last = now;
    let name = match view.space {
        Space::Euclidean => "E3 flat",
        Space::Hyperbolic => "H3 hyperbolic",
        Space::Spherical => "S3 spherical",
    };
    let name = format!("{name}, floor {{4,{}}}", view.tiling.q);
    let mode = if view.fly.is_some() { "fly" } else { "walk" };
    let obj = match (&objects.message, objects.selected()) {
        (Some((msg, at)), _) if now - at < 4.0 => format!(" * {msg}"),
        (_, Some(o)) => format!(
            " * {} [{}/{}] size {:.2} reach {:.2} ({}k tris)",
            o.name,
            objects.selected + 1,
            objects.list.len(),
            o.size,
            o.size * o.shape.max_radius(),
            o.triangles / 1000
        ),
        _ => String::new(),
    };
    window.title = format!(
        "{name} * {mode} * {:.2} from start * {} snaps * defect {:.0e} * {:.0} fps{obj}  |  click+mouse, WASD, 1/2/3, F fly, R reset, O open .obj, P sample, G carry, Z/X turn, wheel size, N next, Bksp delete, Tab lab",
        view.distance_from_start(),
        view.snaps,
        view.eye().defect(),
        *fps,
    );
}
