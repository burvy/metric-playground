//! Evidence for the task notes (native only). F12 saves the current view. Running with
//! `METRIC_SHOTS=<dir>` steps through the presets below, saves each one, and exits.
//! `METRIC_BENCH=<seconds>` walks in circles in each space with vsync off and logs frame times
//! and the camera defect, then exits.

use std::path::PathBuf;

use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, save_to_disk},
};
use glam::{DQuat, DVec2, DVec3};
use metric_core::curved::{Isometry, Space};

use super::{
    InsideView,
    import::{self, Objects},
};
use crate::AppView;

pub fn add(app: &mut App) {
    app.add_systems(Update, f12_screenshot);
    if let Ok(dir) = std::env::var("METRIC_SHOTS") {
        app.insert_resource(ShotScript {
            dir: dir.into(),
            index: 0,
            frame: 0,
        })
        .add_systems(Update, run_script);
    }
    if let Some(seconds) = std::env::var("METRIC_BENCH")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        app.insert_resource(Bench {
            seconds,
            index: 0,
            start: None,
            frames: Vec::new(),
        })
        .add_systems(Startup, no_vsync)
        .add_systems(Update, run_bench.run_if(in_state(AppView::Inside)));
    }
}

fn no_vsync(mut window: Single<&mut Window, With<bevy::window::PrimaryWindow>>) {
    window.present_mode = bevy::window::PresentMode::AutoNoVsync;
}

#[derive(Resource)]
struct Bench {
    seconds: f64,
    index: usize,
    start: Option<f64>,
    frames: Vec<f64>,
}

/// Walks forward while turning slowly (a big circle through many tiles), for `seconds` per
/// space, then logs mean / 99th-percentile frame time and how far the pose is from an isometry.
fn run_bench(
    time: Res<Time>,
    mut bench: ResMut<Bench>,
    mut view: ResMut<InsideView>,
    mut exit: MessageWriter<AppExit>,
) {
    const SPACES: [Space; 3] = [Space::Hyperbolic, Space::Spherical, Space::Euclidean];
    let Some(&space) = SPACES.get(bench.index) else {
        exit.write(AppExit::Success);
        return;
    };
    let now = time.elapsed_secs_f64();
    let Some(start) = bench.start else {
        *view = InsideView::new(space);
        bench.start = Some(now);
        bench.frames.clear();
        return;
    };
    let dt = time.delta_secs_f64();
    // Skip the first second (world build, pipeline compile).
    if now - start > 1.0 {
        bench.frames.push(dt);
    }
    view.walker.step(DVec2::new(0.0, -1.5 * dt));
    view.walker.turn(0.1 * dt);
    if now - start > bench.seconds + 1.0 {
        let mut f = bench.frames.clone();
        f.sort_by(f64::total_cmp);
        let mean = f.iter().sum::<f64>() / f.len().max(1) as f64;
        let p99 = f.get(f.len() * 99 / 100).copied().unwrap_or(0.0);
        info!(
            "bench {space:?}: {} frames, mean {:.2} ms ({:.0} fps), p99 {:.2} ms; walked to {:.1} from start, {} snaps, defect {:.1e}, ground defect {:.1e}",
            f.len(),
            mean * 1e3,
            1.0 / mean,
            p99 * 1e3,
            view.distance_from_start(),
            view.snaps,
            view.eye().defect(),
            view.walker.ground_defect()
        );
        bench.index += 1;
        bench.start = None;
    }
}

fn f12_screenshot(mut commands: Commands, keys: Res<ButtonInput<KeyCode>>, mut n: Local<u32>) {
    if keys.just_pressed(KeyCode::F12) {
        *n += 1;
        let path = format!("inside-{:03}.png", *n);
        info!("screenshot: {path}");
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(path));
    }
}

#[derive(Resource)]
struct ShotScript {
    dir: PathBuf,
    index: usize,
    frame: u32,
}

struct Preset {
    name: &'static str,
    space: Space,
    /// Distance to walk straight ahead first (with recentring on the way).
    walk: f64,
    yaw: f64,
    pitch: f64,
    /// `Some(height)`: fly mode, hovering this far above the floor.
    fly: Option<f64>,
    /// `Some((sample index, reach, distance ahead))`: place a built-in sample whose farthest
    /// vertex is `reach` from its base centre, standing `distance` ahead (0 = under your feet).
    sample: Option<(usize, f64, f64)>,
}

const PRESETS: &[Preset] = &[
    Preset {
        name: "h3-walk",
        space: Space::Hyperbolic,
        walk: 0.0,
        yaw: 0.15,
        pitch: -0.12,
        fly: None,
        sample: None,
    },
    Preset {
        name: "h3-after-60-units",
        space: Space::Hyperbolic,
        walk: 60.0,
        yaw: 0.15,
        pitch: -0.12,
        fly: None,
        sample: None,
    },
    Preset {
        name: "h3-above",
        space: Space::Hyperbolic,
        walk: 0.0,
        yaw: 0.0,
        pitch: -1.2,
        fly: Some(1.5),
        sample: None,
    },
    Preset {
        name: "s3-walk",
        space: Space::Spherical,
        walk: 0.0,
        yaw: 0.15,
        pitch: 0.0,
        fly: None,
        sample: None,
    },
    Preset {
        name: "s3-look-up",
        space: Space::Spherical,
        walk: 0.0,
        yaw: 0.15,
        pitch: 0.6,
        fly: None,
        sample: None,
    },
    Preset {
        name: "s3-above",
        space: Space::Spherical,
        walk: 0.0,
        yaw: 0.0,
        pitch: -1.2,
        fly: Some(0.6),
        sample: None,
    },
    Preset {
        name: "s3-straight-up",
        space: Space::Spherical,
        walk: 0.0,
        yaw: 0.0,
        pitch: 1.5,
        fly: None,
        sample: None,
    },
    Preset {
        name: "h3-colonnade-small",
        space: Space::Hyperbolic,
        walk: 0.0,
        yaw: 0.0,
        pitch: 0.1,
        fly: None,
        sample: Some((1, 0.4, 0.8)),
    },
    Preset {
        name: "h3-colonnade-big",
        space: Space::Hyperbolic,
        walk: 0.0,
        yaw: 0.0,
        pitch: 0.1,
        fly: None,
        sample: Some((1, 2.5, 2.0)),
    },
    Preset {
        name: "e3-colonnade-big",
        space: Space::Euclidean,
        walk: 0.0,
        yaw: 0.0,
        pitch: 0.1,
        fly: None,
        sample: Some((1, 2.5, 2.0)),
    },
    Preset {
        name: "s3-colonnade-big",
        space: Space::Spherical,
        walk: 0.0,
        yaw: 0.0,
        pitch: 0.1,
        fly: None,
        sample: Some((1, 1.2, 1.0)),
    },
    Preset {
        name: "h3-plaza-big",
        space: Space::Hyperbolic,
        walk: 0.0,
        yaw: 0.0,
        pitch: -0.3,
        fly: Some(0.6),
        sample: Some((0, 3.0, 0.0)),
    },
    Preset {
        name: "s3-plaza-big",
        space: Space::Spherical,
        walk: 0.0,
        yaw: 0.0,
        pitch: -0.3,
        fly: Some(0.6),
        sample: Some((0, 2.0, 0.0)),
    },
    Preset {
        name: "h3-ring",
        space: Space::Hyperbolic,
        walk: 0.0,
        yaw: 0.0,
        pitch: 0.2,
        fly: None,
        sample: Some((2, 1.5, 1.8)),
    },
    Preset {
        name: "e3-walk",
        space: Space::Euclidean,
        walk: 0.0,
        yaw: 0.15,
        pitch: -0.12,
        fly: None,
        sample: None,
    },
];

fn apply(preset: &Preset, view: &mut InsideView, objects: &mut Objects, commands: &mut Commands) {
    *view = InsideView::new(preset.space);
    for o in objects.list.drain(..) {
        for e in o.entities {
            commands.entity(e).despawn();
        }
    }
    objects.poses_are_for(preset.space);
    if let Some((i, reach, ahead)) = preset.sample {
        let (name, bytes) = import::SAMPLES[i];
        let shape = import::parse_obj(bytes, [0.25, 0.55, 0.80, 1.0]).expect("sample parses");
        let size = reach / shape.max_radius();
        import::add_object(objects, view, name.into(), shape, 0.0);
        let o = objects.list.last_mut().unwrap();
        o.size = size;
        o.clamp_size(preset.space);
        o.pose = import::pose_ahead(view, ahead);
    }
    let mut left = preset.walk;
    while left > 0.0 {
        let step = left.min(0.05);
        view.walker.step(DVec2::new(0.0, -step));
        if let Some(g) = view.recenter() {
            import::recenter_objects(objects, &g);
        }
        left -= step;
    }
    view.walker.turn(preset.yaw);
    view.pitch = preset.pitch;
    if let Some(h) = preset.fly {
        let space = preset.space;
        let pose = view
            .walker
            .body()
            .then(&Isometry::translation(space, DVec3::Y * h))
            .then(&Isometry::rotation(
                space,
                DQuat::from_rotation_x(preset.pitch),
            ));
        view.fly = Some(pose);
    }
}

fn run_script(
    mut commands: Commands,
    mut script: ResMut<ShotScript>,
    mut view: ResMut<InsideView>,
    mut objects: ResMut<Objects>,
    mut next: ResMut<NextState<AppView>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(preset) = PRESETS.get(script.index) else {
        // Finally the Tab round trip: lab view, then back to the inside view.
        script.frame += 1;
        let mut shot = |name: &str| {
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(script.dir.join(name)));
        };
        match script.frame {
            1 => next.set(AppView::Lab),
            30 => shot("lab.png"),
            40 => next.set(AppView::Inside),
            70 => {
                info!(
                    "back inside: pitch {:.3}, eye {:?}",
                    view.pitch,
                    view.eye().position()
                );
                shot("back-inside.png")
            }
            80 => _ = exit.write(AppExit::Success),
            _ => {}
        }
        return;
    };
    if script.frame == 0 {
        apply(preset, &mut view, &mut objects, &mut commands);
    }
    script.frame += 1;
    // Wait for the world to build and the pipeline to compile (longer for the first shot).
    let wait = if script.index == 0 { 90 } else { 30 };
    if script.frame == wait {
        let path = script.dir.join(format!("{}.png", preset.name));
        info!("  pitch {:.3}, eye {:?}", view.pitch, view.eye().position());
        info!(
            "shot {}: {:.2} from start, {} snaps, defect {:.1e}",
            preset.name,
            view.distance_from_start(),
            view.snaps,
            view.eye().defect()
        );
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(path));
    }
    if script.frame == wait + 10 {
        script.index += 1;
        script.frame = 0;
    }
}
