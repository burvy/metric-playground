//! Imported .obj meshes: load, bend into the current space (see `subdivide.rs`), place, carry,
//! turn and resize them.
//!
//! O: open a file (native dialog; on the web, the "Open .obj" button or drop a file on the
//! page). Native: you can also drop a file on the window. P: add the next built-in sample.
//! Hold G: carry the selected object. Z/X: turn it. Mouse wheel or [ ]: resize it. N: select
//! the next object. Backspace: delete it.
//!
//! DOC: every object keeps its flat mesh, a size and a pose (an isometry). Moving and turning
//! only change the pose, which the shader applies, so they are free. Resizing changes the
//! shape itself (bending grows with size), so the mesh is rebuilt, in the background, a moment
//! after the last size change.

use std::sync::{Arc, Mutex};

use bevy::{
    camera::visibility::NoFrustumCulling,
    input::mouse::{AccumulatedMouseScroll, MouseScrollUnit},
    prelude::*,
    tasks::{AsyncComputeTaskPool, Task, futures::check_ready},
};
use glam::{DQuat, DVec3};
use metric_core::curved::{Isometry, Space};

use super::{
    InsideEntity, InsideView,
    material::{self, InsideMaterial},
    subdivide::{self, BendOptions, Bent, Shape},
};

/// Built-in samples (P), compiled in so they also work on the web and in screenshots.
pub const SAMPLES: [(&str, &[u8]); 3] = [
    ("plaza", include_bytes!("../../assets/obj/plaza.obj")),
    (
        "colonnade",
        include_bytes!("../../assets/obj/colonnade.obj"),
    ),
    ("ring", include_bytes!("../../assets/obj/ring.obj")),
];

/// Object colours (linear RGB), one per import in turn.
const PALETTE: [[f32; 4]; 5] = [
    [0.80, 0.45, 0.20, 1.0],
    [0.25, 0.55, 0.80, 1.0],
    [0.75, 0.70, 0.30, 1.0],
    [0.55, 0.30, 0.70, 1.0],
    [0.30, 0.70, 0.45, 1.0],
];

/// Seconds after the last size change before the mesh is rebuilt.
const REBUILD_DELAY: f64 = 0.15;
/// Size change per wheel notch / per second of holding [ or ].
const SIZE_STEP: f64 = 1.1;
const TURN_SPEED: f64 = 1.2;
/// H3 objects farther away than this are hidden (deep in the fog, and their pose matrices
/// grow like e^d).
const HIDE_BEYOND: f64 = 30.0;

/// DOC: the largest allowed distance from an object's base centre to its farthest vertex, in
/// curvature radii. S3: exp folds over at pi (the antipode), so stay below with a margin. H3:
/// f32 depth precision runs out around 5-6, and the fog hides it anyway. E3: anything goes.
pub fn max_reach(space: Space) -> f64 {
    match space {
        Space::Spherical => 0.9 * std::f64::consts::PI,
        Space::Hyperbolic => 4.0,
        Space::Euclidean => 20.0,
    }
}

/// Files waiting to be parsed: (name, bytes). Filled from a dialog thread, a drop, or (web) a
/// FileReader callback; drained each frame.
static INCOMING: Mutex<Vec<(String, Vec<u8>)>> = Mutex::new(Vec::new());

pub fn queue_file(name: String, bytes: Vec<u8>) {
    if let Ok(mut q) = INCOMING.lock() {
        q.push((name, bytes));
    }
}

/// One placed object.
pub struct Placed {
    pub name: String,
    pub shape: Arc<Shape>,
    /// Flat mesh units -> curvature radii.
    pub size: f64,
    /// Where its base centre stands, and which way it faces.
    pub pose: Isometry,
    /// Normal pass, plus the antipodal pass in S3.
    pub entities: Vec<Entity>,
    pub materials: Vec<Handle<InsideMaterial>>,
    /// The (space, size) of the mesh currently shown.
    built: Option<(Space, f64)>,
    building: Option<(Space, f64, Task<Bent>)>,
    size_changed_at: f64,
    pub triangles: usize,
    pub tol: f64,
}

impl Placed {
    /// Size limit from [`max_reach`], measured on the actual vertices.
    pub fn clamp_size(&mut self, space: Space) {
        let r = self.shape.max_radius().max(1e-9);
        self.size = self.size.clamp(0.02 / r, max_reach(space) / r);
    }
}

#[derive(Resource, Default)]
pub struct Objects {
    pub list: Vec<Placed>,
    pub selected: usize,
    /// Body^-1 * pose of the selected object while G is held.
    carry: Option<Isometry>,
    next_sample: usize,
    imported: usize,
    /// The space the poses belong to.
    space: Option<Space>,
    /// Last load error or event, shown in the title bar for a few seconds.
    pub message: Option<(String, f64)>,
}

impl Objects {
    /// Declares the current poses valid for `space` (used by the screenshot script, which
    /// places objects itself right after switching space).
    #[cfg(not(target_family = "wasm"))]
    pub fn poses_are_for(&mut self, space: Space) {
        self.space = Some(space);
    }

    pub fn selected(&self) -> Option<&Placed> {
        self.list.get(self.selected)
    }
}

/// Parses an .obj file (all its models, triangulated; materials ignored) into a normalized
/// [`Shape`] with one colour, or with the file's vertex colours if it has them.
pub fn parse_obj(bytes: &[u8], color: [f32; 4]) -> Result<Shape, String> {
    let opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ignore_points: true,
        ignore_lines: true,
    };
    let (models, _materials) = tobj::load_obj_buf(&mut std::io::Cursor::new(bytes), &opts, |_| {
        Err(tobj::LoadError::OpenFileFailed)
    })
    .map_err(|e| format!("not a readable .obj: {e}"))?;
    let mut shape = Shape::default();
    for m in &models {
        let mesh = &m.mesh;
        let base = shape.positions.len() as u32;
        let n = mesh.positions.len() / 3;
        for i in 0..n {
            let p = &mesh.positions[3 * i..3 * i + 3];
            shape
                .positions
                .push(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
            let c = match mesh.vertex_color.get(3 * i..3 * i + 3) {
                Some(c) => [c[0], c[1], c[2], 1.0],
                None => color,
            };
            shape.colors.push(c);
        }
        for [a, b, c] in mesh.indices.as_chunks::<3>().0 {
            shape.triangles.push([a + base, b + base, c + base]);
        }
    }
    if shape.triangles.is_empty() {
        return Err("no triangles in the file".into());
    }
    if shape.positions.iter().any(|p| !p.is_finite()) {
        return Err("the file has non-finite vertices".into());
    }
    shape
        .normalized()
        .ok_or_else(|| "the mesh has zero size".into())
}

/// The pose for a new object: on the ground, `distance` ahead of the walker, facing it.
pub fn pose_ahead(view: &InsideView, distance: f64) -> Isometry {
    let space = view.space;
    view.walker
        .body()
        .then(&Isometry::translation(
            space,
            DVec3::new(0.0, 0.0, -distance),
        ))
        .then(&Isometry::rotation(
            space,
            DQuat::from_rotation_y(std::f64::consts::PI),
        ))
        .renormalize()
}

/// Adds an object a sensible distance ahead of you.
pub fn add_object(objects: &mut Objects, view: &InsideView, name: String, shape: Shape, now: f64) {
    let mut placed = Placed {
        name,
        shape: Arc::new(shape),
        size: 1.0,
        pose: Isometry::identity(view.space),
        entities: Vec::new(),
        materials: Vec::new(),
        built: None,
        building: None,
        size_changed_at: now - REBUILD_DELAY,
        triangles: 0,
        tol: 0.0,
    };
    placed.clamp_size(view.space);
    placed.pose = pose_ahead(view, 0.5 + placed.size * placed.shape.max_radius());
    objects.list.push(placed);
    objects.selected = objects.list.len() - 1;
}

/// Native file dialog on its own thread, so the app keeps drawing.
#[cfg(not(target_family = "wasm"))]
fn open_dialog() {
    std::thread::spawn(|| {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Wavefront OBJ", &["obj", "OBJ"])
            .pick_file()
        else {
            return;
        };
        read_path(&path);
    });
}

#[cfg(not(target_family = "wasm"))]
fn read_path(path: &std::path::Path) {
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "object".into());
    match std::fs::read(path) {
        Ok(bytes) => queue_file(name, bytes),
        Err(e) => warn!("could not read {}: {e}", path.display()),
    }
}

/// O / P / drops: turn incoming files into objects.
pub fn load_objects(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    view: Res<InsideView>,
    mut objects: ResMut<Objects>,
    #[cfg(not(target_family = "wasm"))] mut drops: MessageReader<bevy::window::FileDragAndDrop>,
) {
    if keys.just_pressed(KeyCode::KeyO) {
        #[cfg(not(target_family = "wasm"))]
        open_dialog();
        #[cfg(target_family = "wasm")]
        web::click_input();
    }
    #[cfg(not(target_family = "wasm"))]
    for d in drops.read() {
        if let bevy::window::FileDragAndDrop::DroppedFile { path_buf, .. } = d {
            read_path(path_buf);
        }
    }
    let now = time.elapsed_secs_f64();
    let mut files: Vec<(String, Vec<u8>)> = INCOMING
        .lock()
        .map(|mut q| q.drain(..).collect())
        .unwrap_or_default();
    if keys.just_pressed(KeyCode::KeyP) {
        let (name, bytes) = SAMPLES[objects.next_sample % SAMPLES.len()];
        objects.next_sample += 1;
        files.push((name.into(), bytes.to_vec()));
    }
    for (name, bytes) in files {
        let color = PALETTE[objects.imported % PALETTE.len()];
        objects.imported += 1;
        match parse_obj(&bytes, color) {
            Ok(shape) => {
                info!(
                    "imported {name}: {} vertices, {} triangles",
                    shape.positions.len(),
                    shape.triangles.len()
                );
                objects.message = Some((format!("loaded {name}"), now));
                add_object(&mut objects, &view, name, shape, now);
            }
            Err(e) => {
                warn!("{name}: {e}");
                objects.message = Some((format!("{name}: {e}"), now));
            }
        }
    }
}

/// G / Z / X / wheel / [ ] / N / Backspace.
pub fn edit_objects(
    keys: Res<ButtonInput<KeyCode>>,
    scroll: Res<AccumulatedMouseScroll>,
    time: Res<Time>,
    view: Res<InsideView>,
    mut objects: ResMut<Objects>,
    mut commands: Commands,
) {
    let dt = time.delta_secs_f64();
    let now = time.elapsed_secs_f64();
    let space = view.space;
    if objects.list.is_empty() {
        objects.carry = None;
        return;
    }
    if keys.just_pressed(KeyCode::KeyN) {
        objects.selected = (objects.selected + 1) % objects.list.len();
    }
    if keys.just_pressed(KeyCode::Backspace) {
        let i = objects.selected.min(objects.list.len() - 1);
        let gone = objects.list.remove(i);
        for e in gone.entities {
            commands.entity(e).despawn();
        }
        objects.selected = i.saturating_sub(1);
        objects.carry = None;
        return;
    }
    let body = view.walker.body();
    let carry = if keys.pressed(KeyCode::KeyG) {
        match objects.carry {
            Some(rel) => Some(rel),
            None => {
                let pose = objects.list[objects.selected].pose;
                Some(body.inverse().then(&pose))
            }
        }
    } else {
        None
    };
    objects.carry = carry;
    let notches = match scroll.unit {
        MouseScrollUnit::Line => scroll.delta.y as f64,
        MouseScrollUnit::Pixel => scroll.delta.y as f64 / 40.0,
    };
    let held = (keys.pressed(KeyCode::BracketRight) as i32
        - keys.pressed(KeyCode::BracketLeft) as i32) as f64;
    let grow = notches + held * 8.0 * dt;
    let turn = (keys.pressed(KeyCode::KeyX) as i32 - keys.pressed(KeyCode::KeyZ) as i32) as f64;

    let sel = objects.selected;
    let o = &mut objects.list[sel];
    if let Some(rel) = carry {
        // DOC: carrying: the object keeps its pose relative to your body, `pose = body * rel`,
        // so it moves with you like something held in your hands, and stays on the ground.
        o.pose = body.then(&rel).renormalize();
    }
    if turn != 0.0 {
        let r = Isometry::rotation(space, DQuat::from_rotation_y(turn * TURN_SPEED * dt));
        o.pose = o.pose.then(&r).renormalize();
        if let Some(rel) = carry {
            objects.carry = Some(rel.then(&r));
        }
    }
    let o = &mut objects.list[sel];
    if grow != 0.0 {
        let before = o.size;
        o.size *= SIZE_STEP.powf(grow);
        o.clamp_size(space);
        if o.size != before {
            o.size_changed_at = now;
        }
    }
}

/// Moves every object along with a recentring move `g` (the same `pose <- g * pose` as the
/// walker gets), so the snap stays invisible.
pub fn recenter_objects(objects: &mut Objects, g: &Isometry) {
    for o in &mut objects.list {
        o.pose = g.then(&o.pose);
    }
    // A carried object's `rel = body^-1 * pose` is unchanged, since both moved by g.
}

/// After a space switch the old poses mean nothing: line the objects up ahead of the new
/// spawn point and rebuild them for the new space.
fn replace_after_space_switch(objects: &mut Objects, view: &InsideView) {
    if objects.space == Some(view.space) {
        return;
    }
    objects.space = Some(view.space);
    objects.carry = None;
    let mut ahead = 0.3;
    for o in &mut objects.list {
        o.clamp_size(view.space);
        let r = o.size * o.shape.max_radius();
        ahead += r;
        o.pose = pose_ahead(view, ahead);
        ahead += r + 0.2;
    }
}

/// Starts background rebuilds when the size or space changed, and swaps finished meshes in.
pub fn build_objects(
    time: Res<Time>,
    view: Res<InsideView>,
    mut objects: ResMut<Objects>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<InsideMaterial>>,
) {
    replace_after_space_switch(&mut objects, &view);
    let now = time.elapsed_secs_f64();
    let space = view.space;
    for o in &mut objects.list {
        let want = (space, o.size);
        // Finished?
        if let Some((s, size, task)) = &mut o.building
            && let Some(bent) = check_ready(task)
        {
            let (s, size) = (*s, *size);
            o.building = None;
            if s == space {
                o.triangles = bent.triangles;
                o.tol = bent.tol;
                let mesh = meshes.add(material::to_mesh(bent.mesh));
                for e in o.entities.drain(..) {
                    commands.entity(e).despawn();
                }
                let passes = if space == Space::Spherical { 2 } else { 1 };
                while o.materials.len() < passes {
                    o.materials.push(materials.add(InsideMaterial::default()));
                }
                for m in &o.materials[..passes] {
                    o.entities.push(
                        commands
                            .spawn((
                                Mesh3d(mesh.clone()),
                                MeshMaterial3d(m.clone()),
                                NoFrustumCulling,
                                InsideEntity,
                                ObjectEntity,
                            ))
                            .id(),
                    );
                }
                o.built = Some((s, size));
            }
        }
        let stale = o.built != Some(want);
        let settled = now - o.size_changed_at >= REBUILD_DELAY;
        let already = o
            .building
            .as_ref()
            .is_some_and(|(s, size, _)| (*s, *size) == want);
        if stale && settled && !already && o.building.is_none() {
            let shape = o.shape.clone();
            let size = o.size;
            let task = AsyncComputeTaskPool::get().spawn(async move {
                subdivide::bend(space, &shape, size, &BendOptions::default())
            });
            o.building = Some((space, size, task));
        }
    }
}

/// Marks the entities of imported objects, so rebuilding the world leaves them alone.
#[derive(Component)]
pub struct ObjectEntity;

/// Hides far-away H3 objects and drops any whose pose has overflowed.
pub fn cull_objects(
    view: Res<InsideView>,
    mut objects: ResMut<Objects>,
    mut vis: Query<&mut Visibility, With<ObjectEntity>>,
    mut commands: Commands,
) {
    let here = view.eye().position();
    let space = view.space;
    let mut lost = Vec::new();
    for (i, o) in objects.list.iter().enumerate() {
        let m = o.pose.matrix();
        if !m.is_finite() {
            lost.push(i);
            continue;
        }
        let near =
            space != Space::Hyperbolic || space.distance(here, o.pose.position()) < HIDE_BEYOND;
        let want = if near {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        for e in &o.entities {
            if let Ok(mut v) = vis.get_mut(*e)
                && *v != want
            {
                *v = want;
            }
        }
    }
    for i in lost.into_iter().rev() {
        let gone = objects.list.remove(i);
        warn!("{} drifted out of f64 range and was removed", gone.name);
        for e in gone.entities {
            commands.entity(e).despawn();
        }
        objects.selected = objects.selected.min(objects.list.len().saturating_sub(1));
    }
}

#[cfg(target_family = "wasm")]
pub mod web {
    //! DOC: on the web, a file picker may only open from the browser's own click handler (the
    //! "user activation" rule); Bevy reads keys later, outside that handler. So the page gets
    //! a small "Open .obj" button whose click opens a hidden `<input type=file>`, and the
    //! whole page accepts dropped files.

    use wasm_bindgen::{JsCast, closure::Closure};
    use web_sys::{DragEvent, Event, File, FileReader, HtmlElement, HtmlInputElement};

    const INPUT_ID: &str = "metric-obj-input";

    fn read_file(file: File) {
        let Ok(reader) = FileReader::new() else {
            return;
        };
        let name = file.name();
        let name = name
            .strip_suffix(".obj")
            .or_else(|| name.strip_suffix(".OBJ"))
            .unwrap_or(&name)
            .to_string();
        let r = reader.clone();
        let onload = Closure::<dyn FnMut()>::new(move || {
            if let Ok(buf) = r.result() {
                let bytes = js_sys::Uint8Array::new(&buf).to_vec();
                super::queue_file(name.clone(), bytes);
            }
        });
        reader.set_onload(Some(onload.as_ref().unchecked_ref()));
        onload.forget();
        let _ = reader.read_as_array_buffer(&file);
    }

    /// Adds the button, the hidden input and the drop handlers to the page.
    pub fn install() {
        let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
            return;
        };
        let Some(body) = doc.body() else { return };
        let Ok(input) = doc.create_element("input") else {
            return;
        };
        let Ok(input) = input.dyn_into::<HtmlInputElement>() else {
            return;
        };
        input.set_type("file");
        input.set_accept(".obj");
        input.set_id(INPUT_ID);
        let _ = input.style().set_property("display", "none");
        let inp = input.clone();
        let onchange = Closure::<dyn FnMut()>::new(move || {
            if let Some(files) = inp.files() {
                for i in 0..files.length() {
                    if let Some(f) = files.get(i) {
                        read_file(f);
                    }
                }
            }
            inp.set_value("");
        });
        input.set_onchange(Some(onchange.as_ref().unchecked_ref()));
        onchange.forget();
        let _ = body.append_child(&input);

        if let Ok(button) = doc.create_element("button")
            && let Ok(button) = button.dyn_into::<HtmlElement>()
        {
            button.set_inner_text("Open .obj");
            let style = button.style();
            for (k, v) in [
                ("position", "fixed"),
                ("top", "8px"),
                ("right", "8px"),
                ("z-index", "10"),
                ("font", "14px sans-serif"),
                ("padding", "4px 10px"),
            ] {
                let _ = style.set_property(k, v);
            }
            let inp = input.clone();
            let onclick = Closure::<dyn FnMut()>::new(move || inp.click());
            button.set_onclick(Some(onclick.as_ref().unchecked_ref()));
            onclick.forget();
            let _ = body.append_child(&button);
        }

        let ondragover = Closure::<dyn FnMut(Event)>::new(|e: Event| e.prevent_default());
        body.set_ondragover(Some(ondragover.as_ref().unchecked_ref()));
        ondragover.forget();
        let ondrop = Closure::<dyn FnMut(DragEvent)>::new(|e: DragEvent| {
            e.prevent_default();
            if let Some(files) = e.data_transfer().and_then(|d| d.files()) {
                for i in 0..files.length() {
                    if let Some(f) = files.get(i) {
                        read_file(f);
                    }
                }
            }
        });
        body.set_ondrop(Some(ondrop.as_ref().unchecked_ref()));
        ondrop.forget();
    }

    /// O on the web: try the input directly (works where the browser still counts the key
    /// press as user activation; otherwise use the button).
    pub fn click_input() {
        if let Some(input) = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id(INPUT_ID))
            .and_then(|e| e.dyn_into::<HtmlInputElement>().ok())
        {
            input.click();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_parse() {
        for (name, bytes) in SAMPLES {
            let s = parse_obj(bytes, [1.0; 4]).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(s.triangles.len() >= 12, "{name}");
            let r = s.max_radius();
            assert!(r > 0.5 && r < 1.25, "{name}: {r}");
        }
    }

    #[test]
    fn quads_and_garbage() {
        let quad = b"v 0 0 0\nv 1 0 0\nv 1 0 1\nv 0 0 1\nf 1 2 3 4\n";
        assert_eq!(parse_obj(quad, [1.0; 4]).unwrap().triangles.len(), 2);
        assert!(parse_obj(b"hello", [1.0; 4]).is_err());
        assert!(parse_obj(b"v 0 0 0\nv 0 0 0\nv 0 0 0\nf 1 2 3\n", [1.0; 4]).is_err());
    }

    #[test]
    fn size_clamp_uses_the_farthest_vertex() {
        for (_, bytes) in SAMPLES {
            let shape = Arc::new(parse_obj(bytes, [1.0; 4]).unwrap());
            for space in Space::ALL {
                let mut p = Placed {
                    name: String::new(),
                    shape: shape.clone(),
                    size: 1e3,
                    pose: Isometry::identity(space),
                    entities: Vec::new(),
                    materials: Vec::new(),
                    built: None,
                    building: None,
                    size_changed_at: 0.0,
                    triangles: 0,
                    tol: 0.0,
                };
                p.clamp_size(space);
                let reach = p.size * shape.max_radius();
                assert!((reach - max_reach(space)).abs() < 1e-9, "{space:?}");
            }
        }
    }
}
