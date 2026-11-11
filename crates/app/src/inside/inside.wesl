// The inside view: draws a mesh whose vertices are points of S3, H3 or E3 (as R^4 vectors),
// seen from a camera at the origin. Mirrors `shader_math.rs` line for line (tested there
// against the f64 maths in metric-core); change both together.
//
// Bevy 0.20 shaders are WESL: the material bind group is `constants::MATERIAL_BIND_GROUP`
// (the `#{...}` form in older docs no longer parses).

struct InsideUniform {
    // Ordinary perspective matrix (Bevy's infinite reverse-Z), from Camera::clip_from_view().
    clip_from_view: mat4x4<f32>,
    // DOC: camera^-1 * model placement, computed in f64 on the CPU each frame. For the tiled
    // world the placement is the identity; per-object placements (imported meshes, 016) just
    // use their own material with View * M_obj here.
    view_from_model: mat4x4<f32>,
    // x: curvature k (+1, 0, -1); y: 1 for the S3 antipodal pass; z: fog distance;
    // w: headlight reach L (distance where the light is at half strength).
    params: vec4<f32>,
    // rgb: sky / fog colour (linear); a: ambient light.
    sky: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> u: InsideUniform;

const PI: f32 = 3.14159265358979;

struct VertexIn {
    @location(0) point: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ray_point: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
}

fn inner_k(a: vec4<f32>, b: vec4<f32>, k: f32) -> f32 {
    return dot(a.xyz, b.xyz) + k * a.w * b.w;
}

// Distance from the eye to the model point in direction v (v: any positive multiple of it).
fn ray_distance(v: vec4<f32>, k: f32) -> f32 {
    let r = length(v.xyz);
    if k > 0.0 {
        return atan2(r, v.w);
    } else if k < 0.0 {
        // DOC: f32 limit: r/w -> 1 far away, and the cancellation makes the depth error grow
        // like e^{2d} (about 1e-3 at d = 5, 0.1 at d = 6.5). Fog hides that range.
        return atanh(min(r / v.w, 1.0 - 1e-7));
    }
    return r / v.w;
}

fn antipodal() -> bool {
    return u.params.y > 0.5;
}

@vertex
fn vertex(in: VertexIn) -> VertexOut {
    let k = u.params.x;
    var q = u.view_from_model * in.point;
    let n = u.view_from_model * in.normal;
    var offset = 0.0;
    // DOC: the S3 antipodal pass. Light from a point at distance theta also reaches the eye the
    // long way round the sphere, arriving from direction -q.xyz after travelling 2*pi - theta. So in
    // S3 every mesh is drawn twice; this pass draws -q at distance pi + ray_distance(-q).
    if antipodal() {
        q = -q;
        offset = PI;
    }
    let d = ray_distance(q, k) + offset;
    // DOC: the s-scale. The screen position depends only on the direction of q.xyz, so any
    // positive per-vertex scale draws the same triangle. s = D / |q.xyz| puts the vertex at
    // its true distance, so near-plane clipping happens in true distance. Without it, S3
    // objects near the antipode (|q.xyz| = sin theta -> 0) would be clipped away. The ray_point is
    // scaled by the same s, which keeps the per-pixel depth exact.
    let r = length(q.xyz);
    var s = 1.0;
    if r > 1e-6 {
        s = d / r;
    }
    var out: VertexOut;
    out.clip = u.clip_from_view * vec4(q.xyz * s, 1.0);
    out.ray_point = q * s;
    out.normal = n;
    out.color = in.color;
    return out;
}

struct FragmentOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

fn sn(t: f32, k: f32) -> f32 {
    if k > 0.0 {
        return sin(t);
    } else if k < 0.0 {
        return sinh(t);
    }
    return t;
}

fn normalize_point(v: vec4<f32>, k: f32) -> vec4<f32> {
    if k == 0.0 {
        return v / v.w;
    }
    return v / sqrt(abs(inner_k(v, v, k)));
}

fn tangent_at(p: vec4<f32>, v: vec4<f32>, k: f32) -> vec4<f32> {
    if k == 0.0 {
        return vec4(v.xyz, 0.0);
    }
    return v - p * (inner_k(p, v, k) / k);
}

// Inverse-sphere-area falloff 1/sn(D)^2, softened to 1 at the lamp.
fn falloff(d: f32, k: f32, l: f32) -> f32 {
    let a = sn(l, k) * sn(l, k);
    let b = sn(d, k) * sn(d, k);
    return a / (a + b);
}

// Fog by true distance, 1 - exp(-(D/f)^2): clear up close, then closing in fast, so the edge of
// a finite world (and H3's far f32 range) disappears without fogging the near field.
fn fog_amount(d: f32, f: f32) -> f32 {
    let x = d / f;
    return 1.0 - exp(-x * x);
}

@fragment
fn fragment(in: VertexOut) -> FragmentOut {
    let k = u.params.x;
    var sign = 1.0;
    var offset = 0.0;
    if antipodal() {
        sign = -1.0;
        offset = PI;
    }
    // DOC: per-pixel depth. The interpolated ray_point is a positive multiple of the true
    // surface point on this pixel's ray, so ray_distance gives the exact distance D. It is
    // stored as 1 / (1 + D): 1 at the eye and 0 at infinity, which matches Bevy's reverse-Z
    // depth buffer (GreaterEqual) and needs no far distance. S3's long-way images
    // (D >= pi) land behind the direct ones (D <= pi) in the same buffer.
    let d = ray_distance(in.ray_point, k) + offset;

    // DOC: lighting, done in the curved space: a lamp at the eye. p is the true surface point
    // (flipped back in the antipodal pass), n the interpolated normal (never flipped) made tangent at p, and
    // o - p*p.w the direction from p toward the eye (tangent at p in all three spaces).
    // Two-sided Lambert times the curved falloff, then ambient, then fog by true distance.
    let p = normalize_point(in.ray_point, k) * sign;
    let n = tangent_at(p, in.normal, k);
    let to_eye = vec4(0.0, 0.0, 0.0, 1.0) - p * p.w;
    let nn = sqrt(max(inner_k(n, n, k), 1e-12));
    let ne = sqrt(max(inner_k(to_eye, to_eye, k), 1e-12));
    let lambert = abs(inner_k(n, to_eye, k)) / (nn * ne);
    let light = u.sky.a + (1.0 - u.sky.a) * lambert * falloff(d, k, u.params.w);
    let fog = fog_amount(d, u.params.z);

    var out: FragmentOut;
    out.color = vec4(mix(in.color.rgb * light, u.sky.rgb, fog), 1.0);
    out.depth = 1.0 / (1.0 + d);
    return out;
}
