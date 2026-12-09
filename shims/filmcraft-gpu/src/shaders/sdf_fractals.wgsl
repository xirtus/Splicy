// Splicy Studio Real-Time 3D SDF Fractal Raymarching & Psychedelic Feedback Compute Shader
// (WGSL — runs natively on Metal, Vulkan, and DirectX 12).
//
// Operates on linear-light RGBA f32 frames (`vec4<f32>` per pixel).
// Implements 6 iconic 2009-2015 3D SDF fractal worlds with seamless crossfade morphing,
// audio-reactive Inigo Quilez orbit-trap cosine palettes, volumetric glow, distance fog,
// and Pass 2 MilkDrop / Resolume ping-pong feedback with UV zoom, rotation, and RGB split.

struct SdfParams {
    width: u32,
    height: u32,
    time: f32,
    world_a: u32,
    world_b: u32,
    morph: f32,
    fold_scale: f32,
    camera_speed: f32,
    bass: f32,
    mid: f32,
    high: f32,
    beat_pulse: f32,
    orbit_shift: f32,
    feedback_amount: f32,
    feedback_zoom: f32,
    feedback_rot: f32,
    palette_id: u32,
    has_prev: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> u: SdfParams;
@group(0) @binding(1) var<storage, read> prev_frame: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

const TAU: f32 = 6.28318530718;

fn rot2(p: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}

fn glsl_mod_f(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

fn glsl_mod3(x: vec3<f32>, y: vec3<f32>) -> vec3<f32> {
    return x - y * floor(x / y);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / max(k, 1e-5);
    return min(a, b) - h * h * k * 0.25;
}

fn sd_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// World 0: Mandelbulb (power 8.0 + bass * 2.0, spherical folding + orbit trap)
fn sdf_mandelbulb(p: vec3<f32>) -> vec2<f32> {
    var z = p;
    var dr = 1.0;
    var r = 0.0;
    var trap = 10.0;
    let power = 8.0 + u.bass * 2.0;

    for (var i: i32 = 0; i < 7; i = i + 1) {
        r = length(z);
        if (r > 2.5) {
            break;
        }
        let inv_r = 1.0 / max(r, 1e-5);
        var theta = acos(clamp(z.z * inv_r, -1.0, 1.0));
        var phi = atan2(z.y, z.x);
        dr = pow(max(r, 1e-5), power - 1.0) * power * dr + 1.0;

        let zr = pow(max(r, 1e-5), power);
        theta = theta * power + u.mid * 0.25;
        phi = phi * power + u.time * 0.15;

        let st = sin(theta);
        z = zr * vec3<f32>(st * cos(phi), st * sin(phi), cos(theta)) + p;
        trap = min(trap, length(z.xz));
    }

    let dist = 0.5 * log(max(r, 1e-5)) * r / max(dr, 1e-5);
    return vec2<f32>(dist, clamp(trap, 0.0, 2.0));
}

// World 1: Mandelbox / Kalibox (box-fold + sphere-fold sci-fi cathedral)
fn sdf_mandelbox(p: vec3<f32>) -> vec2<f32> {
    let q = p * 1.4;
    var z = q;
    var dr = 1.0;
    var trap = 10.0;
    let scale = -(2.05 + 0.25 * clamp(u.fold_scale, 0.5, 2.5) + 0.12 * u.bass);
    let min_r2 = 0.25;
    let fixed_r2 = 1.0;

    for (var i: i32 = 0; i < 8; i = i + 1) {
        // Box fold
        z = clamp(z, vec3<f32>(-1.0), vec3<f32>(1.0)) * 2.0 - z;
        // Sphere fold
        let r2 = dot(z, z);
        if (r2 < min_r2) {
            let temp = fixed_r2 / min_r2;
            z = z * temp;
            dr = dr * temp;
        } else if (r2 < fixed_r2) {
            let temp = fixed_r2 / max(r2, 1e-5);
            z = z * temp;
            dr = dr * temp;
        }
        z = z * scale + q;
        dr = dr * abs(scale) + 1.0;
        trap = min(trap, length(z) * 0.25);
    }

    let dist = (length(z) - 1.5) / max(abs(dr) * 1.4, 1e-5);
    return vec2<f32>(dist, clamp(trap, 0.0, 2.0));
}

// World 2: KIFS (3D Kaleidoscopic Iterated Function System — tetrahedron/octahedron space folding)
fn sdf_kifs(p: vec3<f32>) -> vec2<f32> {
    var z = p;
    var dr = 1.0;
    var trap = 10.0;
    let scale = 1.85 + 0.15 * clamp(u.fold_scale, 0.5, 2.5);
    let a1 = 0.35 + u.time * 0.18 + u.mid * 0.2;
    let a2 = 0.52 - u.time * 0.13 + u.high * 0.15;
    let offset = vec3<f32>(1.0, 0.85, 0.65) * (scale - 1.0);

    for (var i: i32 = 0; i < 8; i = i + 1) {
        z = abs(z);
        if (z.x - z.y < 0.0) {
            z = vec3<f32>(z.y, z.x, z.z);
        }
        if (z.x - z.z < 0.0) {
            z = vec3<f32>(z.z, z.y, z.x);
        }
        if (z.y - z.z < 0.0) {
            z = vec3<f32>(z.x, z.z, z.y);
        }
        let rxz = rot2(vec2<f32>(z.x, z.z), a1);
        z = vec3<f32>(rxz.x, z.y, rxz.y);
        let ryz = rot2(vec2<f32>(z.y, z.z), a2);
        z = vec3<f32>(z.x, ryz.x, ryz.y);

        z = z * scale - offset;
        dr = dr * scale;
        trap = min(trap, dot(z, z));
    }

    let dist = (length(z) - 1.0) / max(dr, 1e-5);
    return vec2<f32>(dist, clamp(sqrt(max(trap, 0.0)) * 0.5, 0.0, 2.0));
}

// World 3: Menger Sponge (infinite fractal lattice)
fn sdf_menger(p: vec3<f32>) -> vec2<f32> {
    let rep = 3.2 + 0.3 * clamp(u.fold_scale, 0.5, 2.5);
    let q = glsl_mod3(p + vec3<f32>(rep * 0.5), vec3<f32>(rep)) - vec3<f32>(rep * 0.5);
    var d = sd_box(q, vec3<f32>(1.0));
    var s = 1.0;
    var trap = 10.0;

    for (var i: i32 = 0; i < 4; i = i + 1) {
        let a = glsl_mod3(q * s, vec3<f32>(2.0)) - vec3<f32>(1.0);
        s = s * 3.0;
        let r = abs(vec3<f32>(1.0) - 3.0 * abs(a));
        let da = max(r.x, r.y);
        let db = max(r.y, r.z);
        let dc = max(r.z, r.x);
        let c = (min(da, min(db, dc)) - 1.0) / s;
        if (c > d) {
            d = c;
            trap = min(trap, length(r) * 0.35);
        }
    }

    return vec2<f32>(d, clamp(trap, 0.0, 2.0));
}

// World 4: Apollonian / Kleinian Gasket (hyperbolic nested-sphere lattice)
fn sdf_apollonian(p: vec3<f32>) -> vec2<f32> {
    var z = p;
    var s = 1.0;
    var trap = 10.0;
    let k_scale = 1.15 + 0.15 * clamp(u.fold_scale, 0.5, 2.5) + u.bass * 0.12;

    for (var i: i32 = 0; i < 7; i = i + 1) {
        z = vec3<f32>(-1.0) + 2.0 * fract(0.5 * z + vec3<f32>(0.5));
        let r2 = dot(z, z);
        let k = k_scale / max(r2, 0.08);
        z = z * k;
        s = s * k;
        trap = min(trap, r2);
    }

    let dist = 0.25 * abs(z.y) / max(s, 1e-5);
    return vec2<f32>(dist, clamp(sqrt(max(trap, 0.0)), 0.0, 2.0));
}

// World 5: Domain-Repetition Liquid Chrome Tunnel (mod repetition + smin blending)
fn sdf_liquid_tunnel(p: vec3<f32>) -> vec2<f32> {
    let twist = p.z * (0.25 + 0.1 * u.mid) + u.time * 0.35;
    let rxy = rot2(p.xy, twist);
    let q = vec3<f32>(rxy.x, rxy.y, p.z);

    let angle = atan2(q.y, q.x);
    let wall_wave = 0.14 * sin(q.z * 2.5 + u.time * 1.5) * cos(angle * 4.0);
    let tunnel = 1.35 - length(q.xy) + wall_wave;

    let cell = glsl_mod3(q + vec3<f32>(0.9), vec3<f32>(1.8)) - vec3<f32>(0.9);
    let orb = length(cell) - (0.30 + 0.08 * u.bass);

    let ring_r = abs(length(q.xy) - 1.05) - 0.08;
    let ring_z = abs(glsl_mod_f(q.z + 0.75, 1.5) - 0.75) - 0.08;
    let rib = max(ring_r, ring_z);

    let d1 = smin(tunnel, orb, 0.35);
    let dist = smin(d1, rib, 0.25);
    let trap = clamp(0.5 + 0.5 * sin(q.z * 1.5 + length(cell) * 3.0), 0.0, 1.5);
    return vec2<f32>(dist, trap);
}

fn eval_world(world_id: u32, p: vec3<f32>) -> vec2<f32> {
    switch world_id {
        case 0u: { return sdf_mandelbulb(p); }
        case 1u: { return sdf_mandelbox(p); }
        case 2u: { return sdf_kifs(p); }
        case 3u: { return sdf_menger(p); }
        case 4u: { return sdf_apollonian(p); }
        case 5u: { return sdf_liquid_tunnel(p); }
        default: { return sdf_mandelbulb(p); }
    }
}

// __SDF_MAP_BEGIN__
fn map(p: vec3<f32>) -> vec2<f32> {
    let a = eval_world(u.world_a, p);
    if (u.morph > 0.001 && u.world_a != u.world_b) {
        let b = eval_world(u.world_b, p);
        return mix(a, b, clamp(u.morph, 0.0, 1.0));
    }
    return a;
}
// __SDF_MAP_END__

fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = 0.002;
    let k0 = vec3<f32>(1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0, 1.0);
    let k2 = vec3<f32>(-1.0, 1.0, -1.0);
    let k3 = vec3<f32>(1.0, 1.0, 1.0);
    let n = k0 * map(p + k0 * e).x
          + k1 * map(p + k1 * e).x
          + k2 * map(p + k2 * e).x
          + k3 * map(p + k3 * e).x;
    return normalize(n + vec3<f32>(1e-6));
}

// Inigo Quilez cosine palette
fn iq_palette(t: f32, palette_id: u32) -> vec3<f32> {
    var a = vec3<f32>(0.50, 0.50, 0.50);
    var b = vec3<f32>(0.50, 0.50, 0.50);
    var c = vec3<f32>(1.00, 1.00, 1.00);
    var d = vec3<f32>(0.00, 0.33, 0.67);

    switch palette_id % 6u {
        // 0: Cyberpunk Neon Magenta / Cyan
        case 0u: {
            a = vec3<f32>(0.45, 0.25, 0.55);
            b = vec3<f32>(0.55, 0.45, 0.45);
            c = vec3<f32>(1.00, 1.00, 1.00);
            d = vec3<f32>(0.80, 0.20, 0.45);
        }
        // 1: Acid Psychedelic Rainbow
        case 1u: {
            a = vec3<f32>(0.50, 0.50, 0.50);
            b = vec3<f32>(0.50, 0.50, 0.50);
            c = vec3<f32>(1.00, 1.00, 1.00);
            d = vec3<f32>(0.00, 0.33, 0.67);
        }
        // 2: Molten Gold / Crimson
        case 2u: {
            a = vec3<f32>(0.55, 0.22, 0.12);
            b = vec3<f32>(0.45, 0.38, 0.25);
            c = vec3<f32>(1.00, 0.85, 0.60);
            d = vec3<f32>(0.00, 0.15, 0.35);
        }
        // 3: Liquid Chrome Ice
        case 3u: {
            a = vec3<f32>(0.52, 0.58, 0.68);
            b = vec3<f32>(0.38, 0.42, 0.48);
            c = vec3<f32>(1.00, 1.00, 1.00);
            d = vec3<f32>(0.55, 0.62, 0.72);
        }
        // 4: Deep Ultraviolet / Emerald
        case 4u: {
            a = vec3<f32>(0.25, 0.45, 0.50);
            b = vec3<f32>(0.45, 0.55, 0.50);
            c = vec3<f32>(1.00, 1.00, 0.80);
            d = vec3<f32>(0.65, 0.15, 0.40);
        }
        // 5: Synthwave Sunset
        default: {
            a = vec3<f32>(0.55, 0.30, 0.50);
            b = vec3<f32>(0.45, 0.35, 0.45);
            c = vec3<f32>(1.00, 0.90, 0.80);
            d = vec3<f32>(0.10, 0.45, 0.75);
        }
    }

    return clamp(a + b * cos(TAU * (c * t + d)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_prev_bilinear(uv: vec2<f32>) -> vec3<f32> {
    let w_f = f32(u.width);
    let h_f = f32(u.height);
    let fx = clamp(uv.x, 0.0, 1.0) * (w_f - 1.0);
    let fy = clamp(uv.y, 0.0, 1.0) * (h_f - 1.0);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let c00 = prev_frame[y0 * u.width + x0].rgb;
    let c10 = prev_frame[y0 * u.width + x1].rgb;
    let c01 = prev_frame[y1 * u.width + x0].rgb;
    let c11 = prev_frame[y1 * u.width + x1].rgb;

    let top = mix(c00, c10, tx);
    let bot = mix(c01, c11, tx);
    return mix(top, bot, ty);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let w_f = f32(u.width);
    let h_f = f32(u.height);
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(w_f, h_f);
    let aspect = w_f / max(h_f, 1.0);
    let p_screen = vec2<f32>((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0);

    // Camera rig: smooth orbit / fly-through driven by time * camera_speed
    let t_cam = u.time * u.camera_speed;
    let cam_dist = 2.65 - 0.18 * u.bass - 0.10 * u.beat_pulse;
    var ro = vec3<f32>(sin(t_cam * 0.45) * cam_dist, sin(t_cam * 0.31) * 0.65, cos(t_cam * 0.45) * cam_dist);
    var ta = vec3<f32>(0.0, 0.0, 0.0);

    // For infinite tunnel (world 5), fly forward along Z
    if (u.world_a == 5u && (u.morph <= 0.001 || u.world_b == 5u)) {
        ro = vec3<f32>(sin(t_cam * 0.7) * 0.25, cos(t_cam * 0.5) * 0.25, t_cam * 1.4);
        ta = ro + vec3<f32>(sin(t_cam * 0.4) * 0.2, cos(t_cam * 0.35) * 0.2, 2.0);
    }

    let cw = normalize(ta - ro);
    let cu = normalize(cross(cw, vec3<f32>(0.0, 1.0, 0.0)));
    let cv = cross(cu, cw);
    let rd = normalize(cu * p_screen.x + cv * p_screen.y + cw * 1.6);

    // Pass 1: 3D SDF Raymarching + Volumetric Glow
    var total_t = 0.0;
    var hit = false;
    var orbit_trap = 0.0;
    var glow = 0.0;
    var steps_taken = 0.0;
    let max_dist = 20.0;

    for (var i: i32 = 0; i < 72; i = i + 1) {
        let pos = ro + rd * total_t;
        let res = map(pos);
        let d = res.x;
        orbit_trap = res.y;
        glow = glow + exp(-abs(d) * 5.5) * 0.022;
        steps_taken = f32(i);
        if (d < 0.002) {
            hit = true;
            break;
        }
        total_t = total_t + max(d * 0.85, 0.002);
        if (total_t > max_dist) {
            break;
        }
    }

    let pal_t = orbit_trap * 0.75 + u.orbit_shift + u.time * 0.08 + u.mid * 0.25;
    let glow_col = iq_palette(pal_t + 0.35 + u.high * 0.2, u.palette_id);
    let bg_col = iq_palette(uv.y * 0.35 + u.orbit_shift + 0.6, u.palette_id) * 0.08;

    var col = bg_col;
    if (hit) {
        let pos = ro + rd * total_t;
        let n = calc_normal(pos);
        let light_dir = normalize(vec3<f32>(0.6, 0.8, 0.5));
        let diff = max(dot(n, light_dir), 0.0);
        let half_v = normalize(light_dir - rd);
        let spec = pow(max(dot(n, half_v), 0.0), 28.0);
        let fresnel = pow(clamp(1.0 - max(dot(n, -rd), 0.0), 0.0, 1.0), 3.0);
        let ao = clamp(1.0 - steps_taken / 72.0, 0.15, 1.0);

        let base_col = iq_palette(pal_t, u.palette_id);
        let rim_col = iq_palette(pal_t + 0.5, u.palette_id);
        col = base_col * (0.22 + 0.85 * diff) * ao
            + rim_col * fresnel * (0.55 + 0.45 * u.high)
            + vec3<f32>(1.0, 0.96, 0.92) * spec * (0.45 + 0.35 * u.beat_pulse);

        // Exponential distance fog
        let fog = exp(-total_t * 0.12);
        col = mix(bg_col, col, fog);
    }

    // Add volumetric glow boosted by beat_pulse & bass
    col = col + glow_col * glow * (0.55 + 0.5 * u.beat_pulse + 0.35 * u.bass);

    // Soft tone mapping to [0, 1]
    col = col / (vec3<f32>(1.0) + col * 0.45);
    col = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));

    // Pass 2: MilkDrop / Resolume Ping-Pong Feedback (UV zoom + rotation + RGB chromatic split)
    if (u.feedback_amount > 0.001 && u.has_prev != 0u) {
        let centered = uv - vec2<f32>(0.5);
        let zoomed = centered / max(u.feedback_zoom, 0.1);
        let rotated = rot2(zoomed, u.feedback_rot);
        let fb_uv = rotated + vec2<f32>(0.5);

        let split = 0.0035 + 0.006 * u.high + 0.004 * u.beat_pulse;
        let dir = normalize(centered + vec2<f32>(1e-4, 0.0));
        let prev_r = sample_prev_bilinear(fb_uv + dir * split).r;
        let prev_g = sample_prev_bilinear(fb_uv).g;
        let prev_b = sample_prev_bilinear(fb_uv - dir * split).b;
        let prev_rgb = vec3<f32>(prev_r, prev_g, prev_b);

        let fb_amt = clamp(u.feedback_amount, 0.0, 0.96);
        col = clamp(mix(col, prev_rgb * 0.985, fb_amt), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let out_idx = gid.y * u.width + gid.x;
    dst[out_idx] = vec4<f32>(col, 1.0);
}
