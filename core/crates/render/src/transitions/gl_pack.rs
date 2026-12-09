//! Pure-Rust port of 10 popular `gl-transitions` community video transitions:
//!
//! - `gl_burn` (Burn)
//! - `gl_glitch_memories` (GlitchMemories)
//! - `gl_pixelize` (pixelize)
//! - `gl_swirl` (Swirl)
//! - `gl_ripple` (ripple)
//! - `gl_dreamy_zoom` (DreamyZoom)
//! - `gl_kaleidoscope` (kaleidoscope)
//! - `gl_directional_warp` (directionalwarp)
//! - `gl_crosshatch` (crosshatch)
//! - `gl_polka_dots` (PolkaDotsCurtain)
//!
//! Every transition satisfies the Splicy transition contract: exact A at `p <= 0`, exact B at
//! `p >= 1`, continuous near both ends, deterministic, finite-safe, zero panics/unsafe.

use std::f32::consts::{PI, TAU};

use super::{Tx, bell, hash, mix, paint, smoothstep};
use crate::image::Image;

pub(crate) fn apply(id: &str, t: &Tx) -> Option<Image> {
    Some(match id {
        "gl_burn" => gl_burn(t),
        "gl_glitch_memories" => gl_glitch_memories(t),
        "gl_pixelize" => gl_pixelize(t),
        "gl_swirl" => gl_swirl(t),
        "gl_ripple" => gl_ripple(t),
        "gl_dreamy_zoom" => gl_dreamy_zoom(t),
        "gl_kaleidoscope" => gl_kaleidoscope(t),
        "gl_directional_warp" => gl_directional_warp(t),
        "gl_crosshatch" => gl_crosshatch(t),
        "gl_polka_dots" => gl_polka_dots(t),
        _ => return None,
    })
}

/// Mirror a coordinate into `[0, 1]` with a continuous triangle wave (never out of bounds).
#[inline]
fn mirror01(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.5;
    }
    let m = v.rem_euclid(2.0);
    if m <= 1.0 { m } else { 2.0 - m }
}

/// Sanitize an RGBA pixel so every channel is finite and alpha stays in `[0, 1]`.
#[inline]
fn sanitize(c: [f32; 4]) -> [f32; 4] {
    let f = |v: f32| if v.is_finite() { v } else { 0.0 };
    [f(c[0]), f(c[1]), f(c[2]), f(c[3]).clamp(0.0, 1.0)]
}

/// GL Burn: warm additive colour burn across the crossfade.
fn gl_burn(t: &Tx) -> Image {
    let p = t.p;
    let col = t.color("color");
    let env_a = p;
    let env_b = 1.0 - p;
    paint(t.w, t.h, |x, y| {
        let a = t.pa(x, y);
        let b = t.pb(x, y);
        let ba = [a[0] + col[0] * env_a, a[1] + col[1] * env_a, a[2] + col[2] * env_a, a[3]];
        let bb = [b[0] + col[0] * env_b, b[1] + col[1] * env_b, b[2] + col[2] * env_b, b[3]];
        sanitize(mix(ba, bb, p))
    })
}

/// GL Glitch Memories: block-quantized vector distortion with chromatic RGB channel split.
fn gl_glitch_memories(t: &Tx) -> Image {
    let p = t.p;
    let amt = t.frac("amount").clamp(0.0, 2.0);
    let env = bell(p) * amt;
    let cell = (t.wf.min(t.hf) / 16.0).max(2.0);
    let max_shift = t.wf.min(t.hf) * 0.08 * env;
    paint(t.w, t.h, |x, y| {
        let bx = (x / cell).floor() as i32;
        let by = (y / cell).floor() as i32;
        let rx = hash(bx, by, 17) * 2.0 - 1.0;
        let ry = hash(bx, by, 53) * 2.0 - 1.0;
        let dx = rx * max_shift;
        let dy = ry * max_shift * 0.5;
        let ca_r = t.sac(x + dx * 1.4, y + dy);
        let ca_g = t.sac(x + dx * 0.4, y - dy * 0.3);
        let ca_b = t.sac(x - dx * 1.2, y + dy * 0.6);
        let cb_r = t.sbc(x - dx * 1.2, y - dy * 0.6);
        let cb_g = t.sbc(x - dx * 0.4, y + dy * 0.3);
        let cb_b = t.sbc(x + dx * 1.4, y - dy);
        let a = [ca_r[0], ca_g[1], ca_b[2], (ca_r[3] + ca_g[3] + ca_b[3]) / 3.0];
        let b = [cb_r[0], cb_g[1], cb_b[2], (cb_r[3] + cb_g[3] + cb_b[3]) / 3.0];
        sanitize(mix(a, b, p))
    })
}

/// GL Pixelize: progressively coarsens pixel blocks toward the midpoint, then resolves into B.
fn gl_pixelize(t: &Tx) -> Image {
    let p = t.p;
    let squares = t.num("squares").clamp(2.0, 128.0);
    let s = bell(p);
    let max_block = (t.wf.min(t.hf) / squares).max(1.0);
    let block = 1.0 + s * (max_block - 1.0);
    let blend = smoothstep(1.0, 2.5, block);
    paint(t.w, t.h, |x, y| {
        let sx = ((x / block).floor() + 0.5) * block;
        let sy = ((y / block).floor() + 0.5) * block;
        let qx = x + (sx - x) * blend;
        let qy = y + (sy - y) * blend;
        sanitize(mix(t.sac(qx, qy), t.sbc(qx, qy), p))
    })
}

/// GL Swirl: radial vortex twist peaking at the midpoint.
fn gl_swirl(t: &Tx) -> Image {
    let p = t.p;
    let turns = t.num("turns").clamp(0.0, 8.0);
    let env = bell(p);
    let (wf, hf) = (t.wf.max(1.0), t.hf.max(1.0));
    let radius = 0.65_f32;
    paint(t.w, t.h, |x, y| {
        let du = x / wf - 0.5;
        let dv = y / hf - 0.5;
        let r = du.hypot(dv);
        let (su, sv) = if r < radius {
            let pct = (radius - r) / radius;
            let theta = pct * pct * turns * TAU * 1.5 * env;
            let (st, ct) = theta.sin_cos();
            (du * ct - dv * st + 0.5, du * st + dv * ct + 0.5)
        } else {
            (du + 0.5, dv + 0.5)
        };
        let qx = su * wf;
        let qy = sv * hf;
        sanitize(mix(t.sac(qx, qy), t.sbc(qx, qy), p))
    })
}

/// GL Ripple: concentric sinusoidal wave displacement radiating from the centre.
fn gl_ripple(t: &Tx) -> Image {
    let p = t.p;
    let amplitude = t.num("amplitude").clamp(0.5, 200.0);
    let speed = t.num("speed").clamp(0.5, 300.0);
    let env = bell(p);
    let (wf, hf) = (t.wf.max(1.0), t.hf.max(1.0));
    paint(t.w, t.h, |x, y| {
        let du = x / wf - 0.5;
        let dv = y / hf - 0.5;
        let dist = du.hypot(dv);
        let wave = ((p * dist * amplitude - p * speed).sin() + 0.5) / 20.0 * env;
        let ox = du * wave * wf;
        let oy = dv * wave * hf;
        let ca = t.sac(x + ox, y + oy);
        let cb = t.sbc(x - ox * 0.5, y - oy * 0.5);
        sanitize(mix(ca, cb, smoothstep(0.05, 0.95, p)))
    })
}

/// GL Dreamy Zoom: smooth rotational zoom-in on A melting into zoom-out of B.
fn gl_dreamy_zoom(t: &Tx) -> Image {
    let p = t.p;
    let rot_strength = t.num("rotation").clamp(0.0, 36.0) * 0.04;
    let scale_strength = t.num("scale").clamp(0.2, 5.0);
    let (wf, hf) = (t.wf.max(1.0), t.hf.max(1.0));
    let zoom_a = 1.0 + p * scale_strength * 0.35;
    let zoom_b = 1.0 + (1.0 - p) * scale_strength * 0.35;
    let ang_a = p * rot_strength;
    let ang_b = -(1.0 - p) * rot_strength;
    let (sa, ca_rot) = ang_a.sin_cos();
    let (sb, cb_rot) = ang_b.sin_cos();
    let inv_za = 1.0 / zoom_a;
    let inv_zb = 1.0 / zoom_b;
    paint(t.w, t.h, |x, y| {
        let du = x / wf - 0.5;
        let dv = y / hf - 0.5;
        let ua = (du * ca_rot - dv * sa) * inv_za + 0.5;
        let va = (du * sa + dv * ca_rot) * inv_za + 0.5;
        let ub = (du * cb_rot - dv * sb) * inv_zb + 0.5;
        let vb = (du * sb + dv * cb_rot) * inv_zb + 0.5;
        let a = t.sac(ua * wf, va * hf);
        let b = t.sbc(ub * wf, vb * hf);
        sanitize(mix(a, b, smoothstep(0.0, 1.0, p)))
    })
}

/// GL Kaleidoscope: iterative mirror-folded kaleidoscope blending smoothly in and out.
fn gl_kaleidoscope(t: &Tx) -> Image {
    let p = t.p;
    let speed = t.num("speed").clamp(0.0, 10.0);
    let angle = t.num("angle").clamp(0.0, 10.0);
    let power = t.num("power").clamp(0.25, 8.0);
    let w_kal = bell(p);
    let (wf, hf) = (t.wf.max(1.0), t.hf.max(1.0));
    let rot = angle * 0.45 + speed * p * PI * 0.75;
    let (sr, cr) = rot.sin_cos();
    let fold_shift = (0.28 / power.sqrt()).clamp(0.08, 0.55);
    paint(t.w, t.h, |x, y| {
        let u = x / wf;
        let v = y / hf;
        let mut ku = u - 0.5;
        let mut kv = v - 0.5;
        for _ in 0..5 {
            let nx = ku * cr - kv * sr;
            let ny = ku * sr + kv * cr;
            ku = nx.abs() - fold_shift;
            kv = ny.abs() - fold_shift;
        }
        let kx = mirror01(ku + 0.5) * wf;
        let ky = mirror01(kv + 0.5) * hf;
        let straight = mix(t.pa(x, y), t.pb(x, y), p);
        let folded = mix(t.sac(kx, ky), t.sbc(kx, ky), p);
        sanitize(mix(straight, folded, w_kal))
    })
}

/// GL Directional Warp: directional travelling wave that warps A out and B in.
fn gl_directional_warp(t: &Tx) -> Image {
    let p = t.p;
    let (dx, dy) = t.dir();
    let smooth = (t.frac("smoothness") * 0.8).clamp(0.02, 0.85);
    let (wf, hf) = (t.wf.max(1.0), t.hf.max(1.0));
    paint(t.w, t.h, |x, y| {
        let u = x / wf;
        let v = y / hf;
        // Project onto direction in [0, 1]; incoming clip enters from that side.
        let d = (u - 0.5) * dx + (v - 0.5) * dy + 0.5;
        let m = smoothstep(-smooth, 0.0, d - p * (1.0 + smooth));
        let k = 1.0 - m;
        let ua = (u - 0.5) * (1.0 - k) + 0.5;
        let va = (v - 0.5) * (1.0 - k) + 0.5;
        let ub = (u - 0.5) * k + 0.5;
        let vb = (v - 0.5) * k + 0.5;
        sanitize(mix(t.sac(ua * wf, va * hf), t.sbc(ub * wf, vb * hf), k))
    })
}

/// GL Crosshatch: radial diagonal crosshatch dissolve from the centre point.
fn gl_crosshatch(t: &Tx) -> Image {
    let p = t.p;
    let (cx, cy) = t.center();
    let threshold = t.num("threshold").clamp(0.25, 20.0);
    let fe = t.frac("fade_edge").clamp(0.02, 0.5);
    let (wf, hf) = (t.wf.max(1.0), t.hf.max(1.0));
    let (cu, cv) = (cx / wf, cy / hf);
    let max_d = cu.max(1.0 - cu).hypot(cv.max(1.0 - cv)).max(1e-4);
    let freq = 18.0 * threshold;
    let blur_px = t.wf.min(t.hf) * 0.015;
    paint(t.w, t.h, |x, y| {
        let u = x / wf;
        let v = y / hf;
        let dist = ((u - cu).hypot(v - cv) / max_d).clamp(0.0, 1.0);
        let h1 = ((u + v) * freq).sin().abs();
        let h2 = ((u - v) * freq).sin().abs();
        let hatch = (h1 * h2).clamp(0.0, 1.0);
        let field = (dist * 0.65 + hatch * 0.35).clamp(0.0, 1.0);
        let k = 1.0 - smoothstep(p * (1.0 + fe) - fe, p * (1.0 + fe), field);
        let seam = 4.0 * k * (1.0 - k);
        let off = seam * blur_px;
        let ca = if off > 0.25 {
            mix(t.sac(x + off, y + off), t.sac(x - off, y - off), 0.5)
        } else {
            t.pa(x, y)
        };
        let cb = if off > 0.25 {
            mix(t.sbc(x - off, y + off), t.sbc(x + off, y - off), 0.5)
        } else {
            t.pb(x, y)
        };
        sanitize(mix(ca, cb, k))
    })
}

/// GL Polka Dots: aspect-correct circular dots expanding outward from the centre point.
fn gl_polka_dots(t: &Tx) -> Image {
    let p = t.p;
    let (cx, cy) = t.center();
    let dots = t.num("dots").clamp(2.0, 120.0);
    let (wf, hf) = (t.wf.max(1.0), t.hf.max(1.0));
    let min_dim = wf.min(hf).max(1.0);
    let cell = min_dim / dots;
    let (cu, cv) = (cx / wf, cy / hf);
    let max_d = cu.max(1.0 - cu).hypot(cv.max(1.0 - cv)).max(1e-4);
    let aa = (1.5 / cell).clamp(0.005, 0.25);
    let r_max = 0.72_f32;
    paint(t.w, t.h, |x, y| {
        let u = x / wf;
        let v = y / hf;
        let fx = (x / cell).fract();
        let fy = (y / cell).fract();
        let cell_d = (fx - 0.5).hypot(fy - 0.5);
        let center_d = ((u - cu).hypot(v - cv) / max_d).clamp(0.0, 1.0);
        let local_p = (p * 1.6 - center_d * 0.6).clamp(0.0, 1.0);
        let radius = -aa + local_p * (r_max + 2.0 * aa);
        let k = 1.0 - smoothstep(radius - aa, radius + aa, cell_d);
        sanitize(mix(t.pa(x, y), t.pb(x, y), k))
    })
}
