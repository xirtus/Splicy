// Splicy Studio 4-Pass Physical Analog Composite Signal Pipeline (WGSL).
//
// Models a true physical NTSC 3.58 MHz (YIQ) / PAL 4.43 MHz (YUV with (-1)^y V-alternation)
// composite video path across 4 non-aliasing compute passes:
//   Pass 1 (pass1_encode_yiq_pal): Pre-encode RGB lateral split -> sRGB -> YIQ / PAL YUV
//   Pass 2 (pass2_signal_corrupt): 14.3 MHz asymmetric FIR, dot crawl, Y/C crosstalk,
//                                  color-burst phase / hue drift, resonant voltage folding
//   Pass 3 (pass3_loose_sync_decode): Loose H/V-sync PLL + YIQ/PAL -> sRGB -> linear RGBA
//   Pass 4 (pass4_echo_rescan): Temporal affine rescan feedback & echo with soft-knee limiter

struct AnalogParams {
    width: u32,
    height: u32,
    standard: u32,   // 0 = NTSC 3.58 MHz (YIQ), 1 = PAL 4.43 MHz (YUV)
    pass_flags: u32, // bit 0 = has_history, bit 1 = mix_from_dst

    bandwidth_14mhz: f32,
    dot_crawl: f32,
    yc_crosstalk: f32,
    chroma_bleed: f32,

    burst_phase_deg: f32,
    hue_drift: f32,
    rgb_split_px: f32,
    voltage_fold: f32,

    fold_resonance: f32,
    loose_sync: f32,
    echo_decay: f32,
    rescan_feedback: f32,

    rescan_zoom: f32,
    rescan_rotate_rad: f32,
    time_sec: f32,
    mix: f32,
};

@group(0) @binding(0) var<uniform> u: AnalogParams;
@group(0) @binding(1) var<storage, read> buf_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> buf_hist: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> buf_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> buf_hist_out: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const FLAG_HAS_HISTORY: u32 = 1u;
const FLAG_MIX_FROM_DST: u32 = 2u;

fn finite_or(v: f32, fallback: f32) -> f32 {
    return select(fallback, v, v >= -1e20 && v <= 1e20);
}

fn sanitize_pixel(p: vec4<f32>) -> vec4<f32> {
    let a = clamp(finite_or(p.a, 0.0), 0.0, 1.0);
    return vec4<f32>(
        max(finite_or(p.r, 0.0), 0.0),
        max(finite_or(p.g, 0.0), 0.0),
        max(finite_or(p.b, 0.0), 0.0),
        a,
    );
}

fn linear_to_srgb_ch(v: f32) -> f32 {
    let c = max(v, 0.0);
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear_ch(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn straight_srgb_of(p: vec4<f32>) -> vec4<f32> {
    let a = clamp(finite_or(p.a, 0.0), 0.0, 1.0);
    if (a <= 1e-6) {
        return vec4<f32>(0.0, 0.0, 0.0, a);
    }
    let lr = finite_or(p.r / a, 0.0);
    let lg = finite_or(p.g / a, 0.0);
    let lb = finite_or(p.b / a, 0.0);
    return vec4<f32>(
        linear_to_srgb_ch(lr),
        linear_to_srgb_ch(lg),
        linear_to_srgb_ch(lb),
        a,
    );
}

fn premul_linear_from_srgb(srgb: vec3<f32>, alpha: f32) -> vec4<f32> {
    let a = clamp(finite_or(alpha, 0.0), 0.0, 1.0);
    let r = srgb_to_linear_ch(finite_or(srgb.r, 0.0));
    let g = srgb_to_linear_ch(finite_or(srgb.g, 0.0));
    let b = srgb_to_linear_ch(finite_or(srgb.b, 0.0));
    return vec4<f32>(r * a, g * a, b * a, a);
}

fn get_in(x: u32, y: u32) -> vec4<f32> {
    let cx = min(x, u.width - 1u);
    let cy = min(y, u.height - 1u);
    return buf_in[cy * u.width + cx];
}

fn sample_in_bilinear_clamped(x: f32, y: f32) -> vec4<f32> {
    let w_m1 = max(f32(u.width) - 1.0, 0.0);
    let h_m1 = max(f32(u.height) - 1.0, 0.0);
    let fx = clamp(x - 0.5, 0.0, w_m1);
    let fy = clamp(y - 0.5, 0.0, h_m1);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = get_in(x0, y0);
    let b = get_in(x1, y0);
    let c = get_in(x0, y1);
    let d = get_in(x1, y1);
    return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

fn sample_ycc_bilinear(x: f32, y: f32) -> vec4<f32> {
    let w_m1 = max(f32(u.width) - 1.0, 0.0);
    let h_m1 = max(f32(u.height) - 1.0, 0.0);
    let fx = clamp(x, 0.0, w_m1);
    let fy = clamp(y, 0.0, h_m1);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = get_in(x0, y0);
    let b = get_in(x1, y0);
    let c = get_in(x0, y1);
    let d = get_in(x1, y1);
    return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

fn sample_hist_bilinear_clamped(x: f32, y: f32) -> vec4<f32> {
    let w_m1 = max(f32(u.width) - 1.0, 0.0);
    let h_m1 = max(f32(u.height) - 1.0, 0.0);
    let fx = clamp(x - 0.5, 0.0, w_m1);
    let fy = clamp(y - 0.5, 0.0, h_m1);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.width - 1u);
    let y1 = min(y0 + 1u, u.height - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = buf_hist[y0 * u.width + x0];
    let b = buf_hist[y0 * u.width + x1];
    let c = buf_hist[y1 * u.width + x0];
    let d = buf_hist[y1 * u.width + x1];
    return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

fn rgb_to_yiq_pal(rgb: vec3<f32>, y: u32) -> vec3<f32> {
    let lum = 0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b;
    if (u.standard == 1u) {
        let v_sign = select(-1.0, 1.0, (y & 1u) == 0u);
        let uc = -0.14713 * rgb.r - 0.28886 * rgb.g + 0.436 * rgb.b;
        let vc = (0.615 * rgb.r - 0.51499 * rgb.g - 0.10001 * rgb.b) * v_sign;
        return vec3<f32>(lum, uc, vc);
    }
    let ic = 0.5957 * rgb.r - 0.2744 * rgb.g - 0.3213 * rgb.b;
    let qc = 0.2115 * rgb.r - 0.5226 * rgb.g + 0.3111 * rgb.b;
    return vec3<f32>(lum, ic, qc);
}

fn yiq_pal_to_rgb(ycc: vec3<f32>, y: u32) -> vec3<f32> {
    let lum = ycc.x;
    if (u.standard == 1u) {
        let v_sign = select(-1.0, 1.0, (y & 1u) == 0u);
        let uc = ycc.y;
        let vc = ycc.z * v_sign;
        return vec3<f32>(
            lum + 1.13983 * vc,
            lum - 0.39465 * uc - 0.58060 * vc,
            lum + 2.03211 * uc,
        );
    }
    let ic = ycc.y;
    let qc = ycc.z;
    return vec3<f32>(
        lum + 0.9563 * ic + 0.6210 * qc,
        lum - 0.2721 * ic - 0.6474 * qc,
        lum - 1.1070 * ic + 1.7046 * qc,
    );
}

fn wavefold_resonant(v: f32, gain: f32, resonance: f32) -> f32 {
    let x = v * gain * 0.5 + 0.5;
    let tri = abs((x - floor(x)) * 2.0 - 1.0) * 2.0 - 1.0;
    let ring = 0.15 * resonance * sin(v * gain * PI);
    return clamp(tri + ring, -1.5, 1.5);
}

fn soft_knee_limit(v: f32) -> f32 {
    let fv = finite_or(v, 0.0);
    let pos = max(fv, 0.0);
    if (pos <= 0.85) {
        return pos;
    }
    return min(0.85 + (pos - 0.85) / (1.0 + (pos - 0.85) * 2.0), 4.0);
}

// ---------------------------------------------------------------------------
// Pass 1: Pre-encode RGB lateral gun convergence split -> sRGB -> YIQ / PAL
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn pass1_encode_yiq_pal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let split = clamp(finite_or(u.rgb_split_px, 0.0), 0.0, 32.0);
    let cx = f32(gid.x) + 0.5;
    let cy = f32(gid.y) + 0.5;
    let g_px = buf_in[idx];
    var r_px = g_px;
    var b_px = g_px;
    if (split > 1e-5) {
        r_px = sample_in_bilinear_clamped(cx + split, cy);
        b_px = sample_in_bilinear_clamped(cx - split, cy);
    }
    let a = clamp(finite_or(g_px.a, 0.0), 0.0, 1.0);
    let r_srgb = straight_srgb_of(r_px).r;
    let g_srgb = straight_srgb_of(g_px).g;
    let b_srgb = straight_srgb_of(b_px).b;
    let enc = rgb_to_yiq_pal(vec3<f32>(r_srgb, g_srgb, b_srgb), gid.y);
    buf_out[idx] = vec4<f32>(enc, a);
}

// ---------------------------------------------------------------------------
// Pass 2: 14.3 MHz asymmetric FIR, dot crawl, Y/C crosstalk, burst/hue, fold
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn pass2_signal_corrupt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let x = i32(gid.x);
    let y = gid.y;
    let w_i = i32(u.width);
    let idx = y * u.width + gid.x;

    let bw = clamp(finite_or(u.bandwidth_14mhz, 0.75), 0.05, 1.0);
    let dot_crawl = clamp(finite_or(u.dot_crawl, 0.0), 0.0, 1.0);
    let crosstalk = clamp(finite_or(u.yc_crosstalk, 0.0), 0.0, 1.0);
    let bleed = clamp(finite_or(u.chroma_bleed, 0.0), 0.0, 1.0);
    let burst_rad = radians(finite_or(u.burst_phase_deg, 0.0));
    let hue_drift = clamp(finite_or(u.hue_drift, 0.0), 0.0, 1.0);
    let fold = clamp(finite_or(u.voltage_fold, 0.0), 0.0, 1.0);
    let fold_res = clamp(finite_or(u.fold_resonance, 0.0), 0.0, 1.0);
    let t = finite_or(u.time_sec, 0.0);

    let luma_sigma = (1.0 - bw) * 1.3;
    let chroma_sigma = (1.0 - bw) * 3.0 + bleed * 3.5;

    let f_sc = select(
        TAU * (3.579545 / 14.31818),
        TAU * (4.433619 / 14.31818),
        u.standard == 1u,
    );
    let line_phase = select(
        f32(y) * 1.57079632679,
        f32(y) * 0.78539816339,
        u.standard == 1u,
    );
    var pal_err = 0.0;
    if (u.standard == 1u) {
        pal_err = select(-hue_drift * 0.12, hue_drift * 0.12, (y & 1u) == 0u);
    }
    let phase = burst_rad + hue_drift * 0.85 * sin(f32(y) * 0.08 + t * 2.5) + pal_err;
    let sin_p = sin(phase);
    let cos_p = cos(phase);

    var y_acc = 0.0;
    var y_w = 0.0;
    var c1_acc = 0.0;
    var c2_acc = 0.0;
    var c_w = 0.0;

    let row_base = y * u.width;
    for (var k: i32 = -5; k <= 5; k = k + 1) {
        let sx = u32(clamp(x + k, 0, w_i - 1));
        let tap = buf_in[row_base + sx];
        let d = abs(f32(k));
        let wy = select(
            select(0.0, 1.0, k == 0),
            exp(-(d * d) / (2.0 * luma_sigma * luma_sigma)),
            luma_sigma > 0.05,
        );
        let wc = select(
            select(0.0, 1.0, k == 0),
            exp(-(d * d) / (2.0 * chroma_sigma * chroma_sigma)),
            chroma_sigma > 0.05,
        );
        y_acc = y_acc + tap.x * wy;
        y_w = y_w + wy;
        c1_acc = c1_acc + tap.y * wc;
        c2_acc = c2_acc + tap.z * wc;
        c_w = c_w + wc;
    }

    var y_val = y_acc / max(y_w, 1e-6);
    let c1_f = c1_acc / max(c_w, 1e-6);
    let c2_f = c2_acc / max(c_w, 1e-6);

    let sc_angle = f32(gid.x) * f_sc + line_phase + t * 18.0;
    let sc_sin = sin(sc_angle);
    let sc_cos = cos(sc_angle);
    y_val = y_val + dot_crawl * 0.28 * (c1_f * sc_sin + c2_f * sc_cos);

    let xp = u32(min(x + 1, w_i - 1));
    let xm = u32(max(x - 1, 0));
    let dy_dx = buf_in[row_base + xp].x - buf_in[row_base + xm].x;
    let c1_xt = c1_f + crosstalk * 0.40 * dy_dx * sc_sin;
    let c2_xt = c2_f + crosstalk * 0.40 * dy_dx * sc_cos;

    var c1_rot = c1_xt * cos_p - c2_xt * sin_p;
    var c2_rot = c1_xt * sin_p + c2_xt * cos_p;

    if (fold > 0.0) {
        let gain = 1.0 + fold_res * 3.5 + fold * 2.5;
        let yf = wavefold_resonant(y_val, gain, fold_res) * 0.5 + 0.5;
        let c1f = wavefold_resonant(c1_rot, gain, fold_res) * 0.6;
        let c2f = wavefold_resonant(c2_rot, gain, fold_res) * 0.6;
        y_val = y_val + (yf - y_val) * fold;
        c1_rot = c1_rot + (c1f - c1_rot) * fold;
        c2_rot = c2_rot + (c2f - c2_rot) * fold;
    }

    buf_out[idx] = vec4<f32>(y_val, c1_rot, c2_rot, buf_in[idx].w);
}

// ---------------------------------------------------------------------------
// Pass 3: Loose H/V-sync PLL decode & YIQ/PAL -> sRGB -> linear RGBA
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn pass3_loose_sync_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let loose = clamp(finite_or(u.loose_sync, 0.0), 0.0, 1.0);
    let t = finite_or(u.time_sec, 0.0);

    var ycc = buf_in[idx];
    if (loose > 0.0) {
        let v_droop = loose * 0.04 * f32(u.height) * sin(t * 2.3 + 0.4);
        let h_jitter = loose * (
            sin(f32(gid.y) * 0.17 + t * 11.0) * 6.0 +
            sin(f32(gid.y) * 0.043 - t * 3.7) * 10.0
        );
        ycc = sample_ycc_bilinear(f32(gid.x) + h_jitter, f32(gid.y) + v_droop);
    }

    let srgb = yiq_pal_to_rgb(ycc.xyz, gid.y);
    let px = premul_linear_from_srgb(srgb, ycc.w);
    buf_out[idx] = sanitize_pixel(px);
}

// ---------------------------------------------------------------------------
// Pass 4: Temporal frame echo & affine rescan feedback loop + mix
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn pass4_echo_rescan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    var decoded = buf_in[idx];

    if ((u.pass_flags & FLAG_HAS_HISTORY) != 0u) {
        let decay = clamp(finite_or(u.echo_decay, 0.0), 0.0, 0.98);
        let feedback = clamp(finite_or(u.rescan_feedback, 0.0), 0.0, 0.95);
        let gain = decay * feedback;
        if (gain > 1e-6) {
            let zoom = max(clamp(finite_or(u.rescan_zoom, 1.0), 0.85, 1.15), 0.05);
            let max_rot = radians(15.0);
            let rot = clamp(finite_or(u.rescan_rotate_rad, 0.0), -max_rot, max_rot);
            let sin_r = sin(-rot);
            let cos_r = cos(-rot);
            let inv_zoom = 1.0 / zoom;
            let cx = f32(u.width) * 0.5;
            let cy = f32(u.height) * 0.5;
            let dx = (f32(gid.x) + 0.5) - cx;
            let dy = (f32(gid.y) + 0.5) - cy;
            let sx = cx + (dx * cos_r - dy * sin_r) * inv_zoom;
            let sy = cy + (dx * sin_r + dy * cos_r) * inv_zoom;
            let h_px = sample_hist_bilinear_clamped(sx, sy);
            decoded = vec4<f32>(
                soft_knee_limit(decoded.r + h_px.r * gain),
                soft_knee_limit(decoded.g + h_px.g * gain),
                soft_knee_limit(decoded.b + h_px.b * gain),
                clamp(max(decoded.a, h_px.a * gain), 0.0, 1.0),
            );
        }
    }

    decoded = sanitize_pixel(decoded);
    buf_hist_out[idx] = decoded;

    if ((u.pass_flags & FLAG_MIX_FROM_DST) != 0u) {
        let orig = sanitize_pixel(buf_out[idx]);
        let m = clamp(finite_or(u.mix, 1.0), 0.0, 1.0);
        let blended = mix(orig, decoded, m);
        buf_out[idx] = vec4<f32>(blended.rgb, clamp(blended.a, 0.0, 1.0));
    } else {
        buf_out[idx] = decoded;
    }
}
