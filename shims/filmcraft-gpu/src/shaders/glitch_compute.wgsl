// Splicy Studio Video Interlace, Sync Disrupt & Digital Databending Compute Shaders (WGSL).
//
// Operates on premultiplied linear-light RGBA f32 frames (`vec4<f32>` per pixel).
// Entrypoints for GpuOp codes 13, 14, 16, 17, 18, 19:
//   - cs_video_interlace   (op 13)
//   - cs_line_sync_disrupt (op 14)
//   - cs_pixel_sort        (op 16 — bounded span <= 512 O(K log K) heapsort per span)
//   - cs_address_scramble  (op 17)
//   - cs_datamosh          (op 18 — macroblock SAD motion estimation + advection + fb_corrupt)
//   - cs_feedback_rescan   (op 19 — standalone Pass 4 affine rescan feedback)

struct Params {
    width: u32,
    height: u32,
    op: u32,
    mode: u32,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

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

fn blend_pixel(orig: vec4<f32>, fx: vec4<f32>, mix_amt: f32) -> vec4<f32> {
    let o = sanitize_pixel(orig);
    let s = sanitize_pixel(fx);
    let res = mix(o, s, mix_amt);
    return vec4<f32>(res.rgb, clamp(res.a, 0.0, 1.0));
}

fn luma709(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

fn smoothstep_f(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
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

// Emulated 64-bit integer arithmetic (`vec2<u32>(lo, hi)`) so `hash01` matches CPU bit-for-bit.
fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 0xFFFFu;
    let a1 = a.x >> 16u;
    let b0 = b.x & 0xFFFFu;
    let b1 = b.x >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi_carry = (mid >> 16u) + (p01 >> 16u) + (p10 >> 16u) + p11;
    let hi = hi_carry + a.x * b.y + a.y * b.x;
    return vec2<u32>(lo, hi);
}

fn u64_shr(v: vec2<u32>, k: u32) -> vec2<u32> {
    if (k == 0u) {
        return v;
    }
    if (k >= 32u) {
        return vec2<u32>(v.y >> (k - 32u), 0u);
    }
    return vec2<u32>((v.x >> k) | (v.y << (32u - k)), v.y >> k);
}

fn i32_to_u64(v: i32) -> vec2<u32> {
    let lo = bitcast<u32>(v);
    let hi = select(0u, 0xFFFFFFFFu, v < 0);
    return vec2<u32>(lo, hi);
}

fn hash01_u64(x: i32, y: i32, z: i32, seed_lo: u32, seed_hi: u32) -> f32 {
    let kx = vec2<u32>(0x7F4A7C15u, 0x9E3779B9u);
    let ky = vec2<u32>(0x27D4EB4Fu, 0xC2B2AE3Du);
    let kz = vec2<u32>(0x9E3779F9u, 0x165667B1u);
    let ks = vec2<u32>(0x165667C5u, 0x27D4EB2Fu);
    let m1 = vec2<u32>(0x1CE4E5B9u, 0xBF58476Du);
    let m2 = vec2<u32>(0x133111EBu, 0x94D049BBu);

    var h = u64_mul(i32_to_u64(x), kx)
          ^ u64_mul(i32_to_u64(y), ky)
          ^ u64_mul(i32_to_u64(z), kz)
          ^ u64_mul(vec2<u32>(seed_lo, seed_hi), ks);
    h = h ^ u64_shr(h, 31u);
    h = u64_mul(h, m1);
    h = h ^ u64_shr(h, 29u);
    h = u64_mul(h, m2);
    h = h ^ u64_shr(h, 32u);
    let top24 = h.y >> 8u;
    return f32(top24) / 16777216.0;
}

fn get_a(x: i32, y: i32) -> vec4<f32> {
    let cx = u32(clamp(x, 0, i32(u.width) - 1));
    let cy = u32(clamp(y, 0, i32(u.height) - 1));
    return src_a[cy * u.width + cx];
}

fn get_b(x: i32, y: i32) -> vec4<f32> {
    let cx = u32(clamp(x, 0, i32(u.width) - 1));
    let cy = u32(clamp(y, 0, i32(u.height) - 1));
    return src_b[cy * u.width + cx];
}

fn sample_a_bilinear(x: f32, y: f32) -> vec4<f32> {
    let fx = clamp(x - 0.5, 0.0, max(f32(u.width) - 1.0, 0.0));
    let fy = clamp(y - 0.5, 0.0, max(f32(u.height) - 1.0, 0.0));
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = get_a(x0, y0);
    let b = get_a(x0 + 1, y0);
    let c = get_a(x0, y0 + 1);
    let d = get_a(x0 + 1, y0 + 1);
    return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

fn sample_b_bilinear(x: f32, y: f32) -> vec4<f32> {
    let fx = clamp(x - 0.5, 0.0, max(f32(u.width) - 1.0, 0.0));
    let fy = clamp(y - 0.5, 0.0, max(f32(u.height) - 1.0, 0.0));
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = get_b(x0, y0);
    let b = get_b(x0 + 1, y0);
    let c = get_b(x0, y0 + 1);
    let d = get_b(x0 + 1, y0 + 1);
    return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

fn rem_euclid_f(a: f32, b: f32) -> f32 {
    return a - floor(a / b) * b;
}

fn rem_euclid_i(a: i32, b: i32) -> i32 {
    let r = a % b;
    return select(r, r + b, r < 0);
}

// ---------------------------------------------------------------------------
// Op 13: Video Interlace
// ---------------------------------------------------------------------------
fn sample_second_field(x: i32, y: i32, synthetic_dx: f32, has_second: bool) -> vec4<f32> {
    if (has_second) {
        return get_b(x, y);
    }
    if (abs(synthetic_dx) <= 1e-5) {
        return get_a(x, y);
    }
    return sample_a_bilinear(f32(x) + 0.5 + synthetic_dx, f32(y) + 0.5);
}

@compute @workgroup_size(16, 16, 1)
fn cs_video_interlace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let a_px = src_a[idx];
    let mix_amt = clamp(finite_or(u.p3, 1.0), 0.0, 1.0);
    let comb = clamp(finite_or(u.p0, 0.0), 0.0, 1.0);
    let skip_prob = clamp(finite_or(u.p1, 0.0), 0.0, 1.0);
    let has_second = u.c1 > 0.5;

    if (mix_amt <= 0.0 || (!has_second && comb <= 0.0 && skip_prob <= 0.0)) {
        dst[idx] = a_px;
        return;
    }

    let mode = u.mode & 0xFu;
    let top_first = ((u.mode >> 4u) & 1u) != 0u;
    let line_h = clamp((u.mode >> 8u) & 0xFFu, 1u, 16u);
    let frame_idx = u32(max(u.c0, 0.0));
    let t = finite_or(u.p2, 0.0);
    let synthetic_dx = comb * 4.0 * sin(t * TAU * 30.0 + f32(frame_idx) * 1.1 + 0.45);

    let band = gid.y / line_h;
    let odd_band = (band & 1u) == 1u;
    let parity = (frame_idx & 1u) == 1u;
    var use_second = odd_band != (!top_first);
    if (mode == 1u) {
        use_second = use_second != parity;
    }

    let skip_line = skip_prob > 0.0 && hash01_u64(i32(band), i32(frame_idx), 0x517CC1B7, 19u, 0u) < skip_prob;
    if (skip_line) {
        let blank = vec4<f32>(0.0, 0.0, 0.0, clamp(a_px.a, 0.0, 1.0));
        dst[idx] = blend_pixel(a_px, blank, mix_amt);
        return;
    }

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let b_px = sample_second_field(ix, iy, synthetic_dx, has_second);
    var out_px = select(a_px, b_px, use_second);

    if (mode == 2u) {
        let diff = abs(luma709(a_px.rgb) - luma709(b_px.rgb));
        let tooth_gate = smoothstep_f(0.05, 0.15, diff);
        if (tooth_gate > 0.0 && comb > 0.0) {
            let sign_v = select(-1.0, 1.0, odd_band);
            let shift = sign_v * comb * 8.0 * tooth_gate;
            var comb_px = sample_a_bilinear(f32(ix) + 0.5 + shift, f32(iy) + 0.5);
            if (use_second) {
                if (has_second) {
                    comb_px = sample_b_bilinear(f32(ix) + 0.5 + shift, f32(iy) + 0.5);
                } else {
                    comb_px = sample_a_bilinear(f32(ix) + 0.5 + synthetic_dx + shift, f32(iy) + 0.5);
                }
            }
            out_px = blend_pixel(out_px, comb_px, tooth_gate);
        }
    }

    dst[idx] = blend_pixel(a_px, out_px, mix_amt);
}

// ---------------------------------------------------------------------------
// Op 14: Line & Sync Disrupt
// ---------------------------------------------------------------------------
fn quantize_channel(v: f32, bit_crush_bits: u32, posterize_levels: u32) -> f32 {
    var out = clamp(v, 0.0, 1.0);
    if (bit_crush_bits < 8u) {
        let steps = f32((1u << clamp(bit_crush_bits, 1u, 7u)) - 1u);
        out = round(out * steps) / steps;
    }
    if (posterize_levels < 64u) {
        let steps = f32(clamp(posterize_levels, 2u, 63u) - 1u);
        out = round(out * steps) / steps;
    }
    return out;
}

@compute @workgroup_size(16, 16, 1)
fn cs_line_sync_disrupt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let bit_crush_bits = clamp(u.mode & 0xFu, 1u, 8u);
    let posterize_levels = clamp((u.mode >> 4u) & 0x7Fu, 2u, 64u);
    let seed = (u.mode >> 16u) & 0xFFFFu;

    let tear = clamp(finite_or(u.p0, 0.0), 0.0, 1.0);
    let shear = clamp(finite_or(u.p1, 0.0), -1.0, 1.0);
    let roll = clamp(finite_or(u.p2, 0.0), -1.0, 1.0);
    let collapse = clamp(finite_or(u.p3, 0.0), 0.0, 1.0);
    let t = finite_or(u.c0, 0.0);

    if (tear <= 0.0 && shear == 0.0 && roll == 0.0 && collapse <= 0.0 && bit_crush_bits >= 8u && posterize_levels >= 64u) {
        dst[idx] = src_a[idx];
        return;
    }

    let w_f = f32(u.width);
    let h_f = f32(u.height);
    let v = (f32(gid.y) + 0.5) / h_f;
    let active_scale = max(1.0 - collapse * 0.92, 0.05);
    let active_half = 0.5 * active_scale;
    let dy = v - 0.5;

    if (collapse > 0.0 && abs(dy) > active_half) {
        let edge_dist = (abs(dy) - active_half) / (0.025 * collapse + 1e-4);
        let bloom = exp(-edge_dist * edge_dist) * collapse * 0.65;
        let a = clamp(src_a[idx].a, 0.0, 1.0);
        dst[idx] = vec4<f32>(bloom * a, bloom * a, bloom * a, a);
        return;
    }

    let v_collapsed = select(v, 0.5 + dy / active_scale, collapse > 0.0);
    let roll_shift = select(0.0, rem_euclid_f(roll * (t * 0.8 + 0.25), 1.0), abs(roll) > 1e-5);
    let v_rolled = rem_euclid_f(v_collapsed + roll_shift, 1.0);
    let blanking_bar = abs(roll) > 1e-4 && v_rolled < 0.03;

    let band = i32(gid.y / 6u);
    let time_bucket = i32(floor(t * 24.0));
    let tear_hash = hash01_u64(band, time_bucket, i32(seed), 0x7EA4u, 0u);
    var tear_px = 0.0;
    if (tear > 0.0 && tear_hash > 1.0 - tear * 0.65) {
        let dir = hash01_u64(band + 97, time_bucket, i32(seed), 0x319Du, 0u) * 2.0 - 1.0;
        tear_px = dir * tear * 0.35 * w_f;
    }
    var shear_px = 0.0;
    if (abs(shear) > 1e-5) {
        shear_px = shear * 0.20 * w_f * (sin(v * 12.0 + t * 5.0) + 0.5 * (fract(v * 3.0 + t * 1.7) - 0.5));
    }

    let sx = rem_euclid_f(f32(gid.x) + 0.5 + tear_px + shear_px, w_f);
    let sy = clamp(v_rolled * h_f, 0.5, max(h_f - 0.5, 0.5));
    var p = sample_a_bilinear(sx, sy);

    if (blanking_bar) {
        p = vec4<f32>(p.rgb * 0.08, p.a);
    }
    if (collapse > 0.0) {
        let d_norm = dy / 0.025;
        let center_bloom = collapse * 0.9 * exp(-(d_norm * d_norm));
        p = vec4<f32>(p.rgb + vec3<f32>(center_bloom * p.a), p.a);
    }
    if (bit_crush_bits < 8u || posterize_levels < 64u) {
        let srgb_a = straight_srgb_of(p);
        let q = vec3<f32>(
            quantize_channel(srgb_a.r, bit_crush_bits, posterize_levels),
            quantize_channel(srgb_a.g, bit_crush_bits, posterize_levels),
            quantize_channel(srgb_a.b, bit_crush_bits, posterize_levels),
        );
        p = premul_linear_from_srgb(q, srgb_a.a);
    }
    dst[idx] = sanitize_pixel(p);
}

// ---------------------------------------------------------------------------
// Op 16: Bounded-Span Pixel Sort (O(K log K) in-place heapsort per span)
// ---------------------------------------------------------------------------
fn pixel_sort_scalar(p: vec4<f32>, sort_key: u32) -> f32 {
    let s = straight_srgb_of(p);
    let rgb = s.rgb;
    if (sort_key == 0u) {
        return clamp(luma709(rgb), 0.0, 1.0);
    }
    if (sort_key == 3u) {
        return clamp(rgb.r, 0.0, 1.0);
    }
    let max_c = max(rgb.r, max(rgb.g, rgb.b));
    let min_c = min(rgb.r, min(rgb.g, rgb.b));
    let delta = max_c - min_c;
    if (sort_key == 2u) {
        if (max_c <= 1e-6) {
            return 0.0;
        }
        return clamp(delta / max_c, 0.0, 1.0);
    }
    if (delta <= 1e-6) {
        return 0.0;
    }
    var raw_h = 0.0;
    if (abs(max_c - rgb.r) < 1e-6) {
        raw_h = rem_euclid_f((rgb.g - rgb.b) / delta, 6.0);
    } else if (abs(max_c - rgb.g) < 1e-6) {
        raw_h = (rgb.b - rgb.r) / delta + 2.0;
    } else {
        raw_h = (rgb.r - rgb.g) / delta + 4.0;
    }
    return clamp(raw_h / 6.0, 0.0, 1.0);
}

fn sort_line_coords(dir: u32, line_idx: u32, k: u32) -> u32 {
    if (dir == 0u) {
        return line_idx * u.width + k;
    }
    if (dir == 1u) {
        return k * u.width + line_idx;
    }
    let sx = select(0u, line_idx, line_idx < u.width);
    let sy = select(line_idx - u.width + 1u, 0u, line_idx < u.width);
    return (sy + k) * u.width + (sx + k);
}

fn sift_down_span(dir: u32, line_idx: u32, base: u32, start: u32, end: u32, sort_key: u32, reverse: bool) {
    var root = start;
    loop {
        let child = root * 2u + 1u;
        if (child >= end) {
            break;
        }
        var best = root;
        let k_best = pixel_sort_scalar(dst[sort_line_coords(dir, line_idx, base + best)], sort_key);
        let k_child = pixel_sort_scalar(dst[sort_line_coords(dir, line_idx, base + child)], sort_key);
        let child_worse = select(k_child > k_best, k_child < k_best, reverse);
        if (child_worse) {
            best = child;
        }
        let right = child + 1u;
        if (right < end) {
            let k_cur = pixel_sort_scalar(dst[sort_line_coords(dir, line_idx, base + best)], sort_key);
            let k_right = pixel_sort_scalar(dst[sort_line_coords(dir, line_idx, base + right)], sort_key);
            let right_worse = select(k_right > k_cur, k_right < k_cur, reverse);
            if (right_worse) {
                best = right;
            }
        }
        if (best == root) {
            break;
        }
        let idx_a = sort_line_coords(dir, line_idx, base + root);
        let idx_b = sort_line_coords(dir, line_idx, base + best);
        let tmp = dst[idx_a];
        dst[idx_a] = dst[idx_b];
        dst[idx_b] = tmp;
        root = best;
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_pixel_sort(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dir = u.mode & 0x3u;
    let sort_key = (u.mode >> 2u) & 0x3u;
    let reverse = ((u.mode >> 4u) & 1u) != 0u;
    let max_span = clamp((u.mode >> 8u) & 0xFFFu, 4u, 512u);

    let line_idx = gid.x;
    var num_lines = u.height;
    var line_len = u.width;
    if (dir == 1u) {
        num_lines = u.width;
        line_len = u.height;
    } else if (dir == 2u) {
        num_lines = u.width + u.height - 1u;
        let sx = select(0u, line_idx, line_idx < u.width);
        let sy = select(line_idx - u.width + 1u, 0u, line_idx < u.width);
        line_len = min(u.width - sx, u.height - sy);
    }
    if (line_idx >= num_lines || line_len == 0u) {
        return;
    }

    let mix_amt = clamp(finite_or(u.p2, 1.0), 0.0, 1.0);
    for (var k: u32 = 0u; k < line_len; k = k + 1u) {
        let p_idx = sort_line_coords(dir, line_idx, k);
        dst[p_idx] = src_a[p_idx];
    }
    if (mix_amt <= 0.0) {
        return;
    }

    let ta = clamp(finite_or(u.p0, 0.2), 0.0, 1.0);
    let tb = clamp(finite_or(u.p1, 0.85), 0.0, 1.0);
    let lo = min(ta, tb);
    let hi = max(ta, tb);

    var i: u32 = 0u;
    while (i < line_len) {
        let s0 = pixel_sort_scalar(dst[sort_line_coords(dir, line_idx, i)], sort_key);
        if (s0 < lo || s0 > hi) {
            i = i + 1u;
            continue;
        }
        let start = i;
        while (i < line_len && (i - start) < max_span) {
            let sv = pixel_sort_scalar(dst[sort_line_coords(dir, line_idx, i)], sort_key);
            if (sv < lo || sv > hi) {
                break;
            }
            i = i + 1u;
        }
        let span_len = i - start;
        if (span_len > 1u) {
            var h_idx = i32(span_len / 2u) - 1;
            while (h_idx >= 0) {
                sift_down_span(dir, line_idx, start, u32(h_idx), span_len, sort_key, reverse);
                h_idx = h_idx - 1;
            }
            var end = span_len;
            while (end > 1u) {
                end = end - 1u;
                let idx_0 = sort_line_coords(dir, line_idx, start);
                let idx_e = sort_line_coords(dir, line_idx, start + end);
                let tmp = dst[idx_0];
                dst[idx_0] = dst[idx_e];
                dst[idx_e] = tmp;
                sift_down_span(dir, line_idx, start, 0u, end, sort_key, reverse);
            }
        }
    }

    if (mix_amt < 1.0 - 1e-6) {
        for (var k: u32 = 0u; k < line_len; k = k + 1u) {
            let p_idx = sort_line_coords(dir, line_idx, k);
            dst[p_idx] = blend_pixel(src_a[p_idx], dst[p_idx], mix_amt);
        }
    } else {
        for (var k: u32 = 0u; k < line_len; k = k + 1u) {
            let p_idx = sort_line_coords(dir, line_idx, k);
            dst[p_idx] = sanitize_pixel(dst[p_idx]);
        }
    }
}

// ---------------------------------------------------------------------------
// Op 17: Address Scramble
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn cs_address_scramble(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let bs = clamp(u.mode & 0xFFu, 2u, 128u);
    let ch_shift = (u.mode >> 8u) & 0x3u;
    let seed = (u.mode >> 16u) & 0xFFFFu;

    let amt = clamp(finite_or(u.p0, 0.0), 0.0, 1.0);
    let xor_mask = u32(max(finite_or(u.p1, 0.0), 0.0));
    let skew = clamp(i32(round(finite_or(u.p2, 0.0))), -64, 64);

    if (amt <= 0.0 && skew == 0 && ch_shift == 0u) {
        dst[idx] = src_a[idx];
        return;
    }

    let cols = max((u.width + bs - 1u) / bs, 1u);
    let rows = max((u.height + bs - 1u) / bs, 1u);
    let total_blocks = max(cols * rows, 1u);
    let bx = gid.x / bs;
    let by = gid.y / bs;
    let bidx = by * cols + bx;

    let trigger = hash01_u64(i32(bx), i32(by), i32(seed), 0xADDEu, 0u);
    var sx = gid.x;
    var sy = gid.y;
    if (trigger < amt) {
        let dst_blk = (bidx ^ xor_mask) % total_blocks;
        let tbx = dst_blk % cols;
        let tby = dst_blk / cols;
        sx = (tbx * bs + (gid.x % bs)) % u.width;
        sy = (tby * bs + (gid.y % bs)) % u.height;
    }

    let total_px = i32(u.width * u.height);
    let skewed_stride = i32(u.width) + skew;
    let addr = u32(rem_euclid_i(i32(sy) * skewed_stride + i32(sx), total_px));
    let p = src_a[addr];

    var shifted = p;
    if (ch_shift == 1u) {
        shifted = vec4<f32>(p.g, p.b, p.r, p.a);
    } else if (ch_shift == 2u) {
        shifted = vec4<f32>(p.b, p.r, p.g, p.a);
    } else if (ch_shift == 3u) {
        shifted = vec4<f32>(p.b, p.g, p.r, p.a);
    }
    dst[idx] = sanitize_pixel(shifted);
}

// ---------------------------------------------------------------------------
// Op 18: Macroblock SAD Datamosh
// ---------------------------------------------------------------------------
var<workgroup> wg_sad: array<f32, 81>;

@compute @workgroup_size(16, 16, 1)
fn cs_datamosh(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let bs = clamp(u.mode & 0x3Fu, 4u, 32u);
    let drop_i = ((u.mode >> 6u) & 1u) != 0u;
    let seed = (u.mode >> 16u) & 0xFFFFu;
    let amt = clamp(finite_or(u.p0, 0.0), 0.0, 1.0);
    let warp = clamp(finite_or(u.p1, 1.0), 0.0, 4.0);
    let corrupt = clamp(finite_or(u.p2, 0.0), 0.0, 1.0);
    let has_prev = u.c0 > 0.5;

    let bx_px = (gid.x / bs) * bs;
    let by_px = (gid.y / bs) * bs;
    let x_end = min(bx_px + bs, u.width);
    let y_end = min(by_px + bs, u.height);

    // Cooperative 81-candidate SAD search when block_size == 16 (aligned to 16x16 workgroup)
    let lid = lid_v.y * 16u + lid_v.x;
    if (has_prev && bs == 16u && lid < 81u) {
        let dx = i32(lid % 9u) * 2 - 8;
        let dy = i32(lid / 9u) * 2 - 8;
        var sad = 0.0;
        let wg_bx = (gid.x / 16u) * 16u;
        let wg_by = (gid.y / 16u) * 16u;
        let wg_xe = min(wg_bx + 16u, u.width);
        let wg_ye = min(wg_by + 16u, u.height);
        for (var y: u32 = wg_by; y < wg_ye; y = y + 2u) {
            for (var x: u32 = wg_bx; x < wg_xe; x = x + 2u) {
                let c = get_a(i32(x), i32(y));
                let q = get_b(i32(x) + dx, i32(y) + dy);
                sad = sad + abs(luma709(c.rgb) - luma709(q.rgb));
            }
        }
        wg_sad[lid] = sad;
    }
    workgroupBarrier();

    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let orig = src_a[idx];
    if (amt <= 0.0) {
        dst[idx] = orig;
        return;
    }

    var mv = vec2<f32>(0.0, 0.0);
    if (has_prev) {
        var best_sad = 1e30;
        var best_dx = 0;
        var best_dy = 0;
        if (bs == 16u) {
            for (var k: u32 = 0u; k < 81u; k = k + 1u) {
                let s = wg_sad[k];
                if (s < best_sad) {
                    best_sad = s;
                    best_dx = i32(k % 9u) * 2 - 8;
                    best_dy = i32(k / 9u) * 2 - 8;
                }
            }
        } else {
            let step_px = max(bs / 4u, 2u);
            for (var dy: i32 = -8; dy <= 8; dy = dy + 2) {
                for (var dx: i32 = -8; dx <= 8; dx = dx + 2) {
                    var sad = 0.0;
                    for (var y: u32 = by_px; y < y_end; y = y + step_px) {
                        for (var x: u32 = bx_px; x < x_end; x = x + step_px) {
                            let c = get_a(i32(x), i32(y));
                            let q = get_b(i32(x) + dx, i32(y) + dy);
                            sad = sad + abs(luma709(c.rgb) - luma709(q.rgb));
                        }
                    }
                    if (sad < best_sad) {
                        best_sad = sad;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
        }
        mv = vec2<f32>(f32(best_dx), f32(best_dy));
    } else {
        var gx_acc = 0.0;
        var gy_acc = 0.0;
        var cnt = 0.0;
        for (var y: u32 = by_px; y < y_end; y = y + 2u) {
            for (var x: u32 = bx_px; x < x_end; x = x + 2u) {
                let ix = i32(x);
                let iy = i32(y);
                let r = get_a(ix + 1, iy);
                let l = get_a(ix - 1, iy);
                let d = get_a(ix, iy + 1);
                let u_px = get_a(ix, iy - 1);
                gx_acc = gx_acc + luma709(r.rgb) - luma709(l.rgb);
                gy_acc = gy_acc + luma709(d.rgb) - luma709(u_px.rgb);
                cnt = cnt + 1.0;
            }
        }
        let inv = 1.0 / max(cnt, 1.0);
        let h_x = hash01_u64(i32(bx_px), i32(by_px), i32(seed), 0xD47Au, 0u) * 2.0 - 1.0;
        let h_y = hash01_u64(i32(bx_px) + 13, i32(by_px) + 7, i32(seed), 0x054Fu, 0u) * 2.0 - 1.0;
        mv = vec2<f32>(
            clamp(gx_acc * inv * 12.0 + h_x * 4.0, -8.0, 8.0),
            clamp(gy_acc * inv * 12.0 + h_y * 4.0, -8.0, 8.0),
        );
    }

    let adv_x = f32(gid.x) + mv.x * warp + 0.5;
    let adv_y = f32(gid.y) + mv.y * warp + 0.5;
    var mosh = select(sample_a_bilinear(adv_x, adv_y), sample_b_bilinear(adv_x, adv_y), has_prev);
    if (!drop_i) {
        mosh = blend_pixel(orig, mosh, 0.5);
    }

    let block_rand = hash01_u64(i32(bx_px), i32(by_px), i32(seed), 0xFBC0u, 0u);
    if (corrupt > 0.0 && block_rand < corrupt * 0.85) {
        let smear_x = clamp(f32(bx_px) + 0.5, 0.5, max(f32(u.width) - 0.5, 0.5));
        let smear_y = f32(gid.y) + 0.5;
        let smear = select(sample_a_bilinear(smear_x, smear_y), sample_b_bilinear(smear_x, smear_y), has_prev);
        let q_levels = clamp(8.0 - corrupt * 6.0, 2.0, 8.0);
        let dc_offset = (block_rand - 0.5) * 0.45 * corrupt;
        let mixed = mosh.rgb + (smear.rgb - mosh.rgb) * (corrupt * 0.5) + vec3<f32>(dc_offset);
        mosh = vec4<f32>(max(round(mixed * q_levels) / q_levels, vec3<f32>(0.0)), mosh.a);
    }

    dst[idx] = blend_pixel(orig, mosh, amt);
}

// ---------------------------------------------------------------------------
// Op 19: Standalone Temporal Feedback Rescan
// ---------------------------------------------------------------------------
fn soft_knee_limit(v: f32) -> f32 {
    let fv = finite_or(v, 0.0);
    let pos = max(fv, 0.0);
    if (pos <= 0.85) {
        return pos;
    }
    return min(0.85 + (pos - 0.85) / (1.0 + (pos - 0.85) * 2.0), 4.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_feedback_rescan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let cur = sanitize_pixel(src_a[idx]);
    if (u.c0 <= 0.5) {
        dst[idx] = cur;
        return;
    }

    let decay = clamp(finite_or(u.p0, 0.0), 0.0, 0.98);
    let feedback = clamp(finite_or(u.p1, 0.0), 0.0, 0.95);
    let gain = decay * feedback;
    if (gain <= 1e-6) {
        dst[idx] = cur;
        return;
    }

    let zoom = max(clamp(finite_or(u.p2, 1.0), 0.85, 1.15), 0.05);
    let max_rot = radians(15.0);
    let rot = clamp(finite_or(u.p3, 0.0), -max_rot, max_rot);
    let sin_r = sin(-rot);
    let cos_r = cos(-rot);
    let inv_zoom = 1.0 / zoom;
    let cx = f32(u.width) * 0.5;
    let cy = f32(u.height) * 0.5;
    let dx = (f32(gid.x) + 0.5) - cx;
    let dy = (f32(gid.y) + 0.5) - cy;
    let sx = cx + (dx * cos_r - dy * sin_r) * inv_zoom;
    let sy = cy + (dx * sin_r + dy * cos_r) * inv_zoom;
    let h_px = sample_b_bilinear(sx, sy);

    dst[idx] = vec4<f32>(
        soft_knee_limit(cur.r + h_px.r * gain),
        soft_knee_limit(cur.g + h_px.g * gain),
        soft_knee_limit(cur.b + h_px.b * gain),
        clamp(max(cur.a, h_px.a * gain), 0.0, 1.0),
    );
}
