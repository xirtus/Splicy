// Splicy Studio GPU Compute Shaders (WGSL — runs natively on Metal, Vulkan, and DirectX 12).
//
// Operates on premultiplied linear-light RGBA f32 frames (`vec4<f32>` per pixel).
// Supports:
//   op 0: Blend Composite (12 Resolume/Photoshop blend modes + opacity)
//   op 1: Live ChromaKey (YCbCr distance + feather + spill suppression)
//   op 2: Live LumaKey (min/max luma + feather + invert)
//   op 3: RGB Split / Glitch (directional chromatic aberration)
//   op 4: CRT / VHS Scanlines & Tracking Wave
//   op 5: Kaleidoscope (polar mirrored segments)
//   op 6: Pixelate / Mosaic
//   op 7: Strobe Flash / Invert
//   op 8: Neon Edge Glow (3x3 Sobel)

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
}

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

fn idx_of(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(u.width) - 1);
    let cy = clamp(y, 0, i32(u.height) - 1);
    return u32(cy) * u.width + u32(cx);
}

fn sample_a(x: i32, y: i32) -> vec4<f32> {
    return src_a[idx_of(x, y)];
}

fn luma709(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn smoothstep_f(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / max(e1 - e0, 1e-5), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn blend_channel(b: f32, s: f32, mode: u32) -> f32 {
    switch mode {
        case 1u: { return min(b + s, 1.0); }                             // Add
        case 2u: { return 1.0 - (1.0 - b) * (1.0 - s); }                 // Screen
        case 3u: { return b * s; }                                       // Multiply
        case 4u: {                                                       // Overlay
            if (b < 0.5) { return 2.0 * b * s; }
            return 1.0 - 2.0 * (1.0 - b) * (1.0 - s);
        }
        case 5u: { return abs(b - s); }                                  // Difference
        case 6u: { return b + s - 2.0 * b * s; }                         // Exclusion
        case 7u: {                                                       // Hard Light
            if (s < 0.5) { return 2.0 * b * s; }
            return 1.0 - 2.0 * (1.0 - b) * (1.0 - s);
        }
        case 8u: { return max(b, s); }                                   // Lighten
        case 9u: { return min(b, s); }                                   // Darken
        case 10u: { return min(b / max(1.0 - s, 1e-4), 1.0); }           // Color Dodge
        case 11u: { return (1.0 - 2.0 * s) * b * b + 2.0 * s * b; }      // Soft Light
        default: { return s; }                                           // Normal
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let out_idx = gid.y * u.width + gid.x;
    let px = src_a[out_idx];

    switch u.op {
        // op 0: Blend Composite (src_a = base, src_b = top, p0 = opacity, mode = blend mode)
        case 0u: {
            let top = src_b[out_idx];
            let alpha = clamp(top.a * u.p0, 0.0, 1.0);
            let br = blend_channel(px.r, top.r, u.mode);
            let bg = blend_channel(px.g, top.g, u.mode);
            let bb = blend_channel(px.b, top.b, u.mode);
            let out_rgb = mix(px.rgb, vec3<f32>(br, bg, bb), alpha);
            let out_a = clamp(px.a + alpha * (1.0 - px.a), 0.0, 1.0);
            dst[out_idx] = vec4<f32>(out_rgb, out_a);
        }

        // op 1: Live ChromaKey (c0..c2 = key_rgb, p0 = similarity, p1 = smoothness, p2 = spill)
        case 1u: {
            let a = max(px.a, 1e-5);
            var rgb = px.rgb / a;
            let key = vec3<f32>(u.c0, u.c1, u.c2);
            let cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b;
            let cr = 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;
            let kcb = -0.168736 * key.r - 0.331264 * key.g + 0.5 * key.b;
            let kcr = 0.5 * key.r - 0.418688 * key.g - 0.081312 * key.b;
            let dist = length(vec2<f32>(cb - kcb, cr - kcr));
            let mask = smoothstep_f(u.p0, u.p0 + max(u.p1, 0.001), dist);
            let spill = u.p2 * (1.0 - mask);
            if (key.g >= key.r && key.g >= key.b) {
                let avg = 0.5 * (rgb.r + rgb.b);
                rgb.g = mix(rgb.g, min(rgb.g, avg), spill);
            } else if (key.b >= key.r) {
                let avg = 0.5 * (rgb.r + rgb.g);
                rgb.b = mix(rgb.b, min(rgb.b, avg), spill);
            }
            let new_a = px.a * mask;
            dst[out_idx] = vec4<f32>(rgb * new_a, new_a);
        }

        // op 2: Live LumaKey (p0 = min_luma, p1 = max_luma, p2 = smoothness, mode = invert)
        case 2u: {
            let y = luma709(px.rgb);
            let lo = smoothstep_f(u.p0 - u.p2, u.p0 + u.p2, y);
            let hi = 1.0 - smoothstep_f(u.p1 - u.p2, u.p1 + u.p2, y);
            var mask = clamp(lo * hi, 0.0, 1.0);
            if (u.mode != 0u) {
                mask = 1.0 - mask;
            }
            dst[out_idx] = px * mask;
        }

        // op 3: RGB Split / Glitch (p0 = offset_px, p1 = angle_rad)
        case 3u: {
            let dx = i32(round(cos(u.p1) * u.p0));
            let dy = i32(round(sin(u.p1) * u.p0));
            let pr = sample_a(ix + dx, iy + dy);
            let pb = sample_a(ix - dx, iy - dy);
            dst[out_idx] = vec4<f32>(pr.r, px.g, pb.b, px.a);
        }

        // op 4: CRT / VHS Scanlines & Tracking Wave (p0 = scanline_strength, p1 = tracking_jitter, p2 = time_sec)
        case 4u: {
            let wave = sin(f32(iy) * 0.08 + u.p2 * 6.0) * u.p1 * 12.0;
            let s = sample_a(ix + i32(round(wave)), iy);
            let scan = select(1.0, 1.0 - u.p0 * 0.65, (gid.y & 1u) == 1u);
            dst[out_idx] = vec4<f32>(s.rgb * scan, s.a);
        }

        // op 5: Kaleidoscope (p0 = segments, p1 = rotation_rad)
        case 5u: {
            let cx = f32(u.width) * 0.5;
            let cy = f32(u.height) * 0.5;
            let dx = f32(ix) - cx;
            let dy = f32(iy) - cy;
            let r = length(vec2<f32>(dx, dy));
            let seg = max(u.p0, 2.0);
            let sector = 6.2831853 / seg;
            var ang = atan2(dy, dx) + u.p1;
            ang = ang - floor(ang / sector) * sector;
            if (ang > sector * 0.5) {
                ang = sector - ang;
            }
            let sx = i32(round(cx + r * cos(ang)));
            let sy = i32(round(cy + r * sin(ang)));
            dst[out_idx] = sample_a(sx, sy);
        }

        // op 6: Pixelate / Mosaic (p0 = block_size)
        case 6u: {
            let bs = max(i32(round(u.p0)), 1);
            let bx = (ix / bs) * bs + bs / 2;
            let by = (iy / bs) * bs + bs / 2;
            dst[out_idx] = sample_a(bx, by);
        }

        // op 7: Strobe Flash / Invert (p0 = intensity, mode = invert)
        case 7u: {
            if (u.mode != 0u) {
                let inv = vec3<f32>(1.0) - px.rgb;
                dst[out_idx] = vec4<f32>(mix(px.rgb, inv, clamp(u.p0, 0.0, 1.0)), px.a);
            } else {
                dst[out_idx] = vec4<f32>(mix(px.rgb, vec3<f32>(1.0), clamp(u.p0, 0.0, 1.0)), px.a);
            }
        }

        // op 8: Neon Edge Glow (p0 = threshold, p1 = mix, c0..c2 = glow_color)
        case 8u: {
            let tl = luma709(sample_a(ix - 1, iy - 1).rgb);
            let tc = luma709(sample_a(ix,     iy - 1).rgb);
            let tr = luma709(sample_a(ix + 1, iy - 1).rgb);
            let ml = luma709(sample_a(ix - 1, iy    ).rgb);
            let mr = luma709(sample_a(ix + 1, iy    ).rgb);
            let bl = luma709(sample_a(ix - 1, iy + 1).rgb);
            let bc = luma709(sample_a(ix,     iy + 1).rgb);
            let br = luma709(sample_a(ix + 1, iy + 1).rgb);
            let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let mag = length(vec2<f32>(gx, gy));
            let edge = smoothstep_f(u.p0, u.p0 + 0.15, mag);
            let glow = vec3<f32>(u.c0, u.c1, u.c2) * edge;
            dst[out_idx] = vec4<f32>(clamp(px.rgb + glow * u.p1, vec3<f32>(0.0), vec3<f32>(1.0)), px.a);
        }

        default: {
            dst[out_idx] = px;
        }
    }
}
