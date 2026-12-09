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
//   op 9: Rutt-Etra Scan Processor (3D CRT luma heightfield scanlines)
//   op 10: LZX Thermal / Gradient Colourizer (4 analog palettes + phase + mix)
//   op 11: Luma UV Displacement Mixer (src_b luma displaces src_a sampling)
//   op 12: LZX Video-Rate Plasma / Wave Oscillator (oscillators & interference rings)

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

fn sample_a_bilinear(fx: f32, fy: f32) -> vec4<f32> {
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = sample_a(x0, y0);
    let c10 = sample_a(x0 + 1, y0);
    let c01 = sample_a(x0, y0 + 1);
    let c11 = sample_a(x0 + 1, y0 + 1);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn ramp5(
    t: f32,
    c0: vec3<f32>,
    c1: vec3<f32>,
    c2: vec3<f32>,
    c3: vec3<f32>,
    c4: vec3<f32>,
) -> vec3<f32> {
    let s = clamp(t, 0.0, 1.0) * 4.0;
    if (s < 1.0) {
        return mix(c0, c1, s);
    } else if (s < 2.0) {
        return mix(c1, c2, s - 1.0);
    } else if (s < 3.0) {
        return mix(c2, c3, s - 2.0);
    }
    return mix(c3, c4, s - 3.0);
}

fn lzx_palette(t_in: f32, palette: u32) -> vec3<f32> {
    let t = t_in - floor(t_in);
    switch palette {
        // 1: Acid Neon
        case 1u: {
            return ramp5(
                t,
                vec3<f32>(0.06, 0.0, 0.16),
                vec3<f32>(0.0, 0.35, 1.0),
                vec3<f32>(0.0, 1.0, 0.85),
                vec3<f32>(0.65, 1.0, 0.0),
                vec3<f32>(1.0, 0.05, 0.75),
            );
        }
        // 2: Vaporwave
        case 2u: {
            return ramp5(
                t,
                vec3<f32>(0.06, 0.04, 0.22),
                vec3<f32>(0.48, 0.12, 0.68),
                vec3<f32>(1.0, 0.24, 0.64),
                vec3<f32>(1.0, 0.68, 0.45),
                vec3<f32>(0.45, 0.96, 1.0),
            );
        }
        // 3: CRT Phosphor Green/Amber
        case 3u: {
            return ramp5(
                t,
                vec3<f32>(0.01, 0.04, 0.02),
                vec3<f32>(0.04, 0.48, 0.18),
                vec3<f32>(0.25, 0.95, 0.42),
                vec3<f32>(1.0, 0.72, 0.12),
                vec3<f32>(1.0, 0.96, 0.75),
            );
        }
        // 0 (default): Thermal IR
        default: {
            return ramp5(
                t,
                vec3<f32>(0.04, 0.0, 0.18),
                vec3<f32>(0.55, 0.0, 0.55),
                vec3<f32>(0.95, 0.15, 0.05),
                vec3<f32>(1.0, 0.78, 0.05),
                vec3<f32>(1.0, 1.0, 0.95),
            );
        }
    }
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

        // op 9: Rutt-Etra Scan Processor (p0 = elevation_px, p1 = scanline_spacing, p2 = line_width, c0..c2 = phosphor_tint)
        case 9u: {
            let elev = clamp(u.p0, 0.0, 64.0);
            let spacing = clamp(u.p1, 2.0, 16.0);
            let lw = clamp(u.p2, 0.2, 2.0);
            let tint = vec3<f32>(u.c0, u.c1, u.c2);
            let margin = lw * 2.5 + 1.0;
            let k_min = max(0, i32(floor((f32(iy) - margin) / spacing)));
            let k_max_img = i32(floor(f32(u.height - 1u) / spacing));
            let k_max = min(k_max_img, i32(ceil((f32(iy) + elev + margin) / spacing)));
            var acc = vec3<f32>(0.0);
            for (var k: i32 = k_min; k <= k_max; k = k + 1) {
                let src_y_f = f32(k) * spacing;
                let src_y = i32(round(src_y_f));
                let s = sample_a(ix, src_y);
                let y_luma = clamp(luma709(s.rgb), 0.0, 1.0);
                let disp_y = src_y_f - y_luma * elev;
                let dist = abs(f32(iy) - disp_y);
                let core = 1.0 - smoothstep_f(lw * 0.5, lw * 1.15 + 0.5, dist);
                let halo = exp(-dist * dist / max(lw * lw * 2.5, 0.25)) * 0.35;
                let intensity = core + halo;
                let base_col = (mix(s.rgb, vec3<f32>(y_luma), 0.35) + vec3<f32>(0.08)) * tint;
                acc = acc + base_col * (0.35 + 0.85 * y_luma) * intensity;
            }
            dst[out_idx] = vec4<f32>(clamp(acc, vec3<f32>(0.0), vec3<f32>(1.0)), px.a);
        }

        // op 10: LZX Thermal / Gradient Colourizer (mode = palette 0..3, p0 = phase_shift, p1 = mix)
        case 10u: {
            let y = clamp(luma709(px.rgb), 0.0, 1.0);
            let col = lzx_palette(y + u.p0, u.mode);
            let m = clamp(u.p1, 0.0, 1.0);
            dst[out_idx] = vec4<f32>(mix(px.rgb, col, m), px.a);
        }

        // op 11: Luma UV Displacement Mixer (p0 = amount_x_px, p1 = amount_y_px; src_b luma displaces src_a)
        case 11u: {
            let mod_px = src_b[out_idx];
            let disp = (luma709(mod_px.rgb) - 0.5) * 2.0;
            let sx = f32(ix) + disp * u.p0;
            let sy = f32(iy) + disp * u.p1;
            dst[out_idx] = sample_a_bilinear(sx, sy);
        }

        // op 12: LZX Video-Rate Plasma / Wave Oscillator (p0 = time_sec, p1 = freq, p2 = rings, mode = palette)
        case 12u: {
            let w_f = max(f32(u.width), 1.0);
            let h_f = max(f32(u.height), 1.0);
            let nx = (f32(gid.x) + 0.5) / w_f * 2.0 - 1.0;
            let ny = (f32(gid.y) + 0.5) / h_f * 2.0 - 1.0;
            let ax = nx * (w_f / h_f);
            let freq = clamp(u.p1, 1.0, 20.0);
            let t = u.p0;
            let rings_amt = clamp(u.p2, 0.0, 1.0);
            let w1 = sin(ax * freq * 3.14159265 + t * 1.7);
            let w2 = sin(ny * freq * 3.14159265 - t * 1.3);
            let w3 = sin((ax + ny) * freq * 2.2 + t * 1.1);
            let plasma = (w1 + w2 + w3) / 3.0;
            let c1 = vec2<f32>(sin(t * 0.7) * 0.35, cos(t * 0.5) * 0.35);
            let c2 = vec2<f32>(-sin(t * 0.6) * 0.35, sin(t * 0.8) * 0.35);
            let r1 = length(vec2<f32>(ax, ny) - c1);
            let r2 = length(vec2<f32>(ax, ny) - c2);
            let ring_wave = 0.5 * (sin(r1 * freq * 6.2831853 - t * 2.5) + sin(r2 * freq * 6.2831853 + t * 2.1));
            let v = mix(plasma, ring_wave, rings_amt) * 0.5 + 0.5;
            let col = lzx_palette(v, u.mode);
            dst[out_idx] = vec4<f32>(col, 1.0);
        }

        default: {
            dst[out_idx] = px;
        }
    }
}
