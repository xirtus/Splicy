// Splicy Studio Fused Single-Pass WGSL Megakernel
// (runs natively on Apple Metal, Vulkan, and DirectX 12).
//
// Fuses the full video pipeline into ONE `@compute @workgroup_size(16, 16, 1)` dispatch:
//   1. Planar YUV420 (BT.709, packed u32 bytes) -> Linear RGBA decode directly on GPU
//   2. Optional directional RGB Split & CRT tracking wave sampled straight from YUV420
//   3. Fused Color Grade: exposure (stops), temperature/tint warmth, 3-way lift/gamma/gain,
//      contrast, saturation, and optional 3D LUT (tetrahedral interpolation)
//   4. Fused Live Keying & FX: optional ChromaKey (YCbCr + spill suppression),
//      optional CRT scanlines, and optional 12-mode blend composite onto a base layer

const FLAG_LIMITED_RANGE: u32 = 1u;
const FLAG_LUT3D: u32         = 2u;
const FLAG_CHROMA_KEY: u32    = 4u;
const FLAG_RGB_SPLIT: u32     = 8u;
const FLAG_CRT_SCANLINES: u32 = 16u;
const FLAG_BLEND_BASE: u32    = 32u;

struct MegaParams {
    // Block 0: dimensions
    width: u32,
    height: u32,
    uv_width: u32,
    uv_height: u32,
    // Block 1: byte offsets inside packed `yuv_data` + feature bitmask
    y_offset: u32,
    u_offset: u32,
    v_offset: u32,
    flags: u32,
    // Block 2: LUT & blend config
    lut_size: u32,
    blend_mode: u32,
    lut_intensity: f32,
    blend_opacity: f32,
    // Block 3: primary color grade
    exposure: f32,
    contrast: f32,
    saturation: f32,
    temperature: f32,
    // Block 4: tint + RGB split + CRT scanlines
    tint: f32,
    rgb_split_px: f32,
    rgb_split_angle_rad: f32,
    crt_scanlines: f32,
    // Block 5: CRT jitter/time + ChromaKey thresholds
    crt_jitter: f32,
    crt_time: f32,
    chroma_similarity: f32,
    chroma_smoothness: f32,
    // Block 6: Lift (RGB) + ChromaKey spill
    lift_r: f32,
    lift_g: f32,
    lift_b: f32,
    chroma_spill: f32,
    // Block 7: Gamma (RGB)
    gamma_r: f32,
    gamma_g: f32,
    gamma_b: f32,
    _pad0: f32,
    // Block 8: Gain (RGB)
    gain_r: f32,
    gain_g: f32,
    gain_b: f32,
    _pad1: f32,
    // Block 9: ChromaKey reference RGB
    key_r: f32,
    key_g: f32,
    key_b: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> u: MegaParams;
@group(0) @binding(1) var<storage, read> yuv_data: array<u32>;
@group(0) @binding(2) var<storage, read> lut3d: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> base_layer: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;

fn read_yuv_u8(byte_idx: u32) -> f32 {
    let word = yuv_data[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return f32((word >> shift) & 0xFFu);
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.04045) {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(rgb.r),
        srgb_to_linear_ch(rgb.g),
        srgb_to_linear_ch(rgb.b),
    );
}

fn sample_yuv420_linear(ix: i32, iy: i32) -> vec3<f32> {
    let cx = u32(clamp(ix, 0, i32(u.width) - 1));
    let cy = u32(clamp(iy, 0, i32(u.height) - 1));
    let uvx = min(cx >> 1u, u.uv_width - 1u);
    let uvy = min(cy >> 1u, u.uv_height - 1u);

    let y_raw = read_yuv_u8(u.y_offset + cy * u.width + cx);
    let u_raw = read_yuv_u8(u.u_offset + uvy * u.uv_width + uvx);
    let v_raw = read_yuv_u8(u.v_offset + uvy * u.uv_width + uvx);

    var y: f32;
    var cb: f32;
    var cr: f32;
    if ((u.flags & FLAG_LIMITED_RANGE) != 0u) {
        y  = (y_raw - 16.0) / 219.0;
        cb = (u_raw - 128.0) / 224.0;
        cr = (v_raw - 128.0) / 224.0;
    } else {
        y  = y_raw / 255.0;
        cb = (u_raw - 128.0) / 255.0;
        cr = (v_raw - 128.0) / 255.0;
    }

    // BT.709 matrix (Kr = 0.2126, Kb = 0.0722)
    let r_srgb = y + 1.5748 * cr;
    let g_srgb = y - 0.187324 * cb - 0.468124 * cr;
    let b_srgb = y + 1.8556 * cb;
    return srgb_to_linear(vec3<f32>(r_srgb, g_srgb, b_srgb));
}

fn lut_fetch(r: u32, g: u32, b: u32, n: u32) -> vec3<f32> {
    return lut3d[r + g * n + b * n * n].rgb;
}

// Tetrahedral 3D LUT interpolation (6-tetrahedra cube partition)
fn sample_lut3d_tetrahedral(rgb: vec3<f32>, n: u32) -> vec3<f32> {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let scale = f32(n - 1u);
    let p = c * scale;
    let max_i = n - 2u;

    let r0 = min(u32(floor(p.r)), max_i);
    let g0 = min(u32(floor(p.g)), max_i);
    let b0 = min(u32(floor(p.b)), max_i);
    let r1 = r0 + 1u;
    let g1 = g0 + 1u;
    let b1 = b0 + 1u;

    let fr = p.r - f32(r0);
    let fg = p.g - f32(g0);
    let fb = p.b - f32(b0);

    let c000 = lut_fetch(r0, g0, b0, n);
    let c111 = lut_fetch(r1, g1, b1, n);

    if (fr >= fg) {
        if (fg >= fb) {
            let c100 = lut_fetch(r1, g0, b0, n);
            let c110 = lut_fetch(r1, g1, b0, n);
            return c000 * (1.0 - fr) + c100 * (fr - fg) + c110 * (fg - fb) + c111 * fb;
        } else if (fr >= fb) {
            let c100 = lut_fetch(r1, g0, b0, n);
            let c101 = lut_fetch(r1, g0, b1, n);
            return c000 * (1.0 - fr) + c100 * (fr - fb) + c101 * (fb - fg) + c111 * fg;
        } else {
            let c001 = lut_fetch(r0, g0, b1, n);
            let c101 = lut_fetch(r1, g0, b1, n);
            return c000 * (1.0 - fb) + c001 * (fb - fr) + c101 * (fr - fg) + c111 * fg;
        }
    } else {
        if (fb >= fg) {
            let c001 = lut_fetch(r0, g0, b1, n);
            let c011 = lut_fetch(r0, g1, b1, n);
            return c000 * (1.0 - fb) + c001 * (fb - fg) + c011 * (fg - fr) + c111 * fr;
        } else if (fb >= fr) {
            let c010 = lut_fetch(r0, g1, b0, n);
            let c011 = lut_fetch(r0, g1, b1, n);
            return c000 * (1.0 - fg) + c010 * (fg - fb) + c011 * (fb - fr) + c111 * fr;
        } else {
            let c010 = lut_fetch(r0, g1, b0, n);
            let c110 = lut_fetch(r1, g1, b0, n);
            return c000 * (1.0 - fg) + c010 * (fg - fr) + c110 * (fr - fb) + c111 * fb;
        }
    }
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

    var sx = i32(gid.x);
    let sy = i32(gid.y);
    let out_idx = gid.y * u.width + gid.x;

    // 1. Optional CRT tracking wave offset before YUV420 fetch
    if ((u.flags & FLAG_CRT_SCANLINES) != 0u && u.crt_jitter != 0.0) {
        let wave = sin(f32(sy) * 0.08 + u.crt_time * 6.0) * u.crt_jitter * 12.0;
        sx = sx + i32(round(wave));
    }

    // 2. Planar YUV420 (BT.709) -> Linear RGB (+ optional RGB Split directly on YUV)
    var rgb: vec3<f32>;
    if ((u.flags & FLAG_RGB_SPLIT) != 0u && u.rgb_split_px != 0.0) {
        let dx = i32(round(cos(u.rgb_split_angle_rad) * u.rgb_split_px));
        let dy = i32(round(sin(u.rgb_split_angle_rad) * u.rgb_split_px));
        let r_ch = sample_yuv420_linear(sx + dx, sy + dy).r;
        let g_ch = sample_yuv420_linear(sx, sy).g;
        let b_ch = sample_yuv420_linear(sx - dx, sy - dy).b;
        rgb = vec3<f32>(r_ch, g_ch, b_ch);
    } else {
        rgb = sample_yuv420_linear(sx, sy);
    }

    // 3. Fused Color Grade (Exposure -> Temp/Tint -> 3-way Lift/Gamma/Gain -> Contrast -> Saturation -> 3D LUT)
    rgb = rgb * exp2(u.exposure);

    if (u.temperature != 0.0 || u.tint != 0.0) {
        rgb = vec3<f32>(
            rgb.r * max(1.0 + u.temperature * 0.25, 0.0),
            rgb.g * max(1.0 + u.tint * 0.25, 0.0),
            rgb.b * max(1.0 - u.temperature * 0.25, 0.0),
        );
    }

    let lift = vec3<f32>(u.lift_r, u.lift_g, u.lift_b);
    let gamma = max(vec3<f32>(u.gamma_r, u.gamma_g, u.gamma_b), vec3<f32>(0.01));
    let gain = vec3<f32>(u.gain_r, u.gain_g, u.gain_b);
    rgb = max(rgb * gain + lift, vec3<f32>(0.0));
    rgb = pow(rgb, vec3<f32>(1.0) / gamma);

    rgb = max((rgb - vec3<f32>(0.18)) * u.contrast + vec3<f32>(0.18), vec3<f32>(0.0));

    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = max(mix(vec3<f32>(luma), rgb, u.saturation), vec3<f32>(0.0));

    if ((u.flags & FLAG_LUT3D) != 0u && u.lut_size >= 2u) {
        let lut_rgb = sample_lut3d_tetrahedral(rgb, u.lut_size);
        rgb = mix(rgb, lut_rgb, clamp(u.lut_intensity, 0.0, 1.0));
    }

    // 4. Optional Live ChromaKey (YCbCr distance + feather + spill suppression)
    var alpha: f32 = 1.0;
    if ((u.flags & FLAG_CHROMA_KEY) != 0u) {
        let key = vec3<f32>(u.key_r, u.key_g, u.key_b);
        let cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b;
        let cr = 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;
        let kcb = -0.168736 * key.r - 0.331264 * key.g + 0.5 * key.b;
        let kcr = 0.5 * key.r - 0.418688 * key.g - 0.081312 * key.b;
        let dist = length(vec2<f32>(cb - kcb, cr - kcr));
        let mask = smoothstep_f(u.chroma_similarity, u.chroma_similarity + max(u.chroma_smoothness, 0.001), dist);
        let spill = u.chroma_spill * (1.0 - mask);
        if (key.g >= key.r && key.g >= key.b) {
            let avg = 0.5 * (rgb.r + rgb.b);
            rgb.g = mix(rgb.g, min(rgb.g, avg), spill);
        } else if (key.b >= key.r) {
            let avg = 0.5 * (rgb.r + rgb.g);
            rgb.b = mix(rgb.b, min(rgb.b, avg), spill);
        }
        alpha = mask;
    }

    // 5. Optional CRT Scanlines darkening
    if ((u.flags & FLAG_CRT_SCANLINES) != 0u) {
        let scan = select(1.0, 1.0 - u.crt_scanlines * 0.65, (gid.y & 1u) == 1u);
        rgb = rgb * scan;
    }

    // 6. Optional 12-mode Blend Composite onto base_layer
    if ((u.flags & FLAG_BLEND_BASE) != 0u) {
        let base = base_layer[out_idx];
        let a = clamp(alpha * u.blend_opacity, 0.0, 1.0);
        let br = blend_channel(base.r, rgb.r, u.blend_mode);
        let bg = blend_channel(base.g, rgb.g, u.blend_mode);
        let bb = blend_channel(base.b, rgb.b, u.blend_mode);
        let out_rgb = mix(base.rgb, vec3<f32>(br, bg, bb), a);
        let out_a = clamp(base.a + a * (1.0 - base.a), 0.0, 1.0);
        dst[out_idx] = vec4<f32>(out_rgb, out_a);
    } else {
        dst[out_idx] = vec4<f32>(rgb * alpha, alpha);
    }
}
