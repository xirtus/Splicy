//! Live VJ pixel effects and Interactive Shader Format (ISF) header parser.
//!
//! All processors operate deterministically on [`Image`] (premultiplied linear-light RGBA `f32`)
//! and sanitize non-finite inputs so live stage controls never produce `NaN` or panic.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::Image;
use crate::vfx::glitch::{
    self, AddressScrambleConfig, CompositeSignalConfig, DatamoshConfig, LineSyncDisruptConfig, PixelSortConfig, VideoInterlaceConfig,
};

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn rgb_to_cbcr(rgb: [f32; 3]) -> (f32, f32) {
    let cb = -0.1146 * rgb[0] - 0.3854 * rgb[1] + 0.5 * rgb[2];
    let cr = 0.5 * rgb[0] - 0.4542 * rgb[1] - 0.0458 * rgb[2];
    (cb, cr)
}

#[inline]
fn valid_image(img: &Image) -> bool {
    img.w > 0 && img.h > 0 && img.w.checked_mul(img.h).and_then(|n| n.checked_mul(4)).is_some_and(|len| img.px.len() >= len)
}

#[inline]
fn suppress_spill(rgb: [f32; 3], key: [f32; 3], spill: f32) -> [f32; 3] {
    if spill <= 0.0 {
        return rgb;
    }
    let [mut r, mut g, mut b] = rgb;
    if key[1] >= key[0] && key[1] >= key[2] {
        let excess = (g - r.max(b)).max(0.0);
        g -= excess * spill;
    } else if key[2] >= key[0] && key[2] >= key[1] {
        let excess = (b - r.max(g)).max(0.0);
        b -= excess * spill;
    } else {
        let excess = (r - g.max(b)).max(0.0);
        r -= excess * spill;
    }
    [r.max(0.0), g.max(0.0), b.max(0.0)]
}

/// Live YCbCr-distance chromakey with smooth feathering and green/blue/red spill suppression.
pub fn apply_chroma_key(img: &mut Image, key_rgb: [f32; 3], similarity: f32, smoothness: f32, spill: f32) {
    if !valid_image(img) {
        return;
    }
    let key = [finite_or(key_rgb[0], 0.0).clamp(0.0, 1.0), finite_or(key_rgb[1], 1.0).clamp(0.0, 1.0), finite_or(key_rgb[2], 0.0).clamp(0.0, 1.0)];
    let sim = finite_or(similarity, 0.2).clamp(0.0, 1.0);
    let smooth = finite_or(smoothness, 0.05).clamp(0.0, 1.0);
    let spill = finite_or(spill, 0.0).clamp(0.0, 1.0);
    let (key_cb, key_cr) = rgb_to_cbcr(key);

    img.px.par_chunks_exact_mut(4).for_each(|p| {
        let a = finite_or(p[3], 0.0).clamp(0.0, 1.0);
        if a <= 1e-6 {
            p.copy_from_slice(&[0.0; 4]);
            return;
        }
        let rgb = [finite_or(p[0] / a, 0.0), finite_or(p[1] / a, 0.0), finite_or(p[2] / a, 0.0)];
        let (cb, cr) = rgb_to_cbcr(rgb);
        let dist = ((cb - key_cb).powi(2) + (cr - key_cr).powi(2)).sqrt();
        let mask = if dist <= sim { 0.0 } else { smoothstep(sim, sim + smooth, dist) };
        let new_a = (a * mask).clamp(0.0, 1.0);
        let clean = suppress_spill(rgb, key, spill);
        p[0] = clean[0] * new_a;
        p[1] = clean[1] * new_a;
        p[2] = clean[2] * new_a;
        p[3] = new_a;
    });
}

/// Live luminance key for black/white VJ loops and overlays.
///
/// Pixels with luminance inside `[min_luma, max_luma]` are kept when `invert` is `false` and
/// keyed out when `invert` is `true`, feathered across `smoothness`.
pub fn apply_luma_key(img: &mut Image, min_luma: f32, max_luma: f32, smoothness: f32, invert: bool) {
    if !valid_image(img) {
        return;
    }
    let a0 = finite_or(min_luma, 0.0).clamp(0.0, 1.0);
    let a1 = finite_or(max_luma, 1.0).clamp(0.0, 1.0);
    let (lo, hi) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
    let smooth = finite_or(smoothness, 0.0).clamp(0.0, 1.0);

    img.px.par_chunks_exact_mut(4).for_each(|p| {
        let alpha = finite_or(p[3], 0.0).clamp(0.0, 1.0);
        if alpha <= 1e-6 {
            p.copy_from_slice(&[0.0; 4]);
            return;
        }
        let rgb = [finite_or(p[0] / alpha, 0.0), finite_or(p[1] / alpha, 0.0), finite_or(p[2] / alpha, 0.0)];
        let y = luma(rgb);
        let in_lo = if lo <= 0.0 { 1.0 } else { smoothstep(lo - smooth, lo, y) };
        let in_hi = if hi >= 1.0 { 1.0 } else { 1.0 - smoothstep(hi, hi + smooth, y) };
        let keep = (in_lo * in_hi).clamp(0.0, 1.0);
        let matte = if invert { 1.0 - keep } else { keep };
        p[0] = finite_or(p[0], 0.0) * matte;
        p[1] = finite_or(p[1], 0.0) * matte;
        p[2] = finite_or(p[2], 0.0) * matte;
        p[3] = alpha * matte;
    });
}

/// Chromatic aberration / glitch RGB channel split along `angle_deg` by `offset_px` pixels.
pub fn apply_rgb_split(img: &Image, offset_px: f32, angle_deg: f32) -> Image {
    if !valid_image(img) {
        return Image::new(img.w, img.h);
    }
    let offset = finite_or(offset_px, 0.0);
    let rad = finite_or(angle_deg, 0.0).to_radians();
    let dx = rad.cos() * offset;
    let dy = rad.sin() * offset;
    let (w, h) = (img.w, img.h);
    let mut out = Image::new(w, h);

    out.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let cy = y as f32 + 0.5;
        for x in 0..w {
            let cx = x as f32 + 0.5;
            let r_px = img.sample_bilinear_clamped(cx + dx, cy + dy);
            let g_px = img.get(x, y);
            let b_px = img.sample_bilinear_clamped(cx - dx, cy - dy);
            let a = r_px[3].max(g_px[3]).max(b_px[3]);
            let dst = &mut row[x * 4..x * 4 + 4];
            dst[0] = r_px[0];
            dst[1] = g_px[1];
            dst[2] = b_px[2];
            dst[3] = a;
        }
    });
    out
}

/// CRT scanlines combined with a horizontal VHS tracking wave.
pub fn apply_crt_vhs(img: &Image, scanline_strength: f32, tracking_jitter: f32, time_sec: f32) -> Image {
    if !valid_image(img) {
        return Image::new(img.w, img.h);
    }
    let scan = finite_or(scanline_strength, 0.0).clamp(0.0, 1.0);
    let jitter = finite_or(tracking_jitter, 0.0).max(0.0);
    let t = finite_or(time_sec, 0.0);
    let (w, h) = (img.w, img.h);
    let band_pos = (t * 0.25) - (t * 0.25).floor();
    let mut out = Image::new(w, h);

    out.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let v = y as f32 / h as f32;
        let d = (v - band_pos).abs().min(1.0 - (v - band_pos).abs());
        let band_env = (-d * d / 0.008).exp();
        let wave = (v * 40.0 + t * 12.0).sin() * 0.35 + (v * 180.0 + t * 47.0).sin() * 0.65 * band_env;
        let shift_x = jitter * wave;
        let scan_mod = if y % 2 == 1 { 1.0 - scan } else { 1.0 };
        let cy = y as f32 + 0.5;
        for x in 0..w {
            let p = img.sample_bilinear_clamped(x as f32 + 0.5 + shift_x, cy);
            let dst = &mut row[x * 4..x * 4 + 4];
            dst[0] = p[0] * scan_mod;
            dst[1] = p[1] * scan_mod;
            dst[2] = p[2] * scan_mod;
            dst[3] = p[3];
        }
    });
    out
}

/// Polar-coordinate mirrored kaleidoscope (`segments` clamped to `2..=16`).
pub fn apply_kaleidoscope(img: &Image, segments: u32, rotation_deg: f32) -> Image {
    if !valid_image(img) {
        return Image::new(img.w, img.h);
    }
    let segs = segments.clamp(2, 16) as f32;
    let rot = finite_or(rotation_deg, 0.0).to_radians();
    let wedge = std::f32::consts::TAU / segs;
    let (w, h) = (img.w, img.h);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let mut out = Image::new(w, h);

    out.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let dy = (y as f32 + 0.5) - cy;
        for x in 0..w {
            let dx = (x as f32 + 0.5) - cx;
            let r = (dx * dx + dy * dy).sqrt();
            let theta = (dy.atan2(dx) - rot).rem_euclid(std::f32::consts::TAU);
            let sector = (theta / wedge).floor() as u32;
            let local = theta - (sector as f32) * wedge;
            let folded = if sector % 2 == 1 { wedge - local } else { local };
            let src_angle = folded + rot;
            let sx = cx + r * src_angle.cos();
            let sy = cy + r * src_angle.sin();
            let p = img.sample_bilinear_clamped(sx, sy);
            row[x * 4..x * 4 + 4].copy_from_slice(&p);
        }
    });
    out
}

/// Live pixelate / mosaic box-averaged over `block_size × block_size` cells.
pub fn apply_pixelate(img: &Image, block_size: u32) -> Image {
    if !valid_image(img) {
        return Image::new(img.w, img.h);
    }
    let bs = block_size.max(1) as usize;
    if bs == 1 {
        return img.clone();
    }
    let (w, h) = (img.w, img.h);
    let mut out = Image::new(w, h);

    for by in (0..h).step_by(bs) {
        let y1 = (by + bs).min(h);
        for bx in (0..w).step_by(bs) {
            let x1 = (bx + bs).min(w);
            let avg = block_average(img, bx, x1, by, y1);
            for y in by..y1 {
                for x in bx..x1 {
                    let i = (y * w + x) * 4;
                    out.px[i..i + 4].copy_from_slice(&avg);
                }
            }
        }
    }
    out
}

fn block_average(img: &Image, x0: usize, x1: usize, y0: usize, y1: usize) -> [f32; 4] {
    let mut sum = [0.0f32; 4];
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get(x, y);
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
            sum[3] += p[3];
            count += 1;
        }
    }
    let inv = 1.0 / count.max(1) as f32;
    [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]
}

/// Beat-synced strobe flash (to white) or color invert, blended by `intensity` in `0..=1`.
pub fn apply_strobe(img: &mut Image, intensity: f32, invert: bool) {
    if !valid_image(img) {
        return;
    }
    let amt = finite_or(intensity, 0.0).clamp(0.0, 1.0);
    if amt <= 0.0 {
        return;
    }
    img.px.par_chunks_exact_mut(4).for_each(|p| {
        let a = finite_or(p[3], 0.0).clamp(0.0, 1.0);
        if a <= 1e-6 {
            return;
        }
        let r = finite_or(p[0] / a, 0.0);
        let g = finite_or(p[1] / a, 0.0);
        let b = finite_or(p[2] / a, 0.0);
        let target = if invert { [1.0 - r.clamp(0.0, 1.0), 1.0 - g.clamp(0.0, 1.0), 1.0 - b.clamp(0.0, 1.0)] } else { [1.0, 1.0, 1.0] };
        p[0] = (r + (target[0] - r) * amt) * a;
        p[1] = (g + (target[1] - g) * amt) * a;
        p[2] = (b + (target[2] - b) * amt) * a;
    });
}

/// Sobel edge-detection neon outline glow blended over the source image.
pub fn apply_edge_glow(img: &Image, threshold: f32, glow_color: [f32; 3], mix: f32) -> Image {
    if !valid_image(img) {
        return Image::new(img.w, img.h);
    }
    let thresh = finite_or(threshold, 0.1).clamp(0.0, 1.0);
    let gc = [finite_or(glow_color[0], 0.0).max(0.0), finite_or(glow_color[1], 1.0).max(0.0), finite_or(glow_color[2], 1.0).max(0.0)];
    let m = finite_or(mix, 1.0).clamp(0.0, 1.0);
    let (w, h) = (img.w, img.h);
    let lum = premul_luma_plane(img);
    let edge_hi = (thresh + 0.15).min(1.0).max(thresh + 1e-4);
    let mut out = Image::new(w, h);

    out.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mag = sobel_magnitude(&lum, w, h, x, y);
            let edge = smoothstep(thresh, edge_hi, mag);
            let orig = img.get(x, y);
            let weight = edge * m;
            let dst = &mut row[x * 4..x * 4 + 4];
            dst[0] = orig[0] + gc[0] * weight;
            dst[1] = orig[1] + gc[1] * weight;
            dst[2] = orig[2] + gc[2] * weight;
            dst[3] = orig[3].max(weight).clamp(0.0, 1.0);
        }
    });
    out
}

fn premul_luma_plane(img: &Image) -> Vec<f32> {
    let mut lum = vec![0.0f32; img.w * img.h];
    for (dst, p) in lum.iter_mut().zip(img.px.chunks_exact(4)) {
        *dst = luma([finite_or(p[0], 0.0), finite_or(p[1], 0.0), finite_or(p[2], 0.0)]);
    }
    lum
}

#[inline]
fn sample_plane_clamped(plane: &[f32], w: usize, h: usize, x: isize, y: isize) -> f32 {
    let cx = x.clamp(0, w as isize - 1) as usize;
    let cy = y.clamp(0, h as isize - 1) as usize;
    plane[cy * w + cx]
}

#[inline]
fn sobel_magnitude(lum: &[f32], w: usize, h: usize, x: usize, y: usize) -> f32 {
    let xi = x as isize;
    let yi = y as isize;
    let tl = sample_plane_clamped(lum, w, h, xi - 1, yi - 1);
    let tc = sample_plane_clamped(lum, w, h, xi, yi - 1);
    let tr = sample_plane_clamped(lum, w, h, xi + 1, yi - 1);
    let ml = sample_plane_clamped(lum, w, h, xi - 1, yi);
    let mr = sample_plane_clamped(lum, w, h, xi + 1, yi);
    let bl = sample_plane_clamped(lum, w, h, xi - 1, yi + 1);
    let bc = sample_plane_clamped(lum, w, h, xi, yi + 1);
    let br = sample_plane_clamped(lum, w, h, xi + 1, yi + 1);
    let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
    let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    (gx * gx + gy * gy).sqrt() * 0.25
}

/// Perspective 4-corner projection mapping warp.
///
/// `corners` specifies the normalized `[0..1]` destination positions for `[TL, TR, BR, BL]`.
pub fn apply_quad_warp(img: &Image, corners: [[f32; 2]; 4]) -> Image {
    if !valid_image(img) {
        return Image::new(img.w, img.h);
    }
    if corners.iter().any(|c| !c[0].is_finite() || !c[1].is_finite()) {
        return Image::new(img.w, img.h);
    }
    let Some(inv) = inverse_quad_homography(corners) else {
        return Image::new(img.w, img.h);
    };
    let (w, h) = (img.w, img.h);
    let inv_w = 1.0 / w as f64;
    let inv_h = 1.0 / h as f64;
    let mut out = Image::new(w, h);

    out.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let py = (y as f64 + 0.5) * inv_h;
        for x in 0..w {
            let px = (x as f64 + 0.5) * inv_w;
            let sw = inv[6] * px + inv[7] * py + inv[8];
            if sw.abs() < 1e-12 {
                continue;
            }
            let u = (inv[0] * px + inv[1] * py + inv[2]) / sw;
            let v = (inv[3] * px + inv[4] * py + inv[5]) / sw;
            if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                continue;
            }
            let p = img.sample_bilinear((u * w as f64) as f32, (v * h as f64) as f32);
            row[x * 4..x * 4 + 4].copy_from_slice(&p);
        }
    });
    out
}

/// Compute the inverse 3×3 homography mapping destination quad `corners` (`[TL, TR, BR, BL]`)
/// back to the unit square `[0, 1]²`.
fn inverse_quad_homography(corners: [[f32; 2]; 4]) -> Option<[f64; 9]> {
    let (x0, y0) = (corners[0][0] as f64, corners[0][1] as f64);
    let (x1, y1) = (corners[1][0] as f64, corners[1][1] as f64);
    let (x2, y2) = (corners[2][0] as f64, corners[2][1] as f64);
    let (x3, y3) = (corners[3][0] as f64, corners[3][1] as f64);

    let dx1 = x1 - x2;
    let dy1 = y1 - y2;
    let dx2 = x3 - x2;
    let dy2 = y3 - y2;
    let sx = x0 - x1 + x2 - x3;
    let sy = y0 - y1 + y2 - y3;

    let det = dx1 * dy2 - dx2 * dy1;
    if det.abs() < 1e-12 {
        return None;
    }
    let g = (sx * dy2 - dx2 * sy) / det;
    let h = (dx1 * sy - sx * dy1) / det;
    let a = x1 - x0 + g * x1;
    let b = x3 - x0 + h * x3;
    let c = x0;
    let d = y1 - y0 + g * y1;
    let e = y3 - y0 + h * y3;
    let f = y0;

    invert_mat3([a, b, c, d, e, f, g, h, 1.0])
}

/// Live VJ standalone wrapper for R1 video interlacing.
pub fn apply_video_interlace(img: &Image, second: Option<&Image>, cfg: &VideoInterlaceConfig, frame_idx: u64) -> Image {
    let mut out = img.clone();
    glitch::apply_video_interlace(&mut out, second, cfg, frame_idx);
    out
}

/// Live VJ standalone wrapper for R1 line/sync disruption & bit-crush.
pub fn apply_line_sync_disrupt(img: &Image, cfg: &LineSyncDisruptConfig) -> Image {
    let mut out = img.clone();
    glitch::apply_line_sync_disrupt(&mut out, cfg);
    out
}

/// Live VJ standalone wrapper for the R2 4-pass analog composite signal pipeline.
pub fn apply_analog_composite(img: &Image, history: Option<&Image>, next_history: Option<&mut Image>, cfg: &CompositeSignalConfig) -> Image {
    let mut out = img.clone();
    glitch::apply_analog_composite(&mut out, history, next_history, cfg);
    out
}

/// Live VJ standalone wrapper for Pass 4 rescan feedback/echo.
pub fn apply_feedback_rescan(img: &Image, history: Option<&Image>, echo_decay: f32, rescan_feedback: f32, zoom: f32, rotate_deg: f32) -> Image {
    let mut out = img.clone();
    glitch::apply_feedback_rescan(&mut out, history, echo_decay, rescan_feedback, zoom, rotate_deg);
    out
}

/// Live VJ standalone wrapper for R3 bounded-span pixel sorting.
pub fn apply_pixel_sort(img: &Image, cfg: &PixelSortConfig) -> Image {
    let mut out = img.clone();
    glitch::apply_pixel_sort(&mut out, cfg);
    out
}

/// Live VJ standalone wrapper for R3 address-line scrambling & stride skew.
pub fn apply_address_scramble(img: &Image, cfg: &AddressScrambleConfig) -> Image {
    let mut out = img.clone();
    glitch::apply_address_scramble(&mut out, cfg);
    out
}

/// Live VJ standalone wrapper for R3 macroblock SAD datamoshing.
pub fn apply_datamosh(img: &Image, prev: Option<&Image>, cfg: &DatamoshConfig) -> Image {
    let mut out = img.clone();
    glitch::apply_datamosh(&mut out, prev, cfg);
    out
}

fn invert_mat3(m: [f64; 9]) -> Option<[f64; 9]> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[1] * m[8] - m[2] * m[7]);
    let c11 = m[0] * m[8] - m[2] * m[6];
    let c12 = -(m[0] * m[7] - m[1] * m[6]);
    let c20 = m[1] * m[5] - m[2] * m[4];
    let c21 = -(m[0] * m[5] - m[2] * m[3]);
    let c22 = m[0] * m[4] - m[1] * m[3];
    Some([
        c00 * inv_det,
        c10 * inv_det,
        c20 * inv_det,
        c01 * inv_det,
        c11 * inv_det,
        c21 * inv_det,
        c02 * inv_det,
        c12 * inv_det,
        c22 * inv_det,
    ])
}

/// Supported Interactive Shader Format (ISF) input parameter types.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IsfInputType {
    #[serde(rename = "float")]
    Float,
    #[serde(rename = "bool")]
    Bool,
    #[serde(rename = "color")]
    Color,
    #[serde(rename = "point2D")]
    Point2D,
    #[serde(rename = "long")]
    Long,
    #[serde(rename = "image")]
    Image,
    #[serde(rename = "event")]
    Event,
}

/// A single parameter definition inside an ISF shader's `INPUTS` array.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IsfInput {
    #[serde(rename = "NAME")]
    pub name: String,
    #[serde(rename = "TYPE")]
    pub input_type: IsfInputType,
    #[serde(rename = "LABEL", default)]
    pub label: Option<String>,
    #[serde(rename = "DEFAULT", default)]
    pub default: Option<serde_json::Value>,
    #[serde(rename = "MIN", default)]
    pub min: Option<serde_json::Value>,
    #[serde(rename = "MAX", default)]
    pub max: Option<serde_json::Value>,
    #[serde(rename = "VALUES", default)]
    pub values: Vec<i64>,
    #[serde(rename = "LABELS", default)]
    pub labels: Vec<String>,
}

/// Parsed metadata from the leading `/*{ ... }*/` JSON header of a Vidvox ISF `.fs` shader.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IsfShaderSpec {
    #[serde(rename = "DESCRIPTION", default)]
    pub description: String,
    #[serde(rename = "CREDIT", default)]
    pub credit: String,
    #[serde(rename = "ISFVSN", default)]
    pub isfvsn: String,
    #[serde(rename = "CATEGORIES", default)]
    pub categories: Vec<String>,
    #[serde(rename = "INPUTS", default)]
    pub inputs: Vec<IsfInput>,
}

impl IsfShaderSpec {
    /// Extract and parse the leading `/*{ ... }*/` JSON header block from an ISF `.fs` source.
    pub fn parse(source: &str) -> Result<Self, String> {
        let json_slice = extract_isf_json(source)?;
        serde_json::from_str::<Self>(json_slice).map_err(|e| format!("invalid ISF JSON header: {e}"))
    }
}

fn extract_isf_json(source: &str) -> Result<&str, String> {
    let trimmed = source.strip_prefix('\u{feff}').unwrap_or(source).trim_start();
    let rest = trimmed.strip_prefix("/*").ok_or_else(|| "ISF shader must start with a /*{ ... }*/ header comment".to_string())?;
    let end = rest.find("*/").ok_or_else(|| "unterminated ISF /* header comment".to_string())?;
    let body = rest[..end].trim();
    if !body.starts_with('{') || !body.ends_with('}') {
        return Err("ISF header comment must contain a JSON object".to_string());
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::image::Image;
use crate::vfx::glitch::{
    self, AddressScrambleConfig, CompositeSignalConfig, DatamoshConfig, LineSyncDisruptConfig, PixelSortConfig, VideoInterlaceConfig,
};
    use crate::vj_fx::{
        IsfInputType, IsfShaderSpec, apply_chroma_key, apply_crt_vhs, apply_edge_glow, apply_kaleidoscope, apply_luma_key, apply_pixelate, apply_quad_warp,
        apply_rgb_split, apply_strobe,
    };

    #[test]
    fn chroma_key_removes_green_and_preserves_red() {
        let mut img = Image::new(2, 1);
        img.px[0..4].copy_from_slice(&[0.0, 1.0, 0.0, 1.0]); // pure green
        img.px[4..8].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]); // pure red
        apply_chroma_key(&mut img, [0.0, 1.0, 0.0], 0.2, 0.05, 0.5);

        assert!(img.get(0, 0)[3] < 0.01, "green pixel should be keyed out");
        assert!((img.get(1, 0)[3] - 1.0).abs() < 1e-4, "red pixel should remain opaque");
        assert!((img.get(1, 0)[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn chroma_key_suppresses_green_spill() {
        let mut img = Image::filled(1, 1, [0.5, 0.8, 0.5, 1.0]);
        apply_chroma_key(&mut img, [0.0, 1.0, 0.0], 0.05, 0.02, 1.0);
        let p = img.get(0, 0);
        assert!(p[3] > 0.5);
        let straight_g = p[1] / p[3];
        let straight_r = p[0] / p[3];
        assert!((straight_g - straight_r).abs() < 1e-3, "green spill should be suppressed down to max(r, b)");
    }

    #[test]
    fn luma_key_normal_and_inverted() {
        let mut img = Image::new(2, 1);
        img.px[0..4].copy_from_slice(&[0.05, 0.05, 0.05, 1.0]); // dark
        img.px[4..8].copy_from_slice(&[0.9, 0.9, 0.9, 1.0]); // bright

        let mut normal = img.clone();
        apply_luma_key(&mut normal, 0.2, 1.0, 0.0, false);
        assert!(normal.get(0, 0)[3] < 1e-4);
        assert!((normal.get(1, 0)[3] - 1.0).abs() < 1e-4);

        apply_luma_key(&mut img, 0.2, 1.0, 0.0, true);
        assert!((img.get(0, 0)[3] - 1.0).abs() < 1e-4);
        assert!(img.get(1, 0)[3] < 1e-4);
    }

    #[test]
    fn rgb_split_shifts_red_and_blue_oppositely() {
        let mut img = Image::filled(9, 5, [0.0, 0.0, 0.0, 1.0]);
        let i = (2 * 9 + 4) * 4;
        img.px[i..i + 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);

        let out = apply_rgb_split(&img, 2.0, 0.0);
        // Center keeps green only
        assert!(out.get(4, 2)[1] > 0.9);
        assert!(out.get(4, 2)[0] < 0.1);
        assert!(out.get(4, 2)[2] < 0.1);
        // Red sampled at x + 2 -> pixel at x = 2 reads from x = 4
        assert!(out.get(2, 2)[0] > 0.9);
        // Blue sampled at x - 2 -> pixel at x = 6 reads from x = 4
        assert!(out.get(6, 2)[2] > 0.9);
    }

    #[test]
    fn crt_vhs_darkens_odd_scanlines_and_handles_jitter() {
        let img = Image::filled(8, 4, [0.8, 0.8, 0.8, 1.0]);
        let out = apply_crt_vhs(&img, 0.5, 2.0, 1.25);
        assert!((out.get(4, 0)[0] - 0.8).abs() < 1e-3, "even scanline preserved");
        assert!((out.get(4, 1)[0] - 0.4).abs() < 1e-3, "odd scanline darkened by 50%");
        assert!((out.get(4, 1)[3] - 1.0).abs() < 1e-4, "alpha preserved");
    }

    #[test]
    fn kaleidoscope_produces_symmetric_output() {
        let mut img = Image::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                let i = (y * 16 + x) * 4;
                img.px[i] = x as f32 / 15.0;
                img.px[i + 1] = y as f32 / 15.0;
                img.px[i + 2] = 0.5;
                img.px[i + 3] = 1.0;
            }
        }
        let out = apply_kaleidoscope(&img, 4, 0.0);
        // With 4 mirrored segments at 0 deg rotation, (+dx, +dy) and (-dx, +dy) are mirror-symmetric
        let a = out.get(12, 10);
        let b = out.get(3, 10);
        assert!((a[0] - b[0]).abs() < 1e-3);
        assert!((a[1] - b[1]).abs() < 1e-3);
        assert!((a[3] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn pixelate_averages_blocks_uniformly() {
        let mut img = Image::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                let v = if x < 2 && y < 2 { (x + y) as f32 * 0.25 } else { 1.0 };
                let i = (y * 4 + x) * 4;
                img.px[i..i + 4].copy_from_slice(&[v, v, v, 1.0]);
            }
        }
        let out = apply_pixelate(&img, 2);
        let expected = (0.0 + 0.25 + 0.25 + 0.5) / 4.0;
        for y in 0..2 {
            for x in 0..2 {
                assert!((out.get(x, y)[0] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn strobe_flash_and_invert() {
        let mut flash = Image::filled(2, 2, [0.2, 0.4, 0.6, 1.0]);
        apply_strobe(&mut flash, 1.0, false);
        assert!((flash.get(0, 0)[0] - 1.0).abs() < 1e-5);
        assert!((flash.get(0, 0)[1] - 1.0).abs() < 1e-5);
        assert!((flash.get(0, 0)[2] - 1.0).abs() < 1e-5);

        let mut inv = Image::filled(2, 2, [0.2, 0.4, 0.6, 1.0]);
        apply_strobe(&mut inv, 1.0, true);
        assert!((inv.get(0, 0)[0] - 0.8).abs() < 1e-5);
        assert!((inv.get(0, 0)[1] - 0.6).abs() < 1e-5);
        assert!((inv.get(0, 0)[2] - 0.4).abs() < 1e-5);
    }

    #[test]
    fn edge_glow_highlights_step_edge_and_leaves_flat_area_alone() {
        let mut img = Image::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                let v = if x >= 4 { 1.0 } else { 0.0 };
                let i = (y * 8 + x) * 4;
                img.px[i..i + 4].copy_from_slice(&[v, v, v, 1.0]);
            }
        }
        let out = apply_edge_glow(&img, 0.2, [0.0, 1.0, 0.5], 1.0);
        // Flat black left edge should have zero glow
        assert!(out.get(0, 4)[1] < 1e-4);
        // Step boundary at x=3..4 should have strong cyan-green glow
        assert!(out.get(3, 4)[1] > 0.8);
        assert!(out.get(3, 4)[2] > 0.4);
    }

    #[test]
    fn quad_warp_identity_and_inset() {
        let mut img = Image::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                let i = (y * 8 + x) * 4;
                img.px[i..i + 4].copy_from_slice(&[x as f32 / 7.0, y as f32 / 7.0, 0.5, 1.0]);
            }
        }
        let id = apply_quad_warp(&img, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        for y in 0..8 {
            for x in 0..8 {
                let a = img.get(x, y);
                let b = id.get(x, y);
                for k in 0..4 {
                    assert!((a[k] - b[k]).abs() < 1e-4);
                }
            }
        }

        // Inset quad occupying [0.25..0.75]² -> corner (0, 0) must be transparent, center opaque
        let inset = apply_quad_warp(&img, [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]);
        assert!(inset.get(0, 0)[3] < 1e-5);
        assert!((inset.get(4, 4)[3] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn non_finite_inputs_never_produce_nan() {
        let mut img = Image::filled(4, 4, [0.5, 0.5, 0.5, 1.0]);
        apply_chroma_key(&mut img, [f32::NAN, f32::INFINITY, 0.0], f32::NAN, f32::NEG_INFINITY, f32::NAN);
        apply_luma_key(&mut img, f32::NAN, f32::INFINITY, f32::NAN, false);
        apply_strobe(&mut img, f32::NAN, true);
        let a = apply_rgb_split(&img, f32::NAN, f32::INFINITY);
        let b = apply_crt_vhs(&a, f32::NAN, f32::INFINITY, f32::NAN);
        let c = apply_kaleidoscope(&b, 0, f32::NAN);
        let d = apply_edge_glow(&c, f32::NAN, [f32::NAN, 1.0, 0.0], f32::NAN);
        let e = apply_quad_warp(&d, [[f32::NAN, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        assert!(e.px.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn isf_shader_spec_parses_all_input_types() {
        let src = r#"/*{
            "DESCRIPTION": "Neon Kaleido Glitch",
            "CREDIT": "Splicy VJ Lab",
            "ISFVSN": "2.0",
            "CATEGORIES": ["Stylize", "Glitch"],
            "INPUTS": [
                {"NAME": "inputImage", "TYPE": "image"},
                {"NAME": "amount", "TYPE": "float", "DEFAULT": 0.5, "MIN": 0.0, "MAX": 1.0},
                {"NAME": "invert", "TYPE": "bool", "DEFAULT": false},
                {"NAME": "tint", "TYPE": "color", "DEFAULT": [1.0, 0.0, 0.5, 1.0]},
                {"NAME": "center", "TYPE": "point2D", "DEFAULT": [0.5, 0.5], "MIN": [0.0, 0.0], "MAX": [1.0, 1.0]},
                {"NAME": "mode", "TYPE": "long", "DEFAULT": 0, "VALUES": [0, 1], "LABELS": ["Normal", "Mirror"]},
                {"NAME": "trigger", "TYPE": "event"}
            ]
        }*/
        void main() { gl_FragColor = IMG_THIS_PIXEL(inputImage); }
        "#;

        let spec = IsfShaderSpec::parse(src).expect("valid ISF header should parse");
        assert_eq!(spec.description, "Neon Kaleido Glitch");
        assert_eq!(spec.credit, "Splicy VJ Lab");
        assert_eq!(spec.isfvsn, "2.0");
        assert_eq!(spec.categories, vec!["Stylize", "Glitch"]);
        assert_eq!(spec.inputs.len(), 7);
        assert_eq!(spec.inputs[0].input_type, IsfInputType::Image);
        assert_eq!(spec.inputs[1].input_type, IsfInputType::Float);
        assert_eq!(spec.inputs[1].default, Some(json!(0.5)));
        assert_eq!(spec.inputs[1].min, Some(json!(0.0)));
        assert_eq!(spec.inputs[1].max, Some(json!(1.0)));
        assert_eq!(spec.inputs[2].input_type, IsfInputType::Bool);
        assert_eq!(spec.inputs[3].input_type, IsfInputType::Color);
        assert_eq!(spec.inputs[4].input_type, IsfInputType::Point2D);
        assert_eq!(spec.inputs[5].input_type, IsfInputType::Long);
        assert_eq!(spec.inputs[5].values, vec![0, 1]);
        assert_eq!(spec.inputs[6].input_type, IsfInputType::Event);
    }

    #[test]
    fn isf_shader_spec_rejects_invalid_headers() {
        assert!(IsfShaderSpec::parse("void main() {}").is_err());
        assert!(IsfShaderSpec::parse("/* { \"ISFVSN\": \"2.0\" }").is_err());
        assert!(IsfShaderSpec::parse("/* not json */").is_err());
        assert!(IsfShaderSpec::parse("/*{ \"INPUTS\": [{\"NAME\": \"x\", \"TYPE\": \"unknown\"}] }*/").is_err());
    }
}
