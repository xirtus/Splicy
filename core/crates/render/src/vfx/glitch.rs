//! Video interlacing, line/sync disruptions, 4-pass analog composite signal emulation,
//! and digital databending kernels (R1, R2, R3).
//!
//! All kernels operate deterministically on [`Image`] (premultiplied linear-light RGBA `f32`),
//! preserve image dimensions `(w, h)`, keep all outputs finite with alpha in `[0.0, 1.0]`,
//! and behave as identity pass-through when mix/intensity parameters are zero.

#![forbid(unsafe_code)]

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::effects::{dec, enc};
use crate::image::Image;
use crate::vfx::{hash01, luma, smoothstep};

// ---------------------------------------------------------------------------
// Configuration types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum InterlaceMode {
    #[default]
    FieldWeave,
    OddEvenInterleave,
    CombEnhance,
    ScanlineSkip,
}

impl InterlaceMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::OddEvenInterleave,
            2 => Self::CombEnhance,
            3 => Self::ScanlineSkip,
            _ => Self::FieldWeave,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldOrder {
    #[default]
    TopFirst,
    BottomFirst,
}

impl FieldOrder {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::BottomFirst,
            _ => Self::TopFirst,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoInterlaceConfig {
    pub mode: InterlaceMode,
    pub field_order: FieldOrder,
    pub line_height: u32,
    pub comb_amount: f32,
    pub scanline_skip_prob: f32,
    pub time_sec: f32,
    pub mix: f32,
}

impl Default for VideoInterlaceConfig {
    fn default() -> Self {
        Self {
            mode: InterlaceMode::FieldWeave,
            field_order: FieldOrder::TopFirst,
            line_height: 1,
            comb_amount: 0.45,
            scanline_skip_prob: 0.0,
            time_sec: 0.0,
            mix: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineSyncDisruptConfig {
    pub hsync_tear: f32,
    pub hsync_shear: f32,
    pub vsync_roll: f32,
    pub frame_collapse: f32,
    pub bit_crush_bits: u32,
    pub posterize_levels: u32,
    pub time_sec: f32,
    pub seed: u32,
}

impl Default for LineSyncDisruptConfig {
    fn default() -> Self {
        Self {
            hsync_tear: 0.25,
            hsync_shear: 0.0,
            vsync_roll: 0.0,
            frame_collapse: 0.0,
            bit_crush_bits: 8,
            posterize_levels: 64,
            time_sec: 0.0,
            seed: 1337,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnalogStandard {
    #[default]
    Ntsc358,
    Pal443,
}

impl AnalogStandard {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Pal443,
            _ => Self::Ntsc358,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompositeSignalConfig {
    pub standard: AnalogStandard,
    pub bandwidth_14mhz: f32,
    pub dot_crawl: f32,
    pub yc_crosstalk: f32,
    pub chroma_bleed: f32,
    pub burst_phase_deg: f32,
    pub hue_drift: f32,
    pub rgb_split_px: f32,
    pub voltage_fold: f32,
    pub fold_resonance: f32,
    pub loose_sync: f32,
    pub echo_decay: f32,
    pub rescan_feedback: f32,
    pub rescan_zoom: f32,
    pub rescan_rotate_deg: f32,
    pub time_sec: f32,
    pub mix: f32,
}

impl Default for CompositeSignalConfig {
    fn default() -> Self {
        Self {
            standard: AnalogStandard::Ntsc358,
            bandwidth_14mhz: 0.75,
            dot_crawl: 0.25,
            yc_crosstalk: 0.20,
            chroma_bleed: 0.30,
            burst_phase_deg: 0.0,
            hue_drift: 0.15,
            rgb_split_px: 2.0,
            voltage_fold: 0.0,
            fold_resonance: 0.35,
            loose_sync: 0.15,
            echo_decay: 0.45,
            rescan_feedback: 0.25,
            rescan_zoom: 1.015,
            rescan_rotate_deg: 0.5,
            time_sec: 0.0,
            mix: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PixelSortDirection {
    #[default]
    Horizontal,
    Vertical,
    Diagonal,
}

impl PixelSortDirection {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Vertical,
            2 => Self::Diagonal,
            _ => Self::Horizontal,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PixelSortKey {
    #[default]
    Luminance,
    Hue,
    Saturation,
    Red,
}

impl PixelSortKey {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Hue,
            2 => Self::Saturation,
            3 => Self::Red,
            _ => Self::Luminance,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PixelSortConfig {
    pub direction: PixelSortDirection,
    pub sort_key: PixelSortKey,
    pub threshold_low: f32,
    pub threshold_high: f32,
    pub max_span_px: u32,
    pub reverse: bool,
    pub mix: f32,
}

impl Default for PixelSortConfig {
    fn default() -> Self {
        Self {
            direction: PixelSortDirection::Horizontal,
            sort_key: PixelSortKey::Luminance,
            threshold_low: 0.20,
            threshold_high: 0.85,
            max_span_px: 128,
            reverse: false,
            mix: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AddressScrambleConfig {
    pub scramble_amount: f32,
    pub block_size: u32,
    pub xor_mask: u32,
    pub stride_skew: i32,
    pub channel_shift: u32,
    pub seed: u32,
}

impl Default for AddressScrambleConfig {
    fn default() -> Self {
        Self { scramble_amount: 0.40, block_size: 16, xor_mask: 27, stride_skew: 0, channel_shift: 0, seed: 42 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DatamoshConfig {
    pub amount: f32,
    pub block_size: u32,
    pub mv_warp: f32,
    pub drop_i_frames: bool,
    pub fb_corrupt: f32,
    pub seed: u32,
}

impl Default for DatamoshConfig {
    fn default() -> Self {
        Self { amount: 0.65, block_size: 16, mv_warp: 1.50, drop_i_frames: true, fb_corrupt: 0.20, seed: 777 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeedbackRescanConfig {
    pub echo_decay: f32,
    pub rescan_feedback: f32,
    pub zoom: f32,
    pub rotate_deg: f32,
}

impl Default for FeedbackRescanConfig {
    fn default() -> Self {
        Self { echo_decay: 0.45, rescan_feedback: 0.25, zoom: 1.015, rotate_deg: 0.5 }
    }
}

// ---------------------------------------------------------------------------
// Shared sanitation & sampling helpers
// ---------------------------------------------------------------------------

#[inline]
fn valid_image(img: &Image) -> bool {
    img.w > 0 && img.h > 0 && img.w.checked_mul(img.h).and_then(|n| n.checked_mul(4)).is_some_and(|len| img.px.len() >= len)
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_pixel(p: [f32; 4]) -> [f32; 4] {
    let a = finite_or(p[3], 0.0).clamp(0.0, 1.0);
    [finite_or(p[0], 0.0).max(0.0), finite_or(p[1], 0.0).max(0.0), finite_or(p[2], 0.0).max(0.0), a]
}

#[inline]
fn blend_pixel(orig: [f32; 4], fx: [f32; 4], mix: f32) -> [f32; 4] {
    let s = sanitize_pixel(fx);
    let o = sanitize_pixel(orig);
    [o[0] + (s[0] - o[0]) * mix, o[1] + (s[1] - o[1]) * mix, o[2] + (s[2] - o[2]) * mix, (o[3] + (s[3] - o[3]) * mix).clamp(0.0, 1.0)]
}

#[inline]
fn straight_srgb_of(p: [f32; 4]) -> ([f32; 3], f32) {
    let a = finite_or(p[3], 0.0).clamp(0.0, 1.0);
    if a <= 1e-6 {
        return ([0.0; 3], a);
    }
    let lin = [finite_or(p[0] / a, 0.0), finite_or(p[1] / a, 0.0), finite_or(p[2] / a, 0.0)];
    (enc(lin), a)
}

#[inline]
fn premul_linear_from_srgb(srgb: [f32; 3], alpha: f32) -> [f32; 4] {
    let a = finite_or(alpha, 0.0).clamp(0.0, 1.0);
    let lin = dec([
        finite_or(srgb[0], 0.0).clamp(0.0, 1.0),
        finite_or(srgb[1], 0.0).clamp(0.0, 1.0),
        finite_or(srgb[2], 0.0).clamp(0.0, 1.0),
    ]);
    [lin[0] * a, lin[1] * a, lin[2] * a, a]
}

#[inline]
fn sample_wrapped_h_clamped_v(img: &Image, x: f32, y: f32) -> [f32; 4] {
    let w = img.w as f32;
    let h = img.h as f32;
    let wx = x.rem_euclid(w);
    let cy = y.clamp(0.5, h - 0.5);
    img.sample_bilinear_clamped(wx, cy)
}

// ---------------------------------------------------------------------------
// R1: Video Interlacing
// ---------------------------------------------------------------------------

fn sample_second_field(src: &Image, second: Option<&Image>, x: usize, y: usize, dx: f32) -> [f32; 4] {
    match second {
        Some(b) if valid_image(b) => {
            if dx.abs() <= 1e-5 && b.w == src.w && b.h == src.h {
                b.get(x, y)
            } else {
                let sx = (x as f32 + 0.5 + dx) * b.w as f32 / src.w as f32;
                let sy = (y as f32 + 0.5) * b.h as f32 / src.h as f32;
                b.sample_bilinear_clamped(sx, sy)
            }
        }
        _ => {
            if dx.abs() <= 1e-5 {
                src.get(x, y)
            } else {
                src.sample_bilinear_clamped(x as f32 + 0.5 + dx, y as f32 + 0.5)
            }
        }
    }
}

fn interlace_row(
    src: &Image,
    second: Option<&Image>,
    cfg: &VideoInterlaceConfig,
    frame_idx: u64,
    y: usize,
    row: &mut [f32],
    synthetic_dx: f32,
) {
    let w = src.w;
    let line_h = cfg.line_height.clamp(1, 16) as usize;
    let comb = finite_or(cfg.comb_amount, 0.0).clamp(0.0, 1.0);
    let skip_prob = finite_or(cfg.scanline_skip_prob, 0.0).clamp(0.0, 1.0);
    let mix = finite_or(cfg.mix, 1.0).clamp(0.0, 1.0);
    let band = y / line_h;
    let top_first = cfg.field_order == FieldOrder::TopFirst;
    let parity = (frame_idx & 1) == 1;
    let odd_band = band % 2 == 1;

    let use_second = match cfg.mode {
        InterlaceMode::FieldWeave => odd_band ^ !top_first,
        InterlaceMode::OddEvenInterleave => (odd_band ^ !top_first) ^ parity,
        InterlaceMode::CombEnhance => odd_band ^ !top_first,
        InterlaceMode::ScanlineSkip => odd_band ^ !top_first,
    };

    let skip_line = skip_prob > 0.0 && hash01(band as i64, frame_idx as i64, 0x517c_c1b7, 19) < skip_prob;
    let has_second = second.is_some_and(valid_image);

    for x in 0..w {
        let a_px = src.get(x, y);
        if skip_line {
            let blank = [0.0, 0.0, 0.0, a_px[3].clamp(0.0, 1.0)];
            row[x * 4..x * 4 + 4].copy_from_slice(&blend_pixel(a_px, blank, mix));
            continue;
        }
        let b_px = sample_second_field(src, second, x, y, if has_second { 0.0 } else { synthetic_dx });
        let mut out_px = if use_second { b_px } else { a_px };

        if cfg.mode == InterlaceMode::CombEnhance {
            let diff = (luma([a_px[0], a_px[1], a_px[2]]) - luma([b_px[0], b_px[1], b_px[2]])).abs();
            let tooth_gate = smoothstep(0.05, 0.15, diff);
            if tooth_gate > 0.0 && comb > 0.0 {
                let sign = if odd_band { 1.0 } else { -1.0 };
                let shift = sign * comb * 8.0 * tooth_gate;
                let comb_px = if use_second {
                    let comb_dx = if has_second { shift } else { synthetic_dx + shift };
                    sample_second_field(src, second, x, y, comb_dx)
                } else {
                    src.sample_bilinear_clamped(x as f32 + 0.5 + shift, y as f32 + 0.5)
                };
                out_px = blend_pixel(out_px, comb_px, tooth_gate);
            }
        }
        row[x * 4..x * 4 + 4].copy_from_slice(&blend_pixel(a_px, out_px, mix));
    }
}

/// Apply R1 video interlacing (field weaving, odd/even frame interleave, comb artifact enhancement,
/// or deterministic scanline skipping) using `second` or a synthetic horizontal field-shear fallback.
pub fn apply_video_interlace(img: &mut Image, second: Option<&Image>, cfg: &VideoInterlaceConfig, frame_idx: u64) {
    if !valid_image(img) {
        return;
    }
    let mix = finite_or(cfg.mix, 1.0).clamp(0.0, 1.0);
    if mix <= 0.0 {
        return;
    }
    let comb = finite_or(cfg.comb_amount, 0.0).clamp(0.0, 1.0);
    let skip = finite_or(cfg.scanline_skip_prob, 0.0).clamp(0.0, 1.0);
    if second.is_none() && comb <= 0.0 && skip <= 0.0 {
        return;
    }
    let t = finite_or(cfg.time_sec, 0.0);
    let synthetic_dx = comb * 4.0 * (t * std::f32::consts::TAU * 30.0 + (frame_idx as f32) * 1.1 + 0.45).sin();
    let src = img.clone();
    let w = img.w;

    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        interlace_row(&src, second, cfg, frame_idx, y, row, synthetic_dx);
    });
}

// ---------------------------------------------------------------------------
// R1: Line & Sync Disruptions
// ---------------------------------------------------------------------------

#[inline]
fn quantize_channel(v: f32, bit_crush_bits: u32, posterize_levels: u32) -> f32 {
    let mut out = v.clamp(0.0, 1.0);
    if bit_crush_bits < 8 {
        let steps = ((1u32 << bit_crush_bits.clamp(1, 7)) - 1) as f32;
        out = (out * steps).round() / steps;
    }
    if posterize_levels < 64 {
        let steps = (posterize_levels.clamp(2, 63) - 1) as f32;
        out = (out * steps).round() / steps;
    }
    out
}

fn line_sync_row_geometry(src: &Image, cfg: &LineSyncDisruptConfig, y: usize, row: &mut [f32]) {
    let (w, h) = (src.w, src.h);
    let t = finite_or(cfg.time_sec, 0.0);
    let tear = finite_or(cfg.hsync_tear, 0.0).clamp(0.0, 1.0);
    let shear = finite_or(cfg.hsync_shear, 0.0).clamp(-1.0, 1.0);
    let roll = finite_or(cfg.vsync_roll, 0.0).clamp(-1.0, 1.0);
    let collapse = finite_or(cfg.frame_collapse, 0.0).clamp(0.0, 1.0);

    let v = (y as f32 + 0.5) / h as f32;
    let active_scale = (1.0 - collapse * 0.92).max(0.05);
    let active_half = 0.5 * active_scale;
    let dy = v - 0.5;

    if collapse > 0.0 && dy.abs() > active_half {
        let edge_dist = (dy.abs() - active_half) / (0.025 * collapse + 1e-4);
        let bloom = (-edge_dist * edge_dist).exp() * collapse * 0.65;
        for x in 0..w {
            let a = src.get(x, y)[3].clamp(0.0, 1.0);
            row[x * 4..x * 4 + 4].copy_from_slice(&[bloom * a, bloom * a, bloom * a, a]);
        }
        return;
    }

    let v_collapsed = if collapse > 0.0 { 0.5 + dy / active_scale } else { v };
    let roll_shift = if roll.abs() > 1e-5 { (roll * (t * 0.8 + 0.25)).rem_euclid(1.0) } else { 0.0 };
    let v_rolled = (v_collapsed + roll_shift).rem_euclid(1.0);
    let blanking_bar = roll.abs() > 1e-4 && v_rolled < 0.03;

    let band = y / 6;
    let time_bucket = (t * 24.0).floor() as i64;
    let tear_hash = hash01(band as i64, time_bucket, cfg.seed as i64, 0x7ea4);
    let tear_px = if tear > 0.0 && tear_hash > 1.0 - tear * 0.65 {
        let dir = hash01(band as i64 + 97, time_bucket, cfg.seed as i64, 0x319d) * 2.0 - 1.0;
        dir * tear * 0.35 * w as f32
    } else {
        0.0
    };
    let shear_px = if shear.abs() > 1e-5 {
        shear * 0.20 * w as f32 * ((v * 12.0 + t * 5.0).sin() + 0.5 * ((v * 3.0 + t * 1.7).fract() - 0.5))
    } else {
        0.0
    };
    let sy = v_rolled * h as f32;
    let center_bloom = if collapse > 0.0 { collapse * 0.9 * (-((dy / 0.025).powi(2))).exp() } else { 0.0 };

    for x in 0..w {
        let mut p = sample_wrapped_h_clamped_v(src, x as f32 + 0.5 + tear_px + shear_px, sy);
        if blanking_bar {
            p[0] *= 0.08;
            p[1] *= 0.08;
            p[2] *= 0.08;
        }
        if center_bloom > 0.0 {
            p[0] += center_bloom * p[3];
            p[1] += center_bloom * p[3];
            p[2] += center_bloom * p[3];
        }
        if cfg.bit_crush_bits < 8 || cfg.posterize_levels < 64 {
            let (mut srgb, a) = straight_srgb_of(p);
            srgb[0] = quantize_channel(srgb[0], cfg.bit_crush_bits, cfg.posterize_levels);
            srgb[1] = quantize_channel(srgb[1], cfg.bit_crush_bits, cfg.posterize_levels);
            srgb[2] = quantize_channel(srgb[2], cfg.bit_crush_bits, cfg.posterize_levels);
            p = premul_linear_from_srgb(srgb, a);
        }
        row[x * 4..x * 4 + 4].copy_from_slice(&sanitize_pixel(p));
    }
}

/// Apply R1 horizontal tearing/shear, V-sync roll, frame collapse, bit-crushing, and posterization.
pub fn apply_line_sync_disrupt(img: &mut Image, cfg: &LineSyncDisruptConfig) {
    if !valid_image(img) {
        return;
    }
    let no_geom = finite_or(cfg.hsync_tear, 0.0) <= 0.0
        && finite_or(cfg.hsync_shear, 0.0) == 0.0
        && finite_or(cfg.vsync_roll, 0.0) == 0.0
        && finite_or(cfg.frame_collapse, 0.0) <= 0.0;
    if no_geom && cfg.bit_crush_bits >= 8 && cfg.posterize_levels >= 64 {
        return;
    }
    let src = img.clone();
    let w = img.w;
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        line_sync_row_geometry(&src, cfg, y, row);
    });
}

// ---------------------------------------------------------------------------
// R2: 4-Pass Analog Composite Signal Pipeline
// ---------------------------------------------------------------------------

#[inline]
fn rgb_to_yiq_pal(rgb: [f32; 3], standard: AnalogStandard, y: usize) -> [f32; 3] {
    let lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    match standard {
        AnalogStandard::Ntsc358 => {
            let i = 0.5957 * rgb[0] - 0.2744 * rgb[1] - 0.3213 * rgb[2];
            let q = 0.2115 * rgb[0] - 0.5226 * rgb[1] + 0.3111 * rgb[2];
            [lum, i, q]
        }
        AnalogStandard::Pal443 => {
            let v_sign = if y.is_multiple_of(2) { 1.0 } else { -1.0 };
            let u = -0.14713 * rgb[0] - 0.28886 * rgb[1] + 0.436 * rgb[2];
            let v = (0.615 * rgb[0] - 0.51499 * rgb[1] - 0.10001 * rgb[2]) * v_sign;
            [lum, u, v]
        }
    }
}

#[inline]
fn yiq_pal_to_rgb(ycc: [f32; 3], standard: AnalogStandard, y: usize) -> [f32; 3] {
    let lum = ycc[0];
    match standard {
        AnalogStandard::Ntsc358 => {
            let (i, q) = (ycc[1], ycc[2]);
            [lum + 0.9563 * i + 0.6210 * q, lum - 0.2721 * i - 0.6474 * q, lum - 1.1070 * i + 1.7046 * q]
        }
        AnalogStandard::Pal443 => {
            let v_sign = if y.is_multiple_of(2) { 1.0 } else { -1.0 };
            let (u, v) = (ycc[1], ycc[2] * v_sign);
            [lum + 1.13983 * v, lum - 0.39465 * u - 0.58060 * v, lum + 2.03211 * u]
        }
    }
}

#[inline]
fn wavefold_resonant(v: f32, gain: f32, resonance: f32) -> f32 {
    let x = v * gain * 0.5 + 0.5;
    let tri = ((x - x.floor()) * 2.0 - 1.0).abs() * 2.0 - 1.0;
    let ring = 0.15 * resonance * (v * gain * std::f32::consts::PI).sin();
    (tri + ring).clamp(-1.5, 1.5)
}

/// Pass 1: Pre-encode RGB lateral gun convergence split -> sRGB -> NTSC YIQ / PAL YUV `[Y, C1, C2, A]`.
pub fn pass1_encode_yiq_pal(src: &Image, cfg: &CompositeSignalConfig) -> Vec<[f32; 4]> {
    let (w, h) = (src.w, src.h);
    let split = finite_or(cfg.rgb_split_px, 0.0).clamp(0.0, 32.0);
    let mut out = vec![[0.0f32; 4]; w * h];

    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let cy = y as f32 + 0.5;
        for x in 0..w {
            let cx = x as f32 + 0.5;
            let (r_px, g_px, b_px) = if split > 1e-5 {
                (src.sample_bilinear_clamped(cx + split, cy), src.get(x, y), src.sample_bilinear_clamped(cx - split, cy))
            } else {
                let p = src.get(x, y);
                (p, p, p)
            };
            let a = finite_or(g_px[3], 0.0).clamp(0.0, 1.0);
            let r_srgb = straight_srgb_of(r_px).0[0];
            let g_srgb = straight_srgb_of(g_px).0[1];
            let b_srgb = straight_srgb_of(b_px).0[2];
            let enc_ycc = rgb_to_yiq_pal([r_srgb, g_srgb, b_srgb], cfg.standard, y);
            row[x] = [enc_ycc[0], enc_ycc[1], enc_ycc[2], a];
        }
    });
    out
}

fn corrupt_row(row_in: &[[f32; 4]], row_out: &mut [[f32; 4]], y: usize, cfg: &CompositeSignalConfig) {
    let w = row_in.len();
    let bw = finite_or(cfg.bandwidth_14mhz, 0.75).clamp(0.05, 1.0);
    let dot_crawl = finite_or(cfg.dot_crawl, 0.0).clamp(0.0, 1.0);
    let crosstalk = finite_or(cfg.yc_crosstalk, 0.0).clamp(0.0, 1.0);
    let bleed = finite_or(cfg.chroma_bleed, 0.0).clamp(0.0, 1.0);
    let burst_rad = finite_or(cfg.burst_phase_deg, 0.0).to_radians();
    let hue_drift = finite_or(cfg.hue_drift, 0.0).clamp(0.0, 1.0);
    let fold = finite_or(cfg.voltage_fold, 0.0).clamp(0.0, 1.0);
    let fold_res = finite_or(cfg.fold_resonance, 0.0).clamp(0.0, 1.0);
    let t = finite_or(cfg.time_sec, 0.0);

    let luma_sigma = (1.0 - bw) * 1.3;
    let chroma_sigma = (1.0 - bw) * 3.0 + bleed * 3.5;
    let f_sc = match cfg.standard {
        AnalogStandard::Ntsc358 => std::f32::consts::TAU * (3.579_545 / 14.318_18),
        AnalogStandard::Pal443 => std::f32::consts::TAU * (4.433_619 / 14.318_18),
    };
    let line_phase = match cfg.standard {
        AnalogStandard::Ntsc358 => y as f32 * std::f32::consts::FRAC_PI_2,
        AnalogStandard::Pal443 => y as f32 * std::f32::consts::FRAC_PI_4,
    };
    let pal_err = if cfg.standard == AnalogStandard::Pal443 {
        if y.is_multiple_of(2) { hue_drift * 0.12 } else { -hue_drift * 0.12 }
    } else {
        0.0
    };
    let phase = burst_rad + hue_drift * 0.85 * ((y as f32 * 0.08) + t * 2.5).sin() + pal_err;
    let (sin_p, cos_p) = phase.sin_cos();

    for x in 0..w {
        let (mut y_acc, mut y_w) = (0.0f32, 0.0f32);
        let (mut c1_acc, mut c2_acc, mut c_w) = (0.0f32, 0.0f32, 0.0f32);
        for k in -5isize..=5 {
            let sx = (x as isize + k).clamp(0, w as isize - 1) as usize;
            let tap = row_in[sx];
            let d = (k as f32).abs();
            let wy = if luma_sigma > 0.05 { (-d * d / (2.0 * luma_sigma * luma_sigma)).exp() } else if k == 0 { 1.0 } else { 0.0 };
            let wc = if chroma_sigma > 0.05 { (-d * d / (2.0 * chroma_sigma * chroma_sigma)).exp() } else if k == 0 { 1.0 } else { 0.0 };
            y_acc += tap[0] * wy;
            y_w += wy;
            c1_acc += tap[1] * wc;
            c2_acc += tap[2] * wc;
            c_w += wc;
        }
        let mut y_val = y_acc / y_w.max(1e-6);
        let c1_f = c1_acc / c_w.max(1e-6);
        let c2_f = c2_acc / c_w.max(1e-6);

        let sc_angle = x as f32 * f_sc + line_phase + t * 18.0;
        let (sc_sin, sc_cos) = sc_angle.sin_cos();
        y_val += dot_crawl * 0.28 * (c1_f * sc_sin + c2_f * sc_cos);

        let xp = (x + 1).min(w - 1);
        let xm = x.saturating_sub(1);
        let dy_dx = row_in[xp][0] - row_in[xm][0];
        let c1_xt = c1_f + crosstalk * 0.40 * dy_dx * sc_sin;
        let c2_xt = c2_f + crosstalk * 0.40 * dy_dx * sc_cos;

        let mut c1_rot = c1_xt * cos_p - c2_xt * sin_p;
        let mut c2_rot = c1_xt * sin_p + c2_xt * cos_p;

        if fold > 0.0 {
            let gain = 1.0 + fold_res * 3.5 + fold * 2.5;
            let yf = wavefold_resonant(y_val, gain, fold_res) * 0.5 + 0.5;
            let c1f = wavefold_resonant(c1_rot, gain, fold_res) * 0.6;
            let c2f = wavefold_resonant(c2_rot, gain, fold_res) * 0.6;
            y_val += (yf - y_val) * fold;
            c1_rot += (c1f - c1_rot) * fold;
            c2_rot += (c2f - c2_rot) * fold;
        }

        row_out[x] = [y_val, c1_rot, c2_rot, row_in[x][3]];
    }
}

/// Pass 2: 14.3 MHz asymmetric FIR bandlimiting, dot crawl, Y/C crosstalk, burst phase/hue drift,
/// and resonant voltage wavefolding on the non-aliasing encoded buffer.
pub fn pass2_signal_corrupt(buf_in: &[[f32; 4]], w: usize, h: usize, cfg: &CompositeSignalConfig) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; w * h];
    out.par_chunks_mut(w).zip(buf_in.par_chunks(w)).enumerate().for_each(|(y, (row_out, row_in))| {
        corrupt_row(row_in, row_out, y, cfg);
    });
    out
}

#[inline]
fn sample_ycc_bilinear(buf: &[[f32; 4]], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let fx = x.clamp(0.0, (w - 1) as f32);
    let fy = y.clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let a = buf[y0 * w + x0];
    let b = buf[y0 * w + x1];
    let c = buf[y1 * w + x0];
    let d = buf[y1 * w + x1];
    let mut o = [0.0f32; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        o[k] = top + (bot - top) * ty;
    }
    o
}

/// Pass 3: Loose H/V-sync PLL decoding + YIQ/PAL demodulation back to premultiplied linear RGBA.
pub fn pass3_loose_sync_decode(buf_in: &[[f32; 4]], w: usize, h: usize, cfg: &CompositeSignalConfig) -> Image {
    let loose = finite_or(cfg.loose_sync, 0.0).clamp(0.0, 1.0);
    let t = finite_or(cfg.time_sec, 0.0);
    let mut out = Image::new(w, h);
    let v_droop = if loose > 0.0 { loose * 0.04 * h as f32 * (t * 2.3 + 0.4).sin() } else { 0.0 };

    out.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let h_jitter = if loose > 0.0 {
            loose * ((y as f32 * 0.17 + t * 11.0).sin() * 6.0 + (y as f32 * 0.043 - t * 3.7).sin() * 10.0)
        } else {
            0.0
        };
        let sy = y as f32 + v_droop;
        for x in 0..w {
            let ycc = if loose > 0.0 {
                sample_ycc_bilinear(buf_in, w, h, x as f32 + h_jitter, sy)
            } else {
                buf_in[y * w + x]
            };
            let srgb = yiq_pal_to_rgb([ycc[0], ycc[1], ycc[2]], cfg.standard, y);
            let px = premul_linear_from_srgb(srgb, ycc[3]);
            row[x * 4..x * 4 + 4].copy_from_slice(&sanitize_pixel(px));
        }
    });
    out
}

#[inline]
fn soft_knee_limit(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let pos = v.max(0.0);
    if pos <= 0.85 { pos } else { (0.85 + (pos - 0.85) / (1.0 + (pos - 0.85) * 2.0)).min(4.0) }
}

/// Pass 4: Temporal frame echo & affine rescan feedback loop with soft-knee finite limiter.
pub fn pass4_echo_rescan(img: &mut Image, history: Option<&Image>, fb_cfg: &FeedbackRescanConfig) {
    if !valid_image(img) {
        return;
    }
    let Some(hist) = history.filter(|h| valid_image(h)) else {
        return;
    };
    let decay = finite_or(fb_cfg.echo_decay, 0.0).clamp(0.0, 0.98);
    let feedback = finite_or(fb_cfg.rescan_feedback, 0.0).clamp(0.0, 0.95);
    let gain = decay * feedback;
    if gain <= 1e-6 {
        return;
    }

    let zoom = finite_or(fb_cfg.zoom, 1.0).clamp(0.85, 1.15).max(0.05);
    let rot_rad = finite_or(fb_cfg.rotate_deg, 0.0).clamp(-15.0, 15.0).to_radians();
    let (sin_r, cos_r) = (-rot_rad).sin_cos();
    let inv_zoom = 1.0 / zoom;
    let (w, h) = (img.w, img.h);
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);

    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let dy = (y as f32 + 0.5) - cy;
        for x in 0..w {
            let dx = (x as f32 + 0.5) - cx;
            let sx = cx + (dx * cos_r - dy * sin_r) * inv_zoom * (hist.w as f32 / w as f32);
            let sy = cy + (dx * sin_r + dy * cos_r) * inv_zoom * (hist.h as f32 / h as f32);
            let h_px = hist.sample_bilinear_clamped(sx, sy);
            let dst = &mut row[x * 4..x * 4 + 4];
            for k in 0..3 {
                dst[k] = soft_knee_limit(dst[k] + h_px[k] * gain);
            }
            dst[3] = dst[3].max(h_px[3] * gain).clamp(0.0, 1.0);
        }
    });
}

/// Standalone Pass 4 rescan feedback wrapper (`GpuOp::FeedbackRescan` CPU reference).
pub fn apply_feedback_rescan(img: &mut Image, history: Option<&Image>, echo_decay: f32, rescan_feedback: f32, zoom: f32, rotate_deg: f32) {
    let cfg = FeedbackRescanConfig { echo_decay, rescan_feedback, zoom, rotate_deg };
    pass4_echo_rescan(img, history, &cfg);
}

/// Execute the full 4-pass physical composite analog signal pipeline.
pub fn apply_analog_composite(img: &mut Image, history: Option<&Image>, next_history: Option<&mut Image>, cfg: &CompositeSignalConfig) {
    if !valid_image(img) {
        return;
    }
    let mix = finite_or(cfg.mix, 1.0).clamp(0.0, 1.0);
    if mix <= 0.0 {
        if let Some(nh) = next_history {
            *nh = img.clone();
        }
        return;
    }

    let orig = img.clone();
    let encoded = pass1_encode_yiq_pal(&orig, cfg);
    let corrupted = pass2_signal_corrupt(&encoded, orig.w, orig.h, cfg);
    let mut decoded = pass3_loose_sync_decode(&corrupted, orig.w, orig.h, cfg);
    let fb_cfg = FeedbackRescanConfig {
        echo_decay: cfg.echo_decay,
        rescan_feedback: cfg.rescan_feedback,
        zoom: cfg.rescan_zoom,
        rotate_deg: cfg.rescan_rotate_deg,
    };
    pass4_echo_rescan(&mut decoded, history, &fb_cfg);

    if let Some(nh) = next_history {
        *nh = decoded.clone();
    }

    let w = img.w;
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let o = orig.get(x, y);
            let d = decoded.get(x, y);
            row[x * 4..x * 4 + 4].copy_from_slice(&blend_pixel(o, d, mix));
        }
    });
}

// ---------------------------------------------------------------------------
// R3: Digital Databending — Pixel Sort, Address Scramble, Macroblock Datamosh
// ---------------------------------------------------------------------------

#[inline]
fn pixel_sort_scalar(p: [f32; 4], key: PixelSortKey) -> f32 {
    let (rgb, _) = straight_srgb_of(p);
    match key {
        PixelSortKey::Luminance => luma(rgb).clamp(0.0, 1.0),
        PixelSortKey::Red => rgb[0].clamp(0.0, 1.0),
        PixelSortKey::Saturation | PixelSortKey::Hue => {
            let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
            let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
            let delta = max_c - min_c;
            if key == PixelSortKey::Saturation {
                return if max_c <= 1e-6 { 0.0 } else { (delta / max_c).clamp(0.0, 1.0) };
            }
            if delta <= 1e-6 {
                return 0.0;
            }
            let raw_h = if (max_c - rgb[0]).abs() < 1e-6 {
                ((rgb[1] - rgb[2]) / delta).rem_euclid(6.0)
            } else if (max_c - rgb[1]).abs() < 1e-6 {
                (rgb[2] - rgb[0]) / delta + 2.0
            } else {
                (rgb[0] - rgb[1]) / delta + 4.0
            };
            (raw_h / 6.0).clamp(0.0, 1.0)
        }
    }
}

fn sort_1d_line(line: &mut [([f32; 4], f32)], lo: f32, hi: f32, max_span: usize, reverse: bool) {
    let len = line.len();
    let mut i = 0usize;
    while i < len {
        if line[i].1 < lo || line[i].1 > hi {
            i += 1;
            continue;
        }
        let start = i;
        while i < len && (i - start) < max_span && line[i].1 >= lo && line[i].1 <= hi {
            i += 1;
        }
        if i - start > 1 {
            line[start..i].sort_by(|a, b| if reverse { b.1.total_cmp(&a.1) } else { a.1.total_cmp(&b.1) });
        }
    }
}

fn pixel_sort_horizontal(src: &Image, out: &mut Image, cfg: &PixelSortConfig, lo: f32, hi: f32) {
    let (w, h) = (src.w, src.h);
    let max_span = cfg.max_span_px.clamp(4, 512) as usize;
    let mix = finite_or(cfg.mix, 1.0).clamp(0.0, 1.0);
    out.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let mut line: Vec<([f32; 4], f32)> = (0..w)
            .map(|x| {
                let p = src.get(x, y);
                (p, pixel_sort_scalar(p, cfg.sort_key))
            })
            .collect();
        sort_1d_line(&mut line, lo, hi, max_span, cfg.reverse);
        for (x, (sorted_px, _)) in line.into_iter().enumerate() {
            let orig = src.get(x, y);
            row[x * 4..x * 4 + 4].copy_from_slice(&blend_pixel(orig, sorted_px, mix));
        }
    });
    let _ = h;
}

fn pixel_sort_vertical(src: &Image, out: &mut Image, cfg: &PixelSortConfig, lo: f32, hi: f32) {
    let (w, h) = (src.w, src.h);
    let max_span = cfg.max_span_px.clamp(4, 512) as usize;
    let mix = finite_or(cfg.mix, 1.0).clamp(0.0, 1.0);
    let cols: Vec<Vec<[f32; 4]>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let mut line: Vec<([f32; 4], f32)> = (0..h)
                .map(|y| {
                    let p = src.get(x, y);
                    (p, pixel_sort_scalar(p, cfg.sort_key))
                })
                .collect();
            sort_1d_line(&mut line, lo, hi, max_span, cfg.reverse);
            line.into_iter().map(|(p, _)| p).collect()
        })
        .collect();

    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            let orig = src.get(x, y);
            out.px[i..i + 4].copy_from_slice(&blend_pixel(orig, cols[x][y], mix));
        }
    }
}

fn pixel_sort_diagonal(src: &Image, out: &mut Image, cfg: &PixelSortConfig, lo: f32, hi: f32) {
    let (w, h) = (src.w, src.h);
    let max_span = cfg.max_span_px.clamp(4, 512) as usize;
    let mix = finite_or(cfg.mix, 1.0).clamp(0.0, 1.0);
    let total_diags = w + h - 1;
    let sorted_diags: Vec<(usize, usize, Vec<[f32; 4]>)> = (0..total_diags)
        .into_par_iter()
        .map(|d| {
            let (sx, sy) = if d < w { (d, 0) } else { (0, d - w + 1) };
            let diag_len = (w - sx).min(h - sy);
            let mut line: Vec<([f32; 4], f32)> = (0..diag_len)
                .map(|k| {
                    let p = src.get(sx + k, sy + k);
                    (p, pixel_sort_scalar(p, cfg.sort_key))
                })
                .collect();
            sort_1d_line(&mut line, lo, hi, max_span, cfg.reverse);
            (sx, sy, line.into_iter().map(|(p, _)| p).collect())
        })
        .collect();

    for (sx, sy, pixels) in sorted_diags {
        for (k, px) in pixels.into_iter().enumerate() {
            let (x, y) = (sx + k, sy + k);
            let i = (y * w + x) * 4;
            let orig = src.get(x, y);
            out.px[i..i + 4].copy_from_slice(&blend_pixel(orig, px, mix));
        }
    }
}

/// Apply bounded-span pixel sorting along Horizontal, Vertical, or Diagonal axes.
pub fn apply_pixel_sort(img: &mut Image, cfg: &PixelSortConfig) {
    if !valid_image(img) {
        return;
    }
    let mix = finite_or(cfg.mix, 1.0).clamp(0.0, 1.0);
    if mix <= 0.0 {
        return;
    }
    let a = finite_or(cfg.threshold_low, 0.2).clamp(0.0, 1.0);
    let b = finite_or(cfg.threshold_high, 0.85).clamp(0.0, 1.0);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };

    let src = img.clone();
    match cfg.direction {
        PixelSortDirection::Horizontal => pixel_sort_horizontal(&src, img, cfg, lo, hi),
        PixelSortDirection::Vertical => pixel_sort_vertical(&src, img, cfg, lo, hi),
        PixelSortDirection::Diagonal => pixel_sort_diagonal(&src, img, cfg, lo, hi),
    }
}

/// Apply address-line bit-XOR scrambling, stride skew, and byte-lane channel shift.
pub fn apply_address_scramble(img: &mut Image, cfg: &AddressScrambleConfig) {
    if !valid_image(img) {
        return;
    }
    let amt = finite_or(cfg.scramble_amount, 0.0).clamp(0.0, 1.0);
    let skew = cfg.stride_skew.clamp(-64, 64);
    let ch_shift = (cfg.channel_shift % 4) as usize;
    if amt <= 0.0 && skew == 0 && ch_shift == 0 {
        return;
    }

    let (w, h) = (img.w, img.h);
    let bs = cfg.block_size.clamp(2, 128) as usize;
    let cols = w.div_ceil(bs).max(1);
    let rows = h.div_ceil(bs).max(1);
    let total_blocks = (cols * rows).max(1);
    let total_px = (w * h) as isize;
    let skewed_stride = w as isize + skew as isize;
    let src = img.clone();

    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let by = y / bs;
        for x in 0..w {
            let bx = x / bs;
            let bidx = by * cols + bx;
            let trigger = hash01(bx as i64, by as i64, cfg.seed as i64, 0xadde);
            let (sx, sy) = if trigger < amt {
                let target = ((bidx as u32) ^ cfg.xor_mask) as usize % total_blocks;
                let (tbx, tby) = (target % cols, target / cols);
                ((tbx * bs + (x % bs)) % w, (tby * bs + (y % bs)) % h)
            } else {
                (x, y)
            };

            let addr = ((sy as isize) * skewed_stride + sx as isize).rem_euclid(total_px) as usize;
            let p = src.get(addr % w, addr / w);
            let shifted = match ch_shift {
                1 => [p[1], p[2], p[0], p[3]],
                2 => [p[2], p[0], p[1], p[3]],
                3 => [p[2], p[1], p[0], p[3]],
                _ => p,
            };
            row[x * 4..x * 4 + 4].copy_from_slice(&sanitize_pixel(shifted));
        }
    });
}

// ---------------------------------------------------------------------------
// R3: Macroblock SAD Datamoshing
// ---------------------------------------------------------------------------

fn estimate_block_sad_mv(cur: &Image, prev: Option<&Image>, bx_px: usize, by_px: usize, bs: usize, seed: u32) -> (f32, f32) {
    let (w, h) = (cur.w, cur.h);
    let x_end = (bx_px + bs).min(w);
    let y_end = (by_px + bs).min(h);
    if let Some(p) = prev.filter(|im| valid_image(im) && im.w == w && im.h == h) {
        let mut best_sad = f32::MAX;
        let mut best_mv = (0isize, 0isize);
        for dy in (-8isize..=8).step_by(2) {
            for dx in (-8isize..=8).step_by(2) {
                let mut sad = 0.0f32;
                for y in (by_px..y_end).step_by(2) {
                    for x in (bx_px..x_end).step_by(2) {
                        let c = cur.get(x, y);
                        let q = p.get_clamped(x as isize + dx, y as isize + dy);
                        sad += (luma([c[0], c[1], c[2]]) - luma([q[0], q[1], q[2]])).abs();
                    }
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_mv = (dx, dy);
                }
            }
        }
        return (best_mv.0 as f32, best_mv.1 as f32);
    }

    // Self-frame gradient/hash motion fallback when no previous frame is provided
    let mut gx_acc = 0.0f32;
    let mut gy_acc = 0.0f32;
    let mut cnt = 0.0f32;
    for y in (by_px..y_end).step_by(2) {
        for x in (bx_px..x_end).step_by(2) {
            let r = cur.get_clamped(x as isize + 1, y as isize);
            let l = cur.get_clamped(x as isize - 1, y as isize);
            let d = cur.get_clamped(x as isize, y as isize + 1);
            let u = cur.get_clamped(x as isize, y as isize - 1);
            gx_acc += luma([r[0], r[1], r[2]]) - luma([l[0], l[1], l[2]]);
            gy_acc += luma([d[0], d[1], d[2]]) - luma([u[0], u[1], u[2]]);
            cnt += 1.0;
        }
    }
    let inv = 1.0 / cnt.max(1.0);
    let h_x = hash01(bx_px as i64, by_px as i64, seed as i64, 0xd47a) * 2.0 - 1.0;
    let h_y = hash01(bx_px as i64 + 13, by_px as i64 + 7, seed as i64, 0x054f) * 2.0 - 1.0;
    ((gx_acc * inv * 12.0 + h_x * 4.0).clamp(-8.0, 8.0), (gy_acc * inv * 12.0 + h_y * 4.0).clamp(-8.0, 8.0))
}

fn datamosh_block(
    cur: &Image,
    ref_img: &Image,
    block: (usize, usize, usize),
    mv: (f32, f32),
    cfg: &DatamoshConfig,
    out_px: &mut [f32],
) {
    let (bx_px, by_px, bs) = block;
    let (w, h) = (cur.w, cur.h);
    let amt = finite_or(cfg.amount, 0.0).clamp(0.0, 1.0);
    let warp = finite_or(cfg.mv_warp, 1.0).clamp(0.0, 4.0);
    let corrupt = finite_or(cfg.fb_corrupt, 0.0).clamp(0.0, 1.0);
    let x_end = (bx_px + bs).min(w);
    let y_end = (by_px + bs).min(h);
    let block_rand = hash01(bx_px as i64, by_px as i64, cfg.seed as i64, 0xfbc0);
    let corrupt_active = corrupt > 0.0 && block_rand < corrupt * 0.85;
    let dc_offset = (block_rand - 0.5) * 0.45 * corrupt;

    for y in by_px..y_end {
        for x in bx_px..x_end {
            let orig = cur.get(x, y);
            let adv_x = x as f32 + mv.0 * warp + 0.5;
            let adv_y = y as f32 + mv.1 * warp + 0.5;
            let mut mosh = ref_img.sample_bilinear_clamped(adv_x, adv_y);
            if !cfg.drop_i_frames {
                mosh = blend_pixel(orig, mosh, 0.5);
            }
            if corrupt_active {
                let smear_x = (bx_px as f32 + 0.5).clamp(0.5, w as f32 - 0.5);
                let smear = ref_img.sample_bilinear_clamped(smear_x, y as f32 + 0.5);
                let q_levels = (8.0 - corrupt * 6.0).clamp(2.0, 8.0);
                for k in 0..3 {
                    let mixed = mosh[k] + (smear[k] - mosh[k]) * corrupt * 0.5 + dc_offset;
                    mosh[k] = ((mixed * q_levels).round() / q_levels).max(0.0);
                }
            }
            let final_px = blend_pixel(orig, mosh, amt);
            let idx = (y * w + x) * 4;
            out_px[idx..idx + 4].copy_from_slice(&final_px);
        }
    }
}

/// Apply macroblock SAD motion-vector advection and framebuffer corruption (`datamosh`).
pub fn apply_datamosh(img: &mut Image, prev: Option<&Image>, cfg: &DatamoshConfig) {
    if !valid_image(img) {
        return;
    }
    let amt = finite_or(cfg.amount, 0.0).clamp(0.0, 1.0);
    if amt <= 0.0 {
        return;
    }

    let (w, h) = (img.w, img.h);
    let bs = cfg.block_size.clamp(4, 32) as usize;
    let bx_count = w.div_ceil(bs);
    let by_count = h.div_ceil(bs);
    let cur = img.clone();
    let ref_owned;
    let ref_img = match prev.filter(|p| valid_image(p)) {
        Some(p) if p.w == w && p.h == h => p,
        Some(p) => {
            let mut resized = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let sx = (x as f32 + 0.5) * p.w as f32 / w as f32;
                    let sy = (y as f32 + 0.5) * p.h as f32 / h as f32;
                    let idx = (y * w + x) * 4;
                    resized.px[idx..idx + 4].copy_from_slice(&p.sample_bilinear_clamped(sx, sy));
                }
            }
            ref_owned = resized;
            &ref_owned
        }
        None => &cur,
    };

    let mvs: Vec<(f32, f32)> = (0..bx_count * by_count)
        .into_par_iter()
        .map(|bi| {
            let bx_px = (bi % bx_count) * bs;
            let by_px = (bi / bx_count) * bs;
            estimate_block_sad_mv(&cur, prev.is_some().then_some(ref_img), bx_px, by_px, bs, cfg.seed)
        })
        .collect();

    let mut out = vec![0.0f32; w * h * 4];
    for by in 0..by_count {
        for bx in 0..bx_count {
            let mv = mvs[by * bx_count + bx];
            datamosh_block(&cur, ref_img, (bx * bs, by * bs, bs), mv, cfg, &mut out);
        }
    }
    img.px = out;
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern(w: usize, h: usize) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w.max(1) as f32;
                let v = y as f32 / h.max(1) as f32;
                let bar = if (x / 8) % 2 == 0 { 0.85 } else { 0.15 };
                let srgb = [(0.1 + 0.8 * u).clamp(0.0, 1.0), (0.2 + 0.6 * v).clamp(0.0, 1.0), bar];
                let lin = dec(srgb);
                let i = (y * w + x) * 4;
                img.px[i..i + 4].copy_from_slice(&[lin[0], lin[1], lin[2], 1.0]);
            }
        }
        img
    }

    fn assert_valid(img: &Image, w: usize, h: usize) {
        assert_eq!((img.w, img.h), (w, h));
        assert!(img.px.iter().all(|v| v.is_finite()));
        for p in img.px.chunks_exact(4) {
            assert!((0.0..=1.0).contains(&p[3]), "alpha out of bounds: {}", p[3]);
        }
    }

    fn max_diff(a: &Image, b: &Image) -> f32 {
        a.px.iter().zip(&b.px).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn zero_mix_and_neutral_configs_are_identity() {
        let orig = test_pattern(32, 24);

        let mut i1 = orig.clone();
        apply_video_interlace(&mut i1, None, &VideoInterlaceConfig { mix: 0.0, ..Default::default() }, 0);
        assert!(max_diff(&orig, &i1) < 1e-6);

        let mut i2 = orig.clone();
        apply_line_sync_disrupt(
            &mut i2,
            &LineSyncDisruptConfig {
                hsync_tear: 0.0,
                hsync_shear: 0.0,
                vsync_roll: 0.0,
                frame_collapse: 0.0,
                bit_crush_bits: 8,
                posterize_levels: 64,
                ..Default::default()
            },
        );
        assert!(max_diff(&orig, &i2) < 1e-6);

        let mut i3 = orig.clone();
        apply_analog_composite(&mut i3, None, None, &CompositeSignalConfig { mix: 0.0, ..Default::default() });
        assert!(max_diff(&orig, &i3) < 1e-6);

        let mut i4 = orig.clone();
        apply_pixel_sort(&mut i4, &PixelSortConfig { mix: 0.0, ..Default::default() });
        assert!(max_diff(&orig, &i4) < 1e-6);

        let mut i5 = orig.clone();
        apply_address_scramble(&mut i5, &AddressScrambleConfig { scramble_amount: 0.0, stride_skew: 0, channel_shift: 0, ..Default::default() });
        assert!(max_diff(&orig, &i5) < 1e-6);

        let mut i6 = orig.clone();
        apply_datamosh(&mut i6, None, &DatamoshConfig { amount: 0.0, ..Default::default() });
        assert!(max_diff(&orig, &i6) < 1e-6);
    }

    #[test]
    fn video_interlace_modes_differ_and_stay_valid() {
        let a = test_pattern(32, 24);
        let b = Image::filled(32, 24, [0.9, 0.1, 0.2, 1.0]);

        for mode in [InterlaceMode::FieldWeave, InterlaceMode::OddEvenInterleave, InterlaceMode::CombEnhance, InterlaceMode::ScanlineSkip] {
            let mut out = a.clone();
            let cfg = VideoInterlaceConfig { mode, scanline_skip_prob: 0.5, ..Default::default() };
            apply_video_interlace(&mut out, Some(&b), &cfg, 1);
            assert_valid(&out, 32, 24);
            assert!(max_diff(&a, &out) > 1e-3, "mode {mode:?} should modify image");
        }

        // Verify CombEnhance displaces second field horizontally when second is Some(b)
        let mut b_grad = Image::new(32, 24);
        for y in 0..24 {
            for x in 0..32 {
                let v = if x < 16 { 0.9 } else { 0.1 };
                let i = (y * 32 + x) * 4;
                b_grad.px[i..i + 4].copy_from_slice(&[v, 0.1, 0.1, 1.0]);
            }
        }
        let mut out_weave = a.clone();
        apply_video_interlace(&mut out_weave, Some(&b_grad), &VideoInterlaceConfig { mode: InterlaceMode::FieldWeave, comb_amount: 0.75, ..Default::default() }, 0);
        let mut out_comb = a.clone();
        apply_video_interlace(&mut out_comb, Some(&b_grad), &VideoInterlaceConfig { mode: InterlaceMode::CombEnhance, comb_amount: 0.75, ..Default::default() }, 0);
        assert!(max_diff(&out_weave, &out_comb) > 1e-2, "CombEnhance must horizontally displace second field when Some(b) is provided");
    }

    #[test]
    fn analog_composite_four_passes_and_feedback_are_deterministic() {
        let orig = test_pattern(48, 32);
        let cfg = CompositeSignalConfig {
            standard: AnalogStandard::Pal443,
            voltage_fold: 0.35,
            loose_sync: 0.3,
            rescan_feedback: 0.5,
            echo_decay: 0.7,
            ..Default::default()
        };

        let mut out1 = orig.clone();
        let mut hist1 = Image::new(48, 32);
        apply_analog_composite(&mut out1, None, Some(&mut hist1), &cfg);
        assert_valid(&out1, 48, 32);
        assert!(max_diff(&orig, &out1) > 1e-2);

        let mut out2 = orig.clone();
        apply_analog_composite(&mut out2, Some(&hist1), None, &cfg);
        assert_valid(&out2, 48, 32);
        assert!(max_diff(&out1, &out2) > 1e-4, "Pass 4 history should feed back into frame 2");
    }

    #[test]
    fn databending_ops_stay_finite_and_responsive() {
        let orig = test_pattern(32, 32);
        let shifted = test_pattern(32, 32);

        let mut ps = orig.clone();
        apply_pixel_sort(&mut ps, &PixelSortConfig { direction: PixelSortDirection::Diagonal, ..Default::default() });
        assert_valid(&ps, 32, 32);
        assert!(max_diff(&orig, &ps) > 1e-3);

        let mut sc = orig.clone();
        apply_address_scramble(&mut sc, &AddressScrambleConfig::default());
        assert_valid(&sc, 32, 32);
        assert!(max_diff(&orig, &sc) > 1e-3);

        let mut dm = orig.clone();
        apply_datamosh(&mut dm, Some(&shifted), &DatamoshConfig { fb_corrupt: 0.6, ..Default::default() });
        assert_valid(&dm, 32, 32);
        assert!(max_diff(&orig, &dm) > 1e-3);
    }
}
