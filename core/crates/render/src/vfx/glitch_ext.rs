//! GLEECH-inspired digital glitch and retro pixel effects.
//!
//! All kernels operate deterministically on [`Image`] (premultiplied linear-light RGBA `f32`),
//! preserve image dimensions `(w, h)`, keep all outputs finite with alpha in `[0.0, 1.0]`,
//! and contain zero `unsafe` code or panicking unwraps.

#![forbid(unsafe_code)]

use rayon::prelude::*;

use crate::effects::{dec, enc};
use crate::image::Image;
use crate::vfx::{hash01, lerp3, luma, smoothstep};

// ---------------------------------------------------------------------------
// Shared sanitation & colour-space helpers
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
    let s = enc(lin);
    ([finite_or(s[0], 0.0).clamp(0.0, 1.0), finite_or(s[1], 0.0).clamp(0.0, 1.0), finite_or(s[2], 0.0).clamp(0.0, 1.0)], a)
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
fn rgb_to_ycbcr(rgb: [f32; 3]) -> [f32; 3] {
    let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    [y, cb, cr]
}

#[inline]
fn ycbcr_to_rgb(ycc: [f32; 3]) -> [f32; 3] {
    let (y, cb, cr) = (ycc[0], ycc[1], ycc[2]);
    let r = (y + 1.402 * cr).clamp(0.0, 1.0);
    let g = (y - 0.344_136 * cb - 0.714_136 * cr).clamp(0.0, 1.0);
    let b = (y + 1.772 * cb).clamp(0.0, 1.0);
    [r, g, b]
}

#[inline]
fn quantize_step(v: f32, step: f32) -> f32 {
    if step <= 1e-5 { v } else { (v / step).round() * step }
}

// ---------------------------------------------------------------------------
// 1. JPEG Breakup: 8x8 block coarse quantization + 4:2:0 chroma + dropout/shift
// ---------------------------------------------------------------------------

/// Apply 8×8 block coarse quantization, 4:2:0 chroma subsampling/averaging,
/// and deterministic block dropout or macroblock shift.
pub fn jpeg_breakup(img: &mut Image, quality_loss: f32, block_dropout: f32, seed: u32) {
    if !valid_image(img) {
        return;
    }
    let qloss = finite_or(quality_loss, 0.0).clamp(0.0, 1.0);
    let drop_prob = finite_or(block_dropout, 0.0).clamp(0.0, 1.0);
    if qloss <= 0.0 && drop_prob <= 0.0 {
        return;
    }

    let (w, h) = (img.w, img.h);
    let bx_count = w.div_ceil(8);
    let by_count = h.div_ceil(8);
    let src = img.clone();

    // Process 8-row strips in parallel so every block writes disjoint rows.
    img.px.par_chunks_mut(w * 4 * 8).enumerate().for_each(|(by, strip)| {
        let y0 = by * 8;
        let bh = (h - y0).min(8);

        for bx in 0..bx_count {
            let x0 = bx * 8;
            let bw = (w - x0).min(8);

            let h_drop = hash01(bx as i64, by as i64, seed as i64, 0x1b0c);
            let is_dropped = drop_prob > 0.0 && h_drop < drop_prob;
            let h_mode = hash01(bx as i64 + 31, by as i64 + 17, seed as i64, 0x2c1d);

            // Determine source block origin (either in-place or shifted macroblock).
            let (src_x0, src_y0, flat_corrupt) = if is_dropped {
                if h_mode < 0.35 {
                    (x0, y0, true)
                } else {
                    let dx_b = (hash01(bx as i64, by as i64, seed as i64, 0x41a2) * 9.0).floor() as isize - 4;
                    let dy_b = (hash01(bx as i64, by as i64, seed as i64, 0x52b3) * 9.0).floor() as isize - 4;
                    let sbx = (bx as isize + dx_b).rem_euclid(bx_count as isize) as usize;
                    let sby = (by as isize + dy_b).rem_euclid(by_count as isize) as usize;
                    ((sbx * 8).min(w.saturating_sub(1)), (sby * 8).min(h.saturating_sub(1)), false)
                }
            } else {
                (x0, y0, false)
            };

            // Read 8x8 block in YCbCr + alpha.
            let mut y_blk = [[0.0f32; 8]; 8];
            let mut cb_blk = [[0.0f32; 8]; 8];
            let mut cr_blk = [[0.0f32; 8]; 8];
            let mut a_blk = [[0.0f32; 8]; 8];

            let (mut y_sum, mut cb_sum, mut cr_sum, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for ly in 0..bh {
                let sy = (src_y0 + ly).min(h - 1);
                for lx in 0..bw {
                    let sx = (src_x0 + lx).min(w - 1);
                    let (srgb, a) = straight_srgb_of(src.get(sx, sy));
                    let ycc = rgb_to_ycbcr(srgb);
                    y_blk[ly][lx] = ycc[0];
                    cb_blk[ly][lx] = ycc[1];
                    cr_blk[ly][lx] = ycc[2];
                    a_blk[ly][lx] = a;
                    y_sum += ycc[0];
                    cb_sum += ycc[1];
                    cr_sum += ycc[2];
                    cnt += 1.0;
                }
            }

            let inv_cnt = 1.0 / cnt.max(1.0);
            let y_dc = y_sum * inv_cnt;
            let cb_dc = cb_sum * inv_cnt;
            let cr_dc = cr_sum * inv_cnt;

            if flat_corrupt {
                // Dropped macroblock: flat quantized DC with chromatic glitch shift.
                let cb_glitch = (cb_dc + (h_mode - 0.175) * 1.4).clamp(-0.5, 0.5);
                let cr_glitch = (cr_dc - (h_mode - 0.175) * 1.4).clamp(-0.5, 0.5);
                let y_glitch = (y_dc * 0.65).clamp(0.0, 1.0);
                let rgb = ycbcr_to_rgb([y_glitch, cb_glitch, cr_glitch]);
                for ly in 0..bh {
                    let row_off = ly * w * 4;
                    for lx in 0..bw {
                        let px = premul_linear_from_srgb(rgb, a_blk[ly][lx]);
                        let idx = row_off + (x0 + lx) * 4;
                        strip[idx..idx + 4].copy_from_slice(&sanitize_pixel(px));
                    }
                }
                continue;
            }

            // 4:2:0 chroma block averaging over 2x2 sub-blocks, blending toward 8x8 DC at heavy loss.
            let mut cb_420 = [[0.0f32; 4]; 4];
            let mut cr_420 = [[0.0f32; 4]; 4];
            for cy in 0..bh.div_ceil(2) {
                for cx in 0..bw.div_ceil(2) {
                    let (mut cbs, mut crs, mut n) = (0.0f32, 0.0f32, 0.0f32);
                    for dy in 0..2 {
                        let ly = cy * 2 + dy;
                        if ly >= bh {
                            continue;
                        }
                        for dx in 0..2 {
                            let lx = cx * 2 + dx;
                            if lx >= bw {
                                continue;
                            }
                            cbs += cb_blk[ly][lx];
                            crs += cr_blk[ly][lx];
                            n += 1.0;
                        }
                    }
                    let inv = 1.0 / n.max(1.0);
                    let cb_avg = cbs * inv;
                    let cr_avg = crs * inv;
                    cb_420[cy][cx] = cb_avg + (cb_dc - cb_avg) * (qloss * 0.85);
                    cr_420[cy][cx] = cr_avg + (cr_dc - cr_avg) * (qloss * 0.85);
                }
            }

            // Coarse JPEG-style quantization steps driven by quality_loss.
            let dc_step = qloss * qloss * 0.14;
            let ac_step = qloss * 0.32;
            let chroma_step = qloss * 0.28;
            let ac_atten = 1.0 - qloss * 0.65;
            let y_dc_q = quantize_step(y_dc, dc_step).clamp(0.0, 1.0);

            for ly in 0..bh {
                let row_off = ly * w * 4;
                for lx in 0..bw {
                    let y_ac = (y_blk[ly][lx] - y_dc) * ac_atten;
                    let y_q = (y_dc_q + quantize_step(y_ac, ac_step)).clamp(0.0, 1.0);
                    let cb_q = quantize_step(cb_420[ly / 2][lx / 2], chroma_step).clamp(-0.5, 0.5);
                    let cr_q = quantize_step(cr_420[ly / 2][lx / 2], chroma_step).clamp(-0.5, 0.5);
                    let rgb = ycbcr_to_rgb([y_q, cb_q, cr_q]);
                    let fx_px = premul_linear_from_srgb(rgb, a_blk[ly][lx]);
                    let idx = row_off + (x0 + lx) * 4;
                    if is_dropped {
                        strip[idx..idx + 4].copy_from_slice(&sanitize_pixel(fx_px));
                    } else {
                        let orig = src.get(x0 + lx, y0 + ly);
                        strip[idx..idx + 4].copy_from_slice(&blend_pixel(orig, fx_px, qloss.sqrt()));
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// 2. LED Matrix: circular diode mask + optional R/G/B vertical phosphor stripes
// ---------------------------------------------------------------------------

fn compute_cell_averages(src: &Image, cell: usize) -> (usize, usize, Vec<([f32; 3], f32)>) {
    let (w, h) = (src.w, src.h);
    let cols = w.div_ceil(cell);
    let rows = h.div_ceil(cell);
    let cells: Vec<([f32; 3], f32)> = (0..rows * cols)
        .into_par_iter()
        .map(|ci| {
            let cx = ci % cols;
            let cy = ci / cols;
            let x0 = cx * cell;
            let y0 = cy * cell;
            let x1 = (x0 + cell).min(w);
            let y1 = (y0 + cell).min(h);
            let (mut r, mut g, mut b, mut a, mut n) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for y in y0..y1 {
                for x in x0..x1 {
                    let (srgb, pa) = straight_srgb_of(src.get(x, y));
                    r += srgb[0];
                    g += srgb[1];
                    b += srgb[2];
                    a += pa;
                    n += 1.0;
                }
            }
            let inv = 1.0 / n.max(1.0);
            ([r * inv, g * inv, b * inv], (a * inv).clamp(0.0, 1.0))
        })
        .collect();
    (cols, rows, cells)
}

/// Apply an LED dot-matrix display grid with circular diode mask and optional
/// R/G/B vertical subpixel phosphor stripes.
pub fn led_matrix(img: &mut Image, cell_size: u32, gap: f32, subpixel: bool) {
    if !valid_image(img) {
        return;
    }
    let cell = cell_size.clamp(2, 64) as usize;
    let gap = finite_or(gap, 0.2).clamp(0.0, 0.8);
    let (w, _h) = (img.w, img.h);
    let src = img.clone();
    let (cols, _rows, cells) = compute_cell_averages(&src, cell);

    let cell_f = cell as f32;
    let r_max = (1.0 - gap).max(0.15);
    let aa = (2.0 / cell_f).clamp(0.04, 0.25);

    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let cy = y / cell;
        let ly = (y % cell) as f32 + 0.5;
        let ny = (ly / cell_f - 0.5) * 2.0;

        for x in 0..w {
            let cx = x / cell;
            let lx = (x % cell) as f32 + 0.5;
            let u = lx / cell_f;
            let nx = (u - 0.5) * 2.0;
            let (cell_rgb, _) = cells[cy * cols + cx];
            let orig_a = finite_or(src.get(x, y)[3], 0.0).clamp(0.0, 1.0);

            let dist = nx.hypot(ny);
            let mask = 1.0 - smoothstep(r_max - aa, r_max + aa, dist);
            let core = 0.78 + 0.34 * (1.0 - (dist / r_max).clamp(0.0, 1.0).powi(2));

            let sub = if subpixel {
                let stripe = (u * 3.0).floor() as usize;
                match stripe {
                    0 => [1.35, 0.14, 0.14],
                    1 => [0.14, 1.35, 0.14],
                    _ => [0.14, 0.14, 1.35],
                }
            } else {
                [1.0, 1.0, 1.0]
            };

            let out_srgb = [
                (cell_rgb[0] * mask * core * sub[0]).clamp(0.0, 1.0),
                (cell_rgb[1] * mask * core * sub[1]).clamp(0.0, 1.0),
                (cell_rgb[2] * mask * core * sub[2]).clamp(0.0, 1.0),
            ];
            let px = premul_linear_from_srgb(out_srgb, orig_a);
            row[x * 4..x * 4 + 4].copy_from_slice(&sanitize_pixel(px));
        }
    });
}

// ---------------------------------------------------------------------------
// 3. Glyph ASCII: 5x7 bitmap font ramp (' ' . : - = + * # % @)
// ---------------------------------------------------------------------------

/// Crisp 5×7 procedural bitmap glyphs ordered by ink density:
/// `' '`, `'.'`, `':'`, `'-'`, `'='`, `'+'`, `'*'`, `'#'`, `'%'`, `'@'`.
const GLYPHS_5X7: [[u8; 7]; 10] = [
    // ' '
    [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000],
    // '.'
    [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
    // ':'
    [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
    // '-'
    [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
    // '='
    [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
    // '+'
    [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
    // '*'
    [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
    // '#'
    [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010],
    // '%'
    [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000],
    // '@'
    [0b01110, 0b10001, 0b10111, 0b10101, 0b10110, 0b10000, 0b01110],
];

/// Render the frame as a crisp 5×7 procedural ASCII glyph grid, blending
/// monochrome terminal phosphor green/white with source colour via `colorize`.
pub fn glyph_ascii(img: &mut Image, cell_size: u32, colorize: f32) {
    if !valid_image(img) {
        return;
    }
    let cell = cell_size.clamp(4, 64) as usize;
    let colorize = finite_or(colorize, 0.5).clamp(0.0, 1.0);
    let (w, _h) = (img.w, img.h);
    let src = img.clone();
    let (cols, _rows, cells) = compute_cell_averages(&src, cell);

    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let cy = y / cell;
        let gy = ((y % cell) * 7 / cell).min(6);

        for x in 0..w {
            let cx = x / cell;
            let gx = ((x % cell) * 5 / cell).min(4);
            let (cell_rgb, _) = cells[cy * cols + cx];
            let orig_a = finite_or(src.get(x, y)[3], 0.0).clamp(0.0, 1.0);

            let lum = luma(cell_rgb).clamp(0.0, 1.0);
            let glyph_idx = ((lum * 9.999) as usize).min(9);
            let bit_on = ((GLYPHS_5X7[glyph_idx][gy] >> (4 - gx)) & 1) != 0;

            let out_srgb = if bit_on {
                // Monochrome terminal green-white phosphor ramp.
                let gain = 0.35 + 0.65 * lum;
                let mono = [(0.20 + 0.72 * lum) * gain, 0.96 * gain, (0.35 + 0.58 * lum) * gain];
                let tinted = [
                    (cell_rgb[0] * 1.15).clamp(0.0, 1.0),
                    (cell_rgb[1] * 1.15).clamp(0.0, 1.0),
                    (cell_rgb[2] * 1.15).clamp(0.0, 1.0),
                ];
                lerp3(mono, tinted, colorize)
            } else {
                let bg_mono = [0.015, 0.035, 0.020];
                let bg_tint = [cell_rgb[0] * 0.07, cell_rgb[1] * 0.07, cell_rgb[2] * 0.07];
                lerp3(bg_mono, bg_tint, colorize)
            };

            let px = premul_linear_from_srgb(out_srgb, orig_a);
            row[x * 4..x * 4 + 4].copy_from_slice(&sanitize_pixel(px));
        }
    });
}

// ---------------------------------------------------------------------------
// 4. Pixel Stretch: directional pixel stretch & pigment drag
// ---------------------------------------------------------------------------

fn stretch_line(line: &[[f32; 4]], out: &mut [[f32; 4]], threshold: f32, stretch_len: usize, drag: f32) {
    let mut active_px = [0.0f32; 4];
    let mut remaining = 0usize;
    let mut prev_lum = 0.0f32;
    let inv_len = 1.0 / (stretch_len.max(1) as f32);

    for (i, &p) in line.iter().enumerate() {
        let (srgb, _) = straight_srgb_of(p);
        let lum = luma(srgb).clamp(0.0, 1.0);
        let contrast = if i == 0 { 0.0 } else { (lum - prev_lum).abs() };
        prev_lum = lum;

        let energy = lum.max(contrast * 1.6);
        if energy >= threshold {
            active_px = sanitize_pixel(p);
            remaining = stretch_len;
            out[i] = active_px;
        } else if remaining > 0 {
            let decay = (remaining as f32 * inv_len) * drag;
            let blended = blend_pixel(p, active_px, decay.clamp(0.0, 1.0));
            // Viscous pigment drag: pulled colour slowly absorbs underlying pixel.
            let absorb = (1.0 - drag * 0.85).clamp(0.02, 0.5);
            active_px = blend_pixel(active_px, p, absorb);
            remaining -= 1;
            out[i] = blended;
        } else {
            out[i] = sanitize_pixel(p);
        }
    }
}

/// Apply directional pixel stretch & pigment drag smearing bright or
/// high-contrast pixels along scanlines (`vertical == false`) or columns (`vertical == true`).
pub fn pixel_stretch(img: &mut Image, threshold: f32, stretch_len: u32, vertical: bool, drag: f32) {
    if !valid_image(img) {
        return;
    }
    let threshold = finite_or(threshold, 0.55).clamp(0.0, 1.0);
    let len = stretch_len.clamp(0, 512) as usize;
    let drag = finite_or(drag, 0.8).clamp(0.0, 1.0);
    if len == 0 || drag <= 0.0 {
        return;
    }

    let (w, h) = (img.w, img.h);
    let src = img.clone();

    if !vertical {
        img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
            let line: Vec<[f32; 4]> = (0..w).map(|x| src.get(x, y)).collect();
            let mut out = vec![[0.0f32; 4]; w];
            stretch_line(&line, &mut out, threshold, len, drag);
            for (x, px) in out.into_iter().enumerate() {
                row[x * 4..x * 4 + 4].copy_from_slice(&px);
            }
        });
    } else {
        let cols: Vec<Vec<[f32; 4]>> = (0..w)
            .into_par_iter()
            .map(|x| {
                let line: Vec<[f32; 4]> = (0..h).map(|y| src.get(x, y)).collect();
                let mut out = vec![[0.0f32; 4]; h];
                stretch_line(&line, &mut out, threshold, len, drag);
                out
            })
            .collect();

        img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
            for (x, col) in cols.iter().enumerate() {
                row[x * 4..x * 4 + 4].copy_from_slice(&col[y]);
            }
        });
    }
}

// ---------------------------------------------------------------------------
// 5. Ordered Dither: 4x4 Bayer matrix + retro indexed palettes
// ---------------------------------------------------------------------------

const BAYER_4X4: [[f32; 4]; 4] = [
    [0.0 / 16.0 - 0.5, 8.0 / 16.0 - 0.5, 2.0 / 16.0 - 0.5, 10.0 / 16.0 - 0.5],
    [12.0 / 16.0 - 0.5, 4.0 / 16.0 - 0.5, 14.0 / 16.0 - 0.5, 6.0 / 16.0 - 0.5],
    [3.0 / 16.0 - 0.5, 11.0 / 16.0 - 0.5, 1.0 / 16.0 - 0.5, 9.0 / 16.0 - 0.5],
    [15.0 / 16.0 - 0.5, 7.0 / 16.0 - 0.5, 13.0 / 16.0 - 0.5, 5.0 / 16.0 - 0.5],
];

const PALETTE_GAMEBOY: &[[f32; 3]] = &[
    [0.059, 0.220, 0.059],
    [0.188, 0.384, 0.188],
    [0.545, 0.675, 0.059],
    [0.608, 0.737, 0.059],
];

const PALETTE_CGA: &[[f32; 3]] = &[
    [0.000, 0.000, 0.000],
    [0.333, 1.000, 1.000],
    [1.000, 0.333, 1.000],
    [1.000, 1.000, 1.000],
];

const PALETTE_CYBERPUNK: &[[f32; 3]] = &[
    [0.043, 0.024, 0.118],
    [0.180, 0.059, 0.349],
    [0.000, 0.902, 0.961],
    [1.000, 0.098, 0.588],
    [0.988, 0.929, 0.145],
    [1.000, 0.420, 0.090],
    [0.784, 0.063, 0.251],
    [0.941, 0.973, 1.000],
];

const PALETTE_VAPORWAVE: &[[f32; 3]] = &[
    [0.129, 0.067, 0.243],
    [0.365, 0.149, 0.510],
    [1.000, 0.443, 0.808],
    [1.000, 0.667, 0.580],
    [0.004, 0.804, 0.996],
    [0.451, 0.980, 0.824],
    [0.725, 0.404, 1.000],
    [1.000, 0.953, 0.878],
];

#[inline]
fn nearest_palette_color(rgb: [f32; 3], palette: &[[f32; 3]]) -> [f32; 3] {
    let mut best = palette[0];
    let mut best_dist = f32::MAX;
    for &c in palette {
        let dr = rgb[0] - c[0];
        let dg = rgb[1] - c[1];
        let db = rgb[2] - c[2];
        let d = 0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db;
        if d < best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

/// Apply 4×4 Bayer ordered dithering with retro indexed palette quantization
/// (`0 = Source Quantized`, `1 = GameBoy`, `2 = CGA`, `3 = Cyberpunk`, `4 = Vaporwave`).
pub fn ordered_dither(img: &mut Image, levels: u32, palette_id: u32, strength: f32) {
    if !valid_image(img) {
        return;
    }
    let strength = finite_or(strength, 1.0).clamp(0.0, 1.0);
    if strength <= 0.0 {
        return;
    }
    let lvls = levels.clamp(2, 64) as f32;
    let steps = (lvls - 1.0).max(1.0);
    let w = img.w;
    let palette: Option<&[[f32; 3]]> = match palette_id {
        1 => Some(PALETTE_GAMEBOY),
        2 => Some(PALETTE_CGA),
        3 => Some(PALETTE_CYBERPUNK),
        4 => Some(PALETTE_VAPORWAVE),
        _ => None,
    };
    let spread = match palette_id {
        1 | 2 => 0.36,
        3 | 4 => 0.24,
        _ => 1.0 / steps,
    };

    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let bayer_row = BAYER_4X4[y & 3];
        for x in 0..w {
            let dst = &mut row[x * 4..x * 4 + 4];
            let orig = [dst[0], dst[1], dst[2], dst[3]];
            let (srgb, a) = straight_srgb_of(orig);
            let b = bayer_row[x & 3] * spread;
            let dithered = [
                (srgb[0] + b).clamp(0.0, 1.0),
                (srgb[1] + b).clamp(0.0, 1.0),
                (srgb[2] + b).clamp(0.0, 1.0),
            ];
            let quant = match palette {
                Some(pal) => nearest_palette_color(dithered, pal),
                None => [
                    (dithered[0] * steps).round() / steps,
                    (dithered[1] * steps).round() / steps,
                    (dithered[2] * steps).round() / steps,
                ],
            };
            let fx = premul_linear_from_srgb(quant, a);
            dst.copy_from_slice(&blend_pixel(orig, fx, strength));
        }
    });
}

// ---------------------------------------------------------------------------
// 6. Cross Mosh: high-energy macroblock transfer from offset reference + smear
// ---------------------------------------------------------------------------

/// Apply cross-block / reference mosh transferring high-energy macroblocks from
/// an offset/displaced reference region with directional smear blending.
pub fn cross_mosh(img: &mut Image, block_size: u32, amount: f32, shift_x: i32, shift_y: i32, seed: u32) {
    if !valid_image(img) {
        return;
    }
    let amt = finite_or(amount, 0.0).clamp(0.0, 1.0);
    if amt <= 0.0 {
        return;
    }

    let (w, h) = (img.w, img.h);
    let bs = block_size.clamp(4, 128) as usize;
    let bx_count = w.div_ceil(bs);
    let by_count = h.div_ceil(bs);
    let src = img.clone();

    // Precompute per-block energy and deterministic offset trigger.
    let block_meta: Vec<(bool, isize, isize)> = (0..by_count * bx_count)
        .into_par_iter()
        .map(|bi| {
            let bx = bi % bx_count;
            let by = bi / bx_count;
            let x0 = bx * bs;
            let y0 = by * bs;
            let x1 = (x0 + bs).min(w);
            let y1 = (y0 + bs).min(h);

            let (mut l_sum, mut l_sq, mut cnt) = (0.0f32, 0.0f32, 0.0f32);
            for y in (y0..y1).step_by(2) {
                for x in (x0..x1).step_by(2) {
                    let (srgb, _) = straight_srgb_of(src.get(x, y));
                    let lum = luma(srgb);
                    l_sum += lum;
                    l_sq += lum * lum;
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / cnt.max(1.0);
            let mean = l_sum * inv;
            let var = (l_sq * inv - mean * mean).max(0.0).sqrt();
            let energy = (var * 4.5).clamp(0.0, 1.0);

            let h_trig = hash01(bx as i64, by as i64, seed as i64, 0xc055);
            let active = h_trig < amt * (0.40 + 0.60 * energy);

            let jx = ((hash01(bx as i64 + 19, by as i64, seed as i64, 0x91e3) * 2.0 - 1.0) * (bs as f32 * 0.5)).round() as isize;
            let jy = ((hash01(bx as i64, by as i64 + 23, seed as i64, 0x73d1) * 2.0 - 1.0) * (bs as f32 * 0.5)).round() as isize;
            (active, shift_x as isize + jx, shift_y as isize + jy)
        })
        .collect();

    let wi = w as isize;
    let hi = h as isize;

    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let by = y / bs;
        for x in 0..w {
            let bx = x / bs;
            let (active, dx, dy) = block_meta[by * bx_count + bx];
            if !active {
                continue;
            }
            let orig = src.get(x, y);
            let rx = (x as isize + dx).rem_euclid(wi) as usize;
            let ry = (y as isize + dy).rem_euclid(hi) as usize;
            let ref_px = src.get(rx, ry);

            // Directional smear tap halfway along the macroblock transfer vector.
            let sx = (x as isize + dx / 2).rem_euclid(wi) as usize;
            let sy = (y as isize + dy / 2).rem_euclid(hi) as usize;
            let smear_px = src.get(sx, sy);

            let moshed = blend_pixel(ref_px, smear_px, 0.35 * amt);
            let final_px = blend_pixel(orig, moshed, amt);
            row[x * 4..x * 4 + 4].copy_from_slice(&sanitize_pixel(final_px));
        }
    });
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
                let bar = if (x / 6) % 2 == 0 { 0.9 } else { 0.1 };
                let srgb = [(0.1 + 0.85 * u).clamp(0.0, 1.0), (0.15 + 0.75 * v).clamp(0.0, 1.0), bar];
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
    fn neutral_configs_are_identity() {
        let orig = test_pattern(32, 24);

        let mut i1 = orig.clone();
        jpeg_breakup(&mut i1, 0.0, 0.0, 42);
        assert!(max_diff(&orig, &i1) < 1e-6);

        let mut i2 = orig.clone();
        pixel_stretch(&mut i2, 0.5, 0, false, 0.8);
        assert!(max_diff(&orig, &i2) < 1e-6);

        let mut i3 = orig.clone();
        ordered_dither(&mut i3, 4, 1, 0.0);
        assert!(max_diff(&orig, &i3) < 1e-6);

        let mut i4 = orig.clone();
        cross_mosh(&mut i4, 8, 0.0, 12, 4, 7);
        assert!(max_diff(&orig, &i4) < 1e-6);
    }

    #[test]
    fn all_six_effects_are_deterministic_finite_and_responsive() {
        let orig = test_pattern(40, 32);

        let mut a1 = orig.clone();
        let mut a2 = orig.clone();
        jpeg_breakup(&mut a1, 0.7, 0.25, 101);
        jpeg_breakup(&mut a2, 0.7, 0.25, 101);
        assert_valid(&a1, 40, 32);
        assert!(max_diff(&a1, &a2) < 1e-6);
        assert!(max_diff(&orig, &a1) > 1e-3);

        let mut b1 = orig.clone();
        led_matrix(&mut b1, 6, 0.25, true);
        assert_valid(&b1, 40, 32);
        assert!(max_diff(&orig, &b1) > 1e-3);

        let mut c1 = orig.clone();
        glyph_ascii(&mut c1, 8, 0.5);
        assert_valid(&c1, 40, 32);
        assert!(max_diff(&orig, &c1) > 1e-3);

        let mut d1 = orig.clone();
        pixel_stretch(&mut d1, 0.5, 16, false, 0.85);
        assert_valid(&d1, 40, 32);
        assert!(max_diff(&orig, &d1) > 1e-3);

        let mut d2 = orig.clone();
        pixel_stretch(&mut d2, 0.5, 16, true, 0.85);
        assert_valid(&d2, 40, 32);
        assert!(max_diff(&orig, &d2) > 1e-3);

        for pal in 0..=4 {
            let mut e1 = orig.clone();
            ordered_dither(&mut e1, 4, pal, 1.0);
            assert_valid(&e1, 40, 32);
            assert!(max_diff(&orig, &e1) > 1e-3);
        }

        let mut f1 = orig.clone();
        let mut f2 = orig.clone();
        cross_mosh(&mut f1, 8, 0.75, 16, 4, 404);
        cross_mosh(&mut f2, 8, 0.75, 16, 4, 404);
        assert_valid(&f1, 40, 32);
        assert!(max_diff(&f1, &f2) < 1e-6);
        assert!(max_diff(&orig, &f1) > 1e-3);
    }
}
