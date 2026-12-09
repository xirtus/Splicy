//! Count grids → pixels: the trace images the UI uploads as textures.
//!
//! A cell's intensity grows with the logarithm of its count relative to a reference count (a
//! "full" cell: a flat colour puts a whole column of samples on one waveform cell), so sparse
//! detail stays visible next to flat areas, like a phosphor trace. Traces of several grids add
//! up (R + G + B traces that coincide read white).

use crate::{CIE_D65, CIE_MAX_X, CIE_MAX_Y, CIE_REC709_PRIMARIES, CIE_REC2020_PRIMARIES, CIE_SPECTRAL_LOCUS, Grid, Vectorscope, cie_point};

/// Intensity 0..1 of a cell holding `count` samples (`reference` = a full cell, `gain` = the
/// Brightness setting).
#[inline]
pub fn intensity(count: u32, reference: f32, gain: f32) -> f32 {
    if count == 0 {
        return 0.0;
    }
    let r = (1.0 + reference.max(1.0)).ln();
    (gain * (0.12 + 0.88 * (1.0 + count as f32).ln() / r)).clamp(0.0, 1.0)
}

/// Paint grids of equal size with colours (0..1 RGB), additively, into premultiplied RGBA8 with the
/// highest row at the top. Empty cells are transparent.
pub fn grids(layers: &[(&Grid, [f32; 3])], reference: f32, gain: f32) -> (usize, usize, Vec<u8>) {
    let Some((first, _)) = layers.first() else { return (0, 0, Vec::new()) };
    let (w, h) = (first.cols, first.rows);
    let mut out = vec![0u8; w * h * 4];
    let mut acc = vec![[0f32; 3]; w * h];
    for (g, col) in layers {
        if g.cols != w || g.rows != h {
            continue;
        }
        for row in 0..h {
            let dst = (h - 1 - row) * w;
            for x in 0..w {
                let c = g.data[row * w + x];
                if c > 0 {
                    let i = intensity(c, reference, gain);
                    let a = &mut acc[dst + x];
                    for k in 0..3 {
                        a[k] += col[k] * i;
                    }
                }
            }
        }
    }
    for (o, a) in out.as_chunks_mut::<4>().0.iter_mut().zip(&acc) {
        let m = a[0].max(a[1]).max(a[2]);
        if m <= 0.0 {
            continue;
        }
        o[0] = (a[0].min(1.0) * 255.0).round() as u8;
        o[1] = (a[1].min(1.0) * 255.0).round() as u8;
        o[2] = (a[2].min(1.0) * 255.0).round() as u8;
        o[3] = (m.min(1.0) * 255.0).round() as u8;
    }
    (w, h, out)
}

/// The reference count of a waveform cell: half a column.
pub fn waveform_reference(per_column: usize) -> f32 {
    (per_column as f32 / 2.0).max(1.0)
}

/// Paint a vectorscope: each point takes the colour of its own position (hue = angle) when
/// `colorize`, else `col`, and spreads over its 3 × 3 neighbourhood (falling off), so isolated
/// points stay visible when the scope is drawn smaller than its grid. Premultiplied RGBA8, row
/// 0 = +Cr.
pub fn vectorscope(v: &Vectorscope, col: [f32; 3], gain: f32, colorize: bool) -> (usize, usize, Vec<u8>) {
    let n = v.size;
    let reference = (v.samples as f32 / 64.0).max(1.0);
    let mut level = vec![0f32; n * n];
    let mut tint = vec![[0f32; 3]; n * n];
    for y in 0..n {
        for x in 0..n {
            let c = v.at(x, y);
            if c == 0 {
                continue;
            }
            let i = intensity(c, reference, gain);
            let t = if colorize {
                let [cb, cr] = v.point(x, y);
                // the colour at this chroma with mid luma, desaturated towards white
                let [r, g, b] = filmcraft_color::ycbcr_to_rgb(0.6, cb * 0.8, cr * 0.8, filmcraft_color::Matrix::Bt709);
                [0.55 + 0.45 * r.clamp(0.0, 1.0), 0.55 + 0.45 * g.clamp(0.0, 1.0), 0.55 + 0.45 * b.clamp(0.0, 1.0)]
            } else {
                col
            };
            for (dy, dx, w) in
                [(0i64, 0i64, 1.0f32), (-1, 0, 0.6), (1, 0, 0.6), (0, -1, 0.6), (0, 1, 0.6), (-1, -1, 0.35), (-1, 1, 0.35), (1, -1, 0.35), (1, 1, 0.35)]
            {
                let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                if yy < 0 || xx < 0 || yy >= n as i64 || xx >= n as i64 {
                    continue;
                }
                let k = yy as usize * n + xx as usize;
                if i * w > level[k] {
                    level[k] = i * w;
                    tint[k] = t;
                }
            }
        }
    }
    let mut out = vec![0u8; n * n * 4];
    for ((o, l), t) in out.as_chunks_mut::<4>().0.iter_mut().zip(&level).zip(&tint) {
        if *l > 0.0 {
            o.copy_from_slice(&[
                (t[0] * l * 255.0).round() as u8,
                (t[1] * l * 255.0).round() as u8,
                (t[2] * l * 255.0).round() as u8,
                (l * 255.0).round() as u8,
            ]);
        }
    }
    (n, n, out)
}

/// Convert CIE 1931 `(x, y)` to a displayable sRGB colour (0..1) via Rec. 709 primaries.
#[inline]
fn cie_xy_to_srgb(cx: f32, cy: f32, xyz_to_rgb: &[[f32; 3]; 3]) -> [f32; 3] {
    if cy <= 1e-4 {
        return [0.6, 0.6, 0.6];
    }
    let xyz = [cx / cy, 1.0, (1.0 - cx - cy) / cy];
    let lin = filmcraft_color::spaces::apply3(xyz_to_rgb, xyz).map(|v| v.max(0.0));
    let m = lin[0].max(lin[1]).max(lin[2]);
    if m <= 1e-6 {
        return [0.6, 0.6, 0.6];
    }
    [
        filmcraft_color::linear_to_srgb(lin[0] / m),
        filmcraft_color::linear_to_srgb(lin[1] / m),
        filmcraft_color::linear_to_srgb(lin[2] / m),
    ]
}

/// Premultiplied source-over blend of a straight `[r, g, b, a]` (0..1) pixel into `out`.
#[inline]
fn blend_px(out: &mut [u8], w: usize, h: usize, x: i32, y: i32, rgba: [f32; 4]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let i = (y as usize * w + x as usize) * 4;
    let sa = rgba[3].clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    let inv = 1.0 - sa;
    let sr = rgba[0].clamp(0.0, 1.0) * sa;
    let sg = rgba[1].clamp(0.0, 1.0) * sa;
    let sb = rgba[2].clamp(0.0, 1.0) * sa;
    let dr = out[i] as f32 / 255.0;
    let dg = out[i + 1] as f32 / 255.0;
    let db = out[i + 2] as f32 / 255.0;
    let da = out[i + 3] as f32 / 255.0;
    out[i] = ((sr + dr * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
    out[i + 1] = ((sg + dg * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
    out[i + 2] = ((sb + db * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
    out[i + 3] = ((sa + da * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
}

/// Draw a 1-pixel line segment in image coordinates with premultiplied alpha blending.
fn draw_line(out: &mut [u8], w: usize, h: usize, p0: [f32; 2], p1: [f32; 2], rgba: [f32; 4]) {
    let mut x0 = p0[0].round() as i32;
    let mut y0 = p0[1].round() as i32;
    let x1 = p1[0].round() as i32;
    let y1 = p1[1].round() as i32;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        blend_px(out, w, h, x0, y0, rgba);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

/// Paint a CIE 1931 xy chromaticity scope: subtle spectral-locus outline, Rec. 709 and Rec. 2020
/// gamut triangles, D65 white-point cross (`x = 0.3127, y = 0.3290`), and a coloured density plot.
/// Returns premultiplied RGBA8 with `row 0` at the top (`y = CIE_MAX_Y`).
pub fn cie_chromaticity(g: &Grid, gain: f32) -> (usize, usize, Vec<u8>) {
    let (w, h) = (g.cols, g.rows);
    if w < 2 || h < 2 {
        return (0, 0, Vec::new());
    }
    let mut out = vec![0u8; w * h * 4];
    let xyz_to_rgb = filmcraft_color::spaces::to_f32(&filmcraft_color::spaces::inverse(&filmcraft_color::spaces::Gamut::Bt709.to_xyz()));
    let to_px = |[x, y]: [f32; 2]| [(x / CIE_MAX_X) * (w - 1) as f32, (1.0 - y / CIE_MAX_Y) * (h - 1) as f32];

    // 1. Subtle spectral-locus horseshoe outline (tinted by spectral colour) + line of purples.
    if CIE_SPECTRAL_LOCUS.len() >= 2 {
        for pair in CIE_SPECTRAL_LOCUS.windows(2) {
            let mid = [(pair[0][0] + pair[1][0]) * 0.5, (pair[0][1] + pair[1][1]) * 0.5];
            let rgb = cie_xy_to_srgb(mid[0], mid[1], &xyz_to_rgb);
            draw_line(&mut out, w, h, to_px(pair[0]), to_px(pair[1]), [rgb[0], rgb[1], rgb[2], 0.42]);
        }
        if let (Some(&first), Some(&last)) = (CIE_SPECTRAL_LOCUS.first(), CIE_SPECTRAL_LOCUS.last()) {
            let mid = [(first[0] + last[0]) * 0.5, (first[1] + last[1]) * 0.5];
            let rgb = cie_xy_to_srgb(mid[0], mid[1], &xyz_to_rgb);
            draw_line(&mut out, w, h, to_px(last), to_px(first), [rgb[0], rgb[1], rgb[2], 0.38]);
        }
    }

    // 2. Rec. 2020 gamut triangle (subtle dim outline).
    let rec2020_col = [0.42, 0.48, 0.56, 0.40];
    for i in 0..3 {
        draw_line(&mut out, w, h, to_px(CIE_REC2020_PRIMARIES[i]), to_px(CIE_REC2020_PRIMARIES[(i + 1) % 3]), rec2020_col);
    }

    // 3. Rec. 709 gamut triangle (slightly brighter outline).
    let rec709_col = [0.68, 0.72, 0.76, 0.55];
    for i in 0..3 {
        draw_line(&mut out, w, h, to_px(CIE_REC709_PRIMARIES[i]), to_px(CIE_REC709_PRIMARIES[(i + 1) % 3]), rec709_col);
    }

    // 4. D65 white-point cross (x = 0.3127, y = 0.3290).
    let d65 = to_px(CIE_D65);
    let arm = ((w.min(h) as f32) * 0.024).clamp(3.0, 6.0);
    let d65_col = [0.90, 0.90, 0.90, 0.70];
    draw_line(&mut out, w, h, [d65[0] - arm, d65[1]], [d65[0] + arm, d65[1]], d65_col);
    draw_line(&mut out, w, h, [d65[0], d65[1] - arm], [d65[0], d65[1] + arm], d65_col);

    // 5. Coloured density plot with 3 × 3 neighbourhood spread.
    let samples = g.total();
    if samples > 0 {
        let reference = (samples as f32 / 64.0).max(1.0);
        let mut level = vec![0f32; w * h];
        let mut tint = vec![[0f32; 3]; w * h];
        for row in 0..h {
            let img_y = h - 1 - row;
            for col in 0..w {
                let c = g.at(col, row);
                if c == 0 {
                    continue;
                }
                let inten = intensity(c, reference, gain);
                let [cx, cy] = cie_point(col, row, w);
                let rgb = cie_xy_to_srgb(cx, cy, &xyz_to_rgb);
                let t = [0.25 + 0.75 * rgb[0], 0.25 + 0.75 * rgb[1], 0.25 + 0.75 * rgb[2]];
                for (dy, dx, wt) in
                    [(0i64, 0i64, 1.0f32), (-1, 0, 0.6), (1, 0, 0.6), (0, -1, 0.6), (0, 1, 0.6), (-1, -1, 0.35), (-1, 1, 0.35), (1, -1, 0.35), (1, 1, 0.35)]
                {
                    let (yy, xx) = (img_y as i64 + dy, col as i64 + dx);
                    if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
                        continue;
                    }
                    let k = yy as usize * w + xx as usize;
                    if inten * wt > level[k] {
                        level[k] = inten * wt;
                        tint[k] = t;
                    }
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                let k = y * w + x;
                let l = level[k];
                if l > 0.0 {
                    let t = tint[k];
                    blend_px(&mut out, w, h, x as i32, y as i32, [t[0], t[1], t[2], l]);
                }
            }
        }
    }

    (w, h, out)
}
