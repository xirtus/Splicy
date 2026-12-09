//! Natural-language look LUT synthesis (Splicy Studio `/color-look`) and eyedropper white balance.
//!
//! Turns descriptive look prompts ("warmer and softer", "faded film", "teal and orange",
//! "vintage kodak", "moody noir", "crisp daylight", "golden hour") into both a parametric
//! [`LookGrade`] and a 3D `.cube` [`Lut3d`] with tetrahedral interpolation.

use crate::Lut3d;
use serde::{Deserialize, Serialize};

/// Parametric recipe for a creative colour look, used to synthesize a 3D LUT or seed Lumetri.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LookGrade {
    /// Warmth shift in `[-1.0, 1.0]` (positive = warmer / amber, negative = cooler / blue).
    pub temperature: f32,
    /// Green/magenta tint in `[-1.0, 1.0]` (positive = magenta, negative = green).
    pub tint: f32,
    /// Exposure offset in stops (`[-2.0, 2.0]`).
    pub exposure: f32,
    /// S-curve contrast in `[-1.0, 1.0]` (negative = softer, positive = punchier).
    pub contrast: f32,
    /// Saturation multiplier (`0.0` = monochrome, `1.0` = neutral, `>1.0` = vibrant).
    pub saturation: f32,
    /// Lifted matte black floor in `[0.0, 0.25]` ("faded film").
    pub faded_blacks: f32,
    /// Highlight roll-off softness in `[0.0, 1.0]` ("softer" / filmic shoulder).
    pub soft_rolloff: f32,
    /// Split-tone shadow tint (RGB offsets in `[-0.2, 0.2]`).
    pub shadow_tint: [f32; 3],
    /// Split-tone highlight tint (RGB offsets in `[-0.2, 0.2]`).
    pub highlight_tint: [f32; 3],
}

impl Default for LookGrade {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            tint: 0.0,
            exposure: 0.0,
            contrast: 0.0,
            saturation: 1.0,
            faded_blacks: 0.0,
            soft_rolloff: 0.0,
            shadow_tint: [0.0, 0.0, 0.0],
            highlight_tint: [0.0, 0.0, 0.0],
        }
    }
}

impl LookGrade {
    /// Parse a natural-language look prompt (e.g. `"warmer and softer"`, `"faded film"`,
    /// `"teal and orange"`, `"moody noir"`) into a composable [`LookGrade`].
    pub fn from_prompt(prompt: &str) -> Self {
        let p = prompt.to_ascii_lowercase();
        let mut g = Self::default();

        // Warmth / temperature
        if p.contains("warm") || p.contains("amber") || p.contains("cozy") {
            g.temperature += 0.30;
            g.highlight_tint[0] += 0.04;
            g.highlight_tint[2] -= 0.03;
        }
        if p.contains("golden") || p.contains("sunset") {
            g.temperature += 0.42;
            g.saturation += 0.12;
            g.highlight_tint[0] += 0.06;
            g.highlight_tint[1] += 0.02;
            g.highlight_tint[2] -= 0.05;
        }
        if p.contains("cool") || p.contains("cold") || p.contains("icy") || p.contains("blue") {
            g.temperature -= 0.30;
            g.shadow_tint[2] += 0.04;
        }

        // Softness / contrast
        if p.contains("soft") || p.contains("gentle") || p.contains("dreamy") {
            g.contrast -= 0.22;
            g.soft_rolloff = (g.soft_rolloff + 0.45).min(1.0);
            g.faded_blacks = (g.faded_blacks + 0.025).min(0.20);
        }
        if p.contains("crisp") || p.contains("punchy") || p.contains("high contrast") || p.contains("bold") {
            g.contrast += 0.30;
            g.saturation += 0.08;
        }

        // Faded / film / vintage
        if p.contains("faded") || p.contains("matte") || p.contains("washed") {
            g.faded_blacks = (g.faded_blacks + 0.075).min(0.20);
            g.contrast -= 0.12;
            g.saturation -= 0.18;
        }
        if p.contains("film") || p.contains("kodak") || p.contains("analog") || p.contains("35mm") {
            g.soft_rolloff = (g.soft_rolloff + 0.35).min(1.0);
            g.faded_blacks = (g.faded_blacks + 0.03).min(0.20);
            g.shadow_tint[1] += 0.015;
            g.shadow_tint[2] += 0.02;
            g.highlight_tint[0] += 0.03;
            g.highlight_tint[1] += 0.015;
            g.contrast += 0.10;
        }
        if p.contains("vintage") || p.contains("retro") || p.contains("nostalgic") {
            g.temperature += 0.18;
            g.faded_blacks = (g.faded_blacks + 0.055).min(0.20);
            g.saturation -= 0.20;
            g.shadow_tint[1] += 0.02;
        }

        // Teal & orange / cinematic
        if p.contains("teal") || p.contains("orange") || p.contains("cinematic") || p.contains("blockbuster") {
            g.shadow_tint[0] -= 0.04;
            g.shadow_tint[1] += 0.025;
            g.shadow_tint[2] += 0.05;
            g.highlight_tint[0] += 0.055;
            g.highlight_tint[1] += 0.015;
            g.highlight_tint[2] -= 0.045;
            g.contrast += 0.18;
            g.soft_rolloff = (g.soft_rolloff + 0.25).min(1.0);
        }

        // Moody / dark / bright
        if p.contains("moody") || p.contains("dark") || p.contains("dramatic") {
            g.exposure -= 0.25;
            g.contrast += 0.22;
            g.saturation -= 0.15;
        }
        if p.contains("bright") || p.contains("airy") || p.contains("daylight") || p.contains("clean") {
            g.exposure += 0.18;
            g.soft_rolloff = (g.soft_rolloff + 0.20).min(1.0);
        }

        // Saturation / pastel / monochrome
        if p.contains("vibrant") || p.contains("vivid") || p.contains("pop") {
            g.saturation += 0.28;
        }
        if p.contains("pastel") || p.contains("muted") || p.contains("desaturated") {
            g.saturation -= 0.30;
            g.faded_blacks = (g.faded_blacks + 0.03).min(0.20);
        }
        if p.contains("noir") || p.contains("black and white") || p.contains("b&w") || p.contains("monochrome") {
            g.saturation = 0.0;
            g.contrast += 0.35;
        }

        g.temperature = g.temperature.clamp(-1.0, 1.0);
        g.tint = g.tint.clamp(-1.0, 1.0);
        g.exposure = g.exposure.clamp(-2.0, 2.0);
        g.contrast = g.contrast.clamp(-1.0, 1.0);
        g.saturation = g.saturation.clamp(0.0, 2.0);
        g
    }

    /// Evaluate the look on one display-referred `[r, g, b]` sample in `[0, 1]`.
    #[inline]
    pub fn apply_rgb(&self, rgb: [f32; 3]) -> [f32; 3] {
        let exp_mul = 2f32.powf(self.exposure);
        let mut r = (rgb[0] * exp_mul).clamp(0.0, 2.0);
        let mut g = (rgb[1] * exp_mul).clamp(0.0, 2.0);
        let mut b = (rgb[2] * exp_mul).clamp(0.0, 2.0);

        // Temperature & tint
        let t = self.temperature * 0.14;
        let ti = self.tint * 0.10;
        r *= 1.0 + t + ti * 0.5;
        g *= 1.0 - ti * 0.7;
        b *= 1.0 - t + ti * 0.5;

        // Soft highlight roll-off (filmic shoulder)
        if self.soft_rolloff > 0.0 {
            let k = self.soft_rolloff * 0.65;
            let shoulder = |x: f32| {
                let x = x.max(0.0);
                let soft = x / (1.0 + k * x) * (1.0 + k);
                x + (soft - x) * self.soft_rolloff
            };
            r = shoulder(r);
            g = shoulder(g);
            b = shoulder(b);
        }

        r = r.clamp(0.0, 1.0);
        g = g.clamp(0.0, 1.0);
        b = b.clamp(0.0, 1.0);

        // S-curve contrast around mid-grey (0.5)
        if self.contrast.abs() > 1e-4 {
            let k = 1.0 + self.contrast * 0.75;
            let scurve = |x: f32| {
                let centered = x - 0.5;
                if self.contrast >= 0.0 {
                    (0.5 + centered * k * (1.0 + 0.35 * self.contrast * (1.0 - 4.0 * centered * centered))).clamp(0.0, 1.0)
                } else {
                    (0.5 + centered * k.max(0.25)).clamp(0.0, 1.0)
                }
            };
            r = scurve(r);
            g = scurve(g);
            b = scurve(b);
        }

        // Split-tone shadow & highlight tint
        let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
        let sh_w = (1.0 - luma).powi(2);
        let hi_w = luma.powi(2);
        r += self.shadow_tint[0] * sh_w + self.highlight_tint[0] * hi_w;
        g += self.shadow_tint[1] * sh_w + self.highlight_tint[1] * hi_w;
        b += self.shadow_tint[2] * sh_w + self.highlight_tint[2] * hi_w;

        // Saturation
        let luma2 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = luma2 + (r - luma2) * self.saturation;
        g = luma2 + (g - luma2) * self.saturation;
        b = luma2 + (b - luma2) * self.saturation;

        // Lifted matte blacks ("faded film")
        if self.faded_blacks > 0.0 {
            let lift = self.faded_blacks;
            let scale = 1.0 - lift;
            r = lift + r * scale;
            g = lift + g * scale;
            b = lift + b * scale;
        }

        [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
    }

    /// Synthesize a 3D `.cube` LUT (`size³`, typically `17` or `33`) for this look.
    pub fn to_lut3d(&self, title: &str, size: usize) -> Lut3d {
        let size = size.clamp(2, 65);
        let mut lut = Lut3d::from_fn(size, |rgb| self.apply_rgb(rgb));
        lut.title = title.to_string();
        lut
    }
}

/// Eyedropper white balance: given a sampled display-referred RGB pixel that should be neutral grey,
/// returns `(temperature, tint)` in Lumetri's `[-100.0, 100.0]` range.
pub fn white_balance_from_rgb(rgb: [f32; 3]) -> (f32, f32) {
    let r = rgb[0].max(1e-4);
    let g = rgb[1].max(1e-4);
    let b = rgb[2].max(1e-4);
    // If blue > red the sample is too cool → push temperature positive (warmer).
    let temp = ((b - r) / (r + b) * 180.0).clamp(-100.0, 100.0);
    // If green > avg(r,b) the sample is too green → push tint positive (magenta).
    let rb = 0.5 * (r + b);
    let tint = ((g - rb) / (g + rb) * 180.0).clamp(-100.0, 100.0);
    (temp, tint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmer_and_softer_shifts_warm_and_lowers_contrast() {
        let g = LookGrade::from_prompt("warmer and softer");
        assert!(g.temperature > 0.1);
        assert!(g.contrast < 0.0);
        let mid = g.apply_rgb([0.5, 0.5, 0.5]);
        assert!(mid[0] > mid[2], "warm look should have R > B on neutral grey: {mid:?}");
        let lut = g.to_lut3d("Warmer & Softer", 17);
        assert_eq!(lut.size, 17);
        let text = lut.to_cube();
        assert!(text.contains("LUT_3D_SIZE 17"));
        let parsed = Lut3d::parse_cube(&text).unwrap();
        assert_eq!(parsed.size, 17);
    }

    #[test]
    fn faded_film_lifts_blacks_and_noir_desaturates() {
        let faded = LookGrade::from_prompt("faded film");
        let blk = faded.apply_rgb([0.0, 0.0, 0.0]);
        assert!(blk[0] > 0.05 && blk[1] > 0.05 && blk[2] > 0.05);

        let noir = LookGrade::from_prompt("moody noir");
        let c = noir.apply_rgb([0.8, 0.3, 0.2]);
        assert!((c[0] - c[1]).abs() < 1e-4 && (c[1] - c[2]).abs() < 1e-4);
    }

    #[test]
    fn white_balance_eyedropper_corrects_color_casts() {
        let (t_neutral, ti_neutral) = white_balance_from_rgb([0.5, 0.5, 0.5]);
        assert!(t_neutral.abs() < 1e-4 && ti_neutral.abs() < 1e-4);

        let (t_cool, _) = white_balance_from_rgb([0.4, 0.5, 0.7]);
        assert!(t_cool > 10.0, "cool sample should push warmer");

        let (_, ti_green) = white_balance_from_rgb([0.4, 0.7, 0.4]);
        assert!(ti_green > 10.0, "greenish sample should push toward magenta");
    }
}
