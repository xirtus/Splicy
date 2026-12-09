//! Splicy Studio GPU Compositor & WGSL Compute Engine (`filmcraft-gpu`).
//!
//! * **Desktop (macOS Metal, Linux Vulkan, Windows DirectX 12):** runs real `wgpu` WGSL compute
//!   shaders (`src/shaders/vj_fx.wgsl` and `src/shaders/megakernel.wgsl`) backed by a persistent
//!   [`pool::VramPool`] for zero-allocation steady-state 60/120 fps playback, with automatic
//!   fallback to the exact CPU reference implementation on headless runners.
//! * **SexOS (`target_os = "hermit"`):** probes SexOS's native GPU services (`sexgpu-nv`,
//!   `sex-gpu-amd-accel`, `sex-gpu-intel`) with zero `wgpu` bloat in the ≤ 32 MiB PIE binary and
//!   transparent CPU fallback in QEMU.

#![forbid(unsafe_code)]

pub mod hap;
pub mod isf_compiler;
#[cfg(not(target_os = "hermit"))]
pub mod pool;
pub mod sdf;
pub mod sexos_gpu;
pub mod shader_graph;
#[cfg(not(target_os = "hermit"))]
pub mod wgpu_backend;

use eframe::wgpu as eframe_wgpu;
use filmcraft_render::image::Image;
use filmcraft_render::plan::{DeviceCaps, FramePlan};
use filmcraft_render::vj_fx;
use serde::{Deserialize, Serialize};

/// Active GPU acceleration backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GpuBackendKind {
    Metal,
    Vulkan,
    Dx12,
    SexOsNvidia,
    SexOsAmd,
    SexOsIntel,
    CpuFallback,
}

impl GpuBackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Metal => "Metal (Apple Silicon / macOS)",
            Self::Vulkan => "Vulkan",
            Self::Dx12 => "DirectX 12",
            Self::SexOsNvidia => "SexOS NVIDIA (sex-gpu-nv)",
            Self::SexOsAmd => "SexOS AMD (sex-gpu-amd-accel)",
            Self::SexOsIntel => "SexOS Intel (sex-gpu-intel)",
            Self::CpuFallback => "CPU (Rayon Parallel Fallback)",
        }
    }
}

/// Hardware GPU adapter metadata reported to the UI, CLI, and diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub available: bool,
    pub name: String,
    pub backend: GpuBackendKind,
    pub driver: String,
    pub driver_info: String,
    pub max_texture_dim: u32,
}

impl GpuInfo {
    pub fn cpu_fallback() -> Self {
        Self {
            available: false,
            name: "CPU (Rayon Parallel)".into(),
            backend: GpuBackendKind::CpuFallback,
            driver: "cpu".into(),
            driver_info: "No hardware GPU adapter detected".into(),
            max_texture_dim: 8192,
        }
    }
}

/// A GPU-accelerated compositing or live VJ/linear FX pass.
#[derive(Clone, Copy, Debug)]
pub enum GpuOp {
    /// Blend `src_b` onto `src_a` with `blend_mode` (0..11) and `opacity` (0..1).
    Blend { blend_mode: u32, opacity: f32 },
    ChromaKey { key_rgb: [f32; 3], similarity: f32, smoothness: f32, spill: f32 },
    LumaKey { min_luma: f32, max_luma: f32, smoothness: f32, invert: bool },
    RgbSplit { offset_px: f32, angle_deg: f32 },
    CrtVhs { scanline_strength: f32, tracking_jitter: f32, time_sec: f32 },
    Kaleidoscope { segments: u32, rotation_deg: f32 },
    Pixelate { block_size: u32 },
    Strobe { intensity: f32, invert: bool },
    EdgeGlow { threshold: f32, glow_color: [f32; 3], mix: f32 },
    /// Classic 1970s Rutt-Etra 3D CRT luma-displaced scanline heightfield.
    RuttEtra { elevation_px: f32, scanline_spacing: f32, line_width: f32, tint: [f32; 3] },
    /// LZX analog luminance-to-palette thermal / gradient colourizer.
    ThermalColorize { palette: u32, phase: f32, mix: f32 },
    /// Luma UV displacement mixer: `src_b` luminance `(luma - 0.5) * 2.0` displaces `src_a`.
    LumaDisplace { amount_x_px: f32, amount_y_px: f32 },
    /// LZX video-rate plasma & concentric interference ring oscillator.
    VideoPlasma { time_sec: f32, freq: f32, rings: f32, palette: u32 },
}

impl GpuOp {
    pub(crate) fn to_uniforms(self) -> (u32, u32, f32, f32, f32, f32, [f32; 4]) {
        match self {
            Self::Blend { blend_mode, opacity } => (0, blend_mode, opacity, 0.0, 0.0, 0.0, [0.0; 4]),
            Self::ChromaKey { key_rgb, similarity, smoothness, spill } => {
                (1, 0, similarity, smoothness, spill, 0.0, [key_rgb[0], key_rgb[1], key_rgb[2], 1.0])
            }
            Self::LumaKey { min_luma, max_luma, smoothness, invert } => {
                (2, u32::from(invert), min_luma, max_luma, smoothness, 0.0, [0.0; 4])
            }
            Self::RgbSplit { offset_px, angle_deg } => {
                (3, 0, offset_px, angle_deg.to_radians(), 0.0, 0.0, [0.0; 4])
            }
            Self::CrtVhs { scanline_strength, tracking_jitter, time_sec } => {
                (4, 0, scanline_strength, tracking_jitter, time_sec, 0.0, [0.0; 4])
            }
            Self::Kaleidoscope { segments, rotation_deg } => {
                (5, 0, segments as f32, rotation_deg.to_radians(), 0.0, 0.0, [0.0; 4])
            }
            Self::Pixelate { block_size } => (6, 0, block_size as f32, 0.0, 0.0, 0.0, [0.0; 4]),
            Self::Strobe { intensity, invert } => (7, u32::from(invert), intensity, 0.0, 0.0, 0.0, [0.0; 4]),
            Self::EdgeGlow { threshold, glow_color, mix } => {
                (8, 0, threshold, mix, 0.0, 0.0, [glow_color[0], glow_color[1], glow_color[2], 1.0])
            }
            Self::RuttEtra { elevation_px, scanline_spacing, line_width, tint } => {
                (9, 0, elevation_px, scanline_spacing, line_width, 0.0, [tint[0], tint[1], tint[2], 1.0])
            }
            Self::ThermalColorize { palette, phase, mix } => {
                (10, palette, phase, mix, 0.0, 0.0, [0.0; 4])
            }
            Self::LumaDisplace { amount_x_px, amount_y_px } => {
                (11, 0, amount_x_px, amount_y_px, 0.0, 0.0, [0.0; 4])
            }
            Self::VideoPlasma { time_sec, freq, rings, palette } => {
                (12, palette, time_sec, freq, rings, 0.0, [0.0; 4])
            }
        }
    }
}

/// Parameters for the fused single-pass WGSL megakernel (`shaders/megakernel.wgsl`):
/// Planar YUV420 (BT.709) decode + primary/3-way color grade + optional 3D LUT +
/// optional ChromaKey / RGB Split / CRT Scanlines / 12-mode blend composite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MegakernelGrade {
    /// Exposure adjustment in stops (`0.0` = neutral).
    pub exposure: f32,
    /// Contrast multiplier around 0.18 linear mid-grey (`1.0` = neutral).
    pub contrast: f32,
    /// Saturation multiplier (`1.0` = neutral, `0.0` = monochrome).
    pub saturation: f32,
    /// Color temperature warmth shift (`-1.0..=1.0`, `0.0` = neutral).
    pub temperature: f32,
    /// Green/magenta tint shift (`-1.0..=1.0`, `0.0` = neutral).
    pub tint: f32,
    /// 3-way lift shadow offset (`[0.0, 0.0, 0.0]` = neutral).
    pub lift: [f32; 3],
    /// 3-way gamma midtone exponent (`[1.0, 1.0, 1.0]` = neutral).
    pub gamma: [f32; 3],
    /// 3-way gain highlight multiplier (`[1.0, 1.0, 1.0]` = neutral).
    pub gain: [f32; 3],
    /// 3D LUT cube edge size (e.g. `17` or `33`); `0` auto-infers from the LUT slice length.
    pub lut_size: u32,
    /// 3D LUT blend intensity (`0.0..=1.0`, default `1.0`).
    pub lut_intensity: f32,
    /// Decode YUV420 as studio/limited range (`16..235`, `16..240`) instead of full range (`0..255`).
    pub limited_range: bool,
    /// Optional fused ChromaKey: `(key_rgb, similarity, smoothness, spill)`.
    pub chroma_key: Option<([f32; 3], f32, f32, f32)>,
    /// Optional fused RGB Split / Glitch: `(offset_px, angle_deg)`.
    pub rgb_split: Option<(f32, f32)>,
    /// Optional fused CRT/VHS Scanlines: `(scanline_strength, tracking_jitter, time_sec)`.
    pub crt_vhs: Option<(f32, f32, f32)>,
    /// Optional fused blend mode (`0..=11`) and opacity (`0.0..=1.0`) when compositing onto a base layer.
    pub blend: Option<(u32, f32)>,
}

impl Default for MegakernelGrade {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            temperature: 0.0,
            tint: 0.0,
            lift: [0.0, 0.0, 0.0],
            gamma: [1.0, 1.0, 1.0],
            gain: [1.0, 1.0, 1.0],
            lut_size: 0,
            lut_intensity: 1.0,
            limited_range: false,
            chroma_key: None,
            rgb_split: None,
            crt_vhs: None,
            blend: None,
        }
    }
}

/// Infer `(cube_edge, floats_per_entry)` from a 3D LUT float slice (supports both `vec4` RGBA
/// and flat `vec3` RGB `.cube` buffers).
pub(crate) fn infer_lut_cube_size(len: usize, hint: u32) -> Option<(u32, usize)> {
    if hint >= 2 {
        let entries = (hint as usize).checked_pow(3)?;
        if len >= entries * 4 {
            return Some((hint, 4));
        }
        if len >= entries * 3 {
            return Some((hint, 3));
        }
        return None;
    }
    for stride in [4usize, 3usize] {
        if len % stride == 0 {
            let entries = len / stride;
            let n = (entries as f64).cbrt().round() as usize;
            if n >= 2 && n.saturating_mul(n).saturating_mul(n) == entries {
                return Some((n as u32, stride));
            }
        }
    }
    None
}

/// High-level GPU compute engine with automatic hardware detection and CPU fallback.
pub struct GpuEngine {
    #[cfg(not(target_os = "hermit"))]
    wgpu: Option<wgpu_backend::WgpuEngine>,
    #[cfg(not(target_os = "hermit"))]
    sdf_renderer: Option<sdf::WgpuSdfRenderer>,
    #[cfg(not(target_os = "hermit"))]
    sdf_init_attempted: bool,
    info: GpuInfo,
    pub gpu_frames: u64,
    pub cpu_fallback_frames: u64,
}

impl GpuEngine {
    /// Probe the host for a hardware GPU (Metal / Vulkan / DX12 on desktop; SexOS GPU on SexOS).
    pub fn probe() -> Self {
        #[cfg(not(target_os = "hermit"))]
        {
            if let Some(engine) = wgpu_backend::WgpuEngine::try_new() {
                let info = engine.info.clone();
                return Self {
                    wgpu: Some(engine),
                    sdf_renderer: None,
                    sdf_init_attempted: false,
                    info,
                    gpu_frames: 0,
                    cpu_fallback_frames: 0,
                };
            }
            Self {
                wgpu: None,
                sdf_renderer: None,
                sdf_init_attempted: true,
                info: GpuInfo::cpu_fallback(),
                gpu_frames: 0,
                cpu_fallback_frames: 0,
            }
        }
        #[cfg(target_os = "hermit")]
        {
            let info = sexos_gpu::probe_sexos_gpu();
            Self { info, gpu_frames: 0, cpu_fallback_frames: 0 }
        }
    }

    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    pub fn is_hardware_gpu(&self) -> bool {
        self.info.available
    }

    #[cfg(not(target_os = "hermit"))]
    pub(crate) fn wgpu(&self) -> Option<&wgpu_backend::WgpuEngine> {
        self.wgpu.as_ref()
    }

    /// Number of persistent VRAM buffer pool hits (zero-allocation buffer reuses).
    pub fn pool_hits(&self) -> u64 {
        #[cfg(not(target_os = "hermit"))]
        if let Some(engine) = self.wgpu.as_ref() {
            return engine.pool_hits();
        }
        0
    }

    /// Number of persistent VRAM buffer pool misses (buffer allocations / resizes).
    pub fn pool_misses(&self) -> u64 {
        #[cfg(not(target_os = "hermit"))]
        if let Some(engine) = self.wgpu.as_ref() {
            return engine.pool_misses();
        }
        0
    }

    /// Execute a compositing or VJ/linear FX pass on the hardware GPU when available, falling back
    /// seamlessly to the exact CPU reference implementation otherwise.
    pub fn run(&mut self, src_a: &Image, src_b: Option<&Image>, op: GpuOp) -> Image {
        #[cfg(not(target_os = "hermit"))]
        if let Some(engine) = self.wgpu.as_mut()
            && let Some(out) = engine.run_op(src_a, src_b, op)
        {
            self.gpu_frames += 1;
            return out;
        }
        self.cpu_fallback_frames += 1;
        run_cpu_fallback(src_a, src_b, op)
    }

    /// Execute the fused single-pass WGSL megakernel directly from planar YUV420 (BT.709) planes:
    /// GPU YUV420→Linear RGBA decode + color grade + optional 3D LUT + optional live FX in ONE
    /// dispatch, with exact CPU fallback when no hardware GPU is present.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fused_yuv420_grade(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        w: usize,
        h: usize,
        grade: &MegakernelGrade,
        lut: Option<&[f32]>,
    ) -> Image {
        self.run_fused_yuv420_grade_with_base(y, u, v, w, h, grade, lut, None)
    }

    /// Same as [`Self::run_fused_yuv420_grade`], with an optional base layer for fused 12-mode
    /// blend compositing in the same single GPU dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fused_yuv420_grade_with_base(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        w: usize,
        h: usize,
        grade: &MegakernelGrade,
        lut: Option<&[f32]>,
        base: Option<&Image>,
    ) -> Image {
        #[cfg(not(target_os = "hermit"))]
        if let Some(engine) = self.wgpu.as_mut()
            && let Some(out) = engine.run_fused_yuv420_grade(y, u, v, w, h, grade, lut, base)
        {
            self.gpu_frames += 1;
            return out;
        }
        self.cpu_fallback_frames += 1;
        run_fused_yuv420_grade_cpu(y, u, v, w, h, grade, lut, base)
    }

    /// Render a real-time 3D SDF fractal & psychedelic feedback frame on the hardware GPU
    /// (`shaders/sdf_fractals.wgsl`) when available, falling back seamlessly to the exact
    /// deterministic CPU implementation (`sdf::render_sdf_cpu`) otherwise.
    pub fn render_sdf_fractal(
        &mut self,
        w: usize,
        h: usize,
        scene: &sdf::SdfScene,
        prev_frame: Option<&Image>,
    ) -> Image {
        #[cfg(not(target_os = "hermit"))]
        {
            if self.wgpu.is_some() && !self.sdf_init_attempted {
                self.sdf_init_attempted = true;
                self.sdf_renderer = sdf::WgpuSdfRenderer::try_new();
            }
            if let Some(renderer) = self.sdf_renderer.as_mut()
                && let Some(out) = renderer.render(w, h, scene, prev_frame)
            {
                self.gpu_frames += 1;
                return out;
            }
        }
        self.cpu_fallback_frames += 1;
        sdf::render_sdf_cpu(w, h, scene, prev_frame)
    }
}

fn run_cpu_fallback(src_a: &Image, src_b: Option<&Image>, op: GpuOp) -> Image {
    match op {
        GpuOp::Blend { blend_mode, opacity } => {
            let mut out = src_a.clone();
            if let Some(b) = src_b
                && b.w == src_a.w
                && b.h == src_a.h
            {
                let op_c = opacity.clamp(0.0, 1.0);
                for (dst, top) in out.px.chunks_exact_mut(4).zip(b.px.chunks_exact(4)) {
                    let a = (top[3] * op_c).clamp(0.0, 1.0);
                    for c in 0..3 {
                        let blended = blend_channel_cpu(dst[c], top[c], blend_mode);
                        dst[c] = dst[c] * (1.0 - a) + blended * a;
                    }
                    dst[3] = (dst[3] + a * (1.0 - dst[3])).clamp(0.0, 1.0);
                }
            }
            out
        }
        GpuOp::ChromaKey { key_rgb, similarity, smoothness, spill } => {
            let mut out = src_a.clone();
            vj_fx::apply_chroma_key(&mut out, key_rgb, similarity, smoothness, spill);
            out
        }
        GpuOp::LumaKey { min_luma, max_luma, smoothness, invert } => {
            let mut out = src_a.clone();
            vj_fx::apply_luma_key(&mut out, min_luma, max_luma, smoothness, invert);
            out
        }
        GpuOp::RgbSplit { offset_px, angle_deg } => vj_fx::apply_rgb_split(src_a, offset_px, angle_deg),
        GpuOp::CrtVhs { scanline_strength, tracking_jitter, time_sec } => {
            vj_fx::apply_crt_vhs(src_a, scanline_strength, tracking_jitter, time_sec)
        }
        GpuOp::Kaleidoscope { segments, rotation_deg } => vj_fx::apply_kaleidoscope(src_a, segments, rotation_deg),
        GpuOp::Pixelate { block_size } => vj_fx::apply_pixelate(src_a, block_size),
        GpuOp::Strobe { intensity, invert } => {
            let mut out = src_a.clone();
            vj_fx::apply_strobe(&mut out, intensity, invert);
            out
        }
        GpuOp::EdgeGlow { threshold, glow_color, mix } => vj_fx::apply_edge_glow(src_a, threshold, glow_color, mix),
        GpuOp::RuttEtra { elevation_px, scanline_spacing, line_width, tint } => {
            if src_a.w == 0 || src_a.h == 0 {
                return src_a.clone();
            }
            let (w, h) = (src_a.w, src_a.h);
            let elev = elevation_px.clamp(0.0, 64.0);
            let spacing = scanline_spacing.clamp(2.0, 16.0);
            let lw = line_width.clamp(0.2, 2.0);
            let margin = lw * 2.5 + 1.0;
            let k_max_img = ((h - 1) as f32 / spacing).floor() as i32;
            let mut out = Image::new(w, h);
            for iy in 0..h {
                let fy = iy as f32;
                let k_min = (((fy - margin) / spacing).floor() as i32).max(0);
                let k_max = (((fy + elev + margin) / spacing).ceil() as i32).min(k_max_img);
                for ix in 0..w {
                    let mut acc = [0.0f32; 3];
                    for k in k_min..=k_max {
                        let src_y_f = k as f32 * spacing;
                        let src_y = (src_y_f.round() as i32).clamp(0, h as i32 - 1) as usize;
                        let si = (src_y * w + ix) * 4;
                        let sr = src_a.px[si];
                        let sg = src_a.px[si + 1];
                        let sb = src_a.px[si + 2];
                        let y_luma = (0.2126 * sr + 0.7152 * sg + 0.0722 * sb).clamp(0.0, 1.0);
                        let disp_y = src_y_f - y_luma * elev;
                        let dist = (fy - disp_y).abs();
                        let core = 1.0 - smoothstep_cpu(lw * 0.5, lw * 1.15 + 0.5, dist);
                        let halo = (-(dist * dist) / (lw * lw * 2.5).max(0.25)).exp() * 0.35;
                        let intensity = core + halo;
                        let scale = (0.35 + 0.85 * y_luma) * intensity;
                        let s_rgb = [sr, sg, sb];
                        for c in 0..3 {
                            let base_c = (s_rgb[c] * 0.65 + y_luma * 0.35 + 0.08) * tint[c];
                            acc[c] += base_c * scale;
                        }
                    }
                    let oi = (iy * w + ix) * 4;
                    out.px[oi] = acc[0].clamp(0.0, 1.0);
                    out.px[oi + 1] = acc[1].clamp(0.0, 1.0);
                    out.px[oi + 2] = acc[2].clamp(0.0, 1.0);
                    out.px[oi + 3] = src_a.px[oi + 3];
                }
            }
            out
        }
        GpuOp::ThermalColorize { palette, phase, mix } => {
            let mut out = src_a.clone();
            let m = mix.clamp(0.0, 1.0);
            for px in out.px.chunks_exact_mut(4) {
                let y = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).clamp(0.0, 1.0);
                let col = lzx_palette_cpu(y + phase, palette);
                for c in 0..3 {
                    px[c] = px[c] * (1.0 - m) + col[c] * m;
                }
            }
            out
        }
        GpuOp::LumaDisplace { amount_x_px, amount_y_px } => {
            if src_a.w == 0 || src_a.h == 0 {
                return src_a.clone();
            }
            let (w, h) = (src_a.w, src_a.h);
            let mod_img = match src_b {
                Some(b) if b.w == w && b.h == h => b,
                _ => src_a,
            };
            let mut out = Image::new(w, h);
            for iy in 0..h {
                for ix in 0..w {
                    let oi = (iy * w + ix) * 4;
                    let mr = mod_img.px[oi];
                    let mg = mod_img.px[oi + 1];
                    let mb = mod_img.px[oi + 2];
                    let disp = ((0.2126 * mr + 0.7152 * mg + 0.0722 * mb) - 0.5) * 2.0;
                    let sx = ix as f32 + disp * amount_x_px;
                    let sy = iy as f32 + disp * amount_y_px;
                    let p = sample_bilinear_cpu(src_a, sx, sy);
                    out.px[oi..oi + 4].copy_from_slice(&p);
                }
            }
            out
        }
        GpuOp::VideoPlasma { time_sec, freq, rings, palette } => {
            if src_a.w == 0 || src_a.h == 0 {
                return src_a.clone();
            }
            let (w, h) = (src_a.w, src_a.h);
            let w_f = (w as f32).max(1.0);
            let h_f = (h as f32).max(1.0);
            let aspect = w_f / h_f;
            let f_clamped = freq.clamp(1.0, 20.0);
            let rings_amt = rings.clamp(0.0, 1.0);
            let c1 = [(time_sec * 0.7).sin() * 0.35, (time_sec * 0.5).cos() * 0.35];
            let c2 = [-(time_sec * 0.6).sin() * 0.35, (time_sec * 0.8).sin() * 0.35];
            let mut out = Image::new(w, h);
            for iy in 0..h {
                let ny = (iy as f32 + 0.5) / h_f * 2.0 - 1.0;
                for ix in 0..w {
                    let nx = (ix as f32 + 0.5) / w_f * 2.0 - 1.0;
                    let ax = nx * aspect;
                    let w1 = (ax * f_clamped * std::f32::consts::PI + time_sec * 1.7).sin();
                    let w2 = (ny * f_clamped * std::f32::consts::PI - time_sec * 1.3).sin();
                    let w3 = ((ax + ny) * f_clamped * 2.2 + time_sec * 1.1).sin();
                    let plasma = (w1 + w2 + w3) / 3.0;
                    let r1 = ((ax - c1[0]).powi(2) + (ny - c1[1]).powi(2)).sqrt();
                    let r2 = ((ax - c2[0]).powi(2) + (ny - c2[1]).powi(2)).sqrt();
                    let ring_wave = 0.5
                        * ((r1 * f_clamped * std::f32::consts::TAU - time_sec * 2.5).sin()
                            + (r2 * f_clamped * std::f32::consts::TAU + time_sec * 2.1).sin());
                    let v = (plasma * (1.0 - rings_amt) + ring_wave * rings_amt) * 0.5 + 0.5;
                    let col = lzx_palette_cpu(v, palette);
                    let oi = (iy * w + ix) * 4;
                    out.px[oi] = col[0];
                    out.px[oi + 1] = col[1];
                    out.px[oi + 2] = col[2];
                    out.px[oi + 3] = 1.0;
                }
            }
            out
        }
    }
}

#[inline]
fn sample_clamped_cpu(img: &Image, x: i32, y: i32) -> [f32; 4] {
    let cx = x.clamp(0, img.w as i32 - 1) as usize;
    let cy = y.clamp(0, img.h as i32 - 1) as usize;
    let i = (cy * img.w + cx) * 4;
    [img.px[i], img.px[i + 1], img.px[i + 2], img.px[i + 3]]
}

#[inline]
fn sample_bilinear_cpu(img: &Image, fx: f32, fy: f32) -> [f32; 4] {
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = sample_clamped_cpu(img, x0, y0);
    let c10 = sample_clamped_cpu(img, x0 + 1, y0);
    let c01 = sample_clamped_cpu(img, x0, y0 + 1);
    let c11 = sample_clamped_cpu(img, x0 + 1, y0 + 1);
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = c00[c] * (1.0 - tx) + c10[c] * tx;
        let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

#[inline]
fn ramp5_cpu(t: f32, c0: [f32; 3], c1: [f32; 3], c2: [f32; 3], c3: [f32; 3], c4: [f32; 3]) -> [f32; 3] {
    let s = t.clamp(0.0, 1.0) * 4.0;
    let (a, b, f) = if s < 1.0 {
        (c0, c1, s)
    } else if s < 2.0 {
        (c1, c2, s - 1.0)
    } else if s < 3.0 {
        (c2, c3, s - 2.0)
    } else {
        (c3, c4, s - 3.0)
    };
    [a[0] * (1.0 - f) + b[0] * f, a[1] * (1.0 - f) + b[1] * f, a[2] * (1.0 - f) + b[2] * f]
}

#[inline]
fn lzx_palette_cpu(t_in: f32, palette: u32) -> [f32; 3] {
    let t = t_in - t_in.floor();
    match palette {
        1 => ramp5_cpu(t, [0.06, 0.0, 0.16], [0.0, 0.35, 1.0], [0.0, 1.0, 0.85], [0.65, 1.0, 0.0], [1.0, 0.05, 0.75]),
        2 => ramp5_cpu(t, [0.06, 0.04, 0.22], [0.48, 0.12, 0.68], [1.0, 0.24, 0.64], [1.0, 0.68, 0.45], [0.45, 0.96, 1.0]),
        3 => ramp5_cpu(t, [0.01, 0.04, 0.02], [0.04, 0.48, 0.18], [0.25, 0.95, 0.42], [1.0, 0.72, 0.12], [1.0, 0.96, 0.75]),
        _ => ramp5_cpu(t, [0.04, 0.0, 0.18], [0.55, 0.0, 0.55], [0.95, 0.15, 0.05], [1.0, 0.78, 0.05], [1.0, 1.0, 0.95]),
    }
}

#[inline]
fn srgb_to_linear_ch(c: f32) -> f32 {
    let v = c.clamp(0.0, 1.0);
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

#[inline]
fn smoothstep_cpu(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn blend_channel_cpu(b: f32, s: f32, mode: u32) -> f32 {
    match mode {
        1 => (b + s).min(1.0),
        2 => 1.0 - (1.0 - b) * (1.0 - s),
        3 => b * s,
        4 => {
            if b < 0.5 {
                2.0 * b * s
            } else {
                1.0 - 2.0 * (1.0 - b) * (1.0 - s)
            }
        }
        5 => (b - s).abs(),
        6 => b + s - 2.0 * b * s,
        7 => {
            if s < 0.5 {
                2.0 * b * s
            } else {
                1.0 - 2.0 * (1.0 - b) * (1.0 - s)
            }
        }
        8 => b.max(s),
        9 => b.min(s),
        10 => (b / (1.0 - s).max(1e-4)).min(1.0),
        11 => (1.0 - 2.0 * s) * b * b + 2.0 * s * b,
        _ => s,
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_yuv420_linear_cpu(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    w: usize,
    h: usize,
    uv_w: usize,
    uv_h: usize,
    limited_range: bool,
    ix: i32,
    iy: i32,
) -> [f32; 3] {
    let cx = ix.clamp(0, w as i32 - 1) as usize;
    let cy = iy.clamp(0, h as i32 - 1) as usize;
    let uvx = (cx >> 1).min(uv_w - 1);
    let uvy = (cy >> 1).min(uv_h - 1);

    let y_raw = y_plane[cy * w + cx] as f32;
    let u_raw = u_plane[uvy * uv_w + uvx] as f32;
    let v_raw = v_plane[uvy * uv_w + uvx] as f32;

    let (y, cb, cr) = if limited_range {
        ((y_raw - 16.0) / 219.0, (u_raw - 128.0) / 224.0, (v_raw - 128.0) / 224.0)
    } else {
        (y_raw / 255.0, (u_raw - 128.0) / 255.0, (v_raw - 128.0) / 255.0)
    };

    let r_srgb = y + 1.5748 * cr;
    let g_srgb = y - 0.187324 * cb - 0.468124 * cr;
    let b_srgb = y + 1.8556 * cb;
    [srgb_to_linear_ch(r_srgb), srgb_to_linear_ch(g_srgb), srgb_to_linear_ch(b_srgb)]
}

fn sample_lut3d_tetrahedral_cpu(rgb: [f32; 3], lut: &[f32], n: usize, stride: usize) -> [f32; 3] {
    let fetch = |r: usize, g: usize, b: usize| -> [f32; 3] {
        let base = (r + g * n + b * n * n) * stride;
        [lut[base], lut[base + 1], lut[base + 2]]
    };

    let scale = (n - 1) as f32;
    let pr = rgb[0].clamp(0.0, 1.0) * scale;
    let pg = rgb[1].clamp(0.0, 1.0) * scale;
    let pb = rgb[2].clamp(0.0, 1.0) * scale;
    let max_i = n - 2;

    let r0 = (pr.floor() as usize).min(max_i);
    let g0 = (pg.floor() as usize).min(max_i);
    let b0 = (pb.floor() as usize).min(max_i);
    let (r1, g1, b1) = (r0 + 1, g0 + 1, b0 + 1);

    let fr = pr - r0 as f32;
    let fg = pg - g0 as f32;
    let fb = pb - b0 as f32;

    let c000 = fetch(r0, g0, b0);
    let c111 = fetch(r1, g1, b1);

    let interp = |a: [f32; 3], wa: f32, b: [f32; 3], wb: f32, c: [f32; 3], wc: f32, d: [f32; 3], wd: f32| -> [f32; 3] {
        [
            a[0] * wa + b[0] * wb + c[0] * wc + d[0] * wd,
            a[1] * wa + b[1] * wb + c[1] * wc + d[1] * wd,
            a[2] * wa + b[2] * wb + c[2] * wc + d[2] * wd,
        ]
    };

    if fr >= fg {
        if fg >= fb {
            let c100 = fetch(r1, g0, b0);
            let c110 = fetch(r1, g1, b0);
            interp(c000, 1.0 - fr, c100, fr - fg, c110, fg - fb, c111, fb)
        } else if fr >= fb {
            let c100 = fetch(r1, g0, b0);
            let c101 = fetch(r1, g0, b1);
            interp(c000, 1.0 - fr, c100, fr - fb, c101, fb - fg, c111, fg)
        } else {
            let c001 = fetch(r0, g0, b1);
            let c101 = fetch(r1, g0, b1);
            interp(c000, 1.0 - fb, c001, fb - fr, c101, fr - fg, c111, fg)
        }
    } else if fb >= fg {
        let c001 = fetch(r0, g0, b1);
        let c011 = fetch(r0, g1, b1);
        interp(c000, 1.0 - fb, c001, fb - fg, c011, fg - fr, c111, fr)
    } else if fb >= fr {
        let c010 = fetch(r0, g1, b0);
        let c011 = fetch(r0, g1, b1);
        interp(c000, 1.0 - fg, c010, fg - fb, c011, fb - fr, c111, fr)
    } else {
        let c010 = fetch(r0, g1, b0);
        let c110 = fetch(r1, g1, b0);
        interp(c000, 1.0 - fg, c010, fg - fr, c110, fr - fb, c111, fb)
    }
}

/// Exact CPU fallback for [`GpuEngine::run_fused_yuv420_grade`], matching `shaders/megakernel.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn run_fused_yuv420_grade_cpu(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    w: usize,
    h: usize,
    grade: &MegakernelGrade,
    lut: Option<&[f32]>,
    base: Option<&Image>,
) -> Image {
    if w == 0 || h == 0 {
        return Image::new(w, h);
    }
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    if y.len() < w * h || u.len() < uv_w * uv_h || v.len() < uv_w * uv_h {
        return Image::new(w, h);
    }

    let lut_info = lut.and_then(|s| infer_lut_cube_size(s.len(), grade.lut_size).map(|(n, st)| (s, n as usize, st)));
    let exp_mul = grade.exposure.exp2();
    let base_valid = match (grade.blend, base) {
        (Some((mode, op)), Some(b)) if b.w == w && b.h == h => Some((mode, op, b)),
        _ => None,
    };

    let mut px = vec![0.0f32; w * h * 4];
    for py in 0..h {
        let sy = py as i32;
        for px_x in 0..w {
            let mut sx = px_x as i32;
            if let Some((_, jitter, t)) = grade.crt_vhs
                && jitter != 0.0
            {
                let wave = (sy as f32 * 0.08 + t * 6.0).sin() * jitter * 12.0;
                sx += wave.round() as i32;
            }

            let mut rgb = if let Some((offset_px, angle_deg)) = grade.rgb_split
                && offset_px != 0.0
            {
                let rad = angle_deg.to_radians();
                let dx = (rad.cos() * offset_px).round() as i32;
                let dy = (rad.sin() * offset_px).round() as i32;
                let r = sample_yuv420_linear_cpu(y, u, v, w, h, uv_w, uv_h, grade.limited_range, sx + dx, sy + dy)[0];
                let g = sample_yuv420_linear_cpu(y, u, v, w, h, uv_w, uv_h, grade.limited_range, sx, sy)[1];
                let b = sample_yuv420_linear_cpu(y, u, v, w, h, uv_w, uv_h, grade.limited_range, sx - dx, sy - dy)[2];
                [r, g, b]
            } else {
                sample_yuv420_linear_cpu(y, u, v, w, h, uv_w, uv_h, grade.limited_range, sx, sy)
            };

            // Exposure
            for c in &mut rgb {
                *c *= exp_mul;
            }

            // Temperature / Tint
            if grade.temperature != 0.0 || grade.tint != 0.0 {
                rgb[0] *= (1.0 + grade.temperature * 0.25).max(0.0);
                rgb[1] *= (1.0 + grade.tint * 0.25).max(0.0);
                rgb[2] *= (1.0 - grade.temperature * 0.25).max(0.0);
            }

            // 3-way Lift / Gamma / Gain
            for c in 0..3 {
                let g = grade.gamma[c].max(0.01);
                rgb[c] = (rgb[c] * grade.gain[c] + grade.lift[c]).max(0.0).powf(1.0 / g);
            }

            // Contrast
            for c in &mut rgb {
                *c = ((*c - 0.18) * grade.contrast + 0.18).max(0.0);
            }

            // Saturation
            let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            for c in &mut rgb {
                *c = (luma + (*c - luma) * grade.saturation).max(0.0);
            }

            // Optional 3D LUT (tetrahedral)
            if let Some((lut_slice, n, stride)) = lut_info {
                let lut_rgb = sample_lut3d_tetrahedral_cpu(rgb, lut_slice, n, stride);
                let amt = grade.lut_intensity.clamp(0.0, 1.0);
                for c in 0..3 {
                    rgb[c] = rgb[c] * (1.0 - amt) + lut_rgb[c] * amt;
                }
            }

            // Optional ChromaKey
            let mut alpha = 1.0f32;
            if let Some((key, sim, smooth, spill_amt)) = grade.chroma_key {
                let cb = -0.168736 * rgb[0] - 0.331264 * rgb[1] + 0.5 * rgb[2];
                let cr = 0.5 * rgb[0] - 0.418688 * rgb[1] - 0.081312 * rgb[2];
                let kcb = -0.168736 * key[0] - 0.331264 * key[1] + 0.5 * key[2];
                let kcr = 0.5 * key[0] - 0.418688 * key[1] - 0.081312 * key[2];
                let dist = ((cb - kcb).powi(2) + (cr - kcr).powi(2)).sqrt();
                let mask = smoothstep_cpu(sim, sim + smooth.max(0.001), dist);
                let spill = spill_amt * (1.0 - mask);
                if key[1] >= key[0] && key[1] >= key[2] {
                    let avg = 0.5 * (rgb[0] + rgb[2]);
                    rgb[1] = rgb[1] * (1.0 - spill) + rgb[1].min(avg) * spill;
                } else if key[2] >= key[0] {
                    let avg = 0.5 * (rgb[0] + rgb[1]);
                    rgb[2] = rgb[2] * (1.0 - spill) + rgb[2].min(avg) * spill;
                }
                alpha = mask;
            }

            // Optional CRT scanlines
            if let Some((scan_strength, _, _)) = grade.crt_vhs
                && (py & 1) == 1
            {
                let scan = 1.0 - scan_strength * 0.65;
                for c in &mut rgb {
                    *c *= scan;
                }
            }

            let out_i = (py * w + px_x) * 4;
            if let Some((mode, opacity, base_img)) = base_valid {
                let a = (alpha * opacity).clamp(0.0, 1.0);
                let b_px = &base_img.px[out_i..out_i + 4];
                for c in 0..3 {
                    let blended = blend_channel_cpu(b_px[c], rgb[c], mode);
                    px[out_i + c] = b_px[c] * (1.0 - a) + blended * a;
                }
                px[out_i + 3] = (b_px[3] + a * (1.0 - b_px[3])).clamp(0.0, 1.0);
            } else {
                px[out_i] = rgb[0] * alpha;
                px[out_i + 1] = rgb[1] * alpha;
                px[out_i + 2] = rgb[2] * alpha;
                px[out_i + 3] = alpha;
            }
        }
    }

    Image { w, h, px }
}

// ------------------------------------------------------------------- FilmCraft UI-egui interface

/// A plan's uploads, made ahead of compositing.
#[derive(Clone, Default)]
pub struct PreparedPlan {
    bytes: usize,
}

impl PreparedPlan {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

pub fn prepare(plan: &FramePlan) -> PreparedPlan {
    let side = plan.max_side() as usize;
    PreparedPlan { bytes: side.saturating_mul(side).saturating_mul(16) }
}

/// The compositor's counters and active GPU state, matching FilmCraft's `GpuCompositor` interface.
pub struct GpuCompositor {
    pub engine: GpuEngine,
    pub gpu_transitions: u64,
    pub cpu_transitions: u64,
    pub gpu_adjustments: u64,
    pub cpu_adjustments: u64,
    pub uploaded_bytes: u64,
    #[cfg(not(target_os = "hermit"))]
    effect_graph_cache: std::sync::Mutex<std::collections::HashMap<u64, wgpu::ComputePipeline>>,
}

impl GpuCompositor {
    pub fn new(_device: &eframe_wgpu::Device, _queue: &eframe_wgpu::Queue) -> Self {
        Self::probe()
    }

    /// Probe the host GPU and construct a standalone [`GpuCompositor`] with an empty
    /// effect-graph pipeline cache.
    pub fn probe() -> Self {
        Self {
            engine: GpuEngine::probe(),
            gpu_transitions: 0,
            cpu_transitions: 0,
            gpu_adjustments: 0,
            cpu_adjustments: 0,
            uploaded_bytes: 0,
            #[cfg(not(target_os = "hermit"))]
            effect_graph_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    pub fn caps(&self) -> DeviceCaps {
        let side = if self.engine.is_hardware_gpu() {
            self.engine.info().max_texture_dim.min(8192)
        } else {
            0
        };
        DeviceCaps { adjust_side: side }
    }

    pub fn composite_prepared(
        &mut self,
        plan: &FramePlan,
        prep: Option<&PreparedPlan>,
    ) -> (&eframe_wgpu::TextureView, (u32, u32)) {
        if let Some(p) = prep {
            self.uploaded_bytes = self.uploaded_bytes.saturating_add(p.bytes() as u64);
        }
        unreachable!("use GpuEngine::run for offscreen WGSL compositing ({} px plan)", plan.max_side())
    }

    /// Execute a runtime-compiled ISF WGSL shader into an RGBA8 output buffer on the hardware GPU.
    pub fn render_isf_shader(
        &self,
        compiled: &isf_compiler::CompiledIsfWgsl,
        input_rgba: Option<&[u8]>,
        width: u32,
        height: u32,
        time: f32,
        params: &[(String, isf_compiler::IsfParamValue)],
    ) -> Result<Vec<u8>, String> {
        #[cfg(not(target_os = "hermit"))]
        {
            let wgpu_engine = self
                .engine
                .wgpu()
                .ok_or_else(|| "no hardware wgpu adapter available for ISF shader".to_string())?;
            isf_compiler::render_isf_wgpu(
                wgpu_engine.device(),
                wgpu_engine.queue(),
                compiled,
                input_rgba,
                width,
                height,
                time,
                params,
            )
        }
        #[cfg(target_os = "hermit")]
        {
            let _ = (compiled, input_rgba, width, height, time, params);
            Err("ISF GPU compilation requires desktop wgpu backend".into())
        }
    }

    /// Compile (on cache miss) and execute a fused single-shader [`shader_graph::EffectGraph`]
    /// on the hardware GPU with zero intermediate VRAM ping-pong passes.
    pub fn execute_effect_graph(
        &self,
        src_rgba: &[u8],
        width: u32,
        height: u32,
        time: f32,
        graph: &shader_graph::EffectGraph,
    ) -> Result<Vec<u8>, String> {
        #[cfg(not(target_os = "hermit"))]
        {
            let wgpu_engine = self
                .engine
                .wgpu()
                .ok_or_else(|| "no hardware wgpu adapter available for effect graph".to_string())?;
            shader_graph::execute_effect_graph_wgpu(
                wgpu_engine.device(),
                wgpu_engine.queue(),
                &self.effect_graph_cache,
                src_rgba,
                width,
                height,
                time,
                graph,
            )
        }
        #[cfg(target_os = "hermit")]
        {
            let _ = (src_rgba, width, height, time, graph);
            Err("effect graph GPU execution requires desktop wgpu backend".into())
        }
    }

    /// Number of compiled fused effect-graph pipelines currently cached by topology hash.
    pub fn effect_graph_cache_len(&self) -> usize {
        #[cfg(not(target_os = "hermit"))]
        {
            self.effect_graph_cache.lock().map(|g| g.len()).unwrap_or(0)
        }
        #[cfg(target_os = "hermit")]
        {
            0
        }
    }

    /// Parse a HAP / HAP Alpha / HAP Q frame (Raw or Snappy), upload its BC1/BC3 texture
    /// blocks directly to the GPU when `TEXTURE_COMPRESSION_BC` is supported (falling back
    /// to pure-Rust block decoding otherwise), and return RGBA8 pixels.
    pub fn upload_hap_frame_to_rgba(
        &self,
        hap_bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let frame = hap::parse_hap_frame(hap_bytes)?;
        #[cfg(not(target_os = "hermit"))]
        if let Some(wgpu_engine) = self.engine.wgpu() {
            return hap::upload_hap_frame_wgpu(
                wgpu_engine.device(),
                wgpu_engine.queue(),
                &frame,
                width,
                height,
            );
        }
        hap::decode_hap_frame_cpu(&frame, width, height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_identity_lut(n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * n * n * 4);
        let denom = (n - 1) as f32;
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    out.extend_from_slice(&[r as f32 / denom, g as f32 / denom, b as f32 / denom, 1.0]);
                }
            }
        }
        out
    }

    #[test]
    fn vram_pool_reuses_buffers_and_megakernel_matches_cpu() {
        let mut gpu = GpuEngine::probe();

        // 1. Repeated `run` calls reuse persistent VRAM buffers (0 new allocations after frame 1)
        let img = Image::filled(32, 32, [0.25, 0.5, 0.75, 1.0]);
        let _ = gpu.run(&img, None, GpuOp::Strobe { intensity: 0.25, invert: false });
        let misses_after_first = gpu.pool_misses();
        for _ in 0..4 {
            let _ = gpu.run(&img, None, GpuOp::Strobe { intensity: 0.25, invert: false });
        }
        if gpu.is_hardware_gpu() {
            assert_eq!(gpu.pool_misses(), misses_after_first, "steady-state frames must allocate 0 GPU buffers");
            assert!(gpu.pool_hits() >= 20, "expected >=20 VRAM pool hits, got {}", gpu.pool_hits());
        }

        // 2. Fused YUV420 megakernel with grade + 3D LUT + ChromaKey + RGB Split + CRT + Blend
        let (w, h) = (32, 32);
        let y = vec![180u8; w * h];
        let u = vec![110u8; (w / 2) * (h / 2)];
        let v = vec![150u8; (w / 2) * (h / 2)];
        let mut lut = make_identity_lut(9);
        // Apply a warm tint to the 3D LUT so we verify tetrahedral sampling is active
        for chunk in lut.chunks_exact_mut(4) {
            chunk[0] = (chunk[0] * 1.1).min(1.0);
            chunk[2] *= 0.85;
        }
        let base = Image::filled(w, h, [0.1, 0.2, 0.3, 1.0]);
        let grade = MegakernelGrade {
            exposure: 0.35,
            contrast: 1.15,
            saturation: 1.2,
            temperature: 0.15,
            tint: -0.05,
            lift: [0.01, 0.0, 0.0],
            gamma: [1.0, 1.05, 0.95],
            gain: [1.05, 1.0, 0.95],
            lut_size: 9,
            lut_intensity: 0.8,
            limited_range: false,
            chroma_key: Some(([0.0, 1.0, 0.0], 0.25, 0.1, 0.4)),
            rgb_split: Some((2.0, 0.0)),
            crt_vhs: Some((0.3, 0.1, 0.5)),
            blend: Some((2, 0.75)), // Screen blend onto base
        };

        let gpu_out = gpu.run_fused_yuv420_grade_with_base(&y, &u, &v, w, h, &grade, Some(&lut), Some(&base));
        let cpu_out = run_fused_yuv420_grade_cpu(&y, &u, &v, w, h, &grade, Some(&lut), Some(&base));

        assert_eq!((gpu_out.w, gpu_out.h), (w, h));
        for (i, (g, c)) in gpu_out.px.iter().zip(cpu_out.px.iter()).enumerate() {
            assert!(
                (g - c).abs() < 1e-3,
                "GPU/CPU megakernel mismatch at float {i}: gpu={g} cpu={c}"
            );
        }

        // Second megakernel dispatch at same resolution should hit the pool with 0 new misses
        let misses_after_mega = gpu.pool_misses();
        let _ = gpu.run_fused_yuv420_grade(&y, &u, &v, w, h, &MegakernelGrade::default(), None);
        if gpu.is_hardware_gpu() {
            assert_eq!(gpu.pool_misses(), misses_after_mega, "repeated megakernel frames must allocate 0 GPU buffers");
        }
    }

    #[test]
    fn vbash_lzx_analog_synth_ops_run_on_gpu() {
        let mut gpu = GpuEngine::probe();
        let (w, h) = (64, 48);

        // Gradient source A and radial modulator source B
        let mut src_a = Image::new(w, h);
        let mut src_b = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let u = x as f32 / (w - 1) as f32;
                let v = y as f32 / (h - 1) as f32;
                src_a.px[i] = u;
                src_a.px[i + 1] = v;
                src_a.px[i + 2] = 0.5 * (1.0 - u) + 0.5 * v;
                src_a.px[i + 3] = 1.0;

                let dx = u - 0.5;
                let dy = v - 0.5;
                let l = (1.0 - (dx * dx + dy * dy).sqrt() * 2.0).clamp(0.0, 1.0);
                src_b.px[i] = l;
                src_b.px[i + 1] = l;
                src_b.px[i + 2] = l;
                src_b.px[i + 3] = 1.0;
            }
        }

        let ops = [
            (
                "RuttEtra",
                GpuOp::RuttEtra { elevation_px: 18.0, scanline_spacing: 4.0, line_width: 1.0, tint: [0.35, 0.95, 1.0] },
                None,
            ),
            (
                "ThermalColorize",
                GpuOp::ThermalColorize { palette: 0, phase: 0.15, mix: 1.0 },
                None,
            ),
            (
                "LumaDisplace",
                GpuOp::LumaDisplace { amount_x_px: 10.0, amount_y_px: -6.0 },
                Some(&src_b),
            ),
            (
                "VideoPlasma",
                GpuOp::VideoPlasma { time_sec: 1.25, freq: 5.0, rings: 0.5, palette: 2 },
                None,
            ),
        ];

        for (label, op, mod_b) in ops {
            let gpu_out = gpu.run(&src_a, mod_b, op);
            let cpu_out = run_cpu_fallback(&src_a, mod_b, op);
            assert_eq!((gpu_out.w, gpu_out.h), (w, h), "{label} dimensions");

            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (idx, (&g, &c)) in gpu_out.px.iter().zip(cpu_out.px.iter()).enumerate() {
                assert!(g.is_finite(), "{label} non-finite GPU output at {idx}: {g}");
                assert!(
                    (g - c).abs() < 1e-2,
                    "{label} GPU/CPU mismatch at {idx}: gpu={g} cpu={c}"
                );
                if idx % 4 != 3 {
                    min_v = min_v.min(g);
                    max_v = max_v.max(g);
                }
            }
            assert!(
                max_v - min_v > 0.05,
                "{label} produced trivial constant output (min={min_v}, max={max_v})"
            );
        }

        if gpu.is_hardware_gpu() {
            assert!(gpu.gpu_frames >= 4, "expected all 4 vbash/LZX ops on hardware GPU, got {}", gpu.gpu_frames);
        }
    }
}
