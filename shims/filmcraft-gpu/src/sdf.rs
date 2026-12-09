//! Real-Time 3D SDF Fractal Raymarching & Psychedelic Feedback GPU Engine.
//!
//! Runs `shaders/sdf_fractals.wgsl` natively on Metal / Vulkan / DirectX 12 via `wgpu` with
//! persistent [`crate::pool::VramPool`] buffer reuse, and provides an exact deterministic CPU
//! fallback (`render_sdf_cpu`) for headless runners and SexOS QEMU.

#![forbid(unsafe_code)]

use filmcraft_render::image::Image;
use serde::{Deserialize, Serialize};

/// Embedded WGSL compute shader for 3D SDF fractal raymarching & ping-pong feedback.
pub const SDF_FRACTALS_WGSL: &str = include_str!("shaders/sdf_fractals.wgsl");

const MAP_BEGIN_MARKER: &str = "// __SDF_MAP_BEGIN__";
const MAP_END_MARKER: &str = "// __SDF_MAP_END__";
const TAU: f32 = std::f32::consts::TAU;

/// The 6 iconic 2009–2015 3D SDF fractal worlds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SdfWorld {
    /// Power `8 + bass * 2` spherical-folding Mandelbulb with orbit trap.
    Mandelbulb,
    /// Box-fold + sphere-fold sci-fi cathedral (Mandelbox / Kalibox).
    Mandelbox,
    /// 3D Kaleidoscopic Iterated Function System (tetrahedron/octahedron space folding).
    Kifs,
    /// Infinite 3D Menger Sponge fractal lattice.
    MengerSponge,
    /// Hyperbolic nested-sphere Apollonian / Kleinian gasket.
    Apollonian,
    /// Domain-repetition liquid chrome tunnel with smooth-minimum (`smin`) blending.
    LiquidTunnel,
}

impl SdfWorld {
    pub const ALL: [Self; 6] = [
        Self::Mandelbulb,
        Self::Mandelbox,
        Self::Kifs,
        Self::MengerSponge,
        Self::Apollonian,
        Self::LiquidTunnel,
    ];

    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Mandelbulb => 0,
            Self::Mandelbox => 1,
            Self::Kifs => 2,
            Self::MengerSponge => 3,
            Self::Apollonian => 4,
            Self::LiquidTunnel => 5,
        }
    }

    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Mandelbulb,
            1 => Self::Mandelbox,
            2 => Self::Kifs,
            3 => Self::MengerSponge,
            4 => Self::Apollonian,
            5 => Self::LiquidTunnel,
            _ => Self::Mandelbulb,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Mandelbulb => "Mandelbulb",
            Self::Mandelbox => "Mandelbox Cathedral",
            Self::Kifs => "KIFS Kaleidoscope",
            Self::MengerSponge => "Menger Sponge Lattice",
            Self::Apollonian => "Apollonian Gasket",
            Self::LiquidTunnel => "Liquid Chrome Tunnel",
        }
    }
}

/// Standardized audio-reactive scene parameters for 3D SDF raymarching & feedback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SdfScene {
    pub time: f32,
    pub world_a: SdfWorld,
    pub world_b: SdfWorld,
    /// Crossfade morph factor (`0.0..=1.0`) between `world_a` and `world_b`.
    pub morph: f32,
    /// Fractal fold / lattice scale factor (typically `0.5..=2.5`).
    pub fold_scale: f32,
    /// Camera orbit / fly-through speed multiplier.
    pub camera_speed: f32,
    /// Normalized low-frequency audio energy (`0.0..=1.0`).
    pub bass: f32,
    /// Normalized mid-frequency audio energy (`0.0..=1.0`).
    pub mid: f32,
    /// Normalized high-frequency audio energy (`0.0..=1.0`).
    pub high: f32,
    /// Transient beat pulse (`0.0..=1.0`).
    pub beat_pulse: f32,
    /// Orbit-trap palette phase shift.
    pub orbit_shift: f32,
    /// Pass 2 MilkDrop/Resolume ping-pong feedback mix (`0.0..=0.96`).
    pub feedback_amount: f32,
    /// Pass 2 UV feedback zoom factor (`> 1.0` zooms outward into trails).
    pub feedback_zoom: f32,
    /// Pass 2 UV feedback rotation in radians per frame.
    pub feedback_rot: f32,
    /// Inigo Quilez cosine palette preset (`0..=5`).
    pub palette_id: u32,
}

impl Default for SdfScene {
    fn default() -> Self {
        Self {
            time: 0.0,
            world_a: SdfWorld::Mandelbulb,
            world_b: SdfWorld::Mandelbulb,
            morph: 0.0,
            fold_scale: 1.0,
            camera_speed: 1.0,
            bass: 0.0,
            mid: 0.0,
            high: 0.0,
            beat_pulse: 0.0,
            orbit_shift: 0.0,
            feedback_amount: 0.0,
            feedback_zoom: 1.02,
            feedback_rot: 0.0,
            palette_id: 0,
        }
    }
}

/// Parse a natural-language vibe prompt (e.g. `"gothic chrome tunnel melting into a menger sponge"`,
/// `"neon mandelbox cathedral"`, `"psychedelic kaleidoscopic mandelbulb"`) into a ready-to-render
/// [`SdfScene`].
pub fn generate_sdf_from_prompt(prompt: &str) -> SdfScene {
    let lower = prompt.to_ascii_lowercase();
    let mut scene = SdfScene::default();

    let world_patterns: [(SdfWorld, &[&str]); 6] = [
        (SdfWorld::Mandelbulb, &["mandelbulb", "bulb", "coral", "alien"]),
        (
            SdfWorld::Mandelbox,
            &["mandelbox", "kalibox", "cathedral", "citadel", "monolith", "sci-fi", "scifi"],
        ),
        (
            SdfWorld::Kifs,
            &["kifs", "kaleidoscop", "tetrahedr", "octahedr", "origami", "crystal", "prism"],
        ),
        (SdfWorld::MengerSponge, &["menger", "sponge", "lattice", "brutalist", "cube"]),
        (
            SdfWorld::Apollonian,
            &["apollonian", "kleinian", "gasket", "hyperbolic", "foam", "bubble"],
        ),
        (
            SdfWorld::LiquidTunnel,
            &["tunnel", "chrome", "liquid", "wormhole", "vortex", "portal", "mercury"],
        ),
    ];

    // Collect distinct worlds in order of first appearance in the prompt.
    let mut found: Vec<(usize, SdfWorld)> = Vec::new();
    for (world, keywords) in world_patterns {
        let mut earliest: Option<usize> = None;
        for kw in keywords {
            if let Some(pos) = lower.find(kw) {
                earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
            }
        }
        if let Some(pos) = earliest {
            found.push((pos, world));
        }
    }
    found.sort_by_key(|(pos, _)| *pos);

    let has_morph_cue = [
        "melting",
        "into",
        "morph",
        "crossfade",
        "blending",
        "blend",
        "becoming",
        "turning",
        "->",
    ]
    .iter()
    .any(|kw| lower.contains(kw));

    match found.as_slice() {
        [(_, a), (_, b), ..] => {
            scene.world_a = *a;
            scene.world_b = *b;
            scene.morph = if has_morph_cue { 0.5 } else { 0.35 };
        }
        [(_, a)] => {
            scene.world_a = *a;
            scene.world_b = *a;
            scene.morph = 0.0;
        }
        [] => {}
    }

    // Palette selection by vibe keywords
    if ["acid", "psychedelic", "rainbow", "trippy", "lsd", "dmt"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.palette_id = 1;
        scene.feedback_amount = 0.68;
        scene.feedback_zoom = 1.035;
        scene.feedback_rot = 0.04;
        scene.orbit_shift = 0.25;
    } else if ["molten", "fire", "lava", "gold", "crimson", "hell", "inferno"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.palette_id = 2;
    } else if ["chrome", "liquid", "mercury", "ice", "silver", "glass"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.palette_id = 3;
    } else if ["ultraviolet", "emerald", "gothic", "void", "abyss", "dark"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.palette_id = 4;
    } else if ["sunset", "synthwave", "vaporwave", "retro", "outrun"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.palette_id = 5;
    } else if ["neon", "cyber", "magenta", "cyan", "rave"].iter().any(|k| lower.contains(k)) {
        scene.palette_id = 0;
    }

    // Additional feedback cues
    if ["feedback", "milkdrop", "resolume", "trails", "echo", "melting"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.feedback_amount = scene.feedback_amount.max(0.55);
        scene.feedback_zoom = scene.feedback_zoom.max(1.025);
        if scene.feedback_rot == 0.0 {
            scene.feedback_rot = 0.02;
        }
    }

    // Fold scale & camera tempo cues
    if ["dense", "complex", "intense", "cathedral", "gothic", "kaleidoscop"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.fold_scale = 1.45;
    } else if ["minimal", "clean", "smooth", "soft"].iter().any(|k| lower.contains(k)) {
        scene.fold_scale = 0.85;
    }

    if ["fast", "hyper", "warp", "hyperspace", "rush", "rave"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.camera_speed = 1.75;
    } else if ["slow", "ambient", "zen", "dreamy", "meditative"]
        .iter()
        .any(|k| lower.contains(k))
    {
        scene.camera_speed = 0.55;
    }

    scene
}

/// Splice an AI-generated `fn map(p: vec3<f32>) -> vec2<f32>` WGSL snippet into the full
/// `sdf_fractals.wgsl` template and validate it cleanly.
///
/// On desktop platforms with a hardware `wgpu` adapter, this compiles the full WGSL shader inside
/// a `wgpu::ErrorFilter::Validation` scope so invalid WGSL returns `Err(message)` without panicking.
/// On headless/SexOS targets without a GPU adapter, structural WGSL validation is performed.
pub fn validate_wgsl_map_snippet(map_wgsl: &str) -> Result<String, String> {
    let trimmed = map_wgsl.trim();
    if trimmed.is_empty() {
        return Err("WGSL map snippet is empty".into());
    }
    if !trimmed.contains("fn map") {
        return Err("WGSL snippet must define `fn map(p: vec3<f32>) -> vec2<f32>`".into());
    }
    if trimmed.contains("@compute") || trimmed.contains("fn main") {
        return Err("WGSL map snippet must not redefine `@compute` or `fn main`".into());
    }

    // Check balanced braces and parentheses before GPU compilation.
    let mut brace_depth: i32 = 0;
    let mut paren_depth: i32 = 0;
    for ch in trimmed.chars() {
        match ch {
            '{' => brace_depth += 1,
            '}' => {
                brace_depth -= 1;
                if brace_depth < 0 {
                    return Err("unmatched closing brace `}` in WGSL map snippet".into());
                }
            }
            '(' => paren_depth += 1,
            ')' => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return Err("unmatched closing parenthesis `)` in WGSL map snippet".into());
                }
            }
            _ => {}
        }
    }
    if brace_depth != 0 {
        return Err("unbalanced `{}` braces in WGSL map snippet".into());
    }
    if paren_depth != 0 {
        return Err("unbalanced `()` parentheses in WGSL map snippet".into());
    }

    let full_wgsl = splice_map_into_template(trimmed)?;

    #[cfg(not(target_os = "hermit"))]
    if let Some(renderer) = WgpuSdfRenderer::try_new() {
        renderer.validate_wgsl(&full_wgsl)?;
    }

    Ok(full_wgsl)
}

fn splice_map_into_template(map_wgsl: &str) -> Result<String, String> {
    let start = SDF_FRACTALS_WGSL
        .find(MAP_BEGIN_MARKER)
        .ok_or_else(|| "missing SDF map start marker in template".to_string())?;
    let end = SDF_FRACTALS_WGSL
        .find(MAP_END_MARKER)
        .ok_or_else(|| "missing SDF map end marker in template".to_string())?;
    if end <= start {
        return Err("invalid SDF map marker ordering in template".into());
    }

    let mut out = String::with_capacity(SDF_FRACTALS_WGSL.len() + map_wgsl.len());
    out.push_str(&SDF_FRACTALS_WGSL[..start]);
    out.push_str(MAP_BEGIN_MARKER);
    out.push('\n');
    out.push_str(map_wgsl);
    out.push('\n');
    out.push_str(&SDF_FRACTALS_WGSL[end..]);
    Ok(out)
}

// --------------------------------------------------------------------------- Desktop wgpu backend

#[cfg(not(target_os = "hermit"))]
mod wgpu_sdf {
    use std::num::NonZeroU64;

    use bytemuck::{Pod, Zeroable};
    use filmcraft_render::image::Image;

    use super::{SDF_FRACTALS_WGSL, SdfScene};
    use crate::pool::VramPool;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct SdfUniformParams {
        width: u32,
        height: u32,
        time: f32,
        world_a: u32,
        world_b: u32,
        morph: f32,
        fold_scale: f32,
        camera_speed: f32,
        bass: f32,
        mid: f32,
        high: f32,
        beat_pulse: f32,
        orbit_shift: f32,
        feedback_amount: f32,
        feedback_zoom: f32,
        feedback_rot: f32,
        palette_id: u32,
        has_prev: u32,
        _pad0: u32,
        _pad1: u32,
    }

    /// Real-time `wgpu` compute renderer for `shaders/sdf_fractals.wgsl` backed by [`VramPool`].
    pub struct WgpuSdfRenderer {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipeline: wgpu::ComputePipeline,
        bgl: wgpu::BindGroupLayout,
        pool: VramPool,
        pub dispatches: u64,
    }

    impl WgpuSdfRenderer {
        /// Probe the host for a hardware GPU adapter (Metal / Vulkan / DX12), rejecting software
        /// rasterizers (`llvmpipe`, `swiftshader`, `softpipe`).
        pub fn try_new() -> Option<Self> {
            pollster::block_on(Self::try_new_async())
        }

        async fn try_new_async() -> Option<Self> {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await?;

            let raw = adapter.get_info();
            let lower = raw.name.to_ascii_lowercase();
            if raw.device_type == wgpu::DeviceType::Cpu
                || ["llvmpipe", "swiftshader", "softpipe"].iter().any(|s| lower.contains(s))
            {
                return None;
            }

            let (device, queue) = adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("Splicy Studio SDF Fractal GPU"),
                        required_features: wgpu::Features::empty(),
                        required_limits: wgpu::Limits::default(),
                        memory_hints: wgpu::MemoryHints::Performance,
                    },
                    None,
                )
                .await
                .ok()?;

            Some(Self::from_device(device, queue))
        }

        /// Construct an SDF renderer on an existing `wgpu::Device` / `wgpu::Queue`.
        pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("splicy_sdf_fractals_wgsl"),
                source: wgpu::ShaderSource::Wgsl(SDF_FRACTALS_WGSL.into()),
            });

            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("splicy_sdf_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("splicy_sdf_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("splicy_sdf_pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            Self { device, queue, pipeline, bgl, pool: VramPool::new(), dispatches: 0 }
        }

        pub fn pool_hits(&self) -> u64 {
            self.pool.pool_hits
        }

        pub fn pool_misses(&self) -> u64 {
            self.pool.pool_misses
        }

        /// Validate a full WGSL shader string against this device without panicking.
        pub fn validate_wgsl(&self, full_wgsl: &str) -> Result<(), String> {
            self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("splicy_sdf_validate_wgsl"),
                source: wgpu::ShaderSource::Wgsl(full_wgsl.into()),
            });
            if let Some(err) = pollster::block_on(self.device.pop_error_scope()) {
                return Err(format!("WGSL validation failed: {err}"));
            }
            Ok(())
        }

        /// Render a 3D SDF fractal frame on the GPU with optional ping-pong feedback from
        /// `prev_frame`.
        pub fn render(
            &mut self,
            w: usize,
            h: usize,
            scene: &SdfScene,
            prev_frame: Option<&Image>,
        ) -> Option<Image> {
            if w == 0 || h == 0 {
                return Some(Image::new(w, h));
            }
            let pixel_count = w.checked_mul(h)?;
            let byte_len = (pixel_count * 4 * std::mem::size_of::<f32>()) as u64;
            let uniform_len = std::mem::size_of::<SdfUniformParams>() as u64;

            let valid_prev = prev_frame.filter(|img| img.w == w && img.h == h && img.px.len() == pixel_count * 4);
            let has_prev = u32::from(valid_prev.is_some());

            let params = SdfUniformParams {
                width: w as u32,
                height: h as u32,
                time: scene.time,
                world_a: scene.world_a.as_u32(),
                world_b: scene.world_b.as_u32(),
                morph: scene.morph,
                fold_scale: scene.fold_scale,
                camera_speed: scene.camera_speed,
                bass: scene.bass,
                mid: scene.mid,
                high: scene.high,
                beat_pulse: scene.beat_pulse,
                orbit_shift: scene.orbit_shift,
                feedback_amount: scene.feedback_amount,
                feedback_zoom: scene.feedback_zoom,
                feedback_rot: scene.feedback_rot,
                palette_id: scene.palette_id,
                has_prev,
                _pad0: 0,
                _pad1: 0,
            };

            self.pool.ensure_uniform(&self.device, uniform_len);
            self.pool.ensure_src_a(&self.device, byte_len.max(16));
            self.pool.ensure_dst(&self.device, byte_len);
            self.pool.ensure_readback(&self.device, byte_len);

            let uniform_buf = self.pool.uniform()?;
            let prev_buf = self.pool.src_a()?;
            let dst_buf = self.pool.dst()?;
            let readback = self.pool.readback()?;

            self.queue.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&params));
            if let Some(prev) = valid_prev {
                self.queue.write_buffer(prev_buf, 0, bytemuck::cast_slice(&prev.px));
            }

            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("splicy_sdf_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniform_buf,
                            offset: 0,
                            size: NonZeroU64::new(uniform_len),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: prev_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
                ],
            });

            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("splicy_sdf_enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("splicy_sdf_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((w as u32).div_ceil(16), (h as u32).div_ceil(16), 1);
            }
            enc.copy_buffer_to_buffer(dst_buf, 0, readback, 0, byte_len);
            self.queue.submit(Some(enc.finish()));

            let slice = readback.slice(0..byte_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().ok()?.ok()?;

            let mapped = slice.get_mapped_range();
            let px: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
            drop(mapped);
            readback.unmap();

            self.dispatches += 1;
            Some(Image { w, h, px })
        }
    }
}

#[cfg(not(target_os = "hermit"))]
pub use wgpu_sdf::WgpuSdfRenderer;

// --------------------------------------------------------------------------- Exact CPU Fallback

#[derive(Clone, Copy)]
struct Vec2 {
    x: f32,
    y: f32,
}

impl Vec2 {
    #[inline]
    const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    #[inline]
    fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-12 { Self::new(self.x / len, self.y / len) } else { Self::new(0.0, 0.0) }
    }
}

#[derive(Clone, Copy)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    #[inline]
    const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    #[inline]
    fn clamp(self, lo: f32, hi: f32) -> Self {
        Self::new(self.x.clamp(lo, hi), self.y.clamp(lo, hi), self.z.clamp(lo, hi))
    }

    #[inline]
    fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    #[inline]
    fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-12 { self.scale(1.0 / len) } else { Self::splat(0.0) }
    }

    #[inline]
    fn mix(self, o: Self, t: f32) -> Self {
        Self::new(
            self.x * (1.0 - t) + o.x * t,
            self.y * (1.0 - t) + o.y * t,
            self.z * (1.0 - t) + o.z * t,
        )
    }
}

#[inline]
fn rot2_cpu(p: Vec2, a: f32) -> Vec2 {
    let (s, c) = a.sin_cos();
    Vec2::new(c * p.x - s * p.y, s * p.x + c * p.y)
}

#[inline]
fn glsl_mod_f(x: f32, y: f32) -> f32 {
    x - y * (x / y).floor()
}

#[inline]
fn glsl_mod3(x: Vec3, y: Vec3) -> Vec3 {
    Vec3::new(glsl_mod_f(x.x, y.x), glsl_mod_f(x.y, y.y), glsl_mod_f(x.z, y.z))
}

#[inline]
fn smin_cpu(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-5);
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn sd_box_cpu(p: Vec3, b: Vec3) -> f32 {
    let q = p.abs().sub(b);
    let outside = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).length();
    outside + q.x.max(q.y.max(q.z)).min(0.0)
}

fn sdf_mandelbulb_cpu(p: Vec3, s: &SdfScene) -> (f32, f32) {
    let mut z = p;
    let mut dr = 1.0f32;
    let mut r = 0.0f32;
    let mut trap = 10.0f32;
    let power = 8.0 + s.bass * 2.0;

    for _ in 0..7 {
        r = z.length();
        if r > 2.5 {
            break;
        }
        let inv_r = 1.0 / r.max(1e-5);
        let mut theta = (z.z * inv_r).clamp(-1.0, 1.0).acos();
        let mut phi = z.y.atan2(z.x);
        dr = r.max(1e-5).powf(power - 1.0) * power * dr + 1.0;

        let zr = r.max(1e-5).powf(power);
        theta = theta * power + s.mid * 0.25;
        phi = phi * power + s.time * 0.15;

        let st = theta.sin();
        z = Vec3::new(st * phi.cos(), st * phi.sin(), theta.cos()).scale(zr).add(p);
        trap = trap.min(Vec2::new(z.x, z.z).length());
    }

    let dist = 0.5 * r.max(1e-5).ln() * r / dr.max(1e-5);
    (dist, trap.clamp(0.0, 2.0))
}

fn sdf_mandelbox_cpu(p: Vec3, s: &SdfScene) -> (f32, f32) {
    let q = p.scale(1.4);
    let mut z = q;
    let mut dr = 1.0f32;
    let mut trap = 10.0f32;
    let scale = -(2.05 + 0.25 * s.fold_scale.clamp(0.5, 2.5) + 0.12 * s.bass);
    let min_r2 = 0.25f32;
    let fixed_r2 = 1.0f32;

    for _ in 0..8 {
        z = z.clamp(-1.0, 1.0).scale(2.0).sub(z);
        let r2 = z.dot(z);
        if r2 < min_r2 {
            let temp = fixed_r2 / min_r2;
            z = z.scale(temp);
            dr *= temp;
        } else if r2 < fixed_r2 {
            let temp = fixed_r2 / r2.max(1e-5);
            z = z.scale(temp);
            dr *= temp;
        }
        z = z.scale(scale).add(q);
        dr = dr * scale.abs() + 1.0;
        trap = trap.min(z.length() * 0.25);
    }

    let dist = (z.length() - 1.5) / (dr.abs() * 1.4).max(1e-5);
    (dist, trap.clamp(0.0, 2.0))
}

fn sdf_kifs_cpu(p: Vec3, s: &SdfScene) -> (f32, f32) {
    let mut z = p;
    let mut dr = 1.0f32;
    let mut trap = 10.0f32;
    let scale = 1.85 + 0.15 * s.fold_scale.clamp(0.5, 2.5);
    let a1 = 0.35 + s.time * 0.18 + s.mid * 0.2;
    let a2 = 0.52 - s.time * 0.13 + s.high * 0.15;
    let offset = Vec3::new(1.0, 0.85, 0.65).scale(scale - 1.0);

    for _ in 0..8 {
        z = z.abs();
        if z.x - z.y < 0.0 {
            z = Vec3::new(z.y, z.x, z.z);
        }
        if z.x - z.z < 0.0 {
            z = Vec3::new(z.z, z.y, z.x);
        }
        if z.y - z.z < 0.0 {
            z = Vec3::new(z.x, z.z, z.y);
        }
        let rxz = rot2_cpu(Vec2::new(z.x, z.z), a1);
        z = Vec3::new(rxz.x, z.y, rxz.y);
        let ryz = rot2_cpu(Vec2::new(z.y, z.z), a2);
        z = Vec3::new(z.x, ryz.x, ryz.y);

        z = z.scale(scale).sub(offset);
        dr *= scale;
        trap = trap.min(z.dot(z));
    }

    let dist = (z.length() - 1.0) / dr.max(1e-5);
    (dist, (trap.max(0.0).sqrt() * 0.5).clamp(0.0, 2.0))
}

fn sdf_menger_cpu(p: Vec3, s: &SdfScene) -> (f32, f32) {
    let rep = 3.2 + 0.3 * s.fold_scale.clamp(0.5, 2.5);
    let half = Vec3::splat(rep * 0.5);
    let q = glsl_mod3(p.add(half), Vec3::splat(rep)).sub(half);
    let mut d = sd_box_cpu(q, Vec3::splat(1.0));
    let mut scale = 1.0f32;
    let mut trap = 10.0f32;

    for _ in 0..4 {
        let a = glsl_mod3(q.scale(scale), Vec3::splat(2.0)).sub(Vec3::splat(1.0));
        scale *= 3.0;
        let r = Vec3::splat(1.0).sub(a.abs().scale(3.0)).abs();
        let da = r.x.max(r.y);
        let db = r.y.max(r.z);
        let dc = r.z.max(r.x);
        let c = (da.min(db.min(dc)) - 1.0) / scale;
        if c > d {
            d = c;
            trap = trap.min(r.length() * 0.35);
        }
    }

    (d, trap.clamp(0.0, 2.0))
}

fn sdf_apollonian_cpu(p: Vec3, s: &SdfScene) -> (f32, f32) {
    let mut z = p;
    let mut scale = 1.0f32;
    let mut trap = 10.0f32;
    let k_scale = 1.15 + 0.15 * s.fold_scale.clamp(0.5, 2.5) + s.bass * 0.12;

    for _ in 0..7 {
        let fx = (0.5 * z.x + 0.5).rem_euclid(1.0);
        let fy = (0.5 * z.y + 0.5).rem_euclid(1.0);
        let fz = (0.5 * z.z + 0.5).rem_euclid(1.0);
        z = Vec3::new(-1.0 + 2.0 * fx, -1.0 + 2.0 * fy, -1.0 + 2.0 * fz);
        let r2 = z.dot(z);
        let k = k_scale / r2.max(0.08);
        z = z.scale(k);
        scale *= k;
        trap = trap.min(r2);
    }

    let dist = 0.25 * z.y.abs() / scale.max(1e-5);
    (dist, trap.max(0.0).sqrt().clamp(0.0, 2.0))
}

fn sdf_liquid_tunnel_cpu(p: Vec3, s: &SdfScene) -> (f32, f32) {
    let twist = p.z * (0.25 + 0.1 * s.mid) + s.time * 0.35;
    let rxy = rot2_cpu(Vec2::new(p.x, p.y), twist);
    let q = Vec3::new(rxy.x, rxy.y, p.z);

    let angle = q.y.atan2(q.x);
    let wall_wave = 0.14 * (q.z * 2.5 + s.time * 1.5).sin() * (angle * 4.0).cos();
    let tunnel = 1.35 - Vec2::new(q.x, q.y).length() + wall_wave;

    let cell = glsl_mod3(q.add(Vec3::splat(0.9)), Vec3::splat(1.8)).sub(Vec3::splat(0.9));
    let orb = cell.length() - (0.30 + 0.08 * s.bass);

    let ring_r = (Vec2::new(q.x, q.y).length() - 1.05).abs() - 0.08;
    let ring_z = (glsl_mod_f(q.z + 0.75, 1.5) - 0.75).abs() - 0.08;
    let rib = ring_r.max(ring_z);

    let d1 = smin_cpu(tunnel, orb, 0.35);
    let dist = smin_cpu(d1, rib, 0.25);
    let trap = (0.5 + 0.5 * (q.z * 1.5 + cell.length() * 3.0).sin()).clamp(0.0, 1.5);
    (dist, trap)
}

#[inline]
fn eval_world_cpu(world: SdfWorld, p: Vec3, s: &SdfScene) -> (f32, f32) {
    match world {
        SdfWorld::Mandelbulb => sdf_mandelbulb_cpu(p, s),
        SdfWorld::Mandelbox => sdf_mandelbox_cpu(p, s),
        SdfWorld::Kifs => sdf_kifs_cpu(p, s),
        SdfWorld::MengerSponge => sdf_menger_cpu(p, s),
        SdfWorld::Apollonian => sdf_apollonian_cpu(p, s),
        SdfWorld::LiquidTunnel => sdf_liquid_tunnel_cpu(p, s),
    }
}

#[inline]
fn map_cpu(p: Vec3, s: &SdfScene) -> (f32, f32) {
    let (da, ta) = eval_world_cpu(s.world_a, p, s);
    if s.morph > 0.001 && s.world_a != s.world_b {
        let (db, tb) = eval_world_cpu(s.world_b, p, s);
        let m = s.morph.clamp(0.0, 1.0);
        return (da * (1.0 - m) + db * m, ta * (1.0 - m) + tb * m);
    }
    (da, ta)
}

fn calc_normal_cpu(p: Vec3, s: &SdfScene) -> Vec3 {
    let e = 0.002;
    let k0 = Vec3::new(1.0, -1.0, -1.0);
    let k1 = Vec3::new(-1.0, -1.0, 1.0);
    let k2 = Vec3::new(-1.0, 1.0, -1.0);
    let k3 = Vec3::new(1.0, 1.0, 1.0);
    let n = k0
        .scale(map_cpu(p.add(k0.scale(e)), s).0)
        .add(k1.scale(map_cpu(p.add(k1.scale(e)), s).0))
        .add(k2.scale(map_cpu(p.add(k2.scale(e)), s).0))
        .add(k3.scale(map_cpu(p.add(k3.scale(e)), s).0));
    n.add(Vec3::splat(1e-6)).normalize()
}

fn iq_palette_cpu(t: f32, palette_id: u32) -> Vec3 {
    let (a, b, c, d) = match palette_id % 6 {
        0 => (
            Vec3::new(0.45, 0.25, 0.55),
            Vec3::new(0.55, 0.45, 0.45),
            Vec3::new(1.00, 1.00, 1.00),
            Vec3::new(0.80, 0.20, 0.45),
        ),
        1 => (
            Vec3::new(0.50, 0.50, 0.50),
            Vec3::new(0.50, 0.50, 0.50),
            Vec3::new(1.00, 1.00, 1.00),
            Vec3::new(0.00, 0.33, 0.67),
        ),
        2 => (
            Vec3::new(0.55, 0.22, 0.12),
            Vec3::new(0.45, 0.38, 0.25),
            Vec3::new(1.00, 0.85, 0.60),
            Vec3::new(0.00, 0.15, 0.35),
        ),
        3 => (
            Vec3::new(0.52, 0.58, 0.68),
            Vec3::new(0.38, 0.42, 0.48),
            Vec3::new(1.00, 1.00, 1.00),
            Vec3::new(0.55, 0.62, 0.72),
        ),
        4 => (
            Vec3::new(0.25, 0.45, 0.50),
            Vec3::new(0.45, 0.55, 0.50),
            Vec3::new(1.00, 1.00, 0.80),
            Vec3::new(0.65, 0.15, 0.40),
        ),
        _ => (
            Vec3::new(0.55, 0.30, 0.50),
            Vec3::new(0.45, 0.35, 0.45),
            Vec3::new(1.00, 0.90, 0.80),
            Vec3::new(0.10, 0.45, 0.75),
        ),
    };
    let ang = c.scale(t).add(d).scale(TAU);
    Vec3::new(
        (a.x + b.x * ang.x.cos()).clamp(0.0, 1.0),
        (a.y + b.y * ang.y.cos()).clamp(0.0, 1.0),
        (a.z + b.z * ang.z.cos()).clamp(0.0, 1.0),
    )
}

fn sample_prev_bilinear_cpu(prev: &Image, uv: Vec2) -> Vec3 {
    let w_f = prev.w as f32;
    let h_f = prev.h as f32;
    let fx = uv.x.clamp(0.0, 1.0) * (w_f - 1.0);
    let fy = uv.y.clamp(0.0, 1.0) * (h_f - 1.0);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(prev.w - 1);
    let y1 = (y0 + 1).min(prev.h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let fetch = |x: usize, y: usize| -> Vec3 {
        let i = (y * prev.w + x) * 4;
        Vec3::new(prev.px[i], prev.px[i + 1], prev.px[i + 2])
    };

    let c00 = fetch(x0, y0);
    let c10 = fetch(x1, y0);
    let c01 = fetch(x0, y1);
    let c11 = fetch(x1, y1);
    c00.mix(c10, tx).mix(c01.mix(c11, tx), ty)
}

/// Deterministic CPU fallback matching `shaders/sdf_fractals.wgsl` for headless CI and SexOS QEMU.
pub fn render_sdf_cpu(w: usize, h: usize, scene: &SdfScene, prev_frame: Option<&Image>) -> Image {
    if w == 0 || h == 0 {
        return Image::new(w, h);
    }

    let valid_prev = prev_frame.filter(|img| img.w == w && img.h == h && img.px.len() == w * h * 4);
    let w_f = w as f32;
    let h_f = h as f32;
    let aspect = w_f / h_f.max(1.0);

    let t_cam = scene.time * scene.camera_speed;
    let cam_dist = 2.65 - 0.18 * scene.bass - 0.10 * scene.beat_pulse;
    let (ro, ta) = if scene.world_a == SdfWorld::LiquidTunnel
        && (scene.morph <= 0.001 || scene.world_b == SdfWorld::LiquidTunnel)
    {
        let ro = Vec3::new((t_cam * 0.7).sin() * 0.25, (t_cam * 0.5).cos() * 0.25, t_cam * 1.4);
        let ta = ro.add(Vec3::new((t_cam * 0.4).sin() * 0.2, (t_cam * 0.35).cos() * 0.2, 2.0));
        (ro, ta)
    } else {
        let ro = Vec3::new(
            (t_cam * 0.45).sin() * cam_dist,
            (t_cam * 0.31).sin() * 0.65,
            (t_cam * 0.45).cos() * cam_dist,
        );
        (ro, Vec3::splat(0.0))
    };

    let cw = ta.sub(ro).normalize();
    let cu = cw.cross(Vec3::new(0.0, 1.0, 0.0)).normalize();
    let cv = cu.cross(cw);
    let light_dir = Vec3::new(0.6, 0.8, 0.5).normalize();

    let mut px = vec![0.0f32; w * h * 4];
    for py in 0..h {
        for px_x in 0..w {
            let uv = Vec2::new((px_x as f32 + 0.5) / w_f, (py as f32 + 0.5) / h_f);
            let p_screen = Vec2::new((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0);
            let rd = cu.scale(p_screen.x).add(cv.scale(p_screen.y)).add(cw.scale(1.6)).normalize();

            let mut total_t = 0.0f32;
            let mut hit = false;
            let mut orbit_trap = 0.0f32;
            let mut glow = 0.0f32;
            let mut steps_taken = 0.0f32;
            let max_dist = 20.0f32;

            for i in 0..72 {
                let pos = ro.add(rd.scale(total_t));
                let (d, trap) = map_cpu(pos, scene);
                orbit_trap = trap;
                glow += (-d.abs() * 5.5).exp() * 0.022;
                steps_taken = i as f32;
                if d < 0.002 {
                    hit = true;
                    break;
                }
                total_t += (d * 0.85).max(0.002);
                if total_t > max_dist {
                    break;
                }
            }

            let pal_t = orbit_trap * 0.75 + scene.orbit_shift + scene.time * 0.08 + scene.mid * 0.25;
            let glow_col = iq_palette_cpu(pal_t + 0.35 + scene.high * 0.2, scene.palette_id);
            let bg_col = iq_palette_cpu(uv.y * 0.35 + scene.orbit_shift + 0.6, scene.palette_id).scale(0.08);

            let mut col = bg_col;
            if hit {
                let pos = ro.add(rd.scale(total_t));
                let n = calc_normal_cpu(pos, scene);
                let diff = n.dot(light_dir).max(0.0);
                let half_v = light_dir.sub(rd).normalize();
                let spec = n.dot(half_v).max(0.0).powf(28.0);
                let fresnel = (1.0 - n.dot(rd.scale(-1.0)).max(0.0)).clamp(0.0, 1.0).powf(3.0);
                let ao = (1.0 - steps_taken / 72.0).clamp(0.15, 1.0);

                let base_col = iq_palette_cpu(pal_t, scene.palette_id);
                let rim_col = iq_palette_cpu(pal_t + 0.5, scene.palette_id);
                col = base_col
                    .scale((0.22 + 0.85 * diff) * ao)
                    .add(rim_col.scale(fresnel * (0.55 + 0.45 * scene.high)))
                    .add(Vec3::new(1.0, 0.96, 0.92).scale(spec * (0.45 + 0.35 * scene.beat_pulse)));

                let fog = (-total_t * 0.12).exp();
                col = bg_col.mix(col, fog);
            }

            col = col.add(glow_col.scale(glow * (0.55 + 0.5 * scene.beat_pulse + 0.35 * scene.bass)));
            col = Vec3::new(
                (col.x / (1.0 + col.x * 0.45)).clamp(0.0, 1.0),
                (col.y / (1.0 + col.y * 0.45)).clamp(0.0, 1.0),
                (col.z / (1.0 + col.z * 0.45)).clamp(0.0, 1.0),
            );

            if scene.feedback_amount > 0.001
                && let Some(prev) = valid_prev
            {
                let centered = Vec2::new(uv.x - 0.5, uv.y - 0.5);
                let zoom = scene.feedback_zoom.max(0.1);
                let zoomed = Vec2::new(centered.x / zoom, centered.y / zoom);
                let rotated = rot2_cpu(zoomed, scene.feedback_rot);
                let fb_uv = Vec2::new(rotated.x + 0.5, rotated.y + 0.5);

                let split = 0.0035 + 0.006 * scene.high + 0.004 * scene.beat_pulse;
                let dir = Vec2::new(centered.x + 1e-4, centered.y).normalize();
                let prev_r = sample_prev_bilinear_cpu(
                    prev,
                    Vec2::new(fb_uv.x + dir.x * split, fb_uv.y + dir.y * split),
                )
                .x;
                let prev_g = sample_prev_bilinear_cpu(prev, fb_uv).y;
                let prev_b = sample_prev_bilinear_cpu(
                    prev,
                    Vec2::new(fb_uv.x - dir.x * split, fb_uv.y - dir.y * split),
                )
                .z;
                let prev_rgb = Vec3::new(prev_r, prev_g, prev_b).scale(0.985);
                let fb_amt = scene.feedback_amount.clamp(0.0, 0.96);
                col = col.mix(prev_rgb, fb_amt).clamp(0.0, 1.0);
            }

            let out_i = (py * w + px_x) * 4;
            px[out_i] = col.x;
            px[out_i + 1] = col.y;
            px[out_i + 2] = col.z;
            px[out_i + 3] = 1.0;
        }
    }

    Image { w, h, px }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuEngine;

    fn mean_abs_diff(a: &Image, b: &Image) -> f32 {
        assert_eq!((a.w, a.h), (b.w, b.h));
        let sum: f32 = a.px.iter().zip(b.px.iter()).map(|(x, y)| (x - y).abs()).sum();
        sum / a.px.len().max(1) as f32
    }

    fn assert_valid_image(img: &Image) {
        assert!(!img.px.is_empty());
        let mut luma_sum = 0.0f32;
        for px in img.px.chunks_exact(4) {
            for &c in px {
                assert!(c.is_finite(), "non-finite pixel value: {c}");
                assert!((0.0..=1.0).contains(&c), "pixel out of [0,1]: {c}");
            }
            assert!((px[3] - 1.0).abs() < 1e-4, "expected opaque alpha, got {}", px[3]);
            luma_sum += 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
        }
        let avg_luma = luma_sum / (img.w * img.h) as f32;
        assert!(avg_luma > 0.01, "rendered SDF frame is unexpectedly black (avg_luma={avg_luma})");
    }

    #[test]
    fn all_six_sdf_worlds_render_on_gpu_and_match_cpu() {
        let mut gpu = GpuEngine::probe();
        let (w, h) = (32, 32);

        for (idx, &world) in SdfWorld::ALL.iter().enumerate() {
            let scene = SdfScene {
                time: 1.25,
                world_a: world,
                world_b: world,
                morph: 0.0,
                fold_scale: 1.15,
                camera_speed: 1.0,
                bass: 0.4,
                mid: 0.3,
                high: 0.25,
                beat_pulse: 0.5,
                orbit_shift: 0.1 * idx as f32,
                feedback_amount: 0.0,
                feedback_zoom: 1.02,
                feedback_rot: 0.0,
                palette_id: idx as u32,
            };

            let gpu_img = gpu.render_sdf_fractal(w, h, &scene, None);
            let cpu_img = render_sdf_cpu(w, h, &scene, None);
            assert_valid_image(&gpu_img);
            assert_valid_image(&cpu_img);

            let mad = mean_abs_diff(&gpu_img, &cpu_img);
            assert!(
                mad < 0.015,
                "world {:?} GPU vs CPU mean abs diff too large: {mad}",
                world
            );
        }

        if gpu.is_hardware_gpu() {
            assert!(gpu.gpu_frames >= 6, "expected >=6 hardware GPU SDF frames, got {}", gpu.gpu_frames);
        }
    }

    #[test]
    fn sdf_crossfade_morph_and_ping_pong_feedback_work() {
        let mut gpu = GpuEngine::probe();
        let (w, h) = (32, 32);

        let base_a = SdfScene {
            time: 0.8,
            world_a: SdfWorld::LiquidTunnel,
            world_b: SdfWorld::MengerSponge,
            morph: 0.0,
            ..Default::default()
        };
        let base_b = SdfScene { morph: 1.0, ..base_a.clone() };
        let morphed = SdfScene { morph: 0.5, ..base_a.clone() };

        let img_a = gpu.render_sdf_fractal(w, h, &base_a, None);
        let img_b = gpu.render_sdf_fractal(w, h, &base_b, None);
        let img_m = gpu.render_sdf_fractal(w, h, &morphed, None);

        assert_valid_image(&img_m);
        assert!(mean_abs_diff(&img_m, &img_a) > 0.01, "morphed frame should differ from world_a");
        assert!(mean_abs_diff(&img_m, &img_b) > 0.01, "morphed frame should differ from world_b");

        // Pass 2 MilkDrop / Resolume ping-pong feedback
        let fb_scene = SdfScene {
            time: 1.1,
            world_a: SdfWorld::Mandelbulb,
            world_b: SdfWorld::Mandelbulb,
            feedback_amount: 0.72,
            feedback_zoom: 1.05,
            feedback_rot: 0.08,
            high: 0.6,
            beat_pulse: 0.8,
            ..Default::default()
        };
        let no_fb = gpu.render_sdf_fractal(w, h, &fb_scene, None);
        let with_fb = gpu.render_sdf_fractal(w, h, &fb_scene, Some(&img_b));
        assert_valid_image(&with_fb);
        assert!(
            mean_abs_diff(&no_fb, &with_fb) > 0.02,
            "ping-pong feedback with prev_frame must visibly modulate output"
        );
    }

    #[test]
    fn prompt_parser_generates_expected_sdf_scenes() {
        let s1 = generate_sdf_from_prompt("gothic chrome tunnel melting into a menger sponge");
        assert_eq!(s1.world_a, SdfWorld::LiquidTunnel);
        assert_eq!(s1.world_b, SdfWorld::MengerSponge);
        assert!((s1.morph - 0.5).abs() < 1e-4);
        assert!(s1.feedback_amount >= 0.5);

        let s2 = generate_sdf_from_prompt("neon mandelbox cathedral");
        assert_eq!(s2.world_a, SdfWorld::Mandelbox);
        assert_eq!(s2.world_b, SdfWorld::Mandelbox);
        assert_eq!(s2.morph, 0.0);
        assert_eq!(s2.palette_id, 0);

        let s3 = generate_sdf_from_prompt("psychedelic kaleidoscopic mandelbulb");
        assert_eq!(s3.world_a, SdfWorld::Kifs);
        assert_eq!(s3.world_b, SdfWorld::Mandelbulb);
        assert!(s3.morph > 0.0);
        assert!(s3.feedback_amount > 0.6);
        assert_eq!(s3.palette_id, 1);
    }

    #[test]
    fn validate_wgsl_map_snippet_accepts_valid_and_rejects_invalid() {
        let valid_snippet = r#"
fn map(p: vec3<f32>) -> vec2<f32> {
    let d = length(p) - (1.0 + 0.2 * u.bass);
    return vec2<f32>(d, 0.5);
}
"#;
        let assembled = validate_wgsl_map_snippet(valid_snippet)
            .expect("valid custom WGSL map snippet must validate");
        assert!(assembled.contains("let d = length(p)"));

        let bad_syntax = r#"
fn map(p: vec3<f32>) -> vec2<f32> {
    let d: vec4<f32> = 1.0;
    return vec2<f32>(d, 0.0);
}
"#;
        let err = validate_wgsl_map_snippet(bad_syntax);
        assert!(err.is_err(), "type-invalid WGSL snippet must be rejected cleanly");

        assert!(validate_wgsl_map_snippet("").is_err());
        assert!(validate_wgsl_map_snippet("fn foo() {}").is_err());
    }
}
