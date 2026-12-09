//! Real `wgpu` WGSL compute backend for Desktop (macOS Metal, Linux Vulkan, Windows DirectX 12).
//!
//! Uses [`VramPool`] to cache and reuse persistent GPU buffers across frames (0 GPU allocations
//! on steady-state 60/120 fps playback) and dispatches both the multi-op `vj_fx.wgsl` shader and
//! the fused single-pass `megakernel.wgsl` (Planar YUV420 BT.709 decode + full Color Grade +
//! Tetrahedral 3D LUT + ChromaKey + RGB Split + CRT Scanlines + 12-mode Blend).

#![forbid(unsafe_code)]

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use filmcraft_render::image::Image;
use filmcraft_render::vfx::glitch::CompositeSignalConfig;

use crate::analog_pipeline::AnalogPipelineState;
use crate::pool::VramPool;
use crate::{GpuBackendKind, GpuInfo, GpuOp, MegakernelGrade, infer_lut_cube_size};

const SHADER_WGSL: &str = include_str!("shaders/vj_fx.wgsl");
const MEGAKERNEL_WGSL: &str = include_str!("shaders/megakernel.wgsl");
const GLITCH_COMPUTE_WGSL: &str = include_str!("shaders/glitch_compute.wgsl");

const FLAG_LIMITED_RANGE: u32 = 1 << 0;
const FLAG_LUT3D: u32 = 1 << 1;
const FLAG_CHROMA_KEY: u32 = 1 << 2;
const FLAG_RGB_SPLIT: u32 = 1 << 3;
const FLAG_CRT_SCANLINES: u32 = 1 << 4;
const FLAG_BLEND_BASE: u32 = 1 << 5;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UniformParams {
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MegaParams {
    // Block 0
    width: u32,
    height: u32,
    uv_width: u32,
    uv_height: u32,
    // Block 1
    y_offset: u32,
    u_offset: u32,
    v_offset: u32,
    flags: u32,
    // Block 2
    lut_size: u32,
    blend_mode: u32,
    lut_intensity: f32,
    blend_opacity: f32,
    // Block 3
    exposure: f32,
    contrast: f32,
    saturation: f32,
    temperature: f32,
    // Block 4
    tint: f32,
    rgb_split_px: f32,
    rgb_split_angle_rad: f32,
    crt_scanlines: f32,
    // Block 5
    crt_jitter: f32,
    crt_time: f32,
    chroma_similarity: f32,
    chroma_smoothness: f32,
    // Block 6
    lift_r: f32,
    lift_g: f32,
    lift_b: f32,
    chroma_spill: f32,
    // Block 7
    gamma_r: f32,
    gamma_g: f32,
    gamma_b: f32,
    _pad0: f32,
    // Block 8
    gain_r: f32,
    gain_g: f32,
    gain_b: f32,
    _pad1: f32,
    // Block 9
    key_r: f32,
    key_g: f32,
    key_b: f32,
    _pad2: f32,
}

pub struct WgpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    mega_pipeline: wgpu::ComputePipeline,
    mega_bgl: wgpu::BindGroupLayout,
    interlace_pipeline: wgpu::ComputePipeline,
    line_sync_pipeline: wgpu::ComputePipeline,
    pixel_sort_pipeline: wgpu::ComputePipeline,
    address_scramble_pipeline: wgpu::ComputePipeline,
    datamosh_pipeline: wgpu::ComputePipeline,
    feedback_rescan_pipeline: wgpu::ComputePipeline,
    analog_pipeline: AnalogPipelineState,
    pool: VramPool,
    interlace_frame_idx: u64,
    pub info: GpuInfo,
    pub dispatches: u64,
}

impl WgpuEngine {
    /// Probe the system for a hardware GPU adapter (Metal / Vulkan / DX12), rejecting
    /// software rasterizers (`llvmpipe`, `swiftshader`, `softpipe`).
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

        let required_features = if adapter.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
            wgpu::Features::TEXTURE_COMPRESSION_BC
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Splicy Studio GPU Compute"),
                    required_features,
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .ok()?;

        // 1. VJ FX & Blend pipeline
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splicy_vj_fx.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splicy_gpu_bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1),
                storage_ro_entry(2),
                storage_rw_entry(3),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splicy_gpu_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("splicy_vj_fx_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 2. Fused Single-Pass YUV420 + Grade + 3D LUT + FX Megakernel pipeline
        let mega_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splicy_megakernel.wgsl"),
            source: wgpu::ShaderSource::Wgsl(MEGAKERNEL_WGSL.into()),
        });

        let mega_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splicy_megakernel_bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1), // yuv_data: array<u32>
                storage_ro_entry(2), // lut3d: array<vec4<f32>>
                storage_ro_entry(3), // base_layer: array<vec4<f32>>
                storage_rw_entry(4), // dst: array<vec4<f32>>
            ],
        });

        let mega_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splicy_megakernel_layout"),
            bind_group_layouts: &[&mega_bgl],
            push_constant_ranges: &[],
        });

        let mega_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("splicy_megakernel_pipeline"),
            layout: Some(&mega_layout),
            module: &mega_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 3. Glitch / Interlace / Databending compute pipelines (sharing `bgl`)
        let glitch_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splicy_glitch_compute.wgsl"),
            source: wgpu::ShaderSource::Wgsl(GLITCH_COMPUTE_WGSL.into()),
        });
        let make_glitch_pipe = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &glitch_shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let interlace_pipeline = make_glitch_pipe("splicy_interlace_pipeline", "cs_video_interlace");
        let line_sync_pipeline = make_glitch_pipe("splicy_line_sync_pipeline", "cs_line_sync_disrupt");
        let pixel_sort_pipeline = make_glitch_pipe("splicy_pixel_sort_pipeline", "cs_pixel_sort");
        let address_scramble_pipeline = make_glitch_pipe("splicy_address_scramble_pipeline", "cs_address_scramble");
        let datamosh_pipeline = make_glitch_pipe("splicy_datamosh_pipeline", "cs_datamosh");
        let feedback_rescan_pipeline = make_glitch_pipe("splicy_feedback_rescan_pipeline", "cs_feedback_rescan");

        // 4. 4-pass Analog Composite Signal pipeline
        let analog_pipeline = AnalogPipelineState::new(&device);

        let backend = match raw.backend {
            wgpu::Backend::Metal => GpuBackendKind::Metal,
            wgpu::Backend::Vulkan => GpuBackendKind::Vulkan,
            wgpu::Backend::Dx12 => GpuBackendKind::Dx12,
            _ => GpuBackendKind::CpuFallback,
        };

        let info = GpuInfo {
            available: true,
            name: raw.name,
            backend,
            driver: raw.driver,
            driver_info: raw.driver_info,
            max_texture_dim: device.limits().max_texture_dimension_2d,
        };

        Some(Self {
            device,
            queue,
            pipeline,
            bgl,
            mega_pipeline,
            mega_bgl,
            interlace_pipeline,
            line_sync_pipeline,
            pixel_sort_pipeline,
            address_scramble_pipeline,
            datamosh_pipeline,
            feedback_rescan_pipeline,
            analog_pipeline,
            pool: VramPool::new(),
            interlace_frame_idx: 0,
            info,
            dispatches: 0,
        })
    }

    pub fn pool_hits(&self) -> u64 {
        self.pool.pool_hits
    }

    pub fn pool_misses(&self) -> u64 {
        self.pool.pool_misses
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn reset_analog_history(&mut self) {
        self.pool.reset_analog_history();
    }

    pub fn reset_datamosh_history(&mut self) {
        self.pool.reset_datamosh_history();
    }

    pub fn reset_prev_interlace(&mut self) {
        self.pool.reset_prev_interlace();
        self.interlace_frame_idx = 0;
    }

    /// Execute the 4-pass physical analog composite signal pipeline (`analog_composite.wgsl`),
    /// reusing persistent [`VramPool`] intermediate and ping-pong history buffers.
    pub fn run_analog_composite(&mut self, src: &Image, params: &CompositeSignalConfig) -> Option<Image> {
        let (img, passes) = self.analog_pipeline.execute(&self.device, &self.queue, &mut self.pool, src, params)?;
        self.dispatches += passes;
        Some(img)
    }

    /// Execute a GPU compute pass (`GpuOp`) on `src_a` (and optional `src_b` for blend compositing),
    /// reusing persistent VRAM buffers from [`VramPool`].
    pub fn run_op(&mut self, src_a: &Image, src_b: Option<&Image>, op: GpuOp) -> Option<Image> {
        if src_a.w == 0 || src_a.h == 0 {
            return Some(src_a.clone());
        }
        if let GpuOp::AnalogComposite(params) = op {
            return self.run_analog_composite(src_a, &params);
        }

        let w = src_a.w as u32;
        let h = src_a.h as u32;
        let pixel_count = src_a.w.checked_mul(src_a.h)?;
        let byte_len = pixel_count.checked_mul(4)?.checked_mul(std::mem::size_of::<f32>())? as u64;
        if src_a.px.len() < pixel_count * 4 {
            return None;
        }
        let src_a_bytes = bytemuck::cast_slice(&src_a.px[..pixel_count * 4]);
        let uniform_len = std::mem::size_of::<UniformParams>() as u64;

        let (op_id, mode, p0, p1, p2, p3, mut c) = op.to_uniforms();

        self.pool.ensure_uniform(&self.device, uniform_len);
        self.pool.ensure_src_a(&self.device, byte_len);
        self.pool.ensure_src_b(&self.device, byte_len);
        self.pool.ensure_dst(&self.device, byte_len);
        self.pool.ensure_readback(&self.device, byte_len);

        let has_matching_b = src_b.is_some_and(|b| b.w == src_a.w && b.h == src_a.h && b.px.len() >= pixel_count * 4);
        match op {
            GpuOp::VideoInterlace { .. } => {
                self.pool.ensure_prev_interlace(&self.device, byte_len, w, h);
                c[0] = self.interlace_frame_idx as f32;
                c[1] = if has_matching_b || self.pool.is_prev_interlace_populated() { 1.0 } else { 0.0 };
            }
            GpuOp::Datamosh { .. } => {
                self.pool.ensure_history_datamosh(&self.device, byte_len, w, h);
                c[0] = if has_matching_b || self.pool.is_datamosh_history_populated() { 1.0 } else { 0.0 };
            }
            GpuOp::FeedbackRescan { .. } => {
                self.pool.ensure_history_analog(&self.device, byte_len, w, h);
                c[0] = if self.pool.is_analog_history_populated() { 1.0 } else { 0.0 };
            }
            _ => {}
        }

        let params = UniformParams {
            width: w,
            height: h,
            op: op_id,
            mode,
            p0,
            p1,
            p2,
            p3,
            c0: c[0],
            c1: c[1],
            c2: c[2],
            c3: c[3],
        };

        let u_buf = self.pool.uniform()?;
        let a_buf = self.pool.src_a()?;
        let pool_b_buf = self.pool.src_b()?;
        let dst_buf = self.pool.dst()?;
        let readback = self.pool.readback()?;

        self.queue.write_buffer(u_buf, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(a_buf, 0, src_a_bytes);

        let b_binding_buf: &wgpu::Buffer = match op {
            GpuOp::VideoInterlace { .. } if !has_matching_b && self.pool.is_prev_interlace_populated() => {
                self.pool.prev_interlace()?
            }
            GpuOp::Datamosh { .. } if !has_matching_b && self.pool.is_datamosh_history_populated() => {
                self.pool.history_datamosh()?
            }
            GpuOp::FeedbackRescan { .. } => self.pool.history_analog_pair()?.0,
            _ => {
                let b_slice: &[f32] = match src_b {
                    Some(b) if has_matching_b => &b.px[..pixel_count * 4],
                    _ => &src_a.px[..pixel_count * 4],
                };
                self.queue.write_buffer(pool_b_buf, 0, bytemuck::cast_slice(b_slice));
                pool_b_buf
            }
        };

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splicy_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: u_buf,
                        offset: 0,
                        size: NonZeroU64::new(uniform_len),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_binding_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
            ],
        });

        let (pipeline_ref, wg_x, wg_y) = match op {
            GpuOp::VideoInterlace { .. } => (&self.interlace_pipeline, w.div_ceil(16), h.div_ceil(16)),
            GpuOp::LineSyncDisrupt { .. } => (&self.line_sync_pipeline, w.div_ceil(16), h.div_ceil(16)),
            GpuOp::PixelSort { direction, .. } => {
                let num_lines = match direction {
                    1 => w,
                    2 => w + h - 1,
                    _ => h,
                };
                (&self.pixel_sort_pipeline, num_lines.div_ceil(64), 1)
            }
            GpuOp::AddressScramble { .. } => (&self.address_scramble_pipeline, w.div_ceil(16), h.div_ceil(16)),
            GpuOp::Datamosh { .. } => (&self.datamosh_pipeline, w.div_ceil(16), h.div_ceil(16)),
            GpuOp::FeedbackRescan { .. } => (&self.feedback_rescan_pipeline, w.div_ceil(16), h.div_ceil(16)),
            _ => (&self.pipeline, w.div_ceil(16), h.div_ceil(16)),
        };

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("splicy_gpu_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splicy_vj_fx_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline_ref);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        match op {
            GpuOp::VideoInterlace { .. } => {
                if let Some(prev_buf) = self.pool.prev_interlace() {
                    enc.copy_buffer_to_buffer(a_buf, 0, prev_buf, 0, byte_len);
                }
            }
            GpuOp::Datamosh { amount, drop_i_frames, .. } => {
                if let Some(hist_buf) = self.pool.history_datamosh() {
                    let src_hist = if drop_i_frames && amount > 0.0 { dst_buf } else { a_buf };
                    enc.copy_buffer_to_buffer(src_hist, 0, hist_buf, 0, byte_len);
                }
            }
            GpuOp::FeedbackRescan { .. } => {
                if let Some((_, hist_write)) = self.pool.history_analog_pair() {
                    enc.copy_buffer_to_buffer(dst_buf, 0, hist_write, 0, byte_len);
                }
            }
            _ => {}
        }

        enc.copy_buffer_to_buffer(dst_buf, 0, readback, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let px = self.readback_f32(readback, byte_len)?;
        match op {
            GpuOp::VideoInterlace { .. } => {
                self.pool.mark_prev_interlace_populated();
                self.interlace_frame_idx = self.interlace_frame_idx.wrapping_add(1);
            }
            GpuOp::Datamosh { .. } => {
                self.pool.mark_datamosh_history_populated();
            }
            GpuOp::FeedbackRescan { .. } => {
                self.pool.flip_analog_history();
            }
            _ => {}
        }
        self.dispatches += 1;
        Some(Image { w: src_a.w, h: src_a.h, px })
    }

    /// Execute the fused single-pass WGSL megakernel directly from planar YUV420 bytes:
    /// BT.709 YUV420 → Linear RGBA + Color Grade + optional 3D LUT + optional ChromaKey /
    /// RGB Split / CRT Scanlines / 12-mode Blend in ONE GPU dispatch using [`VramPool`].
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
        base: Option<&Image>,
    ) -> Option<Image> {
        if w == 0 || h == 0 {
            return Some(Image::new(w, h));
        }
        let uv_w = w.div_ceil(2);
        let uv_h = h.div_ceil(2);
        let y_len = w.checked_mul(h)?;
        let uv_len = uv_w.checked_mul(uv_h)?;
        if y.len() < y_len || u.len() < uv_len || v.len() < uv_len {
            return None;
        }

        let y_aligned = align4(y_len);
        let uv_aligned = align4(uv_len);
        let y_offset = 0usize;
        let u_offset = y_aligned;
        let v_offset = u_offset + uv_aligned;
        let yuv_total_bytes = (v_offset + uv_aligned).max(16) as u64;

        let dst_bytes = (y_len * 4 * std::mem::size_of::<f32>()) as u64;
        let uniform_len = std::mem::size_of::<MegaParams>() as u64;

        // Resolve optional 3D LUT (supports both vec4 RGBA and flat RGB cube layouts)
        let mut flags: u32 = 0;
        if grade.limited_range {
            flags |= FLAG_LIMITED_RANGE;
        }

        let mut lut_size: u32 = 0;
        let mut lut_rgba_owned: Option<Vec<f32>> = None;
        let mut lut_rgba_borrow: Option<&[f32]> = None;

        if let Some(lut_slice) = lut
            && let Some((n, stride)) = infer_lut_cube_size(lut_slice.len(), grade.lut_size)
        {
            lut_size = n;
            flags |= FLAG_LUT3D;
            if stride == 4 {
                lut_rgba_borrow = Some(lut_slice);
            } else {
                let entries = (n as usize) * (n as usize) * (n as usize);
                let mut packed = Vec::with_capacity(entries * 4);
                for rgb in lut_slice.chunks_exact(3).take(entries) {
                    packed.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 1.0]);
                }
                lut_rgba_owned = Some(packed);
            }
        }

        let lut_upload_slice: Option<&[f32]> =
            lut_rgba_borrow.or(lut_rgba_owned.as_deref());
        let lut_bytes = lut_upload_slice
            .map(|s| std::mem::size_of_val(s) as u64)
            .unwrap_or(16)
            .max(16);

        let (chroma_key_rgb, chroma_sim, chroma_smooth, chroma_spill) = match grade.chroma_key {
            Some((rgb, sim, smooth, spill)) => {
                flags |= FLAG_CHROMA_KEY;
                (rgb, sim, smooth, spill)
            }
            None => ([0.0; 3], 0.0, 0.0, 0.0),
        };

        let (rgb_split_px, rgb_split_angle_rad) = match grade.rgb_split {
            Some((px, deg)) => {
                flags |= FLAG_RGB_SPLIT;
                (px, deg.to_radians())
            }
            None => (0.0, 0.0),
        };

        let (crt_scanlines, crt_jitter, crt_time) = match grade.crt_vhs {
            Some((scan, jitter, t)) => {
                flags |= FLAG_CRT_SCANLINES;
                (scan, jitter, t)
            }
            None => (0.0, 0.0, 0.0),
        };

        let (blend_mode, blend_opacity, base_slice) = match (grade.blend, base) {
            (Some((mode, opacity)), Some(b)) if b.w == w && b.h == h => {
                flags |= FLAG_BLEND_BASE;
                (mode, opacity, Some(b.px.as_slice()))
            }
            _ => (0, 0.0, None),
        };
        let base_bytes = base_slice
            .map(|s| std::mem::size_of_val(s) as u64)
            .unwrap_or(16)
            .max(16);

        let params = MegaParams {
            width: w as u32,
            height: h as u32,
            uv_width: uv_w as u32,
            uv_height: uv_h as u32,
            y_offset: y_offset as u32,
            u_offset: u_offset as u32,
            v_offset: v_offset as u32,
            flags,
            lut_size,
            blend_mode,
            lut_intensity: grade.lut_intensity,
            blend_opacity,
            exposure: grade.exposure,
            contrast: grade.contrast,
            saturation: grade.saturation,
            temperature: grade.temperature,
            tint: grade.tint,
            rgb_split_px,
            rgb_split_angle_rad,
            crt_scanlines,
            crt_jitter,
            crt_time,
            chroma_similarity: chroma_sim,
            chroma_smoothness: chroma_smooth,
            lift_r: grade.lift[0],
            lift_g: grade.lift[1],
            lift_b: grade.lift[2],
            chroma_spill,
            gamma_r: grade.gamma[0],
            gamma_g: grade.gamma[1],
            gamma_b: grade.gamma[2],
            _pad0: 0.0,
            gain_r: grade.gain[0],
            gain_g: grade.gain[1],
            gain_b: grade.gain[2],
            _pad1: 0.0,
            key_r: chroma_key_rgb[0],
            key_g: chroma_key_rgb[1],
            key_b: chroma_key_rgb[2],
            _pad2: 0.0,
        };

        self.pool.ensure_uniform(&self.device, uniform_len);
        self.pool.ensure_yuv(&self.device, yuv_total_bytes);
        self.pool.ensure_lut(&self.device, lut_bytes);
        self.pool.ensure_src_b(&self.device, base_bytes);
        self.pool.ensure_dst(&self.device, dst_bytes);
        self.pool.ensure_readback(&self.device, dst_bytes);

        let u_buf = self.pool.uniform()?;
        let yuv_buf = self.pool.yuv()?;
        let lut_buf = self.pool.lut()?;
        let base_buf = self.pool.src_b()?;
        let dst_buf = self.pool.dst()?;
        let readback = self.pool.readback()?;

        self.queue.write_buffer(u_buf, 0, bytemuck::bytes_of(&params));
        write_plane_aligned(&self.queue, yuv_buf, y_offset as u64, &y[..y_len]);
        write_plane_aligned(&self.queue, yuv_buf, u_offset as u64, &u[..uv_len]);
        write_plane_aligned(&self.queue, yuv_buf, v_offset as u64, &v[..uv_len]);

        if let Some(lut_data) = lut_upload_slice {
            self.queue.write_buffer(lut_buf, 0, bytemuck::cast_slice(lut_data));
        }
        if let Some(base_px) = base_slice {
            self.queue.write_buffer(base_buf, 0, bytemuck::cast_slice(base_px));
        }

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splicy_megakernel_bg"),
            layout: &self.mega_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: u_buf,
                        offset: 0,
                        size: NonZeroU64::new(uniform_len),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: yuv_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: lut_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: base_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst_buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("splicy_megakernel_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splicy_megakernel_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.mega_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((w as u32).div_ceil(16), (h as u32).div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(dst_buf, 0, readback, 0, dst_bytes);
        self.queue.submit(Some(enc.finish()));

        let px = self.readback_f32(readback, dst_bytes)?;
        self.dispatches += 1;
        Some(Image { w, h, px })
    }

    fn readback_f32(&self, readback: &wgpu::Buffer, byte_len: u64) -> Option<Vec<f32>> {
        let slice = readback.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let px: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback.unmap();
        Some(px)
    }
}

#[inline]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Upload a raw `u8` plane to a `wgpu::Buffer` at a 4-byte-aligned offset with zero heap
/// allocations (handles non-4-byte-multiple plane lengths via a 4-byte stack tail).
fn write_plane_aligned(queue: &wgpu::Queue, buf: &wgpu::Buffer, offset: u64, data: &[u8]) {
    let aligned_len = data.len() & !3;
    if aligned_len > 0 {
        queue.write_buffer(buf, offset, &data[..aligned_len]);
    }
    let rem = data.len() - aligned_len;
    if rem > 0 {
        let mut tail = [0u8; 4];
        tail[..rem].copy_from_slice(&data[aligned_len..]);
        queue.write_buffer(buf, offset + aligned_len as u64, &tail);
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_ro_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
