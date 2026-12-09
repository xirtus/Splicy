//! Real `wgpu` WGSL compute backend for Desktop (macOS Metal, Linux Vulkan, Windows DirectX 12).

#![forbid(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use filmcraft_render::image::Image;
use wgpu::util::DeviceExt;

use crate::{GpuBackendKind, GpuInfo, GpuOp};

const SHADER_WGSL: &str = include_str!("shaders/vj_fx.wgsl");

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

pub struct WgpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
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

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Splicy Studio GPU Compute"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splicy_vj_fx.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splicy_gpu_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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

        Some(Self { device, queue, pipeline, bgl, info, dispatches: 0 })
    }

    /// Execute a GPU compute pass (`GpuOp`) on `src_a` (and optional `src_b` for blend compositing).
    pub fn run_op(&mut self, src_a: &Image, src_b: Option<&Image>, op: GpuOp) -> Option<Image> {
        if src_a.w == 0 || src_a.h == 0 {
            return Some(src_a.clone());
        }
        let w = src_a.w as u32;
        let h = src_a.h as u32;
        let n_floats = src_a.px.len();
        let byte_len = (n_floats * std::mem::size_of::<f32>()) as u64;

        let (op_id, mode, p0, p1, p2, p3, c) = op.to_uniforms();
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

        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splicy_u"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let a_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splicy_a"),
            contents: bytemuck::cast_slice(&src_a.px),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let b_slice: &[f32] = match src_b {
            Some(b) if b.w == src_a.w && b.h == src_a.h => &b.px,
            _ => &src_a.px,
        };
        let b_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splicy_b"),
            contents: bytemuck::cast_slice(b_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splicy_dst"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splicy_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splicy_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("splicy_gpu_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splicy_vj_fx_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&dst_buf, 0, &readback, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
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

        self.dispatches += 1;
        Some(Image { w: src_a.w, h: src_a.h, px })
    }
}
