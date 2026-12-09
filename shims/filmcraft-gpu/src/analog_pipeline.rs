//! 4-Pass Physical Composite Analog Signal `wgpu` Compute Pipeline (`shaders/analog_composite.wgsl`).
//!
//! Dispatches 4 ordered compute passes using strict non-aliasing buffers from [`VramPool`]:
//! 1. `pass1_encode_yiq_pal`: `src_a -> intermediate_a`
//! 2. `pass2_signal_corrupt`: `intermediate_a -> intermediate_b`
//! 3. `pass3_loose_sync_decode`: `intermediate_b -> intermediate_a`
//! 4. `pass4_echo_rescan`: `intermediate_a + history_analog[read_idx] -> dst + history_analog[write_idx]`

#![forbid(unsafe_code)]

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use filmcraft_render::image::Image;
use filmcraft_render::vfx::glitch::{AnalogStandard, CompositeSignalConfig};

use crate::pool::VramPool;

const ANALOG_COMPOSITE_WGSL: &str = include_str!("shaders/analog_composite.wgsl");

const PASS_FLAG_HAS_HISTORY: u32 = 1 << 0;
const PASS_FLAG_MIX_FROM_DST: u32 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AnalogParams {
    width: u32,
    height: u32,
    standard: u32,
    pass_flags: u32,

    bandwidth_14mhz: f32,
    dot_crawl: f32,
    yc_crosstalk: f32,
    chroma_bleed: f32,

    burst_phase_deg: f32,
    hue_drift: f32,
    rgb_split_px: f32,
    voltage_fold: f32,

    fold_resonance: f32,
    loose_sync: f32,
    echo_decay: f32,
    rescan_feedback: f32,

    rescan_zoom: f32,
    rescan_rotate_rad: f32,
    time_sec: f32,
    mix: f32,
}

pub(crate) struct AnalogPipelineState {
    bgl: wgpu::BindGroupLayout,
    pass1_pipeline: wgpu::ComputePipeline,
    pass2_pipeline: wgpu::ComputePipeline,
    pass3_pipeline: wgpu::ComputePipeline,
    pass4_pipeline: wgpu::ComputePipeline,
}

impl AnalogPipelineState {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splicy_analog_composite.wgsl"),
            source: wgpu::ShaderSource::Wgsl(ANALOG_COMPOSITE_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splicy_analog_bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1),
                storage_ro_entry(2),
                storage_rw_entry(3),
                storage_rw_entry(4),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splicy_analog_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let make_pipe = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Self {
            bgl,
            pass1_pipeline: make_pipe("splicy_analog_pass1", "pass1_encode_yiq_pal"),
            pass2_pipeline: make_pipe("splicy_analog_pass2", "pass2_signal_corrupt"),
            pass3_pipeline: make_pipe("splicy_analog_pass3", "pass3_loose_sync_decode"),
            pass4_pipeline: make_pipe("splicy_analog_pass4", "pass4_echo_rescan"),
        }
    }

    pub(crate) fn execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut VramPool,
        src: &Image,
        params: &CompositeSignalConfig,
    ) -> Option<(Image, u64)> {
        if src.w == 0 || src.h == 0 {
            return Some((src.clone(), 0));
        }
        let w = src.w as u32;
        let h = src.h as u32;
        let pixel_count = (src.w).checked_mul(src.h)?;
        let byte_len = (pixel_count.checked_mul(4)?.checked_mul(std::mem::size_of::<f32>()))? as u64;
        if src.px.len() < pixel_count * 4 {
            return None;
        }
        let src_bytes = bytemuck::cast_slice(&src.px[..pixel_count * 4]);
        let uniform_len = std::mem::size_of::<AnalogParams>() as u64;

        pool.ensure_uniform(device, uniform_len);
        pool.ensure_src_a(device, byte_len);
        pool.ensure_intermediate_a(device, byte_len);
        pool.ensure_intermediate_b(device, byte_len);
        pool.ensure_history_analog(device, byte_len, w, h);
        pool.ensure_dst(device, byte_len);
        pool.ensure_readback(device, byte_len);

        let mix = if params.mix.is_finite() { params.mix.clamp(0.0, 1.0) } else { 1.0 };
        if mix <= 0.0 {
            let (_, hist_write) = pool.history_analog_pair()?;
            queue.write_buffer(hist_write, 0, src_bytes);
            pool.flip_analog_history();
            return Some((src.clone(), 0));
        }

        let mut pass_flags = 0u32;
        if pool.is_analog_history_populated() {
            pass_flags |= PASS_FLAG_HAS_HISTORY;
        }
        let need_mix_copy = mix < 1.0 - 1e-6;
        if need_mix_copy {
            pass_flags |= PASS_FLAG_MIX_FROM_DST;
        }

        let gpu_params = AnalogParams {
            width: w,
            height: h,
            standard: u32::from(params.standard == AnalogStandard::Pal443),
            pass_flags,
            bandwidth_14mhz: params.bandwidth_14mhz,
            dot_crawl: params.dot_crawl,
            yc_crosstalk: params.yc_crosstalk,
            chroma_bleed: params.chroma_bleed,
            burst_phase_deg: params.burst_phase_deg,
            hue_drift: params.hue_drift,
            rgb_split_px: params.rgb_split_px,
            voltage_fold: params.voltage_fold,
            fold_resonance: params.fold_resonance,
            loose_sync: params.loose_sync,
            echo_decay: params.echo_decay,
            rescan_feedback: params.rescan_feedback,
            rescan_zoom: params.rescan_zoom,
            rescan_rotate_rad: params.rescan_rotate_deg.to_radians(),
            time_sec: params.time_sec,
            mix,
        };

        let u_buf = pool.uniform()?;
        let src_a_buf = pool.src_a()?;
        let inter_a_buf = pool.intermediate_a()?;
        let inter_b_buf = pool.intermediate_b()?;
        let (hist_read_buf, hist_write_buf) = pool.history_analog_pair()?;
        let dst_buf = pool.dst()?;
        let readback = pool.readback()?;

        queue.write_buffer(u_buf, 0, bytemuck::bytes_of(&gpu_params));
        queue.write_buffer(src_a_buf, 0, src_bytes);

        let make_bg = |label: &str, in_buf: &wgpu::Buffer, out_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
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
                    wgpu::BindGroupEntry { binding: 1, resource: in_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: hist_read_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: hist_write_buf.as_entire_binding() },
                ],
            })
        };

        let bg1 = make_bg("splicy_analog_bg1", src_a_buf, inter_a_buf);
        let bg2 = make_bg("splicy_analog_bg2", inter_a_buf, inter_b_buf);
        let bg3 = make_bg("splicy_analog_bg3", inter_b_buf, inter_a_buf);
        let bg4 = make_bg("splicy_analog_bg4", inter_a_buf, dst_buf);

        let wg_x = w.div_ceil(16);
        let wg_y = h.div_ceil(16);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("splicy_analog_enc"),
        });

        for (label, pipe, bg) in [
            ("splicy_analog_p1", &self.pass1_pipeline, &bg1),
            ("splicy_analog_p2", &self.pass2_pipeline, &bg2),
            ("splicy_analog_p3", &self.pass3_pipeline, &bg3),
        ] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if need_mix_copy {
            enc.copy_buffer_to_buffer(src_a_buf, 0, dst_buf, 0, byte_len);
        }

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splicy_analog_p4"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pass4_pipeline);
            pass.set_bind_group(0, &bg4, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        enc.copy_buffer_to_buffer(dst_buf, 0, readback, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let px = readback_f32(device, readback, byte_len)?;
        pool.flip_analog_history();
        Some((Image { w: src.w, h: src.h, px }, 4))
    }
}

fn readback_f32(device: &wgpu::Device, readback: &wgpu::Buffer, byte_len: u64) -> Option<Vec<f32>> {
    let slice = readback.slice(0..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().ok()?.ok()?;

    let data = slice.get_mapped_range();
    let px: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    readback.unmap();
    Some(px)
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
