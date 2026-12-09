//! Single-Shader Effect Graph Compiler (`EffectGraph` & `GraphNode`, Vynth / nodemaru style).
//!
//! Compiles an arbitrary chain of video/VJ effect nodes into **one single fused**
//! `@compute @workgroup_size(8, 8, 1)` WGSL compute shader that executes every node in
//! sequence inside GPU registers with zero intermediate VRAM ping-pong passes.
//!
//! Graph topologies are fingerprinted with 64-bit FNV-1a (`EffectGraph::graph_hash`) and
//! node parameters are uploaded in a flat storage buffer so animated sliders on the same
//! topology incur zero shader recompilations.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// A single effect node in a fused single-shader [`EffectGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum GraphNode {
    RgbSplit {
        amount: f32,
    },
    CrtVhs {
        scanlines: f32,
        curvature: f32,
    },
    Kaleidoscope {
        segments: f32,
    },
    RuttEtra {
        displace: f32,
        scanlines: f32,
    },
    LzxColorize {
        hue_shift: f32,
        saturation: f32,
    },
    ChromaKey {
        key_rgb: [f32; 3],
        threshold: f32,
        softness: f32,
    },
    LumaKey {
        threshold: f32,
        softness: f32,
    },
    Grade {
        exposure: f32,
        contrast: f32,
        saturation: f32,
    },
    Invert {
        mix: f32,
    },
}

impl GraphNode {
    /// Stable topology tag byte used by [`EffectGraph::graph_hash`].
    #[inline]
    fn topology_tag(&self) -> u8 {
        match self {
            Self::RgbSplit { .. } => 1,
            Self::CrtVhs { .. } => 2,
            Self::Kaleidoscope { .. } => 3,
            Self::RuttEtra { .. } => 4,
            Self::LzxColorize { .. } => 5,
            Self::ChromaKey { .. } => 6,
            Self::LumaKey { .. } => 7,
            Self::Grade { .. } => 8,
            Self::Invert { .. } => 9,
        }
    }

    /// Pack this node's runtime parameters into two `vec4<f32>` slots (8 floats).
    fn pack_params(&self) -> [[f32; 4]; 2] {
        match *self {
            Self::RgbSplit { amount } => [[amount, 0.0, 0.0, 0.0], [0.0; 4]],
            Self::CrtVhs { scanlines, curvature } => [[scanlines, curvature, 0.0, 0.0], [0.0; 4]],
            Self::Kaleidoscope { segments } => [[segments, 0.0, 0.0, 0.0], [0.0; 4]],
            Self::RuttEtra { displace, scanlines } => [[displace, scanlines, 0.0, 0.0], [0.0; 4]],
            Self::LzxColorize { hue_shift, saturation } => {
                [[hue_shift, saturation, 0.0, 0.0], [0.0; 4]]
            }
            Self::ChromaKey { key_rgb, threshold, softness } => {
                [[key_rgb[0], key_rgb[1], key_rgb[2], threshold], [softness, 0.0, 0.0, 0.0]]
            }
            Self::LumaKey { threshold, softness } => [[threshold, softness, 0.0, 0.0], [0.0; 4]],
            Self::Grade { exposure, contrast, saturation } => {
                [[exposure, contrast, saturation, 0.0], [0.0; 4]]
            }
            Self::Invert { mix } => [[mix, 0.0, 0.0, 0.0], [0.0; 4]],
        }
    }
}

/// Ordered chain of [`GraphNode`]s compiled into a single fused WGSL compute shader.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EffectGraph {
    pub nodes: Vec<GraphNode>,
}

impl EffectGraph {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn with_nodes(nodes: Vec<GraphNode>) -> Self {
        Self { nodes }
    }

    pub fn push(&mut self, node: GraphNode) -> &mut Self {
        self.nodes.push(node);
        self
    }

    /// 64-bit FNV-1a fingerprint of the graph topology (node count + ordered node kinds).
    ///
    /// Parameter values are passed via a storage buffer, so two frames with the same node
    /// topology produce the exact same hash and hit the compiled pipeline cache with zero
    /// shader recompilations.
    pub fn graph_hash(&self) -> u64 {
        const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

        let mut h = FNV_OFFSET_BASIS;
        for b in (self.nodes.len() as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        for node in &self.nodes {
            h ^= u64::from(node.topology_tag());
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }

    /// Pack all node parameters into a flat `vec4<f32>` array (2 `vec4`s per node; at least 1
    /// dummy `vec4` when empty so the storage binding is always valid).
    pub fn pack_params(&self) -> Vec<[f32; 4]> {
        if self.nodes.is_empty() {
            return vec![[0.0; 4]];
        }
        let mut out = Vec::with_capacity(self.nodes.len() * 2);
        for node in &self.nodes {
            let [a, b] = node.pack_params();
            out.push(a);
            out.push(b);
        }
        out
    }

    /// Compile the entire graph into ONE single fused `@compute @workgroup_size(8, 8, 1)`
    /// WGSL compute shader executing all nodes in sequence inside registers.
    pub fn compile_wgsl(&self) -> String {
        let mut s = String::with_capacity(2048 + self.nodes.len() * 384);
        s.push_str(
            r#"struct GraphUniforms {
    width: u32,
    height: u32,
    time: f32,
    node_count: u32,
};

@group(0) @binding(0) var<uniform> u: GraphUniforms;
@group(0) @binding(1) var<storage, read> src_px: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_px: array<u32>;
@group(0) @binding(3) var<storage, read> node_params: array<vec4<f32>>;

fn sample_src(uv: vec2<f32>, w: u32, h: u32) -> vec4<f32> {
    let clamped = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(0.999999, 0.999999));
    let x = min(u32(clamped.x * f32(w)), w - 1u);
    let y = min(u32(clamped.y * f32(h)), h - 1u);
    return unpack4x8unorm(src_px[y * w + x]);
}

fn luma709(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn rotate_hue(rgb: vec3<f32>, angle: f32) -> vec3<f32> {
    let k = vec3<f32>(0.57735027, 0.57735027, 0.57735027);
    let c = cos(angle);
    let sn = sin(angle);
    return rgb * c + cross(k, rgb) * sn + k * dot(k, rgb) * (1.0 - c);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let w_f = max(f32(u.width), 1.0);
    let h_f = max(f32(u.height), 1.0);
    var uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5, 0.5)) / vec2<f32>(w_f, h_f);
    var color = sample_src(uv, u.width, u.height);
"#,
        );

        for (i, node) in self.nodes.iter().enumerate() {
            let p0 = i * 2;
            let p1 = p0 + 1;
            match node {
                GraphNode::RgbSplit { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: RgbSplit
    {{
        let amt = node_params[{p0}u].x / w_f;
        let r_s = sample_src(uv + vec2<f32>(amt, 0.0), u.width, u.height).r;
        let b_s = sample_src(uv - vec2<f32>(amt, 0.0), u.width, u.height).b;
        color = vec4<f32>(r_s, color.g, b_s, color.a);
    }}
"#
                    ));
                }
                GraphNode::CrtVhs { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: CrtVhs
    {{
        let scan_amt = clamp(node_params[{p0}u].x, 0.0, 1.0);
        let curv = node_params[{p0}u].y;
        if (abs(curv) > 1e-4) {{
            let centered = uv * 2.0 - vec2<f32>(1.0, 1.0);
            let r2 = dot(centered, centered);
            let warped = centered * (1.0 + curv * r2 * 0.25);
            uv = warped * 0.5 + vec2<f32>(0.5, 0.5);
            color = sample_src(uv, u.width, u.height);
        }}
        let scan = 1.0 - scan_amt * (0.5 + 0.5 * sin(f32(gid.y) * 3.14159265 + u.time * 4.0));
        color = vec4<f32>(color.rgb * scan, color.a);
    }}
"#
                    ));
                }
                GraphNode::Kaleidoscope { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: Kaleidoscope
    {{
        let segs = max(node_params[{p0}u].x, 1.0);
        let d = uv - vec2<f32>(0.5, 0.5);
        let r = length(d);
        var ang = atan2(d.y, d.x);
        let slice = 6.2831853 / segs;
        ang = abs(((ang % slice) + slice) % slice - slice * 0.5);
        uv = vec2<f32>(0.5, 0.5) + vec2<f32>(cos(ang), sin(ang)) * r;
        color = sample_src(uv, u.width, u.height);
    }}
"#
                    ));
                }
                GraphNode::RuttEtra { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: RuttEtra
    {{
        let disp = node_params[{p0}u].x / h_f;
        let scan_amt = clamp(node_params[{p0}u].y, 0.0, 1.0);
        let y_l = luma709(color.rgb);
        uv = vec2<f32>(uv.x, clamp(uv.y - y_l * disp, 0.0, 1.0));
        color = sample_src(uv, u.width, u.height);
        let line_mod = 1.0 - scan_amt * (0.5 + 0.5 * cos(f32(gid.y) * 1.5707963));
        color = vec4<f32>(color.rgb * line_mod, color.a);
    }}
"#
                    ));
                }
                GraphNode::LzxColorize { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: LzxColorize
    {{
        let hue_shift = node_params[{p0}u].x;
        let sat = max(node_params[{p0}u].y, 0.0);
        let shifted = rotate_hue(color.rgb, hue_shift * 6.2831853);
        let y_l = luma709(shifted);
        let saturated = vec3<f32>(y_l) + (shifted - vec3<f32>(y_l)) * sat;
        color = vec4<f32>(clamp(saturated, vec3<f32>(0.0), vec3<f32>(1.0)), color.a);
    }}
"#
                    ));
                }
                GraphNode::ChromaKey { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: ChromaKey
    {{
        let p_a = node_params[{p0}u];
        let soft = max(node_params[{p1}u].x, 0.001);
        let key_rgb = p_a.xyz;
        let thresh = p_a.w;
        let dist = length(color.rgb - key_rgb);
        let mask = smoothstep(thresh, thresh + soft, dist);
        color = vec4<f32>(color.rgb, color.a * mask);
    }}
"#
                    ));
                }
                GraphNode::LumaKey { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: LumaKey
    {{
        let thresh = node_params[{p0}u].x;
        let soft = max(node_params[{p0}u].y, 0.001);
        let y_l = luma709(color.rgb);
        let mask = smoothstep(thresh, thresh + soft, y_l);
        color = vec4<f32>(color.rgb, color.a * mask);
    }}
"#
                    ));
                }
                GraphNode::Grade { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: Grade
    {{
        let exp_mul = exp2(node_params[{p0}u].x);
        let contrast = node_params[{p0}u].y;
        let sat = node_params[{p0}u].z;
        var rgb = color.rgb * exp_mul;
        rgb = (rgb - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5);
        let y_l = luma709(rgb);
        rgb = vec3<f32>(y_l) + (rgb - vec3<f32>(y_l)) * sat;
        color = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), color.a);
    }}
"#
                    ));
                }
                GraphNode::Invert { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: Invert
    {{
        let m = clamp(node_params[{p0}u].x, 0.0, 1.0);
        let inv = vec3<f32>(1.0) - color.rgb;
        color = vec4<f32>(mix(color.rgb, inv, m), color.a);
    }}
"#
                    ));
                }
            }
        }

        s.push_str(
            r#"
    let out_idx = gid.y * u.width + gid.x;
    dst_px[out_idx] = pack4x8unorm(clamp(color, vec4<f32>(0.0), vec4<f32>(1.0)));
}
"#,
        );
        s
    }
}

#[cfg(not(target_os = "hermit"))]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GraphUniforms {
    width: u32,
    height: u32,
    time: f32,
    node_count: u32,
}

/// Execute an [`EffectGraph`] on `wgpu` using a `graph_hash`-keyed pipeline cache.
#[cfg(not(target_os = "hermit"))]
pub(crate) fn execute_effect_graph_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cache: &std::sync::Mutex<std::collections::HashMap<u64, wgpu::ComputePipeline>>,
    src_rgba: &[u8],
    width: u32,
    height: u32,
    time: f32,
    graph: &EffectGraph,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "effect graph dimensions overflow".to_string())?;
    if src_rgba.len() != expected_len {
        return Err(format!(
            "src_rgba length {} does not match {}x{}x4 ({expected_len})",
            src_rgba.len(),
            width,
            height
        ));
    }

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("effect_graph_bgl"),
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
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let hash = graph.graph_hash();

    // Ensure pipeline is compiled and cached under `hash`
    {
        let mut guard = cache
            .lock()
            .map_err(|_| "effect graph pipeline cache lock poisoned".to_string())?;
        if !guard.contains_key(&hash) {
            let wgsl = graph.compile_wgsl();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("effect_graph_fused_wgsl"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("effect_graph_layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("effect_graph_pipeline"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            guard.insert(hash, pipeline);
        }
    }

    let uniforms = GraphUniforms {
        width,
        height,
        time,
        node_count: graph.nodes.len() as u32,
    };
    let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("effect_graph_uniforms"),
        size: std::mem::size_of::<GraphUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&uniforms));

    let pixel_bytes = expected_len as u64;
    let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("effect_graph_src"),
        size: pixel_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&src_buf, 0, src_rgba);

    let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("effect_graph_dst"),
        size: pixel_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let packed_params = graph.pack_params();
    let params_bytes = bytemuck::cast_slice(&packed_params);
    let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("effect_graph_params"),
        size: params_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&params_buf, 0, params_bytes);

    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("effect_graph_readback"),
        size: pixel_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("effect_graph_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: params_buf.as_entire_binding() },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("effect_graph_encoder"),
    });
    {
        let guard = cache
            .lock()
            .map_err(|_| "effect graph pipeline cache lock poisoned".to_string())?;
        let pipeline = guard
            .get(&hash)
            .ok_or_else(|| "effect graph pipeline missing from cache".to_string())?;
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("effect_graph_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&dst_buf, 0, &readback_buf, 0, pixel_bytes);
    queue.submit(Some(encoder.finish()));

    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("effect graph readback channel error: {e}"))?
        .map_err(|e| format!("effect graph readback map error: {e}"))?;

    let mapped = slice.get_mapped_range();
    let out = mapped.to_vec();
    drop(mapped);
    readback_buf.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuCompositor;

    #[test]
    fn effect_graph_hash_is_topology_sensitive_and_param_invariant() {
        let g1 = EffectGraph::with_nodes(vec![
            GraphNode::RgbSplit { amount: 4.0 },
            GraphNode::Grade { exposure: 0.2, contrast: 1.1, saturation: 1.0 },
        ]);
        let g2 = EffectGraph::with_nodes(vec![
            GraphNode::RgbSplit { amount: 12.0 },
            GraphNode::Grade { exposure: -0.5, contrast: 1.8, saturation: 0.5 },
        ]);
        let g3 = EffectGraph::with_nodes(vec![
            GraphNode::Grade { exposure: 0.2, contrast: 1.1, saturation: 1.0 },
            GraphNode::RgbSplit { amount: 4.0 },
        ]);

        assert_eq!(g1.graph_hash(), g2.graph_hash(), "same topology must share pipeline hash");
        assert_ne!(g1.graph_hash(), g3.graph_hash(), "reordered topology must produce distinct hash");
        assert_ne!(g1.graph_hash(), EffectGraph::new().graph_hash());
    }

    #[test]
    fn effect_graph_compiles_and_executes_all_nine_nodes_with_pipeline_cache() {
        let comp = GpuCompositor::probe();
        if !comp.engine.is_hardware_gpu() {
            return;
        }

        let (w, h) = (32u32, 32u32);
        let mut src = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                src.push(((x * 255) / (w - 1)) as u8);
                src.push(((y * 255) / (h - 1)) as u8);
                src.push(128);
                src.push(255);
            }
        }

        // 1. Exact Invert check
        let inv_graph = EffectGraph::with_nodes(vec![GraphNode::Invert { mix: 1.0 }]);
        let wgsl = inv_graph.compile_wgsl();
        assert!(wgsl.contains("@compute @workgroup_size(8, 8, 1)"));
        let inv_out = comp
            .execute_effect_graph(&src, w, h, 0.0, &inv_graph)
            .expect("invert effect graph should run on GPU");
        assert_eq!(inv_out.len(), src.len());
        assert_eq!(comp.effect_graph_cache_len(), 1);
        for (i, (s, d)) in src.chunks_exact(4).zip(inv_out.chunks_exact(4)).enumerate() {
            assert!(
                (d[0] as i32 - (255 - s[0] as i32)).abs() <= 1
                    && (d[1] as i32 - (255 - s[1] as i32)).abs() <= 1
                    && (d[2] as i32 - (255 - s[2] as i32)).abs() <= 1
                    && d[3] == 255,
                "invert mismatch at px {i}: src={s:?} dst={d:?}"
            );
        }

        // 2. Repeated frame with same topology + different parameter must reuse cached pipeline
        let inv_half = EffectGraph::with_nodes(vec![GraphNode::Invert { mix: 0.5 }]);
        let _ = comp
            .execute_effect_graph(&src, w, h, 0.5, &inv_half)
            .expect("cached invert graph should run");
        assert_eq!(
            comp.effect_graph_cache_len(),
            1,
            "same topology with animated params must compile 0 times"
        );

        // 3. ChromaKey + LumaKey sanity check
        let key_src = [0u8, 255, 0, 255, 255, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255];
        let ck_graph = EffectGraph::with_nodes(vec![GraphNode::ChromaKey {
            key_rgb: [0.0, 1.0, 0.0],
            threshold: 0.2,
            softness: 0.1,
        }]);
        let ck_out = comp
            .execute_effect_graph(&key_src, 4, 1, 0.0, &ck_graph)
            .expect("chroma key graph should run");
        assert!(ck_out[3] < 10, "pure green should be keyed out, alpha={}", ck_out[3]);
        assert!(ck_out[7] > 245, "pure red should remain opaque, alpha={}", ck_out[7]);

        // 4. All 9 nodes fused into ONE single WGSL compute shader
        let full_graph = EffectGraph::with_nodes(vec![
            GraphNode::Kaleidoscope { segments: 6.0 },
            GraphNode::RgbSplit { amount: 3.0 },
            GraphNode::CrtVhs { scanlines: 0.25, curvature: 0.15 },
            GraphNode::RuttEtra { displace: 6.0, scanlines: 0.2 },
            GraphNode::LzxColorize { hue_shift: 0.25, saturation: 1.3 },
            GraphNode::Grade { exposure: 0.1, contrast: 1.1, saturation: 1.1 },
            GraphNode::ChromaKey { key_rgb: [0.0, 1.0, 0.0], threshold: 0.1, softness: 0.1 },
            GraphNode::LumaKey { threshold: 0.02, softness: 0.05 },
            GraphNode::Invert { mix: 0.2 },
        ]);
        let full_wgsl = full_graph.compile_wgsl();
        assert_eq!(
            full_wgsl.matches("@compute @workgroup_size(8, 8, 1)").count(),
            1,
            "entire graph must compile into exactly ONE fused compute shader"
        );
        let full_out = comp
            .execute_effect_graph(&src, w, h, 1.25, &full_graph)
            .expect("9-node fused effect graph should execute on GPU");
        assert_eq!(full_out.len(), src.len());
        // Verify non-trivial output
        let min_v = *full_out.iter().min().unwrap();
        let max_v = *full_out.iter().max().unwrap();
        assert!(max_v - min_v > 20, "fused graph output should be non-trivial");
        assert_eq!(comp.effect_graph_cache_len(), 3);
    }
}
