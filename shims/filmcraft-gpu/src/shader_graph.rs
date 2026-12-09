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
    VideoInterlace {
        line_height: f32,
        comb_amount: f32,
        scanline_skip: f32,
        mix: f32,
    },
    LineSyncDisrupt {
        hsync_tear: f32,
        hsync_shear: f32,
        vsync_roll: f32,
        frame_collapse: f32,
        bit_crush_bits: f32,
        posterize_levels: f32,
    },
    /// Single-shader in-register analog YIQ encode/corrupt/decode approximation.
    /// For full 4-pass neighborhood FIR + temporal feedback, use [`crate::GpuOp::AnalogComposite`].
    AnalogEncodeCorruptDecode {
        burst_phase_deg: f32,
        hue_drift: f32,
        chroma_bleed: f32,
        voltage_fold: f32,
        fold_resonance: f32,
        loose_sync: f32,
        rgb_split_px: f32,
        mix: f32,
    },
    PixelSortSpan {
        threshold_low: f32,
        threshold_high: f32,
        max_span_px: f32,
        reverse: f32,
        mix: f32,
    },
    AddressScramble {
        scramble_amount: f32,
        block_size: f32,
        xor_mask: f32,
        stride_skew: f32,
        channel_shift: f32,
        seed: f32,
    },
    /// GLEECH-inspired domain-warped liquid chrome metallic generator.
    LiquidChrome {
        scale: f32,
        speed: f32,
        mix: f32,
    },
    /// GLEECH-inspired animated refractive underwater light caustics generator.
    Caustics {
        scale: f32,
        intensity: f32,
        mix: f32,
    },
    /// GLEECH-inspired holographic scanline, glitch shift & iridescent projection.
    Hologram {
        scanlines: f32,
        shift: f32,
        mix: f32,
    },
    /// GLEECH-inspired Voronoi glass shatter with prismatic RGB dispersion.
    PrismaticShatter {
        cells: f32,
        dispersion: f32,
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
            Self::VideoInterlace { .. } => 10,
            Self::LineSyncDisrupt { .. } => 11,
            Self::AnalogEncodeCorruptDecode { .. } => 12,
            Self::PixelSortSpan { .. } => 13,
            Self::AddressScramble { .. } => 14,
            Self::LiquidChrome { .. } => 15,
            Self::Caustics { .. } => 16,
            Self::Hologram { .. } => 17,
            Self::PrismaticShatter { .. } => 18,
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
            Self::VideoInterlace { line_height, comb_amount, scanline_skip, mix } => {
                [[line_height, comb_amount, scanline_skip, mix], [0.0; 4]]
            }
            Self::LineSyncDisrupt {
                hsync_tear,
                hsync_shear,
                vsync_roll,
                frame_collapse,
                bit_crush_bits,
                posterize_levels,
            } => [
                [hsync_tear, hsync_shear, vsync_roll, frame_collapse],
                [bit_crush_bits, posterize_levels, 0.0, 0.0],
            ],
            Self::AnalogEncodeCorruptDecode {
                burst_phase_deg,
                hue_drift,
                chroma_bleed,
                voltage_fold,
                fold_resonance,
                loose_sync,
                rgb_split_px,
                mix,
            } => [
                [burst_phase_deg, hue_drift, chroma_bleed, voltage_fold],
                [fold_resonance, loose_sync, rgb_split_px, mix],
            ],
            Self::PixelSortSpan { threshold_low, threshold_high, max_span_px, reverse, mix } => {
                [[threshold_low, threshold_high, max_span_px, reverse], [mix, 0.0, 0.0, 0.0]]
            }
            Self::AddressScramble {
                scramble_amount,
                block_size,
                xor_mask,
                stride_skew,
                channel_shift,
                seed,
            } => [
                [scramble_amount, block_size, xor_mask, stride_skew],
                [channel_shift, seed, 0.0, 0.0],
            ],
            Self::LiquidChrome { scale, speed, mix } => [[scale, speed, mix, 0.0], [0.0; 4]],
            Self::Caustics { scale, intensity, mix } => [[scale, intensity, mix, 0.0], [0.0; 4]],
            Self::Hologram { scanlines, shift, mix } => [[scanlines, shift, mix, 0.0], [0.0; 4]],
            Self::PrismaticShatter { cells, dispersion, mix } => {
                [[cells, dispersion, mix, 0.0], [0.0; 4]]
            }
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

fn hash32(a: u32, b: u32, c: u32) -> f32 {
    var h = a * 747796405u + b * 2891336453u + c * 277803737u + 277803737u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn graph_wavefold(v: f32, gain: f32, res: f32) -> f32 {
    let x = v * gain * 0.5 + 0.5;
    let tri = abs((x - floor(x)) * 2.0 - 1.0) * 2.0 - 1.0;
    let ring = 0.15 * res * sin(v * gain * 3.14159265);
    return clamp(tri + ring, -1.5, 1.5);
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
                GraphNode::VideoInterlace { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: VideoInterlace
    {{
        let line_h = max(u32(round(clamp(node_params[{p0}u].x, 1.0, 16.0))), 1u);
        let comb = clamp(node_params[{p0}u].y, 0.0, 1.0);
        let skip_prob = clamp(node_params[{p0}u].z, 0.0, 1.0);
        let m = clamp(node_params[{p0}u].w, 0.0, 1.0);
        if (m > 0.0) {{
            let band = gid.y / line_h;
            let odd = (band & 1u) == 1u;
            let frame_bucket = u32(max(u.time * 30.0, 0.0));
            if (skip_prob > 0.0 && hash32(band, frame_bucket, 1337u) < skip_prob) {{
                color = vec4<f32>(mix(color.rgb, vec3<f32>(0.0), m), color.a);
            }} else if (odd) {{
                let dx = comb * 4.0 * sin(u.time * 188.49556 + f32(band) * 0.25) / w_f;
                let alt = sample_src(uv + vec2<f32>(dx, 0.0), u.width, u.height);
                color = mix(color, alt, m);
            }}
        }}
    }}
"#
                    ));
                }
                GraphNode::LineSyncDisrupt { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: LineSyncDisrupt
    {{
        let p_a = node_params[{p0}u];
        let p_b = node_params[{p1}u];
        let tear = clamp(p_a.x, 0.0, 1.0);
        let shear = clamp(p_a.y, -1.0, 1.0);
        let roll = clamp(p_a.z, -1.0, 1.0);
        let collapse = clamp(p_a.w, 0.0, 1.0);
        let bits = clamp(round(p_b.x), 1.0, 8.0);
        let levels = clamp(round(p_b.y), 2.0, 64.0);
        let dy = uv.y - 0.5;
        let active_scale = max(1.0 - collapse * 0.92, 0.05);
        let v_c = select(uv.y, 0.5 + dy / active_scale, collapse > 0.0);
        let v_r = fract(v_c + roll * (u.time * 0.8 + 0.25));
        let band = gid.y / 6u;
        let t_bkt = u32(max(floor(u.time * 24.0), 0.0));
        let th = hash32(band, t_bkt, 1337u);
        var tx = 0.0;
        if (tear > 0.0 && th > 1.0 - tear * 0.65) {{
            tx = (hash32(band + 97u, t_bkt, 1337u) * 2.0 - 1.0) * tear * 0.35;
        }}
        let sx = shear * 0.20 * sin(uv.y * 12.0 + u.time * 5.0);
        uv = vec2<f32>(fract(uv.x + tx + sx), clamp(v_r, 0.0, 1.0));
        color = sample_src(uv, u.width, u.height);
        if (bits < 7.5) {{
            let st = exp2(bits) - 1.0;
            color = vec4<f32>(round(color.rgb * st) / st, color.a);
        }}
        if (levels < 63.5) {{
            let st = levels - 1.0;
            color = vec4<f32>(round(color.rgb * st) / st, color.a);
        }}
    }}
"#
                    ));
                }
                GraphNode::AnalogEncodeCorruptDecode { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: AnalogEncodeCorruptDecode (single-pass in-register approximation)
    {{
        let p_a = node_params[{p0}u];
        let p_b = node_params[{p1}u];
        let phase = radians(p_a.x) + clamp(p_a.y, 0.0, 1.0) * 0.85 * sin(f32(gid.y) * 0.08 + u.time * 2.5);
        let bleed = clamp(p_a.z, 0.0, 1.0);
        let fold = clamp(p_a.w, 0.0, 1.0);
        let fold_res = clamp(p_b.x, 0.0, 1.0);
        let loose = clamp(p_b.y, 0.0, 1.0);
        let split_uv = clamp(p_b.z, 0.0, 32.0) / w_f;
        let m = clamp(p_b.w, 0.0, 1.0);
        if (m > 0.0) {{
            let jitter = loose * sin(f32(gid.y) * 0.17 + u.time * 11.0) * 8.0 / w_f;
            let u_j = vec2<f32>(clamp(uv.x + jitter, 0.0, 1.0), uv.y);
            let r_s = sample_src(u_j + vec2<f32>(split_uv, 0.0), u.width, u.height).r;
            let g_s = sample_src(u_j, u.width, u.height).g;
            let b_s = sample_src(u_j - vec2<f32>(split_uv, 0.0), u.width, u.height).b;
            let rgb_in = vec3<f32>(r_s, g_s, b_s);
            let y_val = 0.299 * rgb_in.r + 0.587 * rgb_in.g + 0.114 * rgb_in.b;
            let i_raw = 0.5957 * rgb_in.r - 0.2744 * rgb_in.g - 0.3213 * rgb_in.b;
            let q_raw = 0.2115 * rgb_in.r - 0.5226 * rgb_in.g + 0.3111 * rgb_in.b;
            let nbr = sample_src(u_j - vec2<f32>(bleed * 2.0 / w_f, 0.0), u.width, u.height).rgb;
            let i_n = 0.5957 * nbr.r - 0.2744 * nbr.g - 0.3213 * nbr.b;
            let q_n = 0.2115 * nbr.r - 0.5226 * nbr.g + 0.3111 * nbr.b;
            let i_f = mix(i_raw, 0.5 * (i_raw + i_n), bleed);
            let q_f = mix(q_raw, 0.5 * (q_raw + q_n), bleed);
            let c_p = cos(phase);
            let s_p = sin(phase);
            var yc = y_val;
            var ic = i_f * c_p - q_f * s_p;
            var qc = i_f * s_p + q_f * c_p;
            if (fold > 0.0) {{
                let gain = 1.0 + fold_res * 3.5 + fold * 2.5;
                yc = mix(yc, graph_wavefold(yc, gain, fold_res) * 0.5 + 0.5, fold);
                ic = mix(ic, graph_wavefold(ic, gain, fold_res) * 0.6, fold);
                qc = mix(qc, graph_wavefold(qc, gain, fold_res) * 0.6, fold);
            }}
            let dec = vec3<f32>(
                yc + 0.9563 * ic + 0.6210 * qc,
                yc - 0.2721 * ic - 0.6474 * qc,
                yc - 1.1070 * ic + 1.7046 * qc,
            );
            color = vec4<f32>(mix(color.rgb, clamp(dec, vec3<f32>(0.0), vec3<f32>(1.0)), m), color.a);
        }}
    }}
"#
                    ));
                }
                GraphNode::PixelSortSpan { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: PixelSortSpan (single-shader bounded window rank approximation)
    {{
        let p_a = node_params[{p0}u];
        let p_b = node_params[{p1}u];
        let lo = min(clamp(p_a.x, 0.0, 1.0), clamp(p_a.y, 0.0, 1.0));
        let hi = max(clamp(p_a.x, 0.0, 1.0), clamp(p_a.y, 0.0, 1.0));
        let half_w = i32(clamp(p_a.z, 4.0, 64.0) * 0.25);
        let rev = p_a.w > 0.5;
        let m = clamp(p_b.x, 0.0, 1.0);
        let cur_l = luma709(color.rgb);
        if (m > 0.0 && cur_l >= lo && cur_l <= hi) {{
            var best_col = color;
            var best_l = cur_l;
            for (var k: i32 = -half_w; k <= half_w; k = k + 1) {{
                let su = vec2<f32>(clamp(uv.x + f32(k) / w_f, 0.0, 1.0), uv.y);
                let cand = sample_src(su, u.width, u.height);
                let cl = luma709(cand.rgb);
                if (cl >= lo && cl <= hi) {{
                    let better = select(cl < best_l, cl > best_l, rev);
                    if (better) {{
                        best_l = cl;
                        best_col = cand;
                    }}
                }}
            }}
            color = mix(color, best_col, m);
        }}
    }}
"#
                    ));
                }
                GraphNode::AddressScramble { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: AddressScramble
    {{
        let p_a = node_params[{p0}u];
        let p_b = node_params[{p1}u];
        let amt = clamp(p_a.x, 0.0, 1.0);
        let bs = max(u32(round(clamp(p_a.y, 2.0, 128.0))), 2u);
        let xor_m = u32(max(p_a.z, 0.0));
        let skew = clamp(i32(round(p_a.w)), -64, 64);
        let ch_shift = u32(max(p_b.x, 0.0)) % 4u;
        let seed = u32(max(p_b.y, 0.0));
        let cols = max((u.width + bs - 1u) / bs, 1u);
        let rows = max((u.height + bs - 1u) / bs, 1u);
        let total_b = max(cols * rows, 1u);
        let bx = gid.x / bs;
        let by = gid.y / bs;
        var sx = gid.x;
        var sy = gid.y;
        if (hash32(bx, by, seed) < amt) {{
            let dst_blk = ((by * cols + bx) ^ xor_m) % total_b;
            sx = ((dst_blk % cols) * bs + (gid.x % bs)) % u.width;
            sy = ((dst_blk / cols) * bs + (gid.y % bs)) % u.height;
        }}
        let total_px = i32(u.width * u.height);
        let raw_addr = i32(sy) * (i32(u.width) + skew) + i32(sx);
        let rem = raw_addr % total_px;
        let addr = u32(select(rem, rem + total_px, rem < 0));
        uv = (vec2<f32>(f32(addr % u.width), f32(addr / u.width)) + vec2<f32>(0.5)) / vec2<f32>(w_f, h_f);
        color = sample_src(uv, u.width, u.height);
        if (ch_shift == 1u) {{
            color = vec4<f32>(color.g, color.b, color.r, color.a);
        }} else if (ch_shift == 2u) {{
            color = vec4<f32>(color.b, color.r, color.g, color.a);
        }} else if (ch_shift == 3u) {{
            color = vec4<f32>(color.b, color.g, color.r, color.a);
        }}
    }}
"#
                    ));
                }
                GraphNode::LiquidChrome { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: LiquidChrome
    {{
        let sc = max(node_params[{p0}u].x, 0.5);
        let spd = node_params[{p0}u].y;
        let m = clamp(node_params[{p0}u].z, 0.0, 1.0);
        if (m > 0.0) {{
            let t = u.time * spd;
            let p = uv * sc;
            let q = vec2<f32>(
                sin(p.y * 1.7 + t) + cos(p.x * 1.3 - t * 0.7),
                cos(p.x * 1.9 + t * 0.8) - sin(p.y * 1.5 + t * 0.6),
            );
            let w = p + q * 0.45;
            let gx = cos(w.x * 2.3 + cos(w.y * 2.1 + t)) * 2.3;
            let gy = -sin(w.y * 2.7 - sin(w.x * 1.9 - t)) * 2.7;
            let n = normalize(vec3<f32>(gx, gy, 1.25));
            let light = normalize(vec3<f32>(cos(t * 0.5) * 0.6, sin(t * 0.4) * 0.6, 0.85));
            let spec = pow(max(dot(n, light), 0.0), 8.0);
            let env = 0.5 + 0.5 * sin((n.x * 2.5 + n.y * 2.1 + t * 0.35) * 3.14159265);
            let irid = 0.5 + 0.5 * cos(vec3<f32>(0.0, 2.094, 4.188) + env * 4.0 + n.x * 2.0);
            let chrome = clamp(vec3<f32>(env * 0.82 + spec * 0.75) * mix(vec3<f32>(0.92, 0.96, 1.0), irid, 0.35), vec3<f32>(0.0), vec3<f32>(1.0));
            color = vec4<f32>(mix(color.rgb, chrome, m), color.a);
        }}
    }}
"#
                    ));
                }
                GraphNode::Caustics { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: Caustics
    {{
        let sc = max(node_params[{p0}u].x, 0.5);
        let inten = max(node_params[{p0}u].y, 0.0);
        let m = clamp(node_params[{p0}u].z, 0.0, 1.0);
        if (m > 0.0) {{
            var p = uv * sc * 6.2831853;
            var acc = 0.0;
            for (var k: i32 = 0; k < 4; k = k + 1) {{
                let t_k = u.time * (0.65 + f32(k) * 0.17);
                p = p + vec2<f32>(
                    cos(t_k - p.x) + sin(t_k + p.y),
                    sin(t_k - p.y) + cos(t_k + p.x),
                ) * 0.45;
                let wave = vec2<f32>(sin(p.x + t_k), cos(p.y - t_k));
                acc = acc + 1.0 / (0.18 + length(wave) * 1.65);
            }}
            let caus = pow(clamp((acc * 0.25 - 0.55) * 0.65 * inten, 0.0, 1.5), 2.0);
            let caus_rgb = vec3<f32>(0.12, 0.72, 1.0) * caus + vec3<f32>(0.95, 0.98, 1.0) * (caus * caus * 0.55);
            let blended = clamp(color.rgb + caus_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            color = vec4<f32>(mix(color.rgb, blended, m), color.a);
        }}
    }}
"#
                    ));
                }
                GraphNode::Hologram { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: Hologram
    {{
        let scans = max(node_params[{p0}u].x, 1.0);
        let sh = node_params[{p0}u].y;
        let m = clamp(node_params[{p0}u].z, 0.0, 1.0);
        if (m > 0.0) {{
            let band = u32(max(floor(uv.y * 24.0), 0.0));
            let t_b = u32(max(floor(u.time * 12.0), 0.0));
            let jitter = (hash32(band, t_b, 9001u) - 0.5) * sh * 0.06;
            let uv_h = vec2<f32>(fract(uv.x + jitter), uv.y);
            let sep = sh * 0.012;
            let r_h = sample_src(uv_h + vec2<f32>(sep, 0.0), u.width, u.height).r;
            let g_h = sample_src(uv_h, u.width, u.height).g;
            let b_h = sample_src(uv_h - vec2<f32>(sep, 0.0), u.width, u.height).b;
            let sampled_h = vec3<f32>(r_h, g_h, b_h);
            let y_h = luma709(sampled_h);
            let sl = 0.65 + 0.35 * sin(uv.y * scans * 6.2831853 - u.time * 6.0);
            let irid = 0.5 + 0.5 * cos(vec3<f32>(0.0, 2.094, 4.188) + uv.y * 5.0 + u.time * 2.0 + y_h * 3.14159265);
            let holo = clamp((sampled_h * 0.55 + vec3<f32>(0.15, 0.85, 1.0) * y_h * 0.65 + irid * 0.25) * sl, vec3<f32>(0.0), vec3<f32>(1.0));
            color = vec4<f32>(mix(color.rgb, holo, m), color.a);
        }}
    }}
"#
                    ));
                }
                GraphNode::PrismaticShatter { .. } => {
                    s.push_str(&format!(
                        r#"
    // Node {i}: PrismaticShatter
    {{
        let cell_n = max(node_params[{p0}u].x, 1.0);
        let disp = node_params[{p0}u].y;
        let m = clamp(node_params[{p0}u].z, 0.0, 1.0);
        if (m > 0.0) {{
            let gv = uv * cell_n;
            let base_c = vec2<i32>(i32(floor(gv.x)), i32(floor(gv.y)));
            let frac_c = fract(gv);
            var d1 = 10.0;
            var d2 = 10.0;
            var best_vec = vec2<f32>(0.0, 0.0);
            for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {{
                for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {{
                    let cx = u32(max(base_c.x + ox + 1024, 0));
                    let cy = u32(max(base_c.y + oy + 1024, 0));
                    let rx = hash32(cx, cy, 31337u);
                    let ry = hash32(cx, cy, 65537u);
                    let fp = vec2<f32>(
                        0.5 + 0.42 * sin(u.time * 0.9 + rx * 6.2831853),
                        0.5 + 0.42 * cos(u.time * 0.8 + ry * 6.2831853),
                    );
                    let diff = vec2<f32>(f32(ox), f32(oy)) + fp - frac_c;
                    let dist = length(diff);
                    if (dist < d1) {{
                        d2 = d1;
                        d1 = dist;
                        best_vec = diff;
                    }} else if (dist < d2) {{
                        d2 = dist;
                    }}
                }}
            }}
            let refract_uv = best_vec * disp * 0.08;
            let r_p = sample_src(uv + refract_uv * 1.25, u.width, u.height).r;
            let g_p = sample_src(uv + refract_uv, u.width, u.height).g;
            let b_p = sample_src(uv + refract_uv * 0.75, u.width, u.height).b;
            let edge = 1.0 - smoothstep(0.0, 0.08, d2 - d1);
            let glint = (0.5 + 0.5 * cos(vec3<f32>(0.0, 2.094, 4.188) + (best_vec.x + best_vec.y) * 6.0)) * edge * 0.6;
            let shattered = clamp(vec3<f32>(r_p, g_p, b_p) + glint, vec3<f32>(0.0), vec3<f32>(1.0));
            color = vec4<f32>(mix(color.rgb, shattered, m), color.a);
        }}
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

    #[test]
    fn effect_graph_compiles_and_executes_analog_and_glitch_nodes_10_to_14() {
        let g1 = EffectGraph::with_nodes(vec![
            GraphNode::VideoInterlace { line_height: 2.0, comb_amount: 0.6, scanline_skip: 0.1, mix: 1.0 },
            GraphNode::LineSyncDisrupt {
                hsync_tear: 0.3,
                hsync_shear: 0.1,
                vsync_roll: 0.2,
                frame_collapse: 0.0,
                bit_crush_bits: 5.0,
                posterize_levels: 16.0,
            },
            GraphNode::AnalogEncodeCorruptDecode {
                burst_phase_deg: 25.0,
                hue_drift: 0.2,
                chroma_bleed: 0.4,
                voltage_fold: 0.25,
                fold_resonance: 0.4,
                loose_sync: 0.2,
                rgb_split_px: 2.0,
                mix: 1.0,
            },
            GraphNode::PixelSortSpan {
                threshold_low: 0.15,
                threshold_high: 0.85,
                max_span_px: 32.0,
                reverse: 0.0,
                mix: 1.0,
            },
            GraphNode::AddressScramble {
                scramble_amount: 0.4,
                block_size: 8.0,
                xor_mask: 27.0,
                stride_skew: 4.0,
                channel_shift: 1.0,
                seed: 42.0,
            },
        ]);
        let g2 = EffectGraph::with_nodes(vec![
            GraphNode::VideoInterlace { line_height: 4.0, comb_amount: 0.1, scanline_skip: 0.0, mix: 0.5 },
            GraphNode::LineSyncDisrupt {
                hsync_tear: 0.1,
                hsync_shear: 0.0,
                vsync_roll: 0.0,
                frame_collapse: 0.0,
                bit_crush_bits: 8.0,
                posterize_levels: 64.0,
            },
            GraphNode::AnalogEncodeCorruptDecode {
                burst_phase_deg: 0.0,
                hue_drift: 0.0,
                chroma_bleed: 0.1,
                voltage_fold: 0.0,
                fold_resonance: 0.0,
                loose_sync: 0.0,
                rgb_split_px: 0.0,
                mix: 1.0,
            },
            GraphNode::PixelSortSpan {
                threshold_low: 0.2,
                threshold_high: 0.8,
                max_span_px: 16.0,
                reverse: 1.0,
                mix: 0.8,
            },
            GraphNode::AddressScramble {
                scramble_amount: 0.2,
                block_size: 16.0,
                xor_mask: 5.0,
                stride_skew: 0.0,
                channel_shift: 0.0,
                seed: 9.0,
            },
        ]);
        assert_eq!(g1.graph_hash(), g2.graph_hash(), "tags 10..=14 must preserve topology hash invariance");
        assert_eq!(g1.pack_params().len(), 10, "each node must still pack into 2 vec4<f32>s");
        let wgsl = g1.compile_wgsl();
        assert_eq!(wgsl.matches("@compute @workgroup_size(8, 8, 1)").count(), 1);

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
                src.push(if (x / 4) % 2 == 0 { 220 } else { 40 });
                src.push(255);
            }
        }
        let out = comp
            .execute_effect_graph(&src, w, h, 0.5, &g1)
            .expect("nodes 10..=14 fused graph must compile and run on hardware GPU");
        assert_eq!(out.len(), src.len());
        assert_ne!(out, src, "nodes 10..=14 must transform the input frame");
    }

    #[test]
    fn effect_graph_compiles_and_executes_gleech_procedural_nodes_15_to_18() {
        let g1 = EffectGraph::with_nodes(vec![
            GraphNode::LiquidChrome { scale: 4.0, speed: 1.2, mix: 0.75 },
            GraphNode::Caustics { scale: 3.0, intensity: 1.4, mix: 0.65 },
            GraphNode::Hologram { scanlines: 32.0, shift: 1.0, mix: 0.6 },
            GraphNode::PrismaticShatter { cells: 6.0, dispersion: 1.2, mix: 0.8 },
        ]);
        let g2 = EffectGraph::with_nodes(vec![
            GraphNode::LiquidChrome { scale: 8.0, speed: 0.5, mix: 0.5 },
            GraphNode::Caustics { scale: 5.0, intensity: 0.8, mix: 0.4 },
            GraphNode::Hologram { scanlines: 16.0, shift: 0.2, mix: 0.5 },
            GraphNode::PrismaticShatter { cells: 10.0, dispersion: 0.5, mix: 0.5 },
        ]);
        assert_eq!(
            g1.graph_hash(),
            g2.graph_hash(),
            "tags 15..=18 must preserve topology hash invariance"
        );
        assert_eq!(
            g1.pack_params().len(),
            8,
            "4 GLEECH nodes must pack into 8 vec4<f32>s"
        );
        let wgsl = g1.compile_wgsl();
        assert_eq!(wgsl.matches("@compute @workgroup_size(8, 8, 1)").count(), 1);
        assert!(wgsl.contains("LiquidChrome"));
        assert!(wgsl.contains("Caustics"));
        assert!(wgsl.contains("Hologram"));
        assert!(wgsl.contains("PrismaticShatter"));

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
                src.push(110);
                src.push(255);
            }
        }

        // Execute each of the 4 nodes individually on GPU and confirm non-trivial output
        let singles = [
            ("LiquidChrome", GraphNode::LiquidChrome { scale: 4.0, speed: 1.0, mix: 1.0 }),
            ("Caustics", GraphNode::Caustics { scale: 3.0, intensity: 1.5, mix: 1.0 }),
            ("Hologram", GraphNode::Hologram { scanlines: 24.0, shift: 1.0, mix: 1.0 }),
            ("PrismaticShatter", GraphNode::PrismaticShatter { cells: 5.0, dispersion: 1.5, mix: 1.0 }),
        ];
        for (name, node) in singles {
            let single_g = EffectGraph::with_nodes(vec![node]);
            let single_out = comp
                .execute_effect_graph(&src, w, h, 1.25, &single_g)
                .unwrap_or_else(|e| panic!("{name} failed on GPU: {e}"));
            assert_eq!(single_out.len(), src.len(), "{name} output size");
            assert_ne!(single_out, src, "{name} must visibly transform the frame");
        }

        // Execute all 4 fused in a single compute pass
        let fused_out = comp
            .execute_effect_graph(&src, w, h, 1.25, &g1)
            .expect("all 4 GLEECH procedural nodes fused must execute on GPU");
        assert_eq!(fused_out.len(), src.len());
        assert_ne!(fused_out, src);
    }
}
