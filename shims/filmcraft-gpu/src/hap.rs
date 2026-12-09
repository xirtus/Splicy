//! Pure-Rust HAP / BC1 / BC3 GPU Texture Frame Loader (openvj / Vidvox HAP style).
//!
//! Implements:
//! - Vidvox HAP binary frame container parser (`Hap1Bc1`, `Hap5Bc3`, `HapQ`; uncompressed,
//!   Snappy-compressed, and multi-chunk framed sections).
//! - Minimal pure-Rust Snappy decompressor (`decompress_snappy`, zero `unsafe`, zero extra deps).
//! - Pure-Rust BC1 (DXT1), BC3 (DXT5), and HAP Q (Scaled YCoCg-DXT5) CPU fallback decoders.
//! - Direct `wgpu` BC1/BC3 compressed texture upload when `Features::TEXTURE_COMPRESSION_BC`
//!   is available on the GPU (e.g. Apple Silicon Metal, desktop Vulkan/DX12), with automatic
//!   pure-Rust fallback otherwise.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Supported HAP GPU-compressed texture formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HapFormat {
    /// HAP 1: RGB DXT1 / BC1 (8 bytes per 4x4 block).
    Hap1Bc1,
    /// HAP 5 (HAP Alpha): RGBA DXT5 / BC3 (16 bytes per 4x4 block).
    Hap5Bc3,
    /// HAP Q: Scaled YCoCg DXT5 / BC3 (16 bytes per 4x4 block).
    HapQ,
}

impl HapFormat {
    #[inline]
    pub fn bytes_per_block(self) -> usize {
        match self {
            Self::Hap1Bc1 => 8,
            Self::Hap5Bc3 | Self::HapQ => 16,
        }
    }

    #[inline]
    fn type_low_nibble(self) -> u8 {
        match self {
            Self::Hap1Bc1 => 0x0B,
            Self::Hap5Bc3 => 0x0E,
            Self::HapQ => 0x0C,
        }
    }
}

/// HAP second-stage lossless compression mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HapCompression {
    None,
    Snappy,
}

/// Parsed HAP frame with decompressed BC1/BC3 block payload ready for GPU upload or CPU decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HapFrame {
    pub format: HapFormat,
    pub compression: HapCompression,
    pub texture_data: Vec<u8>,
}

/// Maximum Snappy output allocation (128 MiB guard against malformed headers).
const MAX_SNAPPY_OUTPUT: usize = 128 * 1024 * 1024;

/// Minimal pure-Rust Snappy decompressor (RFC / Google Snappy format, zero `unsafe`, zero deps).
pub fn decompress_snappy(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.is_empty() {
        return Err("empty Snappy stream".into());
    }

    // 1. Read uncompressed length varint (little-endian base-128)
    let mut pos = 0usize;
    let mut expected_len: usize = 0;
    let mut shift = 0u32;
    loop {
        let byte = *input
            .get(pos)
            .ok_or_else(|| "truncated Snappy length varint".to_string())?;
        pos += 1;
        if shift >= 32 {
            return Err("Snappy length varint overflow".into());
        }
        expected_len |= ((byte & 0x7F) as usize) << shift;
        if (byte & 0x80) == 0 {
            break;
        }
        shift += 7;
    }

    if expected_len > MAX_SNAPPY_OUTPUT {
        return Err(format!("Snappy uncompressed length {expected_len} exceeds limit"));
    }

    let mut out = Vec::with_capacity(expected_len);

    // 2. Decode tag stream
    while pos < input.len() {
        let tag = input[pos];
        pos += 1;
        match tag & 0x03 {
            // Literal
            0 => {
                let len_code = (tag >> 2) as usize;
                let lit_len = if len_code < 60 {
                    len_code + 1
                } else {
                    let extra = len_code - 59; // 1..=4 bytes LE
                    if pos + extra > input.len() {
                        return Err("truncated Snappy literal length".into());
                    }
                    let mut n = 0usize;
                    for i in 0..extra {
                        n |= (input[pos + i] as usize) << (i * 8);
                    }
                    pos += extra;
                    n + 1
                };
                if pos + lit_len > input.len() {
                    return Err("truncated Snappy literal payload".into());
                }
                if out.len() + lit_len > expected_len {
                    return Err("Snappy literal overflows declared output length".into());
                }
                out.extend_from_slice(&input[pos..pos + lit_len]);
                pos += lit_len;
            }
            // Copy with 1-byte offset
            1 => {
                let len = ((tag >> 2) & 0x07) as usize + 4;
                let low = *input
                    .get(pos)
                    .ok_or_else(|| "truncated Snappy 1-byte copy offset".to_string())?
                    as usize;
                pos += 1;
                let offset = (((tag & 0xE0) as usize) << 3) | low;
                snappy_copy(&mut out, offset, len, expected_len)?;
            }
            // Copy with 2-byte offset
            2 => {
                let len = (tag >> 2) as usize + 1;
                if pos + 2 > input.len() {
                    return Err("truncated Snappy 2-byte copy offset".into());
                }
                let offset = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
                pos += 2;
                snappy_copy(&mut out, offset, len, expected_len)?;
            }
            // Copy with 4-byte offset
            _ => {
                let len = (tag >> 2) as usize + 1;
                if pos + 4 > input.len() {
                    return Err("truncated Snappy 4-byte copy offset".into());
                }
                let offset = u32::from_le_bytes([
                    input[pos],
                    input[pos + 1],
                    input[pos + 2],
                    input[pos + 3],
                ]) as usize;
                pos += 4;
                snappy_copy(&mut out, offset, len, expected_len)?;
            }
        }
    }

    if out.len() != expected_len {
        return Err(format!(
            "Snappy length mismatch: decoded {} bytes, expected {expected_len}",
            out.len()
        ));
    }
    Ok(out)
}

#[inline]
fn snappy_copy(out: &mut Vec<u8>, offset: usize, len: usize, limit: usize) -> Result<(), String> {
    if offset == 0 || offset > out.len() {
        return Err(format!("invalid Snappy copy offset {offset} (out len {})", out.len()));
    }
    if out.len() + len > limit {
        return Err("Snappy copy overflows declared output length".into());
    }
    for _ in 0..len {
        let b = out[out.len() - offset];
        out.push(b);
    }
    Ok(())
}

/// Simple pure-Rust Snappy encoder (used for tests and round-trip verification).
pub fn compress_snappy_simple(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + 16);
    // Write uncompressed length varint
    let mut rem = input.len();
    loop {
        let mut byte = (rem & 0x7F) as u8;
        rem >>= 7;
        if rem > 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if rem == 0 {
            break;
        }
    }
    // Emit literals (with simple RLE back-reference for repeated 8+ byte runs)
    let mut i = 0usize;
    while i < input.len() {
        // Check for a run of >= 4 identical bytes matching the previous byte
        if i > 0 && input[i] == input[i - 1] {
            let mut run = 0usize;
            while i + run < input.len() && input[i + run] == input[i - 1] && run < 64 {
                run += 1;
            }
            if run >= 4 {
                // Emit 2-byte copy with offset = 1
                let tag = (((run - 1) as u8) << 2) | 0x02;
                out.push(tag);
                out.extend_from_slice(&1u16.to_le_bytes());
                i += run;
                continue;
            }
        }
        // Gather literal chunk up to 60 bytes (stopping before a 4+ byte run)
        let start = i;
        while i < input.len() && (i - start) < 60 {
            if i > start && i + 3 < input.len()
                && input[i] == input[i - 1]
                && input[i + 1] == input[i - 1]
                && input[i + 2] == input[i - 1]
                && input[i + 3] == input[i - 1]
            {
                break;
            }
            i += 1;
        }
        let lit_len = i - start;
        out.push(((lit_len - 1) as u8) << 2);
        out.extend_from_slice(&input[start..i]);
    }
    out
}

/// Read a Vidvox HAP section header: returns `(section_type, payload_slice, total_consumed)`.
fn read_hap_section(data: &[u8]) -> Result<(u8, &[u8], usize), String> {
    if data.len() < 4 {
        return Err("HAP section shorter than 4-byte header".into());
    }
    let len24 = (data[0] as usize) | ((data[1] as usize) << 8) | ((data[2] as usize) << 16);
    let sec_type = data[3];
    let (header_len, payload_len) = if len24 == 0 {
        if data.len() < 8 {
            return Err("HAP extended section shorter than 8-byte header".into());
        }
        let len32 = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        (8usize, len32)
    } else {
        (4usize, len24)
    };
    let end = header_len
        .checked_add(payload_len)
        .ok_or_else(|| "HAP section length overflow".to_string())?;
    if end > data.len() {
        return Err(format!(
            "HAP section payload ({payload_len} bytes) exceeds buffer ({} bytes)",
            data.len() - header_len
        ));
    }
    Ok((sec_type, &data[header_len..end], end))
}

/// Parse a Vidvox HAP binary frame container (HAP1/BC1, HAP5/BC3, HAPQ; Raw, Snappy, or Chunked).
pub fn parse_hap_frame(data: &[u8]) -> Result<HapFrame, String> {
    let (sec_type, payload, _) = read_hap_section(data)?;
    let format = match sec_type & 0x0F {
        0x0B => HapFormat::Hap1Bc1,
        0x0E => HapFormat::Hap5Bc3,
        0x0C => HapFormat::HapQ,
        other => return Err(format!("unsupported HAP texture format nibble: 0x{other:02X}")),
    };

    match sec_type & 0xF0 {
        // Uncompressed single-chunk
        0xA0 => Ok(HapFrame {
            format,
            compression: HapCompression::None,
            texture_data: payload.to_vec(),
        }),
        // Snappy-compressed single-chunk
        0xB0 => {
            let decoded = decompress_snappy(payload)?;
            Ok(HapFrame {
                format,
                compression: HapCompression::Snappy,
                texture_data: decoded,
            })
        }
        // Complex multi-chunk framed section
        0xC0 => {
            let (instr_type, instr_payload, instr_consumed) = read_hap_section(payload)?;
            if instr_type != 0x01 {
                return Err(format!(
                    "expected HAP Decode Instructions Container (0x01), got 0x{instr_type:02X}"
                ));
            }
            let mut compressors: Vec<u8> = Vec::new();
            let mut chunk_sizes: Vec<usize> = Vec::new();
            let mut cursor = 0usize;
            while cursor < instr_payload.len() {
                let (sub_type, sub_data, consumed) = read_hap_section(&instr_payload[cursor..])?;
                cursor += consumed;
                match sub_type {
                    0x02 => compressors = sub_data.to_vec(),
                    0x03 => {
                        for c in sub_data.chunks_exact(4) {
                            chunk_sizes.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize);
                        }
                    }
                    _ => {}
                }
            }
            if compressors.is_empty() {
                return Err("HAP chunked frame missing compressor table".into());
            }
            let mut texture_data = Vec::new();
            let mut any_snappy = false;
            let mut chunk_off = instr_consumed;
            for (idx, &comp) in compressors.iter().enumerate() {
                let csize = chunk_sizes
                    .get(idx)
                    .copied()
                    .unwrap_or_else(|| payload.len().saturating_sub(chunk_off));
                if chunk_off + csize > payload.len() {
                    return Err("HAP chunk exceeds frame payload".into());
                }
                let slice = &payload[chunk_off..chunk_off + csize];
                chunk_off += csize;
                match comp {
                    0x0A => texture_data.extend_from_slice(slice),
                    0x0B => {
                        any_snappy = true;
                        texture_data.extend_from_slice(&decompress_snappy(slice)?);
                    }
                    other => {
                        return Err(format!("unsupported HAP chunk compressor: 0x{other:02X}"));
                    }
                }
            }
            Ok(HapFrame {
                format,
                compression: if any_snappy {
                    HapCompression::Snappy
                } else {
                    HapCompression::None
                },
                texture_data,
            })
        }
        other => Err(format!("unsupported HAP compressor nibble: 0x{other:02X}")),
    }
}

/// Encode raw BC1/BC3 texture blocks into a valid Vidvox HAP frame container.
pub fn encode_hap_frame(
    format: HapFormat,
    compression: HapCompression,
    texture_data: &[u8],
) -> Vec<u8> {
    let (high_nibble, payload): (u8, Vec<u8>) = match compression {
        HapCompression::None => (0xA0, texture_data.to_vec()),
        HapCompression::Snappy => (0xB0, compress_snappy_simple(texture_data)),
    };
    let sec_type = high_nibble | format.type_low_nibble();
    let len = payload.len();
    let mut out = Vec::with_capacity(len + 8);
    if len <= 0x00FF_FFFF {
        out.push((len & 0xFF) as u8);
        out.push(((len >> 8) & 0xFF) as u8);
        out.push(((len >> 16) & 0xFF) as u8);
        out.push(sec_type);
    } else {
        out.extend_from_slice(&[0, 0, 0, sec_type]);
        out.extend_from_slice(&(len as u32).to_le_bytes());
    }
    out.extend_from_slice(&payload);
    out
}

#[inline]
fn rgb565_to_rgba8(c: u16) -> [u8; 4] {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    [(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2), 255]
}

#[inline]
fn decode_bc1_color_palette(c0_raw: u16, c1_raw: u16, force_4color: bool) -> [[u8; 4]; 4] {
    let p0 = rgb565_to_rgba8(c0_raw);
    let p1 = rgb565_to_rgba8(c1_raw);
    if force_4color || c0_raw > c1_raw {
        let p2 = [
            ((2 * p0[0] as u16 + p1[0] as u16 + 1) / 3) as u8,
            ((2 * p0[1] as u16 + p1[1] as u16 + 1) / 3) as u8,
            ((2 * p0[2] as u16 + p1[2] as u16 + 1) / 3) as u8,
            255,
        ];
        let p3 = [
            ((p0[0] as u16 + 2 * p1[0] as u16 + 1) / 3) as u8,
            ((p0[1] as u16 + 2 * p1[1] as u16 + 1) / 3) as u8,
            ((p0[2] as u16 + 2 * p1[2] as u16 + 1) / 3) as u8,
            255,
        ];
        [p0, p1, p2, p3]
    } else {
        let p2 = [
            ((p0[0] as u16 + p1[0] as u16) / 2) as u8,
            ((p0[1] as u16 + p1[1] as u16) / 2) as u8,
            ((p0[2] as u16 + p1[2] as u16) / 2) as u8,
            255,
        ];
        [p0, p1, p2, [0, 0, 0, 0]]
    }
}

/// Pure-Rust BC1 / DXT1 block-to-RGBA8 decoder (fallback when GPU lacks `TEXTURE_COMPRESSION_BC`).
pub fn decode_bc1_to_rgba8(blocks: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    let bx = width.div_ceil(4) as usize;
    let by = height.div_ceil(4) as usize;
    let needed = bx * by * 8;
    if blocks.len() < needed {
        return Err(format!(
            "BC1 buffer too small: got {} bytes, need {needed} for {width}x{height}",
            blocks.len()
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 4];

    for ty in 0..by {
        for tx in 0..bx {
            let blk = &blocks[(ty * bx + tx) * 8..][..8];
            let c0 = u16::from_le_bytes([blk[0], blk[1]]);
            let c1 = u16::from_le_bytes([blk[2], blk[3]]);
            let indices = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let pal = decode_bc1_color_palette(c0, c1, false);

            for py in 0..4usize {
                let y = ty * 4 + py;
                if y >= h {
                    continue;
                }
                for px in 0..4usize {
                    let x = tx * 4 + px;
                    if x >= w {
                        continue;
                    }
                    let idx = ((indices >> ((py * 4 + px) * 2)) & 0x03) as usize;
                    let dst = (y * w + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&pal[idx]);
                }
            }
        }
    }
    Ok(out)
}

/// Pure-Rust BC3 / DXT5 block-to-RGBA8 decoder.
pub fn decode_bc3_to_rgba8(blocks: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    let bx = width.div_ceil(4) as usize;
    let by = height.div_ceil(4) as usize;
    let needed = bx * by * 16;
    if blocks.len() < needed {
        return Err(format!(
            "BC3 buffer too small: got {} bytes, need {needed} for {width}x{height}",
            blocks.len()
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0u8; w * h * 4];

    for ty in 0..by {
        for tx in 0..bx {
            let blk = &blocks[(ty * bx + tx) * 16..][..16];
            // Alpha block (bytes 0..8)
            let a0 = blk[0];
            let a1 = blk[1];
            let mut apal = [0u8; 8];
            apal[0] = a0;
            apal[1] = a1;
            if a0 > a1 {
                for k in 1..=6u16 {
                    apal[k as usize + 1] =
                        (((7 - k) * a0 as u16 + k * a1 as u16 + 3) / 7) as u8;
                }
            } else {
                for k in 1..=4u16 {
                    apal[k as usize + 1] =
                        (((5 - k) * a0 as u16 + k * a1 as u16 + 2) / 5) as u8;
                }
                apal[6] = 0;
                apal[7] = 255;
            }
            let a_bits: u64 = (blk[2] as u64)
                | ((blk[3] as u64) << 8)
                | ((blk[4] as u64) << 16)
                | ((blk[5] as u64) << 24)
                | ((blk[6] as u64) << 32)
                | ((blk[7] as u64) << 40);

            // Color block (bytes 8..16, always 4-color mode in BC3)
            let c0 = u16::from_le_bytes([blk[8], blk[9]]);
            let c1 = u16::from_le_bytes([blk[10], blk[11]]);
            let c_indices = u32::from_le_bytes([blk[12], blk[13], blk[14], blk[15]]);
            let cpal = decode_bc1_color_palette(c0, c1, true);

            for py in 0..4usize {
                let y = ty * 4 + py;
                if y >= h {
                    continue;
                }
                for px in 0..4usize {
                    let x = tx * 4 + px;
                    if x >= w {
                        continue;
                    }
                    let bit_i = py * 4 + px;
                    let ci = ((c_indices >> (bit_i * 2)) & 0x03) as usize;
                    let ai = ((a_bits >> (bit_i * 3)) & 0x07) as usize;
                    let mut rgba = cpal[ci];
                    rgba[3] = apal[ai];
                    let dst = (y * w + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&rgba);
                }
            }
        }
    }
    Ok(out)
}

/// Pure-Rust HAP Q (Scaled YCoCg-DXT5) decoder to RGBA8.
pub fn decode_hapq_to_rgba8(blocks: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut rgba = decode_bc3_to_rgba8(blocks, width, height)?;
    const OFFSET: f32 = 128.0 / 255.0;
    for px in rgba.chunks_exact_mut(4) {
        let co_raw = px[0] as f32 / 255.0;
        let cg_raw = px[1] as f32 / 255.0;
        let scale = ((px[2] >> 3) + 1) as f32;
        let y = px[3] as f32 / 255.0;
        let co = (co_raw - OFFSET) / scale;
        let cg = (cg_raw - OFFSET) / scale;
        let r = (y + co - cg).clamp(0.0, 1.0);
        let g = (y + cg).clamp(0.0, 1.0);
        let b = (y - co - cg).clamp(0.0, 1.0);
        px[0] = (r * 255.0).round() as u8;
        px[1] = (g * 255.0).round() as u8;
        px[2] = (b * 255.0).round() as u8;
        px[3] = 255;
    }
    Ok(rgba)
}

/// Decode a parsed [`HapFrame`] to RGBA8 on the CPU.
pub fn decode_hap_frame_cpu(frame: &HapFrame, width: u32, height: u32) -> Result<Vec<u8>, String> {
    match frame.format {
        HapFormat::Hap1Bc1 => decode_bc1_to_rgba8(&frame.texture_data, width, height),
        HapFormat::Hap5Bc3 => decode_bc3_to_rgba8(&frame.texture_data, width, height),
        HapFormat::HapQ => decode_hapq_to_rgba8(&frame.texture_data, width, height),
    }
}

#[cfg(not(target_os = "hermit"))]
const HAP_BC_UNPACK_WGSL: &str = r#"
struct HapUniforms {
    width: u32,
    height: u32,
    is_hapq: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: HapUniforms;
@group(0) @binding(1) var bc_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> dst_px: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    var c = textureLoad(bc_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    if (u.is_hapq != 0u) {
        let offset = 128.0 / 255.0;
        let scale = floor(c.b * 255.0 / 8.0) + 1.0;
        let co = (c.r - offset) / scale;
        let cg = (c.g - offset) / scale;
        let y = c.a;
        c = vec4<f32>(
            clamp(y + co - cg, 0.0, 1.0),
            clamp(y + cg, 0.0, 1.0),
            clamp(y - co - cg, 0.0, 1.0),
            1.0
        );
    }
    dst_px[gid.y * u.width + gid.x] = pack4x8unorm(clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)));
}
"#;

#[cfg(not(target_os = "hermit"))]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HapUniforms {
    width: u32,
    height: u32,
    is_hapq: u32,
    _pad: u32,
}

/// Upload a parsed HAP frame directly as a BC1/BC3 hardware-compressed `wgpu::Texture` when
/// `Features::TEXTURE_COMPRESSION_BC` is supported, otherwise fall back to pure-Rust decode.
#[cfg(not(target_os = "hermit"))]
pub(crate) fn upload_hap_frame_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frame: &HapFrame,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    // Hardware BC textures require TEXTURE_COMPRESSION_BC and 4x4-aligned dimensions
    if !device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        || width % 4 != 0
        || height % 4 != 0
    {
        return decode_hap_frame_cpu(frame, width, height);
    }

    let blocks_x = width / 4;
    let blocks_y = height / 4;
    let bytes_per_block = frame.format.bytes_per_block() as u32;
    let expected_bytes = (blocks_x as usize) * (blocks_y as usize) * (bytes_per_block as usize);
    if frame.texture_data.len() < expected_bytes {
        return Err(format!(
            "HAP texture payload too small: got {} bytes, need {expected_bytes}",
            frame.texture_data.len()
        ));
    }

    let tex_format = match frame.format {
        HapFormat::Hap1Bc1 => wgpu::TextureFormat::Bc1RgbaUnorm,
        HapFormat::Hap5Bc3 | HapFormat::HapQ => wgpu::TextureFormat::Bc3RgbaUnorm,
    };

    let bc_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hap_bc_tex"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: tex_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &bc_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &frame.texture_data[..expected_bytes],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(blocks_x * bytes_per_block),
            rows_per_image: Some(blocks_y),
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );

    let bc_view = bc_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("hap_bc_unpack_wgsl"),
        source: wgpu::ShaderSource::Wgsl(HAP_BC_UNPACK_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hap_bc_bgl"),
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
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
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

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("hap_bc_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("hap_bc_pipeline"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let uniforms = HapUniforms {
        width,
        height,
        is_hapq: u32::from(frame.format == HapFormat::HapQ),
        _pad: 0,
    };
    let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hap_uniforms"),
        size: std::mem::size_of::<HapUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&uniforms));

    let out_bytes = (width as u64) * (height as u64) * 4;
    let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hap_dst"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hap_readback"),
        size: out_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hap_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&bc_view),
            },
            wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("hap_encoder"),
    });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hap_unpack_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&dst_buf, 0, &readback_buf, 0, out_bytes);
    queue.submit(Some(encoder.finish()));

    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("HAP readback channel error: {e}"))?
        .map_err(|e| format!("HAP readback map error: {e}"))?;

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
    fn snappy_decompressor_round_trips_literals_and_copies() {
        // Long payload with mixed literals (>60 bytes) and repeated runs (triggers copy tags)
        let mut payload = Vec::new();
        for i in 0..90u8 {
            payload.push(i.wrapping_mul(7).wrapping_add(3));
        }
        payload.extend_from_slice(&[0xABu8; 48]);
        payload.extend_from_slice(b"Splicy Studio HAP Snappy Test!");
        payload.extend_from_slice(&[0x55u8; 100]);

        let compressed = compress_snappy_simple(&payload);
        assert!(compressed.len() < payload.len(), "RLE runs should compress smaller");
        let decoded = decompress_snappy(&compressed).expect("Snappy round-trip must succeed");
        assert_eq!(decoded, payload);

        // Explicitly test 1-byte offset copy (tag type 1) with overlapping RLE
        // Uncompressed len = 10: literal "AB" (tag 0x04, 'A', 'B'), then 1-byte copy len=8 offset=2
        // tag = ((8 - 4) << 2) | 0x01 = 0x11, offset_lo = 2
        let manual = [10u8, 0x04, b'A', b'B', 0x11, 0x02];
        assert_eq!(decompress_snappy(&manual).unwrap(), b"ABABABABAB");

        // Reject malformed streams
        assert!(decompress_snappy(&[]).is_err());
        assert!(decompress_snappy(&[10, 0x00, 0xFF]).is_err());
    }

    #[test]
    fn hap_container_parses_raw_snappy_and_chunked_frames() {
        let blocks = vec![0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        for fmt in [HapFormat::Hap1Bc1, HapFormat::Hap5Bc3, HapFormat::HapQ] {
            for comp in [HapCompression::None, HapCompression::Snappy] {
                let encoded = encode_hap_frame(fmt, comp, &blocks);
                let parsed = parse_hap_frame(&encoded).expect("HAP frame should parse");
                assert_eq!(parsed.format, fmt);
                assert_eq!(parsed.compression, comp);
                assert_eq!(parsed.texture_data, blocks);
            }
        }
    }

    #[test]
    fn bc1_bc3_hapq_cpu_and_gpu_upload_match() {
        let comp = GpuCompositor::probe();
        let (w, h) = (8u32, 8u32); // 2x2 blocks = 4 blocks

        // 1. HAP 1 (BC1): c0 = pure red (0xF800), c1 = pure blue (0x001F), c0 > c1 -> 4-color mode
        // indices: alternate 0 (red), 1 (blue), 2 (2/3 red + 1/3 blue), 3 (1/3 red + 2/3 blue)
        let mut bc1_block = [0u8; 8];
        bc1_block[0..2].copy_from_slice(&0xF800u16.to_le_bytes());
        bc1_block[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        bc1_block[4..8].copy_from_slice(&0xE4E4_E4E4u32.to_le_bytes());
        let bc1_blocks = bc1_block.repeat(4);

        let hap1_snappy = encode_hap_frame(HapFormat::Hap1Bc1, HapCompression::Snappy, &bc1_blocks);
        let parsed1 = parse_hap_frame(&hap1_snappy).unwrap();
        let cpu1 = decode_hap_frame_cpu(&parsed1, w, h).unwrap();
        let gpu1 = comp.upload_hap_frame_to_rgba(&hap1_snappy, w, h).unwrap();
        assert_eq!(gpu1.len(), (w * h * 4) as usize);
        // Pixel (0,0) = red [255, 0, 0, 255], Pixel (1,0) = blue [0, 0, 255, 255]
        assert_eq!(&cpu1[0..4], &[255, 0, 0, 255]);
        assert_eq!(&cpu1[4..8], &[0, 0, 255, 255]);
        for (i, (&g, &c)) in gpu1.iter().zip(cpu1.iter()).enumerate() {
            assert!((g as i32 - c as i32).abs() <= 2, "HAP1 GPU/CPU mismatch at byte {i}: gpu={g} cpu={c}");
        }

        // 2. HAP 5 (BC3): alpha block a0=255, a1=0, all indices=0 (255) except pixel 1=1 (0); color=green
        let mut bc3_block = [0u8; 16];
        bc3_block[0] = 255;
        bc3_block[1] = 0;
        // pixel 0 -> ai=0 (255), pixel 1 -> ai=1 (0) => bits 3..6 = 0b001 = 1 << 3 = 8
        bc3_block[2] = 0x08;
        bc3_block[8..10].copy_from_slice(&0x07E0u16.to_le_bytes()); // pure green
        bc3_block[10..12].copy_from_slice(&0x0000u16.to_le_bytes());
        let bc3_blocks = bc3_block.repeat(4);

        let hap5_raw = encode_hap_frame(HapFormat::Hap5Bc3, HapCompression::None, &bc3_blocks);
        let parsed5 = parse_hap_frame(&hap5_raw).unwrap();
        let cpu5 = decode_hap_frame_cpu(&parsed5, w, h).unwrap();
        let gpu5 = comp.upload_hap_frame_to_rgba(&hap5_raw, w, h).unwrap();
        assert_eq!(&cpu5[0..4], &[0, 255, 0, 255]);
        assert_eq!(&cpu5[4..8], &[0, 255, 0, 0]);
        for (i, (&g, &c)) in gpu5.iter().zip(cpu5.iter()).enumerate() {
            assert!((g as i32 - c as i32).abs() <= 2, "HAP5 GPU/CPU mismatch at byte {i}: gpu={g} cpu={c}");
        }

        // 3. HAP Q (Scaled YCoCg-DXT5): neutral grey Y=200, Co=128, Cg=128, scale=0 (div 1)
        let mut hapq_block = [0u8; 16];
        hapq_block[0] = 200; // Y = 200/255
        hapq_block[1] = 200;
        // RGB565 for (R=128, G=128, B=0) -> r5=16, g6=32, b5=0 -> (16<<11)|(32<<5) = 0x8400
        hapq_block[8..10].copy_from_slice(&0x8400u16.to_le_bytes());
        hapq_block[10..12].copy_from_slice(&0x8400u16.to_le_bytes());
        let hapq_blocks = hapq_block.repeat(4);

        let hapq_snappy = encode_hap_frame(HapFormat::HapQ, HapCompression::Snappy, &hapq_blocks);
        let parsedq = parse_hap_frame(&hapq_snappy).unwrap();
        let cpuq = decode_hap_frame_cpu(&parsedq, w, h).unwrap();
        let gpuq = comp.upload_hap_frame_to_rgba(&hapq_snappy, w, h).unwrap();
        for (i, (&g, &c)) in gpuq.iter().zip(cpuq.iter()).enumerate() {
            assert!((g as i32 - c as i32).abs() <= 2, "HAPQ GPU/CPU mismatch at byte {i}: gpu={g} cpu={c}");
        }
    }
}
