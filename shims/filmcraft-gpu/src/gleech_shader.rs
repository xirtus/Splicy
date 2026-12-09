//! `.gleech-shader` package loader, GLSL/WGSL compiler, and `wgpu` executor.
//!
//! Supports JSON `.gleech-shader` packages containing either native WGSL (`@compute` or
//! `@fragment`) or GLSL fragment shaders (translated via [`crate::isf_compiler::compile_isf_to_wgsl`]).
//!
//! On SexOS (`target_os = "hermit"`), JSON parsing and WGSL passthrough work with zero
//! external dependencies, while desktop `wgpu` execution is cleanly gated out.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// A single exposed parameter in a `.gleech-shader` package.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GleechShaderParam {
    pub name: String,
    pub label: String,
    pub kind: String,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

/// Parsed `.gleech-shader` JSON package.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GleechShaderPackage {
    pub name: String,
    pub author: String,
    pub license: String,
    /// Shader source language: `"wgsl"` or `"glsl"`.
    pub language: String,
    pub source: String,
    pub params: Vec<GleechShaderParam>,
}

// ------------------------------------------------------------------ Zero-dep JSON parser

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            Self::Obj(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    const MAX_DEPTH: usize = 64;

    fn new(src: &'a str) -> Self {
        let trimmed = src.strip_prefix('\u{feff}').unwrap_or(src);
        Self { bytes: trimmed.as_bytes(), pos: 0, depth: 0 }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("unexpected trailing content at byte {}", self.pos));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected end of JSON input".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => self.parse_literal(b"true", JsonVal::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonVal::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected byte 0x{other:02x} at offset {}",
                self.pos
            )),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        let end = self.pos.saturating_add(expected.len());
        if self.bytes.get(self.pos..end) == Some(expected) {
            self.pos = end;
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        if self.depth >= Self::MAX_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key string at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in object at offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        if self.depth >= Self::MAX_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or ']' in array at offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated \\u escape in JSON string".to_string())?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex escape \\u{s}"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape in JSON string".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("unpaired UTF-16 high surrogate in JSON string".into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid UTF-16 low surrogate in JSON string".into());
                                }
                                let cp = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "invalid Unicode scalar value".to_string())?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| "invalid \\u code point in JSON string".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!("invalid JSON escape \\x{other:02x}"));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(format!(
                        "unescaped control character 0x{b:02x} in JSON string at offset {}",
                        self.pos
                    ));
                }
                _ => {
                    let start = self.pos;
                    while let Some(&c) = self.bytes.get(self.pos) {
                        if c == b'"' || c == b'\\' || c < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| "invalid UTF-8 sequence in JSON string".to_string())?;
                    out.push_str(chunk);
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digit_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.pos == digit_start {
            return Err(format!("invalid JSON number at offset {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("invalid fractional JSON number at offset {start}"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("invalid exponent in JSON number at offset {start}"));
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        let n = slice
            .parse::<f64>()
            .map_err(|e| format!("failed to parse JSON number {slice:?}: {e}"))?;
        if !n.is_finite() {
            return Err(format!("non-finite JSON number {slice:?}"));
        }
        Ok(JsonVal::Num(n))
    }
}

fn is_valid_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

// ------------------------------------------------------------------ Public API

/// Parse a `.gleech-shader` JSON package supporting both `"wgsl"` and `"glsl"` sources.
pub fn parse_gleech_shader(json_text: &str) -> Result<GleechShaderPackage, String> {
    let root = JsonParser::new(json_text).parse_root()?;
    if !matches!(root, JsonVal::Obj(_)) {
        return Err("gleech-shader root must be a JSON object".to_string());
    }

    let name = root
        .get("name")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "gleech-shader missing required non-empty 'name' field".to_string())?
        .to_string();

    let author = root
        .get("author")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();

    let license = root
        .get("license")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();

    let language_raw = root
        .get("language")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "gleech-shader missing required 'language' field".to_string())?;
    let language = language_raw.trim().to_ascii_lowercase();
    if language != "wgsl" && language != "glsl" {
        return Err(format!(
            "gleech-shader unsupported language {language_raw:?} (expected \"wgsl\" or \"glsl\")"
        ));
    }

    let source = root
        .get("source")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "gleech-shader missing required non-empty 'source' field".to_string())?
        .to_string();

    let mut params = Vec::new();
    if let Some(params_val) = root.get("params") {
        let arr = params_val
            .as_arr()
            .ok_or_else(|| "gleech-shader 'params' must be a JSON array".to_string())?;
        for (idx, item) in arr.iter().enumerate() {
            if !matches!(item, JsonVal::Obj(_)) {
                return Err(format!("gleech-shader param[{idx}] must be a JSON object"));
            }
            let p_name = item
                .get("name")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| is_valid_ident(s))
                .ok_or_else(|| {
                    format!("gleech-shader param[{idx}] missing valid identifier 'name'")
                })?
                .to_string();
            let p_label = item
                .get("label")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(&p_name)
                .to_string();
            let p_kind = item
                .get("kind")
                .and_then(JsonVal::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "float".to_string());
            let p_default = item
                .get("default")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.0) as f32;
            let p_min = item
                .get("min")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.0) as f32;
            let p_max = item
                .get("max")
                .and_then(JsonVal::as_f64)
                .unwrap_or(1.0) as f32;
            params.push(GleechShaderParam {
                name: p_name,
                label: p_label,
                kind: p_kind,
                default: p_default,
                min: p_min,
                max: p_max,
            });
        }
    }

    Ok(GleechShaderPackage {
        name,
        author,
        license,
        language,
        source,
        params,
    })
}

/// Wrap raw GLSL fragment source in a minimal ISF `/*{ ... }*/` header when one is not already present.
fn wrap_glsl_as_isf(pkg: &GleechShaderPackage) -> String {
    let trimmed = pkg.source.trim_start();
    if trimmed.starts_with("/*") && trimmed.contains("*/") {
        return pkg.source.clone();
    }

    let mut hdr = String::with_capacity(256 + pkg.params.len() * 96 + pkg.source.len());
    hdr.push_str("/*{\n");
    hdr.push_str(&format!("  \"DESCRIPTION\": \"{}\",\n", json_escape(&pkg.name)));
    hdr.push_str("  \"ISFVSN\": \"2.0\",\n");
    hdr.push_str("  \"INPUTS\": [\n");
    hdr.push_str("    { \"NAME\": \"inputImage\", \"TYPE\": \"image\" }");
    for p in &pkg.params {
        let isf_type = match p.kind.as_str() {
            "bool" => "bool",
            "int" | "long" => "long",
            _ => "float",
        };
        if isf_type == "bool" {
            let def_b = if p.default != 0.0 { "true" } else { "false" };
            hdr.push_str(&format!(
                ",\n    {{ \"NAME\": \"{}\", \"TYPE\": \"bool\", \"DEFAULT\": {} }}",
                json_escape(&p.name),
                def_b
            ));
        } else if isf_type == "long" {
            hdr.push_str(&format!(
                ",\n    {{ \"NAME\": \"{}\", \"TYPE\": \"long\", \"DEFAULT\": {}, \"MIN\": {}, \"MAX\": {} }}",
                json_escape(&p.name),
                p.default.round() as i32,
                p.min.round() as i32,
                p.max.round() as i32
            ));
        } else {
            hdr.push_str(&format!(
                ",\n    {{ \"NAME\": \"{}\", \"TYPE\": \"float\", \"DEFAULT\": {}, \"MIN\": {}, \"MAX\": {} }}",
                json_escape(&p.name),
                p.default,
                p.min,
                p.max
            ));
        }
    }
    hdr.push_str("\n  ]\n}*/\n");
    hdr.push_str(&pkg.source);
    hdr
}

/// Compile a [`GleechShaderPackage`] into WGSL.
///
/// * `"wgsl"` packages return their WGSL source directly.
/// * `"glsl"` packages are translated via [`crate::isf_compiler::compile_isf_to_wgsl`]
///   (wrapping a minimal ISF header automatically if one is not already present).
pub fn compile_gleech_shader_to_wgsl(pkg: &GleechShaderPackage) -> Result<String, String> {
    if pkg.source.trim().is_empty() {
        return Err("gleech-shader source is empty".to_string());
    }
    match pkg.language.as_str() {
        "wgsl" => Ok(pkg.source.clone()),
        "glsl" => {
            let isf_src = wrap_glsl_as_isf(pkg);
            let compiled = crate::isf_compiler::compile_isf_to_wgsl(&isf_src)?;
            Ok(compiled.wgsl_source)
        }
        other => Err(format!("unsupported gleech-shader language: {other:?}")),
    }
}

// ------------------------------------------------------------------ Desktop wgpu execution

#[cfg(not(target_os = "hermit"))]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GleechComputeUniforms {
    width: u32,
    height: u32,
    time: f32,
    param_count: u32,
}

#[cfg(not(target_os = "hermit"))]
const GLEECH_FULLSCREEN_VS_WGSL: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
"#;

#[cfg(not(target_os = "hermit"))]
fn resolve_param_floats(pkg: &GleechShaderPackage, overrides: &[(String, f32)]) -> Vec<f32> {
    let mut vals: Vec<f32> = pkg
        .params
        .iter()
        .map(|p| {
            overrides
                .iter()
                .rev()
                .find(|(k, _)| k == &p.name)
                .map(|(_, v)| *v)
                .unwrap_or(p.default)
        })
        .collect();
    // Ensure at least 4 floats (16 bytes) so storage/uniform buffers are always non-empty and aligned.
    while vals.len() < 4 {
        vals.push(0.0);
    }
    vals
}

#[cfg(not(target_os = "hermit"))]
fn render_wgsl_compute_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wgsl: &str,
    src_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    time: f32,
    pkg: &GleechShaderPackage,
    params: &[(String, f32)],
) -> Result<Vec<u8>, String> {
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "gleech-shader dimensions overflow".to_string())?;

    let owned_blank: Vec<u8>;
    let src_bytes: &[u8] = match src_rgba {
        Some(b) => {
            if b.len() != expected_len {
                return Err(format!(
                    "src_rgba length {} does not match {}x{}x4 ({expected_len})",
                    b.len(),
                    width,
                    height
                ));
            }
            b
        }
        None => {
            owned_blank = vec![0u8; expected_len];
            &owned_blank
        }
    };

    let entry_point = if wgsl.contains("fn cs_main") {
        "cs_main"
    } else {
        "main"
    };

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gleech_wgsl_compute"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gleech_compute_bgl"),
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

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gleech_compute_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gleech_compute_pipeline"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(format!("gleech WGSL compute pipeline error: {err}"));
    }

    let uniforms = GleechComputeUniforms {
        width,
        height,
        time,
        param_count: pkg.params.len() as u32,
    };
    let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gleech_compute_uniforms"),
        size: std::mem::size_of::<GleechComputeUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&uniforms));

    let pixel_bytes = expected_len as u64;
    let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gleech_compute_src"),
        size: pixel_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&src_buf, 0, src_bytes);

    let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gleech_compute_dst"),
        size: pixel_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let param_floats = resolve_param_floats(pkg, params);
    let param_bytes = bytemuck::cast_slice(&param_floats);
    let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gleech_compute_params"),
        size: param_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&params_buf, 0, param_bytes);

    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gleech_compute_readback"),
        size: pixel_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gleech_compute_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: params_buf.as_entire_binding() },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gleech_compute_encoder"),
    });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gleech_compute_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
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
        .map_err(|e| format!("gleech compute readback channel error: {e}"))?
        .map_err(|e| format!("gleech compute readback map error: {e}"))?;

    let mapped = slice.get_mapped_range();
    let out = mapped.to_vec();
    drop(mapped);
    readback_buf.unmap();
    Ok(out)
}

#[cfg(not(target_os = "hermit"))]
fn render_wgsl_fragment_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wgsl: &str,
    src_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    time: f32,
    pkg: &GleechShaderPackage,
    params: &[(String, f32)],
) -> Result<Vec<u8>, String> {
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "gleech-shader dimensions overflow".to_string())?;

    if let Some(src) = src_rgba
        && src.len() != expected_len
    {
        return Err(format!(
            "src_rgba length {} does not match {}x{}x4 ({expected_len})",
            src.len(),
            width,
            height
        ));
    }

    let entry_point = if wgsl.contains("fn fs_main") {
        "fs_main"
    } else {
        "main"
    };

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gleech_fullscreen_vs"),
        source: wgpu::ShaderSource::Wgsl(GLEECH_FULLSCREEN_VS_WGSL.into()),
    });
    let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gleech_wgsl_fragment"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gleech_frag_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gleech_frag_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("gleech_frag_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &vs_module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &fs_module,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        return Err(format!("gleech WGSL fragment pipeline error: {err}"));
    }

    // Uniform buffer layout:
    //   0..8:   resolution: vec2<f32>
    //   8..12:  time: f32
    //   12..16: time_delta: f32
    //   16..:   param floats (padded to multiple of 16 bytes, minimum 64 bytes)
    let param_floats = resolve_param_floats(pkg, params);
    let mut uniform_floats = Vec::with_capacity(4 + param_floats.len());
    uniform_floats.push(width as f32);
    uniform_floats.push(height as f32);
    uniform_floats.push(time);
    uniform_floats.push(1.0 / 60.0);
    uniform_floats.extend_from_slice(&param_floats);
    while uniform_floats.len() < 16 || uniform_floats.len() % 4 != 0 {
        uniform_floats.push(0.0);
    }
    let uniform_bytes = bytemuck::cast_slice(&uniform_floats);
    let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gleech_frag_uniforms"),
        size: uniform_bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u_buf, 0, uniform_bytes);

    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("gleech_frag_sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let (in_w, in_h, in_bytes): (u32, u32, &[u8]) = match src_rgba {
        Some(bytes) => (width, height, bytes),
        None => (1, 1, &[0u8, 0, 0, 255]),
    };
    let input_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gleech_frag_input_tex"),
        size: wgpu::Extent3d { width: in_w, height: in_h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &input_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        in_bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(in_w * 4),
            rows_per_image: Some(in_h),
        },
        wgpu::Extent3d { width: in_w, height: in_h, depth_or_array_layers: 1 },
    );
    let input_view = input_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gleech_frag_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&input_view) },
        ],
    });

    let output_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gleech_frag_output_tex"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let unpadded_bytes_per_row = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
    let readback_size = (padded_bytes_per_row as u64) * (height as u64);

    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gleech_frag_readback"),
        size: readback_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gleech_frag_encoder"),
    });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gleech_frag_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rpass.set_pipeline(&pipeline);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..3, 0..1);
    }

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &output_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("gleech fragment readback channel error: {e}"))?
        .map_err(|e| format!("gleech fragment readback map error: {e}"))?;

    let mapped = slice.get_mapped_range();
    let mut out = Vec::with_capacity(expected_len);
    for row in 0..height as usize {
        let start = row * padded_bytes_per_row as usize;
        let end = start + unpadded_bytes_per_row as usize;
        out.extend_from_slice(&mapped[start..end]);
    }
    drop(mapped);
    readback_buf.unmap();
    Ok(out)
}

/// Execute a [`GleechShaderPackage`] on `wgpu` into an RGBA8 output buffer.
#[cfg(not(target_os = "hermit"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_gleech_shader_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pkg: &GleechShaderPackage,
    src_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    time: f32,
    params: &[(String, f32)],
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }

    match pkg.language.as_str() {
        "glsl" => {
            let isf_src = wrap_glsl_as_isf(pkg);
            let compiled = crate::isf_compiler::compile_isf_to_wgsl(&isf_src)?;
            let isf_params: Vec<(String, crate::isf_compiler::IsfParamValue)> = params
                .iter()
                .map(|(k, v)| {
                    let kind = pkg
                        .params
                        .iter()
                        .find(|p| &p.name == k)
                        .map(|p| p.kind.as_str())
                        .unwrap_or("float");
                    let pv = match kind {
                        "bool" => crate::isf_compiler::IsfParamValue::Bool(*v != 0.0),
                        "int" | "long" => crate::isf_compiler::IsfParamValue::Long(v.round() as i32),
                        _ => crate::isf_compiler::IsfParamValue::Float(*v),
                    };
                    (k.clone(), pv)
                })
                .collect();
            crate::isf_compiler::render_isf_wgpu(
                device,
                queue,
                &compiled,
                src_rgba,
                width,
                height,
                time,
                &isf_params,
            )
        }
        "wgsl" => {
            let wgsl = compile_gleech_shader_to_wgsl(pkg)?;
            if wgsl.contains("@compute") {
                render_wgsl_compute_wgpu(device, queue, &wgsl, src_rgba, width, height, time, pkg, params)
            } else if wgsl.contains("@fragment") {
                render_wgsl_fragment_wgpu(device, queue, &wgsl, src_rgba, width, height, time, pkg, params)
            } else {
                Err("WGSL gleech-shader must define a @compute or @fragment entry point".into())
            }
        }
        other => Err(format!("unsupported gleech-shader language: {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuCompositor;

    const SAMPLE_WGSL_COMPUTE_JSON: &str = r#"{
        "name": "Chrome Invert Tint",
        "author": "GLEECH Lab",
        "license": "MIT",
        "language": "wgsl",
        "params": [
            { "name": "amount", "label": "Mix Amount", "kind": "float", "default": 1.0, "min": 0.0, "max": 1.0 },
            { "name": "gain", "label": "Gain", "kind": "float", "default": 1.0, "min": 0.0, "max": 2.0 }
        ],
        "source": "struct U { width: u32, height: u32, time: f32, param_count: u32 };\n@group(0) @binding(0) var<uniform> u: U;\n@group(0) @binding(1) var<storage, read> src_px: array<u32>;\n@group(0) @binding(2) var<storage, read_write> dst_px: array<u32>;\n@group(0) @binding(3) var<storage, read> params: array<f32>;\n@compute @workgroup_size(8, 8, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n  if (gid.x >= u.width || gid.y >= u.height) { return; }\n  let idx = gid.y * u.width + gid.x;\n  let c = unpack4x8unorm(src_px[idx]);\n  let amt = clamp(params[0], 0.0, 1.0);\n  let gain = params[1];\n  let inv = vec3<f32>(1.0) - c.rgb;\n  let rgb = clamp(mix(c.rgb, inv, amt) * gain, vec3<f32>(0.0), vec3<f32>(1.0));\n  dst_px[idx] = pack4x8unorm(vec4<f32>(rgb, c.a));\n}"
    }"#;

    const SAMPLE_GLSL_JSON: &str = r#"{
        "name": "Neon Pulse",
        "author": "GLEECH Lab",
        "license": "Apache-2.0",
        "language": "glsl",
        "params": [
            { "name": "boost", "label": "Boost", "kind": "float", "default": 0.5, "min": 0.0, "max": 1.0 }
        ],
        "source": "void main() {\n  vec4 c = IMG_NORM_PIXEL(inputImage, isf_FragNormCoord);\n  vec3 out_rgb = clamp(vec3(c.b, c.g, c.r) + vec3(boost * 0.25), 0.0, 1.0);\n  gl_FragColor = vec4(out_rgb, 1.0);\n}"
    }"#;

    #[test]
    fn parse_gleech_shader_handles_wgsl_and_glsl_packages() {
        let wgsl_pkg = parse_gleech_shader(SAMPLE_WGSL_COMPUTE_JSON).expect("WGSL package should parse");
        assert_eq!(wgsl_pkg.name, "Chrome Invert Tint");
        assert_eq!(wgsl_pkg.author, "GLEECH Lab");
        assert_eq!(wgsl_pkg.license, "MIT");
        assert_eq!(wgsl_pkg.language, "wgsl");
        assert_eq!(wgsl_pkg.params.len(), 2);
        assert_eq!(wgsl_pkg.params[0].name, "amount");
        assert_eq!(wgsl_pkg.params[0].label, "Mix Amount");
        assert_eq!(wgsl_pkg.params[0].kind, "float");
        assert!((wgsl_pkg.params[0].default - 1.0).abs() < 1e-6);

        let compiled_wgsl = compile_gleech_shader_to_wgsl(&wgsl_pkg).expect("WGSL passthrough should succeed");
        assert!(compiled_wgsl.contains("@compute"));

        let glsl_pkg = parse_gleech_shader(SAMPLE_GLSL_JSON).expect("GLSL package should parse");
        assert_eq!(glsl_pkg.language, "glsl");
        assert_eq!(glsl_pkg.params.len(), 1);
        let compiled_glsl = compile_gleech_shader_to_wgsl(&glsl_pkg).expect("GLSL should translate to WGSL");
        assert!(compiled_glsl.contains("@fragment"));
    }

    #[test]
    fn parse_gleech_shader_rejects_invalid_packages() {
        assert!(parse_gleech_shader("not json").is_err());
        assert!(parse_gleech_shader(r#"{"name":"x","language":"hlsl","source":"void main(){}"}"#).is_err());
        assert!(parse_gleech_shader(r#"{"name":"","language":"wgsl","source":"// empty"}"#).is_err());
        assert!(parse_gleech_shader(r#"{"name":"x","language":"wgsl","source":""}"#).is_err());
        assert!(
            parse_gleech_shader(
                r#"{"name":"x","language":"wgsl","source":"fn main(){}","params":[{"name":"1bad"}]}"#
            )
            .is_err()
        );
    }

    #[test]
    fn gleech_shader_wgsl_and_glsl_execute_on_gpu() {
        let comp = GpuCompositor::probe();
        if !comp.engine.is_hardware_gpu() {
            return;
        }

        let (w, h) = (16u32, 16u32);
        let mut src = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            src.extend_from_slice(&[200, 100, 40, 255]);
        }

        // 1. WGSL compute package execution with default params (full invert: [55, 155, 215, 255])
        let wgsl_pkg = parse_gleech_shader(SAMPLE_WGSL_COMPUTE_JSON).expect("WGSL package should parse");
        let out_wgsl = comp
            .render_gleech_shader(&wgsl_pkg, Some(&src), w, h, 0.0, &[])
            .expect("WGSL gleech-shader should render on GPU");
        assert_eq!(out_wgsl.len(), src.len());
        assert!((out_wgsl[0] as i32 - 55).abs() <= 2, "R={}", out_wgsl[0]);
        assert!((out_wgsl[1] as i32 - 155).abs() <= 2, "G={}", out_wgsl[1]);
        assert!((out_wgsl[2] as i32 - 215).abs() <= 2, "B={}", out_wgsl[2]);
        assert_eq!(out_wgsl[3], 255);

        // 2. WGSL compute package with runtime param override (amount=0.0 => passthrough)
        let out_pass = comp
            .render_gleech_shader(
                &wgsl_pkg,
                Some(&src),
                w,
                h,
                0.5,
                &[("amount".to_string(), 0.0)],
            )
            .expect("WGSL gleech-shader with param override should render on GPU");
        assert!((out_pass[0] as i32 - 200).abs() <= 2, "pass R={}", out_pass[0]);
        assert!((out_pass[1] as i32 - 100).abs() <= 2, "pass G={}", out_pass[1]);
        assert!((out_pass[2] as i32 - 40).abs() <= 2, "pass B={}", out_pass[2]);

        // 3. GLSL package execution (channel swap + boost=0.0 => [40, 100, 200, 255])
        let glsl_pkg = parse_gleech_shader(SAMPLE_GLSL_JSON).expect("GLSL package should parse");
        let out_glsl = comp
            .render_gleech_shader(
                &glsl_pkg,
                Some(&src),
                w,
                h,
                0.0,
                &[("boost".to_string(), 0.0)],
            )
            .expect("GLSL gleech-shader should render on GPU");
        assert_eq!(out_glsl.len(), src.len());
        assert!((out_glsl[0] as i32 - 40).abs() <= 2, "GLSL R={}", out_glsl[0]);
        assert!((out_glsl[1] as i32 - 100).abs() <= 2, "GLSL G={}", out_glsl[1]);
        assert!((out_glsl[2] as i32 - 200).abs() <= 2, "GLSL B={}", out_glsl[2]);
        assert_eq!(out_glsl[3], 255);
    }
}
