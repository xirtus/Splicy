//! Runtime ISF (Interactive Shader Format) / GLSL 450 → WGSL compiler & `wgpu` executor.
//!
//! Uses `filmcraft_render::vj_fx::IsfShaderSpec::parse` to parse the leading `/*{ ... }*/`
//! Vidvox ISF metadata header, injects a Vulkan GLSL 450 prelude defining ISF built-ins
//! (`TIME`, `RENDERSIZE`, `PASSINDEX`, `FRAMEINDEX`, `isf_FragNormCoord`, `IMG_NORM_PIXEL`,
//! `IMG_PIXEL`, plus typed fields for custom `INPUTS`), translates GLSL → Naga IR → validated
//! WGSL via `naga`, and executes the resulting fragment shader on Metal / Vulkan / DX12.
//!
//! On SexOS (`target_os = "hermit"`), this module provides zero-dependency stubs so the
//! SexOS binary carries zero `naga` / `wgpu` bloat.

#![forbid(unsafe_code)]

use filmcraft_render::vj_fx::{IsfInput, IsfInputType, IsfShaderSpec};

/// Runtime value for an ISF uniform input parameter.
#[derive(Clone, Debug, PartialEq)]
pub enum IsfParamValue {
    Float(f32),
    Bool(bool),
    Long(i32),
    Point2D([f32; 2]),
    Color([f32; 4]),
}

/// Reflected uniform field layout inside `IsfUniforms` (std140 / WGSL uniform buffer).
#[derive(Clone, Debug, PartialEq)]
pub struct IsfUniformField {
    pub name: String,
    pub input_type: IsfInputType,
    pub byte_offset: usize,
    pub default_value: IsfParamValue,
}

/// Result of compiling an ISF `.fs` shader to validated WGSL.
#[derive(Clone, Debug)]
pub struct CompiledIsfWgsl {
    pub spec: IsfShaderSpec,
    pub wgsl_source: String,
    pub glsl_source: String,
    pub uniform_fields: Vec<IsfUniformField>,
    pub uniform_buffer_size: usize,
    pub image_bindings: Vec<(String, u32)>,
    pub pass_count: usize,
}

/// Alias for [`CompiledIsfWgsl`].
pub type IsfCompiledShader = CompiledIsfWgsl;

/// Strip the leading `/*{ ... }*/` ISF JSON header comment and return `(json_body, glsl_body)`.
fn strip_isf_header(source: &str) -> Result<(&str, &str), String> {
    let trimmed = source.strip_prefix('\u{feff}').unwrap_or(source).trim_start();
    let rest = trimmed
        .strip_prefix("/*")
        .ok_or_else(|| "ISF shader must start with a /*{ ... }*/ header comment".to_string())?;
    let end = rest
        .find("*/")
        .ok_or_else(|| "unterminated ISF /* header comment".to_string())?;
    let json_body = rest[..end].trim();
    let glsl_body = &rest[end + 2..];
    Ok((json_body, glsl_body))
}

fn count_isf_passes(json_body: &str) -> usize {
    // Lightweight scan for `"PASSES"` array entries without requiring an extra `serde_json` dep.
    let Some(idx) = json_body.find("\"PASSES\"") else {
        return 1;
    };
    let after = &json_body[idx + "\"PASSES\"".len()..];
    let Some(open) = after.find('[') else {
        return 1;
    };
    let mut depth = 0usize;
    let mut brace_depth = 0usize;
    let mut objects = 0usize;
    for ch in after[open..].chars() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    break;
                }
            }
            '{' => {
                if depth == 1 && brace_depth == 0 {
                    objects += 1;
                }
                brace_depth += 1;
            }
            '}' => brace_depth = brace_depth.saturating_sub(1),
            _ => {}
        }
    }
    objects.max(1)
}

#[inline]
fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

fn default_param_for_input(input: &IsfInput) -> IsfParamValue {
    match input.input_type {
        IsfInputType::Float => {
            let v = input
                .default
                .as_ref()
                .and_then(|d| d.as_f64())
                .map(|v| v as f32)
                .unwrap_or(0.0);
            IsfParamValue::Float(v)
        }
        IsfInputType::Bool => {
            let v = input
                .default
                .as_ref()
                .and_then(|d| d.as_bool().or_else(|| d.as_i64().map(|n| n != 0)))
                .unwrap_or(false);
            IsfParamValue::Bool(v)
        }
        IsfInputType::Long | IsfInputType::Event => {
            let v = input
                .default
                .as_ref()
                .and_then(|d| d.as_i64())
                .map(|v| v as i32)
                .unwrap_or(0);
            IsfParamValue::Long(v)
        }
        IsfInputType::Point2D => {
            let arr = input.default.as_ref().and_then(|d| d.as_array());
            let x = arr.and_then(|a| a.first()).and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
            let y = arr.and_then(|a| a.get(1)).and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
            IsfParamValue::Point2D([x, y])
        }
        IsfInputType::Color => {
            let arr = input.default.as_ref().and_then(|d| d.as_array());
            let r = arr.and_then(|a| a.first()).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let g = arr.and_then(|a| a.get(1)).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let b = arr.and_then(|a| a.get(2)).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let a = arr.and_then(|a| a.get(3)).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            IsfParamValue::Color([r, g, b, a])
        }
        IsfInputType::Image => IsfParamValue::Long(0),
    }
}

/// Pack standard ISF uniforms + custom input values into a std140 byte buffer.
pub fn pack_isf_uniforms(
    compiled: &CompiledIsfWgsl,
    width: u32,
    height: u32,
    time: f32,
    time_delta: f32,
    pass_index: i32,
    frame_index: i32,
    params: &[(String, IsfParamValue)],
) -> Vec<u8> {
    let mut buf = vec![0u8; compiled.uniform_buffer_size.max(32)];

    // Header (32 bytes):
    // 0..8:   vec2 RENDERSIZE
    // 8..12:  float TIME
    // 12..16: float TIMEDELTA
    // 16..20: int PASSINDEX
    // 20..24: int FRAMEINDEX
    // 24..32: vec2 _isf_pad0
    buf[0..4].copy_from_slice(&(width as f32).to_le_bytes());
    buf[4..8].copy_from_slice(&(height as f32).to_le_bytes());
    buf[8..12].copy_from_slice(&time.to_le_bytes());
    buf[12..16].copy_from_slice(&time_delta.to_le_bytes());
    buf[16..20].copy_from_slice(&pass_index.to_le_bytes());
    buf[20..24].copy_from_slice(&frame_index.to_le_bytes());

    for field in &compiled.uniform_fields {
        let val = params
            .iter()
            .find(|(k, _)| k == &field.name)
            .map(|(_, v)| v)
            .unwrap_or(&field.default_value);
        let off = field.byte_offset;
        match val {
            IsfParamValue::Float(v) => {
                if off + 4 <= buf.len() {
                    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            IsfParamValue::Bool(v) => {
                let n: i32 = if *v { 1 } else { 0 };
                if off + 4 <= buf.len() {
                    buf[off..off + 4].copy_from_slice(&n.to_le_bytes());
                }
            }
            IsfParamValue::Long(v) => {
                if off + 4 <= buf.len() {
                    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            IsfParamValue::Point2D([x, y]) => {
                if off + 8 <= buf.len() {
                    buf[off..off + 4].copy_from_slice(&x.to_le_bytes());
                    buf[off + 4..off + 8].copy_from_slice(&y.to_le_bytes());
                }
            }
            IsfParamValue::Color([r, g, b, a]) => {
                if off + 16 <= buf.len() {
                    buf[off..off + 4].copy_from_slice(&r.to_le_bytes());
                    buf[off + 4..off + 8].copy_from_slice(&g.to_le_bytes());
                    buf[off + 8..off + 12].copy_from_slice(&b.to_le_bytes());
                    buf[off + 12..off + 16].copy_from_slice(&a.to_le_bytes());
                }
            }
        }
    }

    buf
}

/// Compile an ISF `.fs` shader (JSON header + GLSL fragment body) into validated WGSL.
#[cfg(not(target_os = "hermit"))]
pub fn compile_isf_to_wgsl(isf_source: &str) -> Result<CompiledIsfWgsl, String> {
    let spec = IsfShaderSpec::parse(isf_source)?;
    let (json_body, glsl_body) = strip_isf_header(isf_source)?;
    let pass_count = count_isf_passes(json_body);

    let mut glsl = String::with_capacity(glsl_body.len() + 1024);
    glsl.push_str("#version 450\n");
    glsl.push_str("layout(location = 0) out vec4 isf_FragColor;\n");
    glsl.push_str("#define gl_FragColor isf_FragColor\n\n");

    // Uniform block (std140 layout, binding 0)
    glsl.push_str("layout(set = 0, binding = 0, std140) uniform IsfUniforms {\n");
    glsl.push_str("    vec2 RENDERSIZE;\n");
    glsl.push_str("    float TIME;\n");
    glsl.push_str("    float TIMEDELTA;\n");
    glsl.push_str("    int PASSINDEX;\n");
    glsl.push_str("    int FRAMEINDEX;\n");
    glsl.push_str("    vec2 _isf_pad0;\n");

    let mut offset: usize = 32;
    let mut uniform_fields = Vec::new();
    let mut bool_defines = Vec::new();
    let mut image_bindings: Vec<(String, u32)> = Vec::new();
    let mut next_tex_binding: u32 = 2;

    for input in &spec.inputs {
        let name = &input.name;
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!("invalid ISF input identifier: {name:?}"));
        }
        match input.input_type {
            IsfInputType::Float => {
                offset = align_up(offset, 4);
                glsl.push_str(&format!("    float {name};\n"));
                uniform_fields.push(IsfUniformField {
                    name: name.clone(),
                    input_type: input.input_type.clone(),
                    byte_offset: offset,
                    default_value: default_param_for_input(input),
                });
                offset += 4;
            }
            IsfInputType::Bool => {
                // WGSL does not allow `bool` inside uniform buffers; store as `int` and alias.
                offset = align_up(offset, 4);
                glsl.push_str(&format!("    int _isf_b_{name};\n"));
                bool_defines.push(format!("#define {name} (_isf_b_{name} != 0)\n"));
                uniform_fields.push(IsfUniformField {
                    name: name.clone(),
                    input_type: input.input_type.clone(),
                    byte_offset: offset,
                    default_value: default_param_for_input(input),
                });
                offset += 4;
            }
            IsfInputType::Long | IsfInputType::Event => {
                offset = align_up(offset, 4);
                glsl.push_str(&format!("    int {name};\n"));
                uniform_fields.push(IsfUniformField {
                    name: name.clone(),
                    input_type: input.input_type.clone(),
                    byte_offset: offset,
                    default_value: default_param_for_input(input),
                });
                offset += 4;
            }
            IsfInputType::Point2D => {
                offset = align_up(offset, 8);
                glsl.push_str(&format!("    vec2 {name};\n"));
                uniform_fields.push(IsfUniformField {
                    name: name.clone(),
                    input_type: input.input_type.clone(),
                    byte_offset: offset,
                    default_value: default_param_for_input(input),
                });
                offset += 8;
            }
            IsfInputType::Color => {
                offset = align_up(offset, 16);
                glsl.push_str(&format!("    vec4 {name};\n"));
                uniform_fields.push(IsfUniformField {
                    name: name.clone(),
                    input_type: input.input_type.clone(),
                    byte_offset: offset,
                    default_value: default_param_for_input(input),
                });
                offset += 16;
            }
            IsfInputType::Image => {
                image_bindings.push((name.clone(), next_tex_binding));
                next_tex_binding += 1;
            }
        }
    }

    let uniform_buffer_size = align_up(offset, 16);
    glsl.push_str("};\n\n");

    for def in &bool_defines {
        glsl.push_str(def);
    }

    // Shared sampler at binding 1
    glsl.push_str("layout(set = 0, binding = 1) uniform sampler isf_sampler;\n");

    // Always ensure `inputImage` is available if not explicitly listed in INPUTS
    if !image_bindings.iter().any(|(n, _)| n == "inputImage") {
        image_bindings.push(("inputImage".to_string(), next_tex_binding));
    }
    for (name, binding) in &image_bindings {
        glsl.push_str(&format!("layout(set = 0, binding = {binding}) uniform texture2D {name};\n"));
    }

    // Standard ISF macros
    glsl.push_str(
        "\n\
        #define isf_FragNormCoord (gl_FragCoord.xy / RENDERSIZE)\n\
        #define vv_FragNormCoord isf_FragNormCoord\n\
        #define IMG_NORM_PIXEL(tex, coord) texture(sampler2D(tex, isf_sampler), coord)\n\
        #define IMG_PIXEL(tex, coord) texture(sampler2D(tex, isf_sampler), (coord) / RENDERSIZE)\n\
        #define IMG_THIS_NORM_PIXEL(tex) IMG_NORM_PIXEL(tex, isf_FragNormCoord)\n\
        #define IMG_THIS_PIXEL(tex) IMG_PIXEL(tex, gl_FragCoord.xy)\n\
        #define IMG_SIZE(tex) vec2(textureSize(sampler2D(tex, isf_sampler), 0))\n\n",
    );

    // Strip any user-provided `#version` line from the GLSL body so we don't duplicate it
    for line in glsl_body.lines() {
        if line.trim_start().starts_with("#version") {
            glsl.push('\n');
        } else {
            glsl.push_str(line);
            glsl.push('\n');
        }
    }

    let mut frontend = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options::from(naga::ShaderStage::Fragment);
    let module = frontend.parse(&options, &glsl).map_err(|errors| {
        let msgs: Vec<String> = errors.errors.iter().map(|e| format!("{e}")).collect();
        format!("ISF GLSL parse error: {}", msgs.join("; "))
    })?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| format!("ISF Naga validation error: {e}"))?;

    let wgsl_source = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .map_err(|e| format!("ISF WGSL emit error: {e}"))?;

    Ok(CompiledIsfWgsl {
        spec,
        wgsl_source,
        glsl_source: glsl,
        uniform_fields,
        uniform_buffer_size,
        image_bindings,
        pass_count,
    })
}

/// SexOS (`target_os = "hermit"`) stub — zero `naga`/`wgpu` dependencies.
#[cfg(target_os = "hermit")]
pub fn compile_isf_to_wgsl(_isf_source: &str) -> Result<CompiledIsfWgsl, String> {
    Err("ISF GPU compilation requires desktop wgpu backend".into())
}

#[cfg(not(target_os = "hermit"))]
const FULLSCREEN_VS_WGSL: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
"#;

/// Execute a compiled ISF WGSL fragment shader on `wgpu` into an RGBA8 output buffer.
#[cfg(not(target_os = "hermit"))]
pub(crate) fn render_isf_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    compiled: &CompiledIsfWgsl,
    input_rgba: Option<&[u8]>,
    width: u32,
    height: u32,
    time: f32,
    params: &[(String, IsfParamValue)],
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    let expected_rgba = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "ISF output dimensions overflow".to_string())?;

    if let Some(src) = input_rgba
        && src.len() != expected_rgba
    {
        return Err(format!(
            "ISF input_rgba length {} does not match {}x{}x4 ({expected_rgba})",
            src.len(),
            width,
            height
        ));
    }

    let vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("isf_fullscreen_vs"),
        source: wgpu::ShaderSource::Wgsl(FULLSCREEN_VS_WGSL.into()),
    });
    let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("isf_fragment_fs"),
        source: wgpu::ShaderSource::Wgsl(compiled.wgsl_source.as_str().into()),
    });

    // Build BindGroupLayout matching binding 0 (uniforms), binding 1 (sampler), bindings 2.. (textures)
    let mut bgl_entries = Vec::with_capacity(2 + compiled.image_bindings.len());
    bgl_entries.push(wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    bgl_entries.push(wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    });
    for &(_, binding) in &compiled.image_bindings {
        bgl_entries.push(wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
    }

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("isf_bgl"),
        entries: &bgl_entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("isf_pipeline_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("isf_render_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &vs_module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &fs_module,
            entry_point: Some("main"),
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

    // Uniform buffer
    let uniform_bytes = pack_isf_uniforms(compiled, width, height, time, 1.0 / 60.0, 0, 0, params);
    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("isf_uniform_buf"),
        size: uniform_bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&uniform_buf, 0, &uniform_bytes);

    // Sampler
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("isf_sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    // Input texture (or 1x1 black dummy if None)
    let (in_w, in_h, in_bytes): (u32, u32, &[u8]) = match input_rgba {
        Some(bytes) => (width, height, bytes),
        None => (1, 1, &[0u8, 0, 0, 255]),
    };
    let input_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("isf_input_tex"),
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

    // BindGroup
    let mut bg_entries = Vec::with_capacity(2 + compiled.image_bindings.len());
    bg_entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: uniform_buf.as_entire_binding(),
    });
    bg_entries.push(wgpu::BindGroupEntry {
        binding: 1,
        resource: wgpu::BindingResource::Sampler(&sampler),
    });
    for &(_, binding) in &compiled.image_bindings {
        bg_entries.push(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(&input_view),
        });
    }
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("isf_bg"),
        layout: &bgl,
        entries: &bg_entries,
    });

    // Output render target texture
    let output_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("isf_output_tex"),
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
        label: Some("isf_readback_buf"),
        size: readback_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("isf_encoder"),
    });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("isf_render_pass"),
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
        .map_err(|e| format!("ISF readback channel error: {e}"))?
        .map_err(|e| format!("ISF readback map error: {e}"))?;

    let mapped = slice.get_mapped_range();
    let mut out = Vec::with_capacity(expected_rgba);
    for row in 0..height as usize {
        let start = row * padded_bytes_per_row as usize;
        let end = start + unpadded_bytes_per_row as usize;
        out.extend_from_slice(&mapped[start..end]);
    }
    drop(mapped);
    readback_buf.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuCompositor;

    const GENERATOR_ISF: &str = r#"/*{
        "DESCRIPTION": "Animated tint & invert test generator",
        "ISFVSN": "2.0",
        "PASSES": [
            { "TARGET": "pass0" },
            {}
        ],
        "INPUTS": [
            { "NAME": "gain", "TYPE": "float", "DEFAULT": 1.0, "MIN": 0.0, "MAX": 2.0 },
            { "NAME": "flip", "TYPE": "bool", "DEFAULT": false },
            { "NAME": "tint", "TYPE": "color", "DEFAULT": [1.0, 0.5, 0.25, 1.0] }
        ]
    }*/
    void main() {
        vec2 uv = isf_FragNormCoord;
        vec3 c = tint.rgb * gain * (0.5 + 0.5 * sin(TIME * 0.0 + uv.x * 0.0));
        if (flip) {
            c = vec3(1.0) - c;
        }
        gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
    }
    "#;

    const FILTER_ISF: &str = r#"/*{
        "DESCRIPTION": "Channel swapper using IMG_NORM_PIXEL and IMG_PIXEL",
        "ISFVSN": "2.0",
        "INPUTS": [
            { "NAME": "inputImage", "TYPE": "image" },
            { "NAME": "mixAmt", "TYPE": "float", "DEFAULT": 1.0 }
        ]
    }*/
    void main() {
        vec4 a = IMG_NORM_PIXEL(inputImage, isf_FragNormCoord);
        vec4 b = IMG_PIXEL(inputImage, gl_FragCoord.xy);
        vec4 swapped = vec4(b.b, a.g, a.r, a.a);
        gl_FragColor = mix(a, swapped, mixAmt);
    }
    "#;

    #[test]
    fn isf_generator_shader_compiles_and_renders_on_gpu() {
        let compiled = compile_isf_to_wgsl(GENERATOR_ISF).expect("generator ISF should compile");
        assert_eq!(compiled.spec.description, "Animated tint & invert test generator");
        assert_eq!(compiled.pass_count, 2);
        assert_eq!(compiled.uniform_fields.len(), 3);
        assert!(compiled.wgsl_source.contains("@fragment"));

        let comp = GpuCompositor::probe();
        if !comp.engine.is_hardware_gpu() {
            return;
        }

        // Render with default tint = [1.0, 0.5, 0.25, 1.0], gain = 1.0, flip = false
        // sin(0) = 0 -> factor = 0.5 -> expected RGB ~= [0.5, 0.25, 0.125] -> [128, 64, 32, 255]
        let out_a = comp
            .render_isf_shader(&compiled, None, 16, 16, 0.0, &[])
            .expect("ISF GPU render should succeed");
        assert_eq!(out_a.len(), 16 * 16 * 4);
        assert!((out_a[0] as i32 - 128).abs() <= 2, "R={}", out_a[0]);
        assert!((out_a[1] as i32 - 64).abs() <= 2, "G={}", out_a[1]);
        assert!((out_a[2] as i32 - 32).abs() <= 2, "B={}", out_a[2]);
        assert_eq!(out_a[3], 255);

        // Render with flip = true -> expected RGB ~= [128, 191, 223, 255]
        let out_b = comp
            .render_isf_shader(
                &compiled,
                None,
                16,
                16,
                0.0,
                &[("flip".to_string(), IsfParamValue::Bool(true))],
            )
            .expect("ISF GPU render with bool override should succeed");
        assert!((out_b[0] as i32 - 128).abs() <= 2, "flipped R={}", out_b[0]);
        assert!((out_b[1] as i32 - 191).abs() <= 2, "flipped G={}", out_b[1]);
        assert!((out_b[2] as i32 - 223).abs() <= 2, "flipped B={}", out_b[2]);
    }

    #[test]
    fn isf_image_filter_shader_samples_input_texture_on_gpu() {
        let compiled = compile_isf_to_wgsl(FILTER_ISF).expect("filter ISF should compile");
        assert!(compiled.wgsl_source.contains("@fragment"));

        let comp = GpuCompositor::probe();
        if !comp.engine.is_hardware_gpu() {
            return;
        }

        let (w, h) = (16u32, 16u32);
        let mut src = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            src.extend_from_slice(&[200, 100, 40, 255]);
        }
        let out = comp
            .render_isf_shader(&compiled, Some(&src), w, h, 0.0, &[])
            .expect("ISF filter GPU render should succeed");
        assert_eq!(out.len(), src.len());
        // R and B swapped: [40, 100, 200, 255]
        assert!((out[0] as i32 - 40).abs() <= 2, "swapped R={}", out[0]);
        assert!((out[1] as i32 - 100).abs() <= 2, "swapped G={}", out[1]);
        assert!((out[2] as i32 - 200).abs() <= 2, "swapped B={}", out[2]);
        assert_eq!(out[3], 255);
    }

    #[test]
    fn isf_compiler_rejects_invalid_header_and_glsl() {
        assert!(compile_isf_to_wgsl("void main() {}").is_err());
        let bad_glsl = r#"/*{"DESCRIPTION": "broken"}*/ void main() { gl_FragColor = undefined_var; }"#;
        assert!(compile_isf_to_wgsl(bad_glsl).is_err());
    }
}
