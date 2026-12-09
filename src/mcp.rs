//! Native built-in MCP Server (Model Context Protocol `2024-11-05`, JSON-RPC 2.0 over stdio)
//! and Live GUI TCP Bridge (`--listen <addr>` / `--mcp --connect <addr>`) for Splicy Studio.
//!
//! Pure JSON-RPC protocol handling (`McpServer::handle_line`) is platform-independent so it
//! compiles cleanly on both desktop hosts and SexOS (`target_os = "hermit"`). TCP networking
//! (`LiveBridge` and remote forwarding) and the stdio loop are gated under
//! `#[cfg(not(target_os = "hermit"))]`.

#![forbid(unsafe_code)]

use filmcraft_engine::render::image::Image;
use filmcraft_engine::{Session, command_specs};
use filmcraft_gpu::isf_compiler::compile_isf_to_wgsl;
use filmcraft_gpu::shader_graph::{EffectGraph, GraphNode};
use filmcraft_gpu::{AnalogStandard, CompositeSignalParams, GpuCompositor, GpuOp};
use serde_json::{Value, json};

#[cfg(not(target_os = "hermit"))]
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(not(target_os = "hermit"))]
use std::net::{TcpListener, TcpStream};
#[cfg(all(unix, not(target_os = "hermit")))]
use std::os::unix::fs::PermissionsExt;
#[cfg(all(unix, not(target_os = "hermit")))]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(not(target_os = "hermit"))]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_os = "hermit"))]
use std::thread;
#[cfg(not(target_os = "hermit"))]
use std::time::Duration;

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "splicy-studio";
const SERVER_VERSION: &str = "0.2.10";

/// Permission tier enforced on MCP `tools/call` requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McpPermissionMode {
    /// Read-only inspection, status, listing, and shader probe/compile preview.
    Observe,
    /// In-memory timeline, VJ, modulation, and variation editing; blocks disk/network writes.
    Edit,
    /// Full unrestricted access including export and file/network import.
    FullControl,
}

impl McpPermissionMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "observe" => Some(Self::Observe),
            "edit" => Some(Self::Edit),
            "full" | "full_control" => Some(Self::FullControl),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Observe => "observe",
            Self::Edit => "edit",
            Self::FullControl => "full_control",
        }
    }

    pub fn allows_command(self, cmd: &str) -> Result<(), String> {
        match self {
            Self::FullControl => Ok(()),
            Self::Observe => {
                let allowed = cmd.ends_with(".inspect")
                    || cmd.ends_with(".status")
                    || cmd.contains(".list")
                    || cmd.ends_with("List")
                    || cmd == "scopes.read"
                    || cmd == "variations.list";
                if allowed {
                    Ok(())
                } else {
                    Err(format!(
                        "permission denied: command `{cmd}` is blocked in MCP `observe` mode (read-only inspection only)"
                    ))
                }
            }
            Self::Edit => {
                let blocked = cmd.starts_with("export.")
                    || cmd == "file.exportMedia"
                    || cmd == "file.import"
                    || cmd.starts_with("streamtube.import");
                if blocked {
                    Err(format!(
                        "permission denied: command `{cmd}` is blocked in MCP `edit` mode (requires `full_control`)"
                    ))
                } else {
                    Ok(())
                }
            }
        }
    }

    pub fn allows_gpu_op(self, op: &str) -> Result<(), String> {
        match self {
            Self::FullControl | Self::Edit => Ok(()),
            Self::Observe => match op {
                "probe" | "compile_isf" | "compile_graph" | "list_analog_glitch_ops" => Ok(()),
                _ => Err(format!(
                    "permission denied: gpu shader op `{op}` is blocked in MCP `observe` mode (probe/compile only)"
                )),
            },
        }
    }
}

/// Generate a copy-paste MCP client configuration snippet (`antigravity`, `claude`, `cursor`, `codex`).
pub fn mcp_config_snippet(client: &str, mode: McpPermissionMode, connect_addr: Option<&str>) -> Result<String, String> {
    let mut args: Vec<String> = vec!["--mcp".to_string()];
    if mode != McpPermissionMode::FullControl {
        args.push("--mcp-mode".to_string());
        args.push(mode.as_str().to_string());
    }
    if let Some(addr) = connect_addr.filter(|a| !a.trim().is_empty()) {
        args.push("--connect".to_string());
        args.push(addr.to_string());
    }

    match client.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "antigravity" | "claude" | "claude_desktop" | "cursor" => {
            let doc = json!({
                "mcpServers": {
                    "splicy-studio": {
                        "command": "splicy-studio",
                        "args": args
                    }
                }
            });
            serde_json::to_string_pretty(&doc).map_err(|e| format!("failed to serialize MCP config JSON: {e}"))
        }
        "codex" => {
            let quoted_args: Vec<String> = args
                .iter()
                .map(|a| format!("\"{}\"", a.replace('\\', "\\\\").replace('"', "\\\"")))
                .collect();
            Ok(format!(
                "[mcp_servers.splicy-studio]\ncommand = \"splicy-studio\"\nargs = [{}]\n",
                quoted_args.join(", ")
            ))
        }
        other => Err(format!(
            "unknown MCP config client `{other}` (expected: antigravity, claude, cursor, codex)"
        )),
    }
}

/// Native MCP JSON-RPC 2.0 server backed by either an in-process [`Session`] or a remote
/// Splicy Studio GUI instance reachable over [`LiveBridge`].
pub struct McpServer {
    pub session: Session,
    remote_addr: Option<String>,
    permission_mode: McpPermissionMode,
}

impl McpServer {
    /// Construct a new MCP server using `session` for local execution, or forwarding
    /// session commands over TCP/Unix socket to `remote_addr` when `--connect` is set.
    pub fn new(session: Session, remote_addr: Option<String>) -> Self {
        Self {
            session,
            remote_addr,
            permission_mode: McpPermissionMode::FullControl,
        }
    }

    /// Override the active [`McpPermissionMode`] for this server.
    pub fn with_permission_mode(mut self, mode: McpPermissionMode) -> Self {
        self.permission_mode = mode;
        self
    }

    /// Process a single newline-delimited JSON-RPC 2.0 message and return an optional
    /// serialized JSON-RPC response line (`None` for notifications and blank lines).
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }

        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return Some(encode_error(Value::Null, -32700, &format!("Parse error: {e}")));
            }
        };

        let id = req.get("id").cloned();
        let Some(method) = req.get("method").and_then(Value::as_str) else {
            return id.map(|req_id| encode_error(req_id, -32600, "Invalid Request: missing `method`"));
        };

        // Notifications have no `id` (or are explicitly `notifications/*`); never reply to them.
        if method == "notifications/initialized" || (method.starts_with("notifications/") && id.is_none()) {
            return None;
        }
        let Some(req_id) = id else {
            return None;
        };

        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let outcome: Result<Value, (i64, String)> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "prompts": {}
                },
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION
                }
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => Ok(self.handle_tool_call(&params)),
            "resources/list" => Ok(json!({ "resources": resource_definitions() })),
            "resources/read" => self.handle_resource_read(&params),
            "prompts/list" => Ok(json!({ "prompts": prompt_definitions() })),
            "prompts/get" => self.handle_prompt_get(&params),
            other => Err((-32601, format!("Method not found: {other}"))),
        };

        Some(match outcome {
            Ok(result) => encode_result(req_id, result),
            Err((code, msg)) => encode_error(req_id, code, &msg),
        })
    }

    fn execute_command(&mut self, command: &str, params: Value) -> Result<Value, String> {
        #[cfg(not(target_os = "hermit"))]
        if let Some(addr) = self.remote_addr.as_deref() {
            return forward_remote_command(addr, command, params);
        }
        #[cfg(target_os = "hermit")]
        if self.remote_addr.is_some() {
            return Err("remote bridge is not available on hermit target".to_string());
        }
        self.session.execute(command, params).map_err(|e| e.to_string())
    }

    fn handle_tool_call(&mut self, params: &Value) -> Value {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return tool_error("missing required `name` in tools/call params");
        };
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

        let result = match name {
            "splicy_smart_action" => self.tool_smart_action(&args),
            "splicy_vj_live" => self.tool_action_dispatch(&args, "vj."),
            "splicy_mod_patch" => self.tool_action_dispatch(&args, ""),
            "splicy_gpu_shader" => self.tool_gpu_shader(&args),
            "splicy_timeline_audio" => self.tool_action_dispatch(&args, ""),
            "splicy_run_command" => self.tool_run_command(&args),
            other => Err(format!("unknown tool `{other}`")),
        };

        match result {
            Ok(val) => tool_ok(&val),
            Err(err) => tool_error(&err),
        }
    }

    fn tool_smart_action(&mut self, args: &Value) -> Result<Value, String> {
        let command = args
            .get("command")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing required `command` string".to_string())?;
        let extra = args.get("params").cloned().unwrap_or_else(|| json!({}));

        if command.starts_with("skills.") {
            self.permission_mode.allows_command(command)?;
            self.execute_command(command, extra)
        } else {
            self.permission_mode.allows_command("skills.run")?;
            let head = command
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_start_matches('/')
                .to_ascii_lowercase();
            if matches!(head.as_str(), "import-url" | "import_url" | "vj-import-url" | "vj_import_url") {
                self.permission_mode.allows_command("streamtube.importUrl")?;
            }
            self.execute_command("skills.run", json!({ "command": command, "args": extra }))
        }
    }

    fn tool_action_dispatch(&mut self, args: &Value, default_prefix: &str) -> Result<Value, String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing required `action` string".to_string())?;
        let params = args.get("params").cloned().unwrap_or_else(|| json!({}));

        let cmd = if !default_prefix.is_empty() && !action.contains('.') {
            format!("{default_prefix}{action}")
        } else {
            action.to_string()
        };
        self.permission_mode.allows_command(&cmd)?;
        self.execute_command(&cmd, params)
    }

    fn tool_run_command(&mut self, args: &Value) -> Result<Value, String> {
        let command = args
            .get("command")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing required `command` string".to_string())?;
        let params = args.get("params").cloned().unwrap_or_else(|| json!({}));
        self.permission_mode.allows_command(command)?;
        self.execute_command(command, params)
    }

    fn tool_gpu_shader(&self, args: &Value) -> Result<Value, String> {
        let op = args
            .get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                "missing required `op` (\"probe\" | \"compile_isf\" | \"compile_graph\" | \"list_analog_glitch_ops\" | \"run_analog_pipeline\" | \"run_glitch_op\")".to_string()
            })?;
        self.permission_mode.allows_gpu_op(op)?;

        match op {
            "probe" => {
                let comp = GpuCompositor::probe();
                let caps = comp.caps();
                Ok(json!({
                    "info": comp.engine.info(),
                    "isHardwareGpu": comp.engine.is_hardware_gpu(),
                    "caps": {
                        "adjustSide": caps.adjust_side
                    }
                }))
            }
            "compile_isf" => {
                let isf_source = args
                    .get("isfSource")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required `isfSource` string for op=\"compile_isf\"".to_string())?;
                let compiled = compile_isf_to_wgsl(isf_source)?;
                let uniforms: Vec<Value> = compiled
                    .uniform_fields
                    .iter()
                    .map(|f| {
                        json!({
                            "name": f.name,
                            "byteOffset": f.byte_offset
                        })
                    })
                    .collect();
                let images: Vec<Value> = compiled
                    .image_bindings
                    .iter()
                    .map(|(name, binding)| json!({ "name": name, "binding": binding }))
                    .collect();
                Ok(json!({
                    "description": compiled.spec.description,
                    "credit": compiled.spec.credit,
                    "categories": compiled.spec.categories,
                    "passCount": compiled.pass_count,
                    "uniformBufferSize": compiled.uniform_buffer_size,
                    "uniformFields": uniforms,
                    "imageBindings": images,
                    "wgsl": compiled.wgsl_source
                }))
            }
            "compile_graph" => {
                let nodes_val = args
                    .get("nodes")
                    .cloned()
                    .ok_or_else(|| "missing required `nodes` array for op=\"compile_graph\"".to_string())?;
                let nodes: Vec<GraphNode> = serde_json::from_value(nodes_val)
                    .map_err(|e| format!("invalid `nodes` array: {e}"))?;
                let graph = EffectGraph::with_nodes(nodes);
                let hash = graph.graph_hash();
                let wgsl = graph.compile_wgsl();
                Ok(json!({
                    "nodeCount": graph.nodes.len(),
                    "graphHash": format!("{hash:016x}"),
                    "graphHashU64": hash,
                    "wgsl": wgsl
                }))
            }
            "list_analog_glitch_ops" => Ok(list_analog_glitch_ops_json()),
            "run_analog_pipeline" => run_analog_pipeline_mcp(args),
            "run_glitch_op" => run_glitch_op_mcp(args),
            other => Err(format!(
                "unknown gpu shader op `{other}` (expected \"probe\", \"compile_isf\", \"compile_graph\", \"list_analog_glitch_ops\", \"run_analog_pipeline\", or \"run_glitch_op\")"
            )),
        }
    }

    fn handle_resource_read(&mut self, params: &Value) -> Result<Value, (i64, String)> {
        let Some(uri) = params.get("uri").and_then(Value::as_str) else {
            return Err((-32602, "missing required `uri` parameter".to_string()));
        };

        let payload: Value = match uri {
            "splicy://session/state" => self
                .execute_command("project.inspect", json!({}))
                .map_err(|e| (-32000, e))?,
            "splicy://vj/deck" => self
                .execute_command("vj.inspect", json!({}))
                .map_err(|e| (-32000, e))?,
            "splicy://modulation/routes" => self
                .execute_command("mod.listRoutes", json!({}))
                .map_err(|e| (-32000, e))?,
            "splicy://streamtube/library" => self
                .execute_command("streamtube.status", json!({}))
                .map_err(|e| (-32000, e))?,
            "splicy://commands/catalog" => {
                let specs = command_specs();
                let items: Vec<Value> = specs
                    .iter()
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "label": c.label,
                            "menu": c.menu,
                            "shortcut": c.shortcut,
                            "params": c.params,
                            "journal": c.journal
                        })
                    })
                    .collect();
                json!({
                    "count": items.len(),
                    "commands": items
                })
            }
            other => return Err((-32602, format!("unknown resource uri: {other}"))),
        };

        let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
        Ok(json!({
            "contents": [{
                "uri": uri,
                "mimeType": "application/json",
                "text": text
            }]
        }))
    }

    fn handle_prompt_get(&self, params: &Value) -> Result<Value, (i64, String)> {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return Err((-32602, "missing required `name` parameter".to_string()));
        };
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

        let (description, text) = match name {
            "prepare-live-vj-set" => {
                let bpm = args.get("bpm").and_then(Value::as_f64).unwrap_or(128.0);
                let vibe = args.get("vibe").and_then(Value::as_str).unwrap_or("neon cyberpunk");
                (
                    "Build and arm a live multi-layer VJ performance deck.",
                    format!(
                        "Prepare a live Splicy Studio VJ set at {bpm} BPM with a '{vibe}' visual vibe:\n\
                         1. Call `splicy_vj_live` with `vj.populateDemoDeck` (or inspect `splicy://vj/deck`).\n\
                         2. Set tempo via `vj.setBpm` to {bpm} and trigger a starting scene.\n\
                         3. Wire audio-reactive modulation routes via `splicy_mod_patch` (`mod.addRoute`).\n\
                         4. Store 3 recallable scenes with `vj.storeScene` and confirm deck readiness."
                    ),
                )
            }
            "record-vj-to-music-video" => {
                let style = args.get("look").and_then(Value::as_str).unwrap_or("cinematic neon");
                (
                    "Record a live VJ session and finish it as a graded timeline edit.",
                    format!(
                        "Turn a live VJ performance into a finished music video with '{style}' colour grading:\n\
                         1. Configure the VJ deck via `splicy_vj_live` and capture the performance to the timeline.\n\
                         2. Run `splicy_smart_action` with `/beat-cut` to mark and align cuts to the beat.\n\
                         3. Apply `/color-look` with prompt '{style}' and `/even-levels` for master loudness."
                    ),
                )
            }
            "polish-podcast-and-shorts" => {
                let platform = args.get("platform").and_then(Value::as_str).unwrap_or("youtube");
                (
                    "Clean dialogue audio, level loudness, and spin out 9:16 vertical shorts.",
                    format!(
                        "Polish a podcast/interview edit and generate vertical shorts for {platform}:\n\
                         1. Inspect `splicy://session/state` to verify the active sequence.\n\
                         2. Run `splicy_smart_action` with `/clean-up-audio` (preset `podcast_clean`).\n\
                         3. Run `/even-levels` targeting `{platform}` and `/duck-music` if background music is present.\n\
                         4. Run `/vertical-shorts` to create a 1080x1920 9:16 reframed sequence."
                    ),
                )
            }
            "design-3d-fractal-stage" => {
                let prompt = args
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("crystalline mandelbulb cathedral");
                (
                    "Design an audio-reactive 3D SDF fractal stage and verify GPU shader compilation.",
                    format!(
                        "Design a 3D SDF fractal stage inspired by '{prompt}':\n\
                         1. Call `splicy_gpu_shader` with `op: \"probe\"` to inspect the active GPU backend.\n\
                         2. Call `splicy_vj_live` with `vj.fractalPrompt` using prompt '{prompt}'.\n\
                         3. Add an LFO via `vj.setLfo` and patch modulation routes via `splicy_mod_patch`.\n\
                         4. Store the look with `vj.storeScene`."
                    ),
                )
            }
            other => return Err((-32602, format!("unknown prompt name: {other}"))),
        };

        Ok(json!({
            "description": description,
            "messages": [{
                "role": "user",
                "content": {
                    "type": "text",
                    "text": text
                }
            }]
        }))
    }
}

fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "splicy_smart_action",
            "description": "Run a Splicy Studio slash smart action (e.g. /clean-up-audio, /import-url, /vj-import-url, /vj-build-set, /vj-vibe-look, /vj-record-to-timeline, /vj-audio-react, /vj-stem-reactive, /vj-auto-shorts, /vj-analog-glitch, /color-look, /beat-cut).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Slash command or skills.* id (e.g. \"/clean-up-audio\", \"/import-url\", \"/vj-import-url\", \"/vj-build-set\", \"/vj-analog-glitch\", \"/color-look\", \"/beat-cut\")."
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional action arguments object."
                    }
                },
                "required": ["command"]
            }
        }),
        json!({
            "name": "splicy_vj_live",
            "description": "Control the live VJ workstation deck (clip pads, A/B crossfader, analog composite signal, video interlacing, line/sync disruption, pixel sort/scramble/datamosh, 3D SDF fractals, scenes, LFOs, transport, scratch, live audio PCM analysis).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "VJ engine action (e.g. \"vj.populateDemoDeck\", \"vj.triggerClip\", \"vj.setCrossfader\", \"vj.setInterlace\", \"vj.setAnalogComposite\", \"vj.setGlitch\", \"vj.resetAnalogFeedback\", \"vj.setFractal\", \"vj.fractalPrompt\", \"vj.storeScene\", \"vj.recallScene\", \"vj.setLfo\", \"vj.setTransport\", \"vj.scratch\", \"vj.feedAudioPcm\")."
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional parameters for the VJ action."
                    }
                },
                "required": ["action"]
            }
        }),
        json!({
            "name": "splicy_mod_patch",
            "description": "Patch audio/LFO/macro modulation routes (including vj.interlace.*, vj.sync.*, vj.analog.*, vj.glitch.*, vj.masterFx.<slot>.<param>, vj.layer.<layer>.fx.<slot>.<param>) and MIDI/OSC control presets.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Modulation or control command (e.g. \"mod.addRoute\", \"mod.listRoutes\", \"mod.clear\", \"mod.setMacro\", \"control.loadPreset\", \"control.setOscOut\")."
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional parameters for the modulation or control action."
                    }
                },
                "required": ["action"]
            }
        }),
        json!({
            "name": "splicy_gpu_shader",
            "description": "Probe the Splicy GPU backend, compile Vidvox ISF shaders or fused EffectGraphs to WGSL, list analog/glitch GPU ops (13..=19), or execute the 4-pass analog composite pipeline and digital glitch kernels on a deterministic test frame.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["probe", "compile_isf", "compile_graph", "list_analog_glitch_ops", "run_analog_pipeline", "run_glitch_op"],
                        "description": "GPU operation to perform."
                    },
                    "isfSource": {
                        "type": "string",
                        "description": "ISF .fs shader source (required when op is \"compile_isf\")."
                    },
                    "nodes": {
                        "type": "array",
                        "description": "Ordered array of EffectGraph GraphNode objects (required when op is \"compile_graph\").",
                        "items": { "type": "object" }
                    },
                    "glitchOp": {
                        "type": "string",
                        "enum": ["video_interlace", "line_sync_disrupt", "pixel_sort", "address_scramble", "datamosh", "feedback_rescan"],
                        "description": "Glitch kernel to execute when op is \"run_glitch_op\"."
                    },
                    "width": {
                        "type": "integer",
                        "description": "Synthetic test frame width in pixels (16..=4096, default 128)."
                    },
                    "height": {
                        "type": "integer",
                        "description": "Synthetic test frame height in pixels (16..=4096, default 128)."
                    },
                    "frames": {
                        "type": "integer",
                        "description": "Number of consecutive frames to run for \"run_analog_pipeline\" (1..=8, default 2)."
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional kernel/pipeline parameter overrides for \"run_analog_pipeline\" or \"run_glitch_op\"."
                    }
                },
                "required": ["op"]
            }
        }),
        json!({
            "name": "splicy_timeline_audio",
            "description": "Run timeline, media import, StreamTube YouTube/URL import & library sync (streamtube.importUrl, streamtube.importToVjPad, streamtube.syncLibrary, streamtube.search, streamtube.setBridge, streamtube.status), stem separation, voice cleanup, colour white-balance, and scope inspection actions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Timeline/audio/colour/StreamTube action (e.g. \"file.openDemoProject\", \"file.import\", \"streamtube.importUrl\", \"streamtube.importToVjPad\", \"streamtube.syncLibrary\", \"streamtube.search\", \"streamtube.setBridge\", \"streamtube.status\", \"moan.exportStems\", \"moan.voiceCleanup\", \"lumetri.whiteBalanceSample\", \"scopes.read\")."
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional parameters for the action."
                    }
                },
                "required": ["action"]
            }
        }),
        json!({
            "name": "splicy_run_command",
            "description": "Universal escape hatch to execute any registered Splicy Studio Session command by id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Registered command id (see splicy://commands/catalog)."
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional command parameters object."
                    }
                },
                "required": ["command"]
            }
        }),
    ]
}

fn list_analog_glitch_ops_json() -> Value {
    json!({
        "ops": [
            {
                "name": "video_interlace",
                "opCode": 13,
                "defaults": {
                    "mode": 0,
                    "topFirst": true,
                    "lineHeight": 1,
                    "combAmount": 0.45,
                    "scanlineSkipProb": 0.0,
                    "timeSec": 0.0,
                    "mix": 1.0
                }
            },
            {
                "name": "line_sync_disrupt",
                "opCode": 14,
                "defaults": {
                    "hsyncTear": 0.25,
                    "hsyncShear": 0.0,
                    "vsyncRoll": 0.0,
                    "frameCollapse": 0.0,
                    "bitCrushBits": 8,
                    "posterizeLevels": 64,
                    "timeSec": 0.0,
                    "seed": 1337
                }
            },
            {
                "name": "analog_composite",
                "opCode": 15,
                "defaults": {
                    "standard": "NTSC_358",
                    "bandwidth14Mhz": 0.75,
                    "dotCrawl": 0.25,
                    "ycCrosstalk": 0.20,
                    "chromaBleed": 0.30,
                    "burstPhaseDeg": 0.0,
                    "hueDrift": 0.15,
                    "rgbSplitPx": 2.0,
                    "voltageFold": 0.0,
                    "foldResonance": 0.35,
                    "looseSync": 0.15,
                    "echoDecay": 0.45,
                    "rescanFeedback": 0.25,
                    "rescanZoom": 1.015,
                    "rescanRotateDeg": 0.5,
                    "timeSec": 0.0,
                    "mix": 1.0
                }
            },
            {
                "name": "pixel_sort",
                "opCode": 16,
                "defaults": {
                    "direction": 0,
                    "sortKey": 0,
                    "thresholdLow": 0.20,
                    "thresholdHigh": 0.85,
                    "maxSpanPx": 128,
                    "reverse": false,
                    "mix": 1.0
                }
            },
            {
                "name": "address_scramble",
                "opCode": 17,
                "defaults": {
                    "scrambleAmount": 0.40,
                    "blockSize": 16,
                    "xorMask": 27,
                    "strideSkew": 0,
                    "channelShift": 0,
                    "seed": 42
                }
            },
            {
                "name": "datamosh",
                "opCode": 18,
                "defaults": {
                    "amount": 0.65,
                    "blockSize": 16,
                    "mvWarp": 1.50,
                    "dropIFrames": true,
                    "fbCorrupt": 0.20,
                    "seed": 777
                }
            },
            {
                "name": "feedback_rescan",
                "opCode": 19,
                "defaults": {
                    "echoDecay": 0.45,
                    "rescanFeedback": 0.25,
                    "zoom": 1.015,
                    "rotateDeg": 0.5
                }
            }
        ]
    })
}

fn synthetic_smpte_gradient_image(w: usize, h: usize, phase: usize) -> Image {
    const BARS: [[f32; 3]; 7] = [
        [0.75, 0.75, 0.75],
        [0.75, 0.75, 0.00],
        [0.00, 0.75, 0.75],
        [0.00, 0.75, 0.00],
        [0.75, 0.00, 0.75],
        [0.75, 0.00, 0.00],
        [0.00, 0.00, 0.75],
    ];
    let mut img = Image::new(w, h);
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    for y in 0..h {
        let v = y as f32 / hf;
        for x in 0..w {
            let u = x as f32 / wf;
            let bar_idx = (((x + phase * 3) * 7) / w.max(1)) % 7;
            let rgb = if y * 3 < h * 2 {
                BARS[bar_idx]
            } else {
                let ramp = (u + (phase as f32) * 0.05).fract();
                [ramp, (1.0 - ramp) * 0.8 + 0.1, (v * 0.7 + 0.2).clamp(0.0, 1.0)]
            };
            let i = (y * w + x) * 4;
            img.px[i] = rgb[0];
            img.px[i + 1] = rgb[1];
            img.px[i + 2] = rgb[2];
            img.px[i + 3] = 1.0;
        }
    }
    img
}

fn image_metrics(img: &Image) -> (bool, f64, String) {
    let mut all_finite = true;
    let mut luma_sum = 0.0_f64;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut px_count = 0usize;
    for px in img.px.chunks_exact(4) {
        if !px.iter().all(|v| v.is_finite()) {
            all_finite = false;
        } else {
            luma_sum += 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
        }
        for &c in px {
            let q = if c.is_finite() { (c.clamp(0.0, 4.0) * 1024.0).round() as u32 } else { u32::MAX };
            for b in q.to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        px_count += 1;
    }
    let luma_mean = if px_count > 0 { luma_sum / px_count as f64 } else { 0.0 };
    (all_finite, luma_mean, format!("{hash:016x}"))
}

fn json_f32(obj: Option<&Value>, camel: &str, snake: &str, default: f32) -> f32 {
    obj.and_then(|o| o.get(camel).or_else(|| o.get(snake)))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn json_u32(obj: Option<&Value>, camel: &str, snake: &str, default: u32) -> u32 {
    obj.and_then(|o| o.get(camel).or_else(|| o.get(snake)))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as u32)
        .unwrap_or(default)
}

fn json_i32(obj: Option<&Value>, camel: &str, snake: &str, default: i32) -> i32 {
    obj.and_then(|o| o.get(camel).or_else(|| o.get(snake)))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .map(|v| v.round() as i32)
        .unwrap_or(default)
}

fn json_bool(obj: Option<&Value>, camel: &str, snake: &str, default: bool) -> bool {
    obj.and_then(|o| o.get(camel).or_else(|| o.get(snake)))
        .and_then(Value::as_bool)
        .unwrap_or(default)
}

fn parse_composite_params(p: Option<&Value>) -> CompositeSignalParams {
    let mut cfg = CompositeSignalParams::default();
    if let Some(std_s) = p.and_then(|o| o.get("standard")).and_then(Value::as_str)
        && std_s.to_ascii_lowercase().contains("pal")
    {
        cfg.standard = AnalogStandard::Pal443;
    }
    cfg.bandwidth_14mhz = json_f32(p, "bandwidth14Mhz", "bandwidth_14mhz", cfg.bandwidth_14mhz).clamp(0.05, 1.0);
    cfg.dot_crawl = json_f32(p, "dotCrawl", "dot_crawl", cfg.dot_crawl).clamp(0.0, 1.0);
    cfg.yc_crosstalk = json_f32(p, "ycCrosstalk", "yc_crosstalk", cfg.yc_crosstalk).clamp(0.0, 1.0);
    cfg.chroma_bleed = json_f32(p, "chromaBleed", "chroma_bleed", cfg.chroma_bleed).clamp(0.0, 1.0);
    cfg.burst_phase_deg = json_f32(p, "burstPhaseDeg", "burst_phase_deg", cfg.burst_phase_deg).clamp(-180.0, 180.0);
    cfg.hue_drift = json_f32(p, "hueDrift", "hue_drift", cfg.hue_drift).clamp(0.0, 1.0);
    cfg.rgb_split_px = json_f32(p, "rgbSplitPx", "rgb_split_px", cfg.rgb_split_px).clamp(0.0, 32.0);
    cfg.voltage_fold = json_f32(p, "voltageFold", "voltage_fold", cfg.voltage_fold).clamp(0.0, 1.0);
    cfg.fold_resonance = json_f32(p, "foldResonance", "fold_resonance", cfg.fold_resonance).clamp(0.0, 1.0);
    cfg.loose_sync = json_f32(p, "looseSync", "loose_sync", cfg.loose_sync).clamp(0.0, 1.0);
    cfg.echo_decay = json_f32(p, "echoDecay", "echo_decay", cfg.echo_decay).clamp(0.0, 0.98);
    cfg.rescan_feedback = json_f32(p, "rescanFeedback", "rescan_feedback", cfg.rescan_feedback).clamp(0.0, 0.95);
    cfg.rescan_zoom = json_f32(p, "rescanZoom", "rescan_zoom", cfg.rescan_zoom).clamp(0.85, 1.15);
    cfg.rescan_rotate_deg = json_f32(p, "rescanRotateDeg", "rescan_rotate_deg", cfg.rescan_rotate_deg).clamp(-15.0, 15.0);
    cfg.time_sec = json_f32(p, "timeSec", "time_sec", cfg.time_sec).max(0.0);
    cfg.mix = json_f32(p, "mix", "mix", cfg.mix).clamp(0.0, 1.0);
    cfg
}

fn run_analog_pipeline_mcp(args: &Value) -> Result<Value, String> {
    let w = args.get("width").and_then(Value::as_u64).unwrap_or(128).clamp(16, 4096) as usize;
    let h = args.get("height").and_then(Value::as_u64).unwrap_or(128).clamp(16, 4096) as usize;
    let frames = args.get("frames").and_then(Value::as_u64).unwrap_or(2).clamp(1, 8) as usize;
    let mut cfg = parse_composite_params(args.get("params"));

    let mut comp = GpuCompositor::probe();
    comp.reset_analog_history();
    let backend = comp.engine.info().backend.label().to_string();
    let base_time = cfg.time_sec;
    let mut out = Image::new(w, h);
    let t0 = std::time::Instant::now();
    for f in 0..frames {
        let src = synthetic_smpte_gradient_image(w, h, f);
        cfg.time_sec = base_time + (f as f32) / 30.0;
        out = comp.run_analog_composite_pipeline(&src, &cfg);
    }
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (all_finite, luma_mean, checksum) = image_metrics(&out);

    Ok(json!({
        "backend": backend,
        "width": w,
        "height": h,
        "frames": frames,
        "latencyMs": latency_ms,
        "allFinite": all_finite,
        "lumaMean": luma_mean,
        "checksumFnv1a": checksum,
    }))
}

fn build_glitch_gpu_op(name: &str, p: Option<&Value>) -> Result<(GpuOp, bool), String> {
    match name {
        "video_interlace" => Ok((
            GpuOp::VideoInterlace {
                mode: json_u32(p, "mode", "mode", 0),
                top_first: json_bool(p, "topFirst", "top_first", true),
                line_height: json_u32(p, "lineHeight", "line_height", 1).clamp(1, 16),
                comb_amount: json_f32(p, "combAmount", "comb_amount", 0.45).clamp(0.0, 1.0),
                scanline_skip_prob: json_f32(p, "scanlineSkipProb", "scanline_skip_prob", 0.0).clamp(0.0, 1.0),
                time_sec: json_f32(p, "timeSec", "time_sec", 0.0).max(0.0),
                mix: json_f32(p, "mix", "mix", 1.0).clamp(0.0, 1.0),
            },
            true,
        )),
        "line_sync_disrupt" => Ok((
            GpuOp::LineSyncDisrupt {
                hsync_tear: json_f32(p, "hsyncTear", "hsync_tear", 0.25).clamp(0.0, 1.0),
                hsync_shear: json_f32(p, "hsyncShear", "hsync_shear", 0.0).clamp(-1.0, 1.0),
                vsync_roll: json_f32(p, "vsyncRoll", "vsync_roll", 0.0).clamp(-1.0, 1.0),
                frame_collapse: json_f32(p, "frameCollapse", "frame_collapse", 0.0).clamp(0.0, 1.0),
                bit_crush_bits: json_u32(p, "bitCrushBits", "bit_crush_bits", 8).clamp(1, 8),
                posterize_levels: json_u32(p, "posterizeLevels", "posterize_levels", 64).clamp(2, 64),
                time_sec: json_f32(p, "timeSec", "time_sec", 0.0).max(0.0),
                seed: json_u32(p, "seed", "seed", 1337).min(65535),
            },
            false,
        )),
        "pixel_sort" => Ok((
            GpuOp::PixelSort {
                direction: json_u32(p, "direction", "direction", 0).min(2),
                sort_key: json_u32(p, "sortKey", "sort_key", 0).min(3),
                threshold_low: json_f32(p, "thresholdLow", "threshold_low", 0.20).clamp(0.0, 1.0),
                threshold_high: json_f32(p, "thresholdHigh", "threshold_high", 0.85).clamp(0.0, 1.0),
                max_span_px: json_u32(p, "maxSpanPx", "max_span_px", 128).clamp(4, 512),
                reverse: json_bool(p, "reverse", "reverse", false),
                mix: json_f32(p, "mix", "mix", 1.0).clamp(0.0, 1.0),
            },
            false,
        )),
        "address_scramble" => Ok((
            GpuOp::AddressScramble {
                scramble_amount: json_f32(p, "scrambleAmount", "scramble_amount", 0.40).clamp(0.0, 1.0),
                block_size: json_u32(p, "blockSize", "block_size", 16).clamp(2, 128),
                xor_mask: json_u32(p, "xorMask", "xor_mask", 27).min(65535),
                stride_skew: json_i32(p, "strideSkew", "stride_skew", 0).clamp(-64, 64),
                channel_shift: json_u32(p, "channelShift", "channel_shift", 0).min(3),
                seed: json_u32(p, "seed", "seed", 42).min(65535),
            },
            false,
        )),
        "datamosh" => Ok((
            GpuOp::Datamosh {
                amount: json_f32(p, "amount", "amount", 0.65).clamp(0.0, 1.0),
                block_size: json_u32(p, "blockSize", "block_size", 16).clamp(4, 32),
                mv_warp: json_f32(p, "mvWarp", "mv_warp", 1.50).clamp(0.0, 4.0),
                drop_i_frames: json_bool(p, "dropIFrames", "drop_i_frames", true),
                fb_corrupt: json_f32(p, "fbCorrupt", "fb_corrupt", 0.20).clamp(0.0, 1.0),
                seed: json_u32(p, "seed", "seed", 777).min(65535),
            },
            true,
        )),
        "feedback_rescan" => Ok((
            GpuOp::FeedbackRescan {
                echo_decay: json_f32(p, "echoDecay", "echo_decay", 0.45).clamp(0.0, 0.98),
                rescan_feedback: json_f32(p, "rescanFeedback", "rescan_feedback", 0.25).clamp(0.0, 0.95),
                zoom: json_f32(p, "zoom", "rescan_zoom", 1.015).clamp(0.85, 1.15),
                rotate_deg: json_f32(p, "rotateDeg", "rescan_rotate_deg", 0.5).clamp(-15.0, 15.0),
            },
            true,
        )),
        other => Err(format!(
            "unknown glitch op `{other}` (expected video_interlace|line_sync_disrupt|pixel_sort|address_scramble|datamosh|feedback_rescan)"
        )),
    }
}

fn run_glitch_op_mcp(args: &Value) -> Result<Value, String> {
    let op_name = args
        .get("glitchOp")
        .or_else(|| args.get("glitch_op"))
        .or_else(|| args.get("opName"))
        .or_else(|| args.get("kind"))
        .or_else(|| args.get("effect"))
        .and_then(Value::as_str)
        .ok_or_else(|| "missing `glitchOp` for op=\"run_glitch_op\"".to_string())?;
    let w = args.get("width").and_then(Value::as_u64).unwrap_or(128).clamp(16, 4096) as usize;
    let h = args.get("height").and_then(Value::as_u64).unwrap_or(128).clamp(16, 4096) as usize;
    let (gpu_op, needs_second) = build_glitch_gpu_op(op_name, args.get("params"))?;

    let src_a = synthetic_smpte_gradient_image(w, h, 0);
    let src_b = synthetic_smpte_gradient_image(w, h, 1);
    let mut comp = GpuCompositor::probe();
    let backend = comp.engine.info().backend.label().to_string();
    let t0 = std::time::Instant::now();
    let out = comp.engine.run(&src_a, if needs_second { Some(&src_b) } else { None }, gpu_op);
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (all_finite, luma_mean, checksum) = image_metrics(&out);

    Ok(json!({
        "op": op_name,
        "backend": backend,
        "width": w,
        "height": h,
        "latencyMs": latency_ms,
        "allFinite": all_finite,
        "lumaMean": luma_mean,
        "checksumFnv1a": checksum,
    }))
}

fn resource_definitions() -> Vec<Value> {
    vec![
        json!({
            "uri": "splicy://session/state",
            "name": "Session State",
            "description": "Current Splicy Studio project, sequences, selection, and playhead state.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "splicy://vj/deck",
            "name": "VJ Deck State",
            "description": "Live VJ workstation layers, pads, crossfader, fractals, LFOs, and scenes.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "splicy://modulation/routes",
            "name": "Modulation Routes",
            "description": "Active audio-reactive, LFO, and macro modulation patch routes.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "splicy://commands/catalog",
            "name": "Command Catalog",
            "description": "Complete catalog of registered Splicy Studio Session commands and parameter schemas.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "splicy://streamtube/library",
            "name": "StreamTube Library",
            "description": "StreamTube YouTube/URL download bridge configuration, library sync status, and imported media items.",
            "mimeType": "application/json"
        }),
    ]
}

fn prompt_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "prepare-live-vj-set",
            "description": "Build and arm a live multi-layer VJ performance deck.",
            "arguments": [
                { "name": "bpm", "description": "Target tempo in BPM (default 128).", "required": false },
                { "name": "vibe", "description": "Visual mood/aesthetic (default \"neon cyberpunk\").", "required": false }
            ]
        }),
        json!({
            "name": "record-vj-to-music-video",
            "description": "Record a live VJ session and finish it as a beat-synced, graded music video.",
            "arguments": [
                { "name": "look", "description": "Color grade look description (default \"cinematic neon\").", "required": false }
            ]
        }),
        json!({
            "name": "polish-podcast-and-shorts",
            "description": "Clean dialogue audio, normalize loudness, duck music, and generate 9:16 vertical shorts.",
            "arguments": [
                { "name": "platform", "description": "Target loudness platform (default \"youtube\").", "required": false }
            ]
        }),
        json!({
            "name": "design-3d-fractal-stage",
            "description": "Design an audio-reactive 3D SDF fractal stage and verify GPU shader capabilities.",
            "arguments": [
                { "name": "prompt", "description": "Fractal stage visual prompt.", "required": false }
            ]
        }),
    ]
}

fn tool_ok(value: &Value) -> Value {
    let text = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false
    })
}

fn tool_error(msg: &str) -> Value {
    let text = serde_json::to_string(&json!({ "error": msg })).unwrap_or_else(|_| "{\"error\":\"serialization error\"}".to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true
    })
}

fn encode_result(id: Value, result: Value) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    }))
    .unwrap_or_else(|_| "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"encode failure\"}}".to_string())
}

fn encode_error(id: Value, code: i64, message: &str) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    }))
    .unwrap_or_else(|_| "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"encode failure\"}}".to_string())
}

/// Run the MCP server over standard input / standard output (newline-delimited JSON-RPC 2.0).
#[cfg(not(target_os = "hermit"))]
pub fn run_stdio(remote_addr: Option<String>, permission_mode: McpPermissionMode) {
    let mut server = McpServer::new(Session::default(), remote_addr).with_permission_mode(permission_mode);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        if let Some(resp) = server.handle_line(&line) {
            if writeln!(out, "{resp}").is_err() || out.flush().is_err() {
                break;
            }
        }
    }
}

#[cfg(not(target_os = "hermit"))]
fn exchange_bridge_stream<S: Read + Write>(mut stream: S, addr: &str, command: &str, params: Value) -> Result<Value, String> {
    let payload = serde_json::to_string(&json!({
        "command": command,
        "params": params
    }))
    .map_err(|e| format!("failed to encode request: {e}"))?;

    writeln!(stream, "{payload}").map_err(|e| format!("failed to send request to {addr}: {e}"))?;
    stream.flush().map_err(|e| format!("failed to flush request to {addr}: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut response_line = String::new();
    let n = reader
        .read_line(&mut response_line)
        .map_err(|e| format!("failed to read response from {addr}: {e}"))?;
    if n == 0 {
        return Err(format!("remote bridge at {addr} closed connection"));
    }

    let resp: Value = serde_json::from_str(response_line.trim())
        .map_err(|e| format!("invalid JSON response from {addr}: {e}"))?;
    if resp.get("ok").and_then(Value::as_bool) == Some(true) {
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    } else {
        let err = resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("remote command failed");
        Err(err.to_string())
    }
}

#[cfg(not(target_os = "hermit"))]
fn forward_remote_command(addr: &str, command: &str, params: Value) -> Result<Value, String> {
    if let Some(socket_path) = addr.strip_prefix("unix:") {
        #[cfg(all(unix, not(target_os = "hermit")))]
        {
            if socket_path.trim().is_empty() {
                return Err("empty unix socket path after `unix:`".to_string());
            }
            let stream = UnixStream::connect(socket_path).map_err(|e| format!("failed to connect to {addr}: {e}"))?;
            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            return exchange_bridge_stream(stream, addr, command, params);
        }
        #[cfg(not(all(unix, not(target_os = "hermit"))))]
        {
            let _ = socket_path;
            return Err("unix domain socket bridge is only supported on Unix desktop hosts".to_string());
        }
    }

    let stream = TcpStream::connect(addr).map_err(|e| format!("failed to connect to {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    exchange_bridge_stream(stream, addr, command, params)
}

#[cfg(not(target_os = "hermit"))]
struct BridgeRequest {
    command: String,
    params: Value,
    reply: Sender<Result<Value, String>>,
}

/// Live GUI TCP / Private Unix Domain Socket bridge (`--listen <addr>` or `--listen unix:<path>`):
/// accepts newline-delimited `{"command":"...","params":{...}}` requests on a background listener
/// thread and dispatches them safely on the GUI/engine thread whenever [`LiveBridge::poll`] is called.
#[cfg(not(target_os = "hermit"))]
pub struct LiveBridge {
    local_addr: String,
    rx: Receiver<BridgeRequest>,
    #[cfg(all(unix, not(target_os = "hermit")))]
    unix_socket_path: Option<std::path::PathBuf>,
}

#[cfg(not(target_os = "hermit"))]
impl Drop for LiveBridge {
    fn drop(&mut self) {
        #[cfg(all(unix, not(target_os = "hermit")))]
        if let Some(path) = self.unix_socket_path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(not(target_os = "hermit"))]
impl LiveBridge {
    /// Bind a TCP (`127.0.0.1:7070`) or private Unix domain socket (`unix:/tmp/splicy.sock`,
    /// mode `0600`) listener and spawn a background acceptor thread.
    pub fn bind(addr: &str) -> Result<Self, String> {
        if let Some(socket_path) = addr.strip_prefix("unix:") {
            #[cfg(all(unix, not(target_os = "hermit")))]
            {
                let trimmed = socket_path.trim();
                if trimmed.is_empty() {
                    return Err("empty unix socket path after `unix:`".to_string());
                }
                let path = std::path::PathBuf::from(trimmed);
                if std::fs::symlink_metadata(&path).is_ok() {
                    let _ = std::fs::remove_file(&path);
                }
                let listener = UnixListener::bind(&path).map_err(|e| format!("bind unix:{trimmed}: {e}"))?;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                    .map_err(|e| format!("chmod 0600 {trimmed}: {e}"))?;

                let local_addr = format!("unix:{trimmed}");
                let (tx, rx) = mpsc::channel::<BridgeRequest>();

                thread::Builder::new()
                    .name("splicy-mcp-unix-bridge".to_string())
                    .spawn(move || {
                        for incoming in listener.incoming() {
                            let Ok(stream) = incoming else { continue };
                            let conn_tx = tx.clone();
                            let _ = thread::Builder::new()
                                .name("splicy-mcp-unix-client".to_string())
                                .spawn(move || {
                                    let Ok(write_stream) = stream.try_clone() else { return };
                                    handle_bridge_io(stream, write_stream, conn_tx);
                                });
                        }
                    })
                    .map_err(|e| format!("spawn unix listener thread: {e}"))?;

                return Ok(Self {
                    local_addr,
                    rx,
                    unix_socket_path: Some(path),
                });
            }
            #[cfg(not(all(unix, not(target_os = "hermit"))))]
            {
                let _ = socket_path;
                return Err("unix domain socket bridge is only supported on Unix desktop hosts".to_string());
            }
        }

        let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| addr.to_string());
        let (tx, rx) = mpsc::channel::<BridgeRequest>();

        thread::Builder::new()
            .name("splicy-mcp-bridge".to_string())
            .spawn(move || {
                for incoming in listener.incoming() {
                    let Ok(stream) = incoming else { continue };
                    let conn_tx = tx.clone();
                    let _ = thread::Builder::new()
                        .name("splicy-mcp-client".to_string())
                        .spawn(move || {
                            let Ok(write_stream) = stream.try_clone() else { return };
                            handle_bridge_io(stream, write_stream, conn_tx);
                        });
                }
            })
            .map_err(|e| format!("spawn listener thread: {e}"))?;

        Ok(Self {
            local_addr,
            rx,
            #[cfg(all(unix, not(target_os = "hermit")))]
            unix_socket_path: None,
        })
    }

    /// The bound socket address (useful when binding to port `0` or a `unix:<path>` socket).
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Drain all queued remote command requests and execute them against `session`,
    /// returning the number of requests processed.
    pub fn poll(&self, session: &mut Session) -> usize {
        let mut count = 0usize;
        while let Ok(req) = self.rx.try_recv() {
            let outcome = session.execute(&req.command, req.params).map_err(|e| e.to_string());
            let _ = req.reply.send(outcome);
            count += 1;
        }
        count
    }
}

#[cfg(not(target_os = "hermit"))]
fn handle_bridge_io<R: Read, W: Write>(reader_stream: R, mut writer: W, tx: Sender<BridgeRequest>) {
    let reader = BufReader::new(reader_stream);

    for line_res in reader.lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(v) => {
                if let Some(command) = v.get("command").and_then(Value::as_str) {
                    let params = v.get("params").cloned().unwrap_or_else(|| json!({}));
                    let (reply_tx, reply_rx) = mpsc::channel();
                    if tx
                        .send(BridgeRequest {
                            command: command.to_string(),
                            params,
                            reply: reply_tx,
                        })
                        .is_err()
                    {
                        break;
                    }
                    match reply_rx.recv_timeout(Duration::from_secs(10)) {
                        Ok(Ok(result)) => json!({ "ok": true, "result": result }),
                        Ok(Err(e)) => json!({ "ok": false, "error": e }),
                        Err(_) => json!({ "ok": false, "error": "session poll timeout" }),
                    }
                } else {
                    json!({ "ok": false, "error": "missing `command` string" })
                }
            }
            Err(e) => json!({ "ok": false, "error": format!("invalid JSON: {e}") }),
        };

        let encoded = serde_json::to_string(&response)
            .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"encode error\"}".to_string());
        if writeln!(writer, "{encoded}").is_err() || writer.flush().is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rpc(server: &mut McpServer, req: Value) -> Value {
        let line = serde_json::to_string(&req).expect("serialize request");
        let resp = server.handle_line(&line).expect("expected JSON-RPC response");
        serde_json::from_str(&resp).expect("valid JSON-RPC response")
    }

    #[test]
    fn mcp_initialize_ping_and_notification() {
        let mut server = McpServer::new(Session::default(), None);

        let init = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {}
            }),
        );
        assert_eq!(init["jsonrpc"], "2.0");
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(init["result"]["serverInfo"]["name"], "splicy-studio");
        assert_eq!(init["result"]["serverInfo"]["version"], "0.2.10");
        assert!(init["result"]["capabilities"]["tools"].is_object());
        assert!(init["result"]["capabilities"]["resources"].is_object());
        assert!(init["result"]["capabilities"]["prompts"].is_object());

        // Notification returns None.
        let notif = server.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        assert!(notif.is_none());

        // Ping returns empty object.
        let ping = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }));
        assert_eq!(ping["result"], json!({}));
    }

    #[test]
    fn mcp_tools_list_returns_six_curated_tools() {
        let mut server = McpServer::new(Session::default(), None);
        let resp = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }));
        let tools = resp["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 6);

        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(
            names,
            vec![
                "splicy_smart_action",
                "splicy_vj_live",
                "splicy_mod_patch",
                "splicy_gpu_shader",
                "splicy_timeline_audio",
                "splicy_run_command",
            ]
        );
    }

    #[test]
    fn mcp_tools_call_vj_live_and_run_command() {
        let mut server = McpServer::new(Session::default(), None);

        // Populate VJ demo deck.
        let vj_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "splicy_vj_live",
                    "arguments": {
                        "action": "vj.populateDemoDeck",
                        "params": {}
                    }
                }
            }),
        );
        assert_eq!(vj_resp["result"]["isError"], false);
        let text = vj_resp["result"]["content"][0]["text"].as_str().expect("text");
        let parsed: Value = serde_json::from_str(text).expect("json payload");
        assert!(parsed["filledPads"].as_u64().unwrap_or(0) > 0);

        // Set crossfader via splicy_vj_live.
        let xf_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "splicy_vj_live",
                    "arguments": {
                        "action": "vj.setCrossfader",
                        "params": { "value": 0.75 }
                    }
                }
            }),
        );
        assert_eq!(xf_resp["result"]["isError"], false);
        let xf_payload: Value =
            serde_json::from_str(xf_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert!((xf_payload["crossfader"].as_f64().unwrap_or(0.0) - 0.75).abs() < 1e-5);

        // Universal escape hatch: splicy_run_command.
        let cmd_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "splicy_run_command",
                    "arguments": {
                        "command": "project.inspect",
                        "params": {}
                    }
                }
            }),
        );
        assert_eq!(cmd_resp["result"]["isError"], false);
        let proj: Value =
            serde_json::from_str(cmd_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert!(proj.is_object());
    }

    #[test]
    fn mcp_tools_call_gpu_shader_probe_isf_and_graph() {
        let mut server = McpServer::new(Session::default(), None);

        // 1. probe
        let probe_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "splicy_gpu_shader",
                    "arguments": { "op": "probe" }
                }
            }),
        );
        assert_eq!(probe_resp["result"]["isError"], false);
        let probe: Value =
            serde_json::from_str(probe_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert!(probe["info"]["name"].is_string());

        // 2. compile_isf
        let isf = r#"/*{
            "DESCRIPTION": "Solid pulse",
            "CREDIT": "Splicy",
            "CATEGORIES": ["Generator"],
            "INPUTS": [
                { "NAME": "gain", "TYPE": "float", "DEFAULT": 0.5, "MIN": 0.0, "MAX": 1.0 }
            ]
        }*/
        void main() {
            vec2 uv = isf_FragNormCoord;
            gl_FragColor = vec4(uv.x * gain, uv.y, 0.5, 1.0);
        }"#;
        let isf_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "splicy_gpu_shader",
                    "arguments": {
                        "op": "compile_isf",
                        "isfSource": isf
                    }
                }
            }),
        );
        assert_eq!(isf_resp["result"]["isError"], false);
        let isf_out: Value =
            serde_json::from_str(isf_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert_eq!(isf_out["description"], "Solid pulse");
        assert!(isf_out["wgsl"].as_str().unwrap_or("").contains("@fragment"));

        // 3. compile_graph
        let graph_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "splicy_gpu_shader",
                    "arguments": {
                        "op": "compile_graph",
                        "nodes": [
                            { "type": "rgbSplit", "amount": 4.0 },
                            { "type": "invert", "mix": 0.5 }
                        ]
                    }
                }
            }),
        );
        assert_eq!(graph_resp["result"]["isError"], false);
        let graph_out: Value =
            serde_json::from_str(graph_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert_eq!(graph_out["nodeCount"], 2);
        assert!(graph_out["wgsl"].as_str().unwrap_or("").contains("@compute"));
    }

    #[test]
    fn mcp_resources_list_and_read() {
        let mut server = McpServer::new(Session::default(), None);

        let list = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 30, "method": "resources/list" }));
        let resources = list["result"]["resources"].as_array().expect("resources");
        assert_eq!(resources.len(), 5);

        for uri in [
            "splicy://session/state",
            "splicy://vj/deck",
            "splicy://modulation/routes",
            "splicy://commands/catalog",
            "splicy://streamtube/library",
        ] {
            let read = rpc(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 31,
                    "method": "resources/read",
                    "params": { "uri": uri }
                }),
            );
            let contents = read["result"]["contents"].as_array().expect("contents");
            assert_eq!(contents.len(), 1);
            assert_eq!(contents[0]["uri"], uri);
            assert_eq!(contents[0]["mimeType"], "application/json");
            let parsed: Value = serde_json::from_str(contents[0]["text"].as_str().expect("text")).expect("json");
            assert!(parsed.is_object());
        }
    }

    #[test]
    fn mcp_prompts_list_and_get() {
        let mut server = McpServer::new(Session::default(), None);

        let list = rpc(&mut server, json!({ "jsonrpc": "2.0", "id": 40, "method": "prompts/list" }));
        let prompts = list["result"]["prompts"].as_array().expect("prompts");
        assert_eq!(prompts.len(), 4);

        for name in [
            "prepare-live-vj-set",
            "record-vj-to-music-video",
            "polish-podcast-and-shorts",
            "design-3d-fractal-stage",
        ] {
            let got = rpc(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 41,
                    "method": "prompts/get",
                    "params": { "name": name }
                }),
            );
            let msgs = got["result"]["messages"].as_array().expect("messages");
            assert_eq!(msgs.len(), 1);
            assert_eq!(msgs[0]["role"], "user");
            assert!(!msgs[0]["content"]["text"].as_str().unwrap_or("").is_empty());
        }
    }

    #[cfg(not(target_os = "hermit"))]
    #[test]
    fn mcp_live_bridge_remote_roundtrip() {
        let bridge = LiveBridge::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = bridge.local_addr().to_string();

        let client_handle = thread::spawn(move || {
            let mut remote_server = McpServer::new(Session::default(), Some(addr));
            rpc(
                &mut remote_server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 50,
                    "method": "tools/call",
                    "params": {
                        "name": "splicy_vj_live",
                        "arguments": {
                            "action": "vj.setCrossfader",
                            "params": { "value": 0.42 }
                        }
                    }
                }),
            )
        });

        let mut gui_session = Session::default();
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            if bridge.poll(&mut gui_session) > 0 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        let resp = client_handle.join().expect("client thread");
        assert_eq!(resp["result"]["isError"], false);
        let payload: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert!((payload["crossfader"].as_f64().unwrap_or(0.0) - 0.42).abs() < 1e-5);
    }

    #[test]
    fn mcp_gpu_shader_lists_and_runs_analog_and_glitch_ops() {
        let mut server = McpServer::new(Session::default(), None);

        let list_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 60,
                "method": "tools/call",
                "params": {
                    "name": "splicy_gpu_shader",
                    "arguments": { "op": "list_analog_glitch_ops" }
                }
            }),
        );
        assert_eq!(list_resp["result"]["isError"], false);
        let list_json: Value =
            serde_json::from_str(list_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert_eq!(list_json["ops"].as_array().expect("ops array").len(), 7);

        let analog_resp = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 61,
                "method": "tools/call",
                "params": {
                    "name": "splicy_gpu_shader",
                    "arguments": {
                        "op": "run_analog_pipeline",
                        "width": 64,
                        "height": 64,
                        "frames": 2,
                        "params": { "standard": "PAL_443", "voltageFold": 0.35 }
                    }
                }
            }),
        );
        assert_eq!(analog_resp["result"]["isError"], false);
        let analog_json: Value =
            serde_json::from_str(analog_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert_eq!(analog_json["allFinite"], true);
        assert_eq!(analog_json["width"], 64);
        assert_eq!(analog_json["frames"], 2);
        assert!(!analog_json["checksumFnv1a"].as_str().unwrap_or("").is_empty());

        for glitch_op in [
            "video_interlace",
            "line_sync_disrupt",
            "pixel_sort",
            "address_scramble",
            "datamosh",
            "feedback_rescan",
        ] {
            let g_resp = rpc(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 62,
                    "method": "tools/call",
                    "params": {
                        "name": "splicy_gpu_shader",
                        "arguments": {
                            "op": "run_glitch_op",
                            "glitchOp": glitch_op,
                            "width": 64,
                            "height": 64
                        }
                    }
                }),
            );
            assert_eq!(g_resp["result"]["isError"], false, "glitch op {glitch_op}");
            let g_json: Value =
                serde_json::from_str(g_resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
            assert_eq!(g_json["op"], glitch_op);
            assert_eq!(g_json["allFinite"], true);
        }
    }

    #[test]
    fn mcp_permission_observe_blocks_mutations_and_allows_inspection() {
        assert_eq!(McpPermissionMode::parse("observe"), Some(McpPermissionMode::Observe));
        assert_eq!(McpPermissionMode::parse("edit"), Some(McpPermissionMode::Edit));
        assert_eq!(McpPermissionMode::parse("full"), Some(McpPermissionMode::FullControl));
        assert_eq!(McpPermissionMode::parse("full_control"), Some(McpPermissionMode::FullControl));
        assert_eq!(McpPermissionMode::parse("nope"), None);

        let mut server = McpServer::new(Session::default(), None).with_permission_mode(McpPermissionMode::Observe);

        // Allowed: project.inspect, variations.list, gpu probe & compile_graph
        let inspect = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 70,
                "method": "tools/call",
                "params": {
                    "name": "splicy_run_command",
                    "arguments": { "command": "project.inspect", "params": {} }
                }
            }),
        );
        assert_eq!(inspect["result"]["isError"], false);

        let var_list = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 71,
                "method": "tools/call",
                "params": {
                    "name": "splicy_run_command",
                    "arguments": { "command": "variations.list", "params": {} }
                }
            }),
        );
        assert_eq!(var_list["result"]["isError"], false);

        let probe = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 72,
                "method": "tools/call",
                "params": {
                    "name": "splicy_gpu_shader",
                    "arguments": { "op": "probe" }
                }
            }),
        );
        assert_eq!(probe["result"]["isError"], false);

        // Blocked: mutating VJ command and variations.explore
        let blocked_vj = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 73,
                "method": "tools/call",
                "params": {
                    "name": "splicy_vj_live",
                    "arguments": { "action": "vj.setCrossfader", "params": { "value": 0.5 } }
                }
            }),
        );
        assert_eq!(blocked_vj["result"]["isError"], true);
        assert!(blocked_vj["result"]["content"][0]["text"].as_str().unwrap_or("").contains("permission denied"));

        let blocked_explore = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 74,
                "method": "tools/call",
                "params": {
                    "name": "splicy_smart_action",
                    "arguments": { "command": "/explore-variations", "params": { "seed": 1 } }
                }
            }),
        );
        assert_eq!(blocked_explore["result"]["isError"], true);
    }

    #[test]
    fn mcp_permission_edit_allows_vj_variations_and_blocks_exports() {
        let mut server = McpServer::new(Session::default(), None).with_permission_mode(McpPermissionMode::Edit);

        let vj_ok = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 80,
                "method": "tools/call",
                "params": {
                    "name": "splicy_vj_live",
                    "arguments": { "action": "vj.setCrossfader", "params": { "value": 0.65 } }
                }
            }),
        );
        assert_eq!(vj_ok["result"]["isError"], false);

        let var_ok = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 81,
                "method": "tools/call",
                "params": {
                    "name": "splicy_run_command",
                    "arguments": { "command": "variations.explore", "params": { "seed": 12, "count": 4 } }
                }
            }),
        );
        assert_eq!(var_ok["result"]["isError"], false);

        for blocked_cmd in ["export.start", "file.import", "streamtube.importUrl"] {
            let resp = rpc(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 82,
                    "method": "tools/call",
                    "params": {
                        "name": "splicy_run_command",
                        "arguments": { "command": blocked_cmd, "params": {} }
                    }
                }),
            );
            assert_eq!(resp["result"]["isError"], true, "expected {blocked_cmd} to be blocked in edit mode");
            assert!(resp["result"]["content"][0]["text"].as_str().unwrap_or("").contains("permission denied"));
        }
    }

    #[test]
    fn mcp_config_snippet_generates_valid_json_and_toml() {
        for client in ["antigravity", "claude", "cursor"] {
            let out = mcp_config_snippet(client, McpPermissionMode::Edit, Some("unix:/tmp/splicy.sock"))
                .expect("valid json client");
            let parsed: Value = serde_json::from_str(&out).expect("valid JSON snippet");
            assert_eq!(parsed["mcpServers"]["splicy-studio"]["command"], "splicy-studio");
            let args = parsed["mcpServers"]["splicy-studio"]["args"].as_array().expect("args array");
            assert_eq!(
                args,
                &vec![
                    json!("--mcp"),
                    json!("--mcp-mode"),
                    json!("edit"),
                    json!("--connect"),
                    json!("unix:/tmp/splicy.sock"),
                ]
            );
        }

        let codex = mcp_config_snippet("codex", McpPermissionMode::Observe, None).expect("codex toml");
        assert!(codex.contains("[mcp_servers.splicy-studio]"));
        assert!(codex.contains("command = \"splicy-studio\""));
        assert!(codex.contains("\"--mcp\""));
        assert!(codex.contains("\"--mcp-mode\""));
        assert!(codex.contains("\"observe\""));

        assert!(mcp_config_snippet("unknown-client", McpPermissionMode::FullControl, None).is_err());
    }

    #[cfg(all(unix, not(target_os = "hermit")))]
    #[test]
    fn mcp_live_bridge_unix_socket_roundtrip_and_mode_0600() {
        let dir = filmcraft_engine::private_temp_dir().expect("private temp dir");
        let sock_path = dir.join(format!("splicy-mcp-test-{}.sock", std::process::id()));
        let addr = format!("unix:{}", sock_path.display());

        let bridge = LiveBridge::bind(&addr).expect("bind unix socket");
        let mode = std::fs::metadata(&sock_path).expect("stat socket").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let connect_addr = bridge.local_addr().to_string();
        let client_handle = thread::spawn(move || {
            let mut remote_server = McpServer::new(Session::default(), Some(connect_addr));
            rpc(
                &mut remote_server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 90,
                    "method": "tools/call",
                    "params": {
                        "name": "splicy_vj_live",
                        "arguments": {
                            "action": "vj.setCrossfader",
                            "params": { "value": 0.33 }
                        }
                    }
                }),
            )
        });

        let mut gui_session = Session::default();
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            if bridge.poll(&mut gui_session) > 0 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        let resp = client_handle.join().expect("client thread");
        assert_eq!(resp["result"]["isError"], false);
        let payload: Value =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert!((payload["crossfader"].as_f64().unwrap_or(0.0) - 0.33).abs() < 1e-5);
    }

    #[test]
    fn mcp_variations_explore_apply_branch_list_and_slash_skill() {
        let mut server = McpServer::new(Session::default(), None);

        // /explore-variations via splicy_smart_action (deterministic seed)
        let r1 = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 91,
                "method": "tools/call",
                "params": {
                    "name": "splicy_smart_action",
                    "arguments": {
                        "command": "/explore-variations",
                        "params": { "seed": 4242, "count": 5, "strength": 0.4 }
                    }
                }
            }),
        );
        assert_eq!(r1["result"]["isError"], false);
        let p1: Value = serde_json::from_str(r1["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert_eq!(p1["seed"], 4242);
        assert_eq!(p1["count"], 5);
        assert_eq!(p1["cards"].as_array().expect("cards").len(), 5);
        let card2_seed = p1["cards"][2]["seed"].as_u64().expect("card2 seed");
        let card2_xf = p1["cards"][2]["crossfader"].as_f64().expect("card2 xf");

        // Apply card 2
        let r2 = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 92,
                "method": "tools/call",
                "params": {
                    "name": "splicy_run_command",
                    "arguments": {
                        "command": "variations.apply",
                        "params": { "index": 2 }
                    }
                }
            }),
        );
        assert_eq!(r2["result"]["isError"], false);
        assert!((f64::from(server.session.vj.crossfader) - card2_xf).abs() < 1e-5);

        // Branch from card 2
        let r3 = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 93,
                "method": "tools/call",
                "params": {
                    "name": "splicy_run_command",
                    "arguments": {
                        "command": "variations.branch",
                        "params": { "index": 2, "strength": 0.2, "count": 4 }
                    }
                }
            }),
        );
        assert_eq!(r3["result"]["isError"], false);
        let p3: Value = serde_json::from_str(r3["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert_eq!(p3["parentIndex"], 2);
        assert_eq!(p3["parentSeed"], card2_seed);
        assert_eq!(p3["count"], 4);

        // List current variations
        let r4 = rpc(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 94,
                "method": "tools/call",
                "params": {
                    "name": "splicy_run_command",
                    "arguments": {
                        "command": "variations.list",
                        "params": {}
                    }
                }
            }),
        );
        assert_eq!(r4["result"]["isError"], false);
        let p4: Value = serde_json::from_str(r4["result"]["content"][0]["text"].as_str().expect("text")).expect("json");
        assert_eq!(p4["count"], 4);
        assert_eq!(p4["lastSeed"], p3["seed"]);
    }
}
