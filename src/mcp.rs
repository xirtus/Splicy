//! Native built-in MCP Server (Model Context Protocol `2024-11-05`, JSON-RPC 2.0 over stdio)
//! and Live GUI TCP Bridge (`--listen <addr>` / `--mcp --connect <addr>`) for Splicy Studio.
//!
//! Pure JSON-RPC protocol handling (`McpServer::handle_line`) is platform-independent so it
//! compiles cleanly on both desktop hosts and SexOS (`target_os = "hermit"`). TCP networking
//! (`LiveBridge` and remote forwarding) and the stdio loop are gated under
//! `#[cfg(not(target_os = "hermit"))]`.

#![forbid(unsafe_code)]

use filmcraft_engine::{Session, command_specs};
use filmcraft_gpu::GpuCompositor;
use filmcraft_gpu::isf_compiler::compile_isf_to_wgsl;
use filmcraft_gpu::shader_graph::{EffectGraph, GraphNode};
use serde_json::{Value, json};

#[cfg(not(target_os = "hermit"))]
use std::io::{BufRead, BufReader, Write};
#[cfg(not(target_os = "hermit"))]
use std::net::{TcpListener, TcpStream};
#[cfg(not(target_os = "hermit"))]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_os = "hermit"))]
use std::thread;
#[cfg(not(target_os = "hermit"))]
use std::time::Duration;

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "splicy-studio";
const SERVER_VERSION: &str = "0.2.10";

/// Native MCP JSON-RPC 2.0 server backed by either an in-process [`Session`] or a remote
/// Splicy Studio GUI instance reachable over [`LiveBridge`].
pub struct McpServer {
    pub session: Session,
    remote_addr: Option<String>,
}

impl McpServer {
    /// Construct a new MCP server using `session` for local execution, or forwarding
    /// session commands over TCP to `remote_addr` when `--connect` is set.
    pub fn new(session: Session, remote_addr: Option<String>) -> Self {
        Self { session, remote_addr }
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
            return forward_tcp_command(addr, command, params);
        }
        #[cfg(target_os = "hermit")]
        if self.remote_addr.is_some() {
            return Err("remote TCP bridge is not available on hermit target".to_string());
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
            self.execute_command(command, extra)
        } else {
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
        self.execute_command(command, params)
    }

    fn tool_gpu_shader(&self, args: &Value) -> Result<Value, String> {
        let op = args
            .get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing required `op` (\"probe\" | \"compile_isf\" | \"compile_graph\")".to_string())?;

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
            other => Err(format!("unknown gpu shader op `{other}` (expected \"probe\", \"compile_isf\", or \"compile_graph\")")),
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
            "description": "Run a Splicy Studio slash smart action (e.g. /clean-up-audio, /import-url, /vj-import-url, /vj-build-set, /vj-vibe-look, /vj-record-to-timeline, /vj-audio-react, /vj-stem-reactive, /vj-auto-shorts, /color-look, /beat-cut).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Slash command or skills.* id (e.g. \"/clean-up-audio\", \"/import-url\", \"/vj-import-url\", \"/vj-build-set\", \"/color-look\", \"/beat-cut\")."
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
            "description": "Control the live VJ workstation deck (clip pads, A/B crossfader, 3D SDF fractals, scenes, LFOs, transport, scratch, live audio PCM analysis).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "VJ engine action (e.g. \"vj.populateDemoDeck\", \"vj.triggerClip\", \"vj.setCrossfader\", \"vj.setFractal\", \"vj.fractalPrompt\", \"vj.storeScene\", \"vj.recallScene\", \"vj.setLfo\", \"vj.setTransport\", \"vj.scratch\", \"vj.feedAudioPcm\")."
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
            "description": "Patch audio/LFO/macro modulation routes and MIDI/OSC control presets.",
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
            "description": "Probe the Splicy GPU backend, compile Vidvox ISF shaders to WGSL, or compile a fused single-shader EffectGraph to WGSL.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["probe", "compile_isf", "compile_graph"],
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
pub fn run_stdio(remote_addr: Option<String>) {
    let mut server = McpServer::new(Session::default(), remote_addr);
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
fn forward_tcp_command(addr: &str, command: &str, params: Value) -> Result<Value, String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("failed to connect to {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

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
struct BridgeRequest {
    command: String,
    params: Value,
    reply: Sender<Result<Value, String>>,
}

/// Live GUI TCP bridge (`--listen <addr>`): accepts newline-delimited
/// `{"command":"...","params":{...}}` requests on a background listener thread and dispatches
/// them safely on the GUI/engine thread whenever [`LiveBridge::poll`] is called.
#[cfg(not(target_os = "hermit"))]
pub struct LiveBridge {
    local_addr: String,
    rx: Receiver<BridgeRequest>,
}

#[cfg(not(target_os = "hermit"))]
impl LiveBridge {
    /// Bind a TCP listener on `addr` (e.g. `127.0.0.1:7070` or `127.0.0.1:0`) and spawn
    /// a background acceptor thread.
    pub fn bind(addr: &str) -> Result<Self, String> {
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
                        .spawn(move || handle_bridge_connection(stream, conn_tx));
                }
            })
            .map_err(|e| format!("spawn listener thread: {e}"))?;

        Ok(Self { local_addr, rx })
    }

    /// The bound socket address (useful when binding to port `0`).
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
fn handle_bridge_connection(stream: TcpStream, tx: Sender<BridgeRequest>) {
    let Ok(write_stream) = stream.try_clone() else { return };
    let mut writer = write_stream;
    let reader = BufReader::new(stream);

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
}
