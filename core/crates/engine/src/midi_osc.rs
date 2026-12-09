//! Universal MIDI 1.0 & OSC 1.0 Controller Mapping + Learn Engine (`control.*`).
//!
//! Maps any MIDI Note, Control Change (CC), Pitch Bend, or Open Sound Control (OSC 1.0)
//! address to **any** Splicy command and parameter (VJ clip pads, column scenes, A/B
//! crossfader, layer opacity/blend/ChromaKey/LumaKey, 3D SDF fractal morph/fold/feedback,
//! Lumetri grades, audio mixer faders, or Splicy Smart Actions).
//!
//! Pure Rust, zero external crates, `#![forbid(unsafe_code)]`, works identically on macOS,
//! Linux, Windows, and SexOS (`x86_64-sex-std`).

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::net::UdpSocket;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, str_p, u64_p};
use crate::{Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal: true, named: crate::commands::NamedKeys::NONE }
}

fn query(id: &'static str, label: &'static str, params: &'static str, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled: always, run, journal: false, named: crate::commands::NamedKeys::NONE }
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        query("control.inspect", "Inspect MIDI / OSC Mappings", "{}", inspect),
        spec(
            "control.bind",
            "Bind MIDI / OSC Control",
            &["VJ", "MIDI / OSC"],
            r#"{"source":obj,"target":obj}"#,
            always,
            bind,
        ),
        spec("control.unbind", "Remove MIDI / OSC Mapping", &["VJ", "MIDI / OSC"], r#"{"id":str}"#, always, unbind),
        spec("control.clear", "Clear All MIDI / OSC Mappings", &["VJ", "MIDI / OSC"], "{}", always, clear),
        spec(
            "control.learnStart",
            "Start MIDI / OSC Learn",
            &["VJ", "MIDI / OSC"],
            r#"{"command":str,"params":obj?,"valueKey":str?,"min":n=0,"max":n=1,"curve":"linear"|"log"|"toggle"|"momentary"|"trigger"|"relativeEncoder"?,"invert":bool=false}"#,
            always,
            learn_start,
        ),
        spec("control.learnCancel", "Cancel MIDI / OSC Learn", &["VJ", "MIDI / OSC"], "{}", always, learn_cancel),
        spec(
            "control.loadPreset",
            "Load MIDI / OSC Controller Preset",
            &["VJ", "MIDI / OSC"],
            r#"{"preset":"midi_keyboard_32"|"apc40_launchpad"|"touchosc_resolume"}"#,
            always,
            load_preset,
        ),
        spec("control.midiBytes", "Process Raw MIDI 1.0 Bytes", &[], r#"{"bytes":[n]}"#, always, midi_bytes),
        spec(
            "control.oscPacket",
            "Process OSC 1.0 Packet or Message",
            &[],
            r#"{"bytes":[n]?,"address":str?,"value":n?}"#,
            always,
            osc_packet,
        ),
        spec("control.startOsc", "Start OSC UDP Listener", &["VJ", "MIDI / OSC"], r#"{"port":n=7000}"#, always, start_osc),
        spec("control.stopOsc", "Stop OSC UDP Listener", &["VJ", "MIDI / OSC"], "{}", always, stop_osc),
        spec("control.pollOsc", "Poll Incoming OSC UDP Packets", &[], "{}", always, poll_osc),
        spec("control.setOscOut", "Set OSC Out UDP Target", &["VJ", "MIDI / OSC"], r#"{"addr":str}"#, always, set_osc_out),
        spec("control.sendOsc", "Send OSC 1.0 Float Packet", &["VJ", "MIDI / OSC"], r#"{"address":str,"value":n}"#, always, send_osc),
        query("control.exportMap", "Export MIDI / OSC Mapping Profile", "{}", export_map),
        spec("control.importMap", "Import MIDI / OSC Mapping Profile", &["VJ", "MIDI / OSC"], r#"{"mappings":[obj]}"#, always, import_map),
    ]
}

// ------------------------------------------------------------------------------------- MIDI 1.0

/// Decoded MIDI 1.0 channel voice message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidiMessage {
    NoteOn { channel: u8, note: u8, velocity: u8 },
    NoteOff { channel: u8, note: u8, velocity: u8 },
    ControlChange { channel: u8, cc: u8, value: u8 },
    PitchBend { channel: u8, value: u16 },
    ProgramChange { channel: u8, program: u8 },
}

impl MidiMessage {
    /// Parse a standard 2- or 3-byte MIDI 1.0 channel voice message.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        let status = *bytes.first()?;
        if status < 0x80 || status >= 0xF0 {
            return None;
        }
        let kind = status & 0xF0;
        let channel = (status & 0x0F) + 1; // 1-based MIDI channel (1..=16)
        match kind {
            0x80 if bytes.len() >= 3 => Some(Self::NoteOff { channel, note: bytes[1] & 0x7F, velocity: bytes[2] & 0x7F }),
            0x90 if bytes.len() >= 3 => {
                let note = bytes[1] & 0x7F;
                let vel = bytes[2] & 0x7F;
                if vel == 0 {
                    Some(Self::NoteOff { channel, note, velocity: 0 })
                } else {
                    Some(Self::NoteOn { channel, note, velocity: vel })
                }
            }
            0xB0 if bytes.len() >= 3 => Some(Self::ControlChange { channel, cc: bytes[1] & 0x7F, value: bytes[2] & 0x7F }),
            0xC0 if bytes.len() >= 2 => Some(Self::ProgramChange { channel, program: bytes[1] & 0x7F }),
            0xE0 if bytes.len() >= 3 => {
                let lsb = (bytes[1] & 0x7F) as u16;
                let msb = (bytes[2] & 0x7F) as u16;
                Some(Self::PitchBend { channel, value: (msb << 7) | lsb })
            }
            _ => None,
        }
    }

    pub fn to_source_and_norm(self) -> (ControlSource, f64, bool, String) {
        match self {
            Self::NoteOn { channel, note, velocity } => (
                ControlSource::MidiNote { channel: Some(channel), note },
                velocity as f64 / 127.0,
                true,
                format!("Ch{channel} Note {note} On (vel {velocity})"),
            ),
            Self::NoteOff { channel, note, .. } => (
                ControlSource::MidiNote { channel: Some(channel), note },
                0.0,
                false,
                format!("Ch{channel} Note {note} Off"),
            ),
            Self::ControlChange { channel, cc, value } => (
                ControlSource::MidiCc { channel: Some(channel), cc },
                value as f64 / 127.0,
                value >= 64,
                format!("Ch{channel} CC{cc} = {value}"),
            ),
            Self::PitchBend { channel, value } => (
                ControlSource::MidiPitchBend { channel: Some(channel) },
                value as f64 / 16383.0,
                value >= 8192,
                format!("Ch{channel} PitchBend = {value}"),
            ),
            Self::ProgramChange { channel, program } => (
                ControlSource::MidiProgram { channel: Some(channel), program },
                1.0,
                true,
                format!("Ch{channel} Program {program}"),
            ),
        }
    }
}

// ------------------------------------------------------------------------------------- OSC 1.0

/// Decoded OSC 1.0 message (address + numeric/bool arguments).
#[derive(Clone, Debug, PartialEq)]
pub struct OscMessage {
    pub address: String,
    pub value: f64,
    pub pressed: bool,
}

fn read_osc_string(buf: &[u8], pos: &mut usize) -> Option<String> {
    let start = *pos;
    if start >= buf.len() {
        return None;
    }
    let nul = buf[start..].iter().position(|&b| b == 0)?;
    let s = std::str::from_utf8(&buf[start..start + nul]).ok()?.to_string();
    let padded = (nul + 1 + 3) & !3;
    *pos = (start + padded).min(buf.len());
    Some(s)
}

impl OscMessage {
    /// Parse one or more OSC 1.0 messages (supports both single messages and `#bundle` packets).
    pub fn parse_packet(buf: &[u8]) -> Vec<Self> {
        if buf.starts_with(b"#bundle\0") && buf.len() >= 16 {
            let mut out = Vec::new();
            let mut pos = 16usize; // skip "#bundle\0" + 8-byte timetag
            while pos + 4 <= buf.len() {
                let len = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
                pos += 4;
                if len == 0 || pos + len > buf.len() {
                    break;
                }
                out.extend(Self::parse_packet(&buf[pos..pos + len]));
                pos += len;
            }
            return out;
        }
        Self::parse_single(buf).into_iter().collect()
    }

    pub fn parse_single(buf: &[u8]) -> Option<Self> {
        let mut pos = 0usize;
        let address = read_osc_string(buf, &mut pos)?;
        if !address.starts_with('/') {
            return None;
        }
        let mut value = 1.0f64;
        let mut pressed = true;
        if let Some(tags) = read_osc_string(buf, &mut pos)
            && let Some(first_tag) = tags.strip_prefix(',').and_then(|t| t.chars().next())
        {
            match first_tag {
                'f' if pos + 4 <= buf.len() => {
                    let f = f32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as f64;
                    value = if f.is_finite() { f } else { 0.0 };
                    pressed = value > 0.0;
                }
                'i' if pos + 4 <= buf.len() => {
                    let i = i32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as f64;
                    value = i;
                    pressed = i > 0.0;
                }
                'T' => {
                    value = 1.0;
                    pressed = true;
                }
                'F' => {
                    value = 0.0;
                    pressed = false;
                }
                _ => {}
            }
        }
        Some(Self { address, value, pressed })
    }

    /// Encode a single OSC 1.0 float message (useful for tests & outgoing feedback).
    pub fn encode_float(address: &str, value: f32) -> Vec<u8> {
        let mut out = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
        };
        push_str(&mut out, address);
        push_str(&mut out, ",f");
        out.extend_from_slice(&value.to_be_bytes());
        out
    }
}

// ------------------------------------------------------------------------------------- mapping model

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ControlSource {
    MidiNote { channel: Option<u8>, note: u8 },
    MidiCc { channel: Option<u8>, cc: u8 },
    MidiPitchBend { channel: Option<u8> },
    MidiProgram { channel: Option<u8>, program: u8 },
    Osc { address: String },
}

impl ControlSource {
    pub fn matches(&self, incoming: &ControlSource) -> bool {
        match (self, incoming) {
            (Self::MidiNote { channel: c1, note: n1 }, Self::MidiNote { channel: c2, note: n2 }) => n1 == n2 && (c1.is_none() || c1 == c2),
            (Self::MidiCc { channel: c1, cc: cc1 }, Self::MidiCc { channel: c2, cc: cc2 }) => cc1 == cc2 && (c1.is_none() || c1 == c2),
            (Self::MidiPitchBend { channel: c1 }, Self::MidiPitchBend { channel: c2 }) => c1.is_none() || c1 == c2,
            (Self::MidiProgram { channel: c1, program: p1 }, Self::MidiProgram { channel: c2, program: p2 }) => p1 == p2 && (c1.is_none() || c1 == c2),
            (Self::Osc { address: a1 }, Self::Osc { address: a2 }) => a1 == a2,
            _ => false,
        }
    }

    pub fn id_key(&self) -> String {
        match self {
            Self::MidiNote { channel, note } => format!("midi:ch{}:note:{note}", channel.map_or("*".into(), |c| c.to_string())),
            Self::MidiCc { channel, cc } => format!("midi:ch{}:cc:{cc}", channel.map_or("*".into(), |c| c.to_string())),
            Self::MidiPitchBend { channel } => format!("midi:ch{}:bend", channel.map_or("*".into(), |c| c.to_string())),
            Self::MidiProgram { channel, program } => format!("midi:ch{}:prog:{program}", channel.map_or("*".into(), |c| c.to_string())),
            Self::Osc { address } => format!("osc:{address}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ControlCurve {
    #[default]
    Linear,
    Logarithmic,
    Toggle,
    Momentary,
    Trigger,
    RelativeEncoder,
}

impl ControlCurve {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "log" | "logarithmic" => Self::Logarithmic,
            "toggle" => Self::Toggle,
            "momentary" => Self::Momentary,
            "trigger" => Self::Trigger,
            "relative" | "relativeencoder" | "relative_encoder" | "encoder" => Self::RelativeEncoder,
            _ => Self::Linear,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ControlTarget {
    pub command: String,
    pub params: Value,
    /// Optional JSON key inside `params` that receives the scaled control value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_key: Option<String>,
    pub min: f64,
    pub max: f64,
    pub curve: ControlCurve,
    pub invert: bool,
}

impl Default for ControlTarget {
    fn default() -> Self {
        Self {
            command: "vj.setCrossfader".into(),
            params: json!({}),
            value_key: Some("value".into()),
            min: 0.0,
            max: 1.0,
            curve: ControlCurve::Linear,
            invert: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ControlMapping {
    pub id: String,
    pub source: ControlSource,
    pub target: ControlTarget,
}

#[derive(Default)]
pub struct ControlState {
    pub mappings: Vec<ControlMapping>,
    pub learning: Option<ControlTarget>,
    pub last_message: String,
    pub toggle_states: BTreeMap<String, bool>,
    pub encoder_values: BTreeMap<String, f64>,
    pub osc_port: Option<u16>,
    pub osc_out_target: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    osc_socket: Option<UdpSocket>,
}

impl ControlState {
    pub fn bind(&mut self, source: ControlSource, target: ControlTarget) -> ControlMapping {
        let id = source.id_key();
        self.mappings.retain(|m| m.id != id);
        let m = ControlMapping { id, source, target };
        self.mappings.push(m.clone());
        m
    }
}

// ------------------------------------------------------------------------------------- dispatch

fn dispatch_incoming(s: &mut Session, source: ControlSource, norm_val: f64, pressed: bool, label: String) -> Result<Value> {
    s.control.last_message = label.clone();

    // If MIDI/OSC Learn is armed, bind this source immediately and exit Learn mode!
    if let Some(target) = s.control.learning.take() {
        let bound = s.control.bind(source.clone(), target);
        let fired = fire_mapping(s, &bound, norm_val, pressed);
        return Ok(json!({
            "learned": true,
            "mapping": bound,
            "message": label,
            "fired": fired,
        }));
    }

    let matched: Vec<ControlMapping> = s.control.mappings.iter().filter(|m| m.source.matches(&source)).cloned().collect();
    let mut results = Vec::new();
    for m in &matched {
        results.push(fire_mapping(s, m, norm_val, pressed));
    }
    Ok(json!({
        "learned": false,
        "message": label,
        "matched": matched.len(),
        "results": results,
    }))
}

fn fire_mapping(s: &mut Session, m: &ControlMapping, norm_val: f64, pressed: bool) -> Value {
    let t = &m.target;
    let mut params = if t.params.is_object() { t.params.clone() } else { json!({}) };
    let v = if t.invert { 1.0 - norm_val } else { norm_val };

    match t.curve {
        ControlCurve::Trigger => {
            if !pressed {
                return json!({"id": m.id, "skipped": "note_off"});
            }
            if let Some(key) = &t.value_key {
                params[key] = json!(t.max);
            }
        }
        ControlCurve::Toggle => {
            if !pressed {
                return json!({"id": m.id, "skipped": "note_off"});
            }
            let cur = s.control.toggle_states.entry(m.id.clone()).or_insert(false);
            *cur = !*cur;
            let state = *cur;
            if let Some(key) = &t.value_key {
                params[key] = json!(state);
            }
        }
        ControlCurve::Momentary => {
            if let Some(key) = &t.value_key {
                params[key] = json!(pressed);
            }
        }
        ControlCurve::Linear => {
            let scaled = t.min + v.clamp(0.0, 1.0) * (t.max - t.min);
            if let Some(key) = &t.value_key {
                params[key] = json!(scaled);
            }
        }
        ControlCurve::Logarithmic => {
            let shaped = v.clamp(0.0, 1.0).powi(2);
            let scaled = t.min + shaped * (t.max - t.min);
            if let Some(key) = &t.value_key {
                params[key] = json!(scaled);
            }
        }
        ControlCurve::RelativeEncoder => {
            let raw = (norm_val * 127.0).round() as i32;
            let delta = if (1..=63).contains(&raw) {
                raw as f64
            } else if (65..=127).contains(&raw) {
                (raw - 128) as f64
            } else {
                0.0
            };
            let signed = if t.invert { -delta } else { delta };
            let cur = s.control.encoder_values.entry(m.id.clone()).or_insert(0.5);
            *cur = (*cur + signed / 127.0).clamp(0.0, 1.0);
            let scaled = t.min + *cur * (t.max - t.min);
            if let Some(key) = &t.value_key {
                params[key] = json!(scaled);
            }
        }
    }

    match s.execute(&t.command, params) {
        Ok(res) => json!({"id": m.id, "command": t.command, "ok": true, "result": res}),
        Err(e) => json!({"id": m.id, "command": t.command, "ok": false, "error": e.to_string()}),
    }
}

// ------------------------------------------------------------------------------------- commands

fn inspect(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({
        "mappings": s.control.mappings,
        "count": s.control.mappings.len(),
        "learning": s.control.learning,
        "lastMessage": s.control.last_message,
        "oscPort": s.control.osc_port,
        "oscOutTarget": s.control.osc_out_target,
    }))
}

fn bind(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.bind";
    let src_v = p.get("source").ok_or_else(|| bad(CMD, "need `source`"))?;
    let tgt_v = p.get("target").ok_or_else(|| bad(CMD, "need `target`"))?;
    let source: ControlSource = serde_json::from_value(src_v.clone()).map_err(|e| bad(CMD, format!("invalid source: {e}")))?;
    let target: ControlTarget = serde_json::from_value(tgt_v.clone()).map_err(|e| bad(CMD, format!("invalid target: {e}")))?;
    let m = s.control.bind(source, target);
    Ok(json!({"bound": m}))
}

fn unbind(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.unbind";
    let id = str_p(p, "id").ok_or_else(|| bad(CMD, "need `id`"))?;
    let before = s.control.mappings.len();
    s.control.mappings.retain(|m| m.id != id);
    Ok(json!({"removed": before - s.control.mappings.len()}))
}

fn clear(s: &mut Session, _: &Value) -> Result<Value> {
    let n = s.control.mappings.len();
    s.control.mappings.clear();
    s.control.toggle_states.clear();
    s.control.encoder_values.clear();
    Ok(json!({"cleared": n}))
}

fn learn_start(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.learnStart";
    let command = str_p(p, "command").ok_or_else(|| bad(CMD, "need `command`"))?.to_string();
    let target = ControlTarget {
        command,
        params: p.get("params").cloned().unwrap_or_else(|| json!({})),
        value_key: str_p(p, "valueKey").map(str::to_string),
        min: f64_p(p, "min").unwrap_or(0.0),
        max: f64_p(p, "max").unwrap_or(1.0),
        curve: str_p(p, "curve").map(ControlCurve::parse).unwrap_or(ControlCurve::Linear),
        invert: bool_p(p, "invert").unwrap_or(false),
    };
    s.control.learning = Some(target.clone());
    Ok(json!({"learning": target}))
}

fn learn_cancel(s: &mut Session, _: &Value) -> Result<Value> {
    s.control.learning = None;
    Ok(json!({"learning": false}))
}

fn load_preset(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.loadPreset";
    let preset = str_p(p, "preset").ok_or_else(|| bad(CMD, "need `preset`"))?.to_ascii_lowercase();
    s.control.mappings.clear();
    match preset.as_str() {
        "midi_keyboard_32" | "keyboard" => {
            // Notes 36..67 (C2..G4) -> 4x8 VJ Clip Trigger Matrix
            for layer in 0..4usize {
                for col in 0..8usize {
                    let note = (36 + layer * 8 + col) as u8;
                    s.control.bind(
                        ControlSource::MidiNote { channel: None, note },
                        ControlTarget {
                            command: "vj.triggerClip".into(),
                            params: json!({"layer": layer, "col": col}),
                            value_key: None,
                            min: 0.0,
                            max: 1.0,
                            curve: ControlCurve::Trigger,
                            invert: false,
                        },
                    );
                }
            }
            // Mod wheel (CC 1) & Pitch Bend -> A/B Crossfader
            let xf_target = ControlTarget {
                command: "vj.setCrossfader".into(),
                params: json!({}),
                value_key: Some("value".into()),
                min: 0.0,
                max: 1.0,
                curve: ControlCurve::Linear,
                invert: false,
            };
            s.control.bind(ControlSource::MidiCc { channel: None, cc: 1 }, xf_target.clone());
            s.control.bind(ControlSource::MidiPitchBend { channel: None }, xf_target);
            // CC 70..73 -> Layer 1..4 Opacity
            for layer in 0..4usize {
                s.control.bind(
                    ControlSource::MidiCc { channel: None, cc: (70 + layer) as u8 },
                    ControlTarget {
                        command: "vj.setLayer".into(),
                        params: json!({"layer": layer}),
                        value_key: Some("opacity".into()),
                        min: 0.0,
                        max: 1.0,
                        curve: ControlCurve::Linear,
                        invert: false,
                    },
                );
            }
            // CC 74..76 -> 3D SDF Fractal Morph / Feedback / Fold Scale; CC 77 -> Master Opacity
            s.control.bind(
                ControlSource::MidiCc { channel: None, cc: 74 },
                ControlTarget { command: "vj.setFractal".into(), params: json!({}), value_key: Some("morph".into()), min: 0.0, max: 1.0, curve: ControlCurve::Linear, invert: false },
            );
            s.control.bind(
                ControlSource::MidiCc { channel: None, cc: 75 },
                ControlTarget { command: "vj.setFractal".into(), params: json!({}), value_key: Some("feedbackAmount".into()), min: 0.0, max: 0.95, curve: ControlCurve::Linear, invert: false },
            );
            s.control.bind(
                ControlSource::MidiCc { channel: None, cc: 76 },
                ControlTarget { command: "vj.setFractal".into(), params: json!({}), value_key: Some("foldScale".into()), min: 1.0, max: 4.0, curve: ControlCurve::Linear, invert: false },
            );
            s.control.bind(
                ControlSource::MidiCc { channel: None, cc: 77 },
                ControlTarget { command: "vj.setMaster".into(), params: json!({}), value_key: Some("opacity".into()), min: 0.0, max: 1.0, curve: ControlCurve::Linear, invert: false },
            );
        }
        "apc40_launchpad" | "apc40" | "launchpad" => {
            // Grid pads Notes 0..31 -> 4x8 Clip Trigger Matrix
            for layer in 0..4usize {
                for col in 0..8usize {
                    let note = (layer * 8 + col) as u8;
                    s.control.bind(
                        ControlSource::MidiNote { channel: None, note },
                        ControlTarget {
                            command: "vj.triggerClip".into(),
                            params: json!({"layer": layer, "col": col}),
                            value_key: None,
                            min: 0.0,
                            max: 1.0,
                            curve: ControlCurve::Trigger,
                            invert: false,
                        },
                    );
                }
            }
            // Scene launch Notes 82..89 -> Column Launch 0..7
            for col in 0..8usize {
                s.control.bind(
                    ControlSource::MidiNote { channel: None, note: (82 + col) as u8 },
                    ControlTarget {
                        command: "vj.triggerColumn".into(),
                        params: json!({"col": col}),
                        value_key: None,
                        min: 0.0,
                        max: 1.0,
                        curve: ControlCurve::Trigger,
                        invert: false,
                    },
                );
            }
            // APC40 Crossfader CC 15 + Track Faders CC 7 on Ch 1..4
            s.control.bind(
                ControlSource::MidiCc { channel: None, cc: 15 },
                ControlTarget { command: "vj.setCrossfader".into(), params: json!({}), value_key: Some("value".into()), min: 0.0, max: 1.0, curve: ControlCurve::Linear, invert: false },
            );
            for layer in 0..4usize {
                s.control.bind(
                    ControlSource::MidiCc { channel: Some((layer + 1) as u8), cc: 7 },
                    ControlTarget { command: "vj.setLayer".into(), params: json!({"layer": layer}), value_key: Some("opacity".into()), min: 0.0, max: 1.0, curve: ControlCurve::Linear, invert: false },
                );
            }
        }
        "touchosc_resolume" | "touchosc" | "resolume" => {
            s.control.bind(
                ControlSource::Osc { address: "/composition/crossfader/phase".into() },
                ControlTarget { command: "vj.setCrossfader".into(), params: json!({}), value_key: Some("value".into()), min: 0.0, max: 1.0, curve: ControlCurve::Linear, invert: false },
            );
            s.control.bind(
                ControlSource::Osc { address: "/splicy/master/blackout".into() },
                ControlTarget { command: "vj.setMaster".into(), params: json!({}), value_key: Some("blackout".into()), min: 0.0, max: 1.0, curve: ControlCurve::Toggle, invert: false },
            );
            for layer in 0..4usize {
                s.control.bind(
                    ControlSource::Osc { address: format!("/composition/layers/{}/video/opacity", layer + 1) },
                    ControlTarget { command: "vj.setLayer".into(), params: json!({"layer": layer}), value_key: Some("opacity".into()), min: 0.0, max: 1.0, curve: ControlCurve::Linear, invert: false },
                );
                for col in 0..8usize {
                    s.control.bind(
                        ControlSource::Osc { address: format!("/composition/layers/{}/clips/{}/connect", layer + 1, col + 1) },
                        ControlTarget { command: "vj.triggerClip".into(), params: json!({"layer": layer, "col": col}), value_key: None, min: 0.0, max: 1.0, curve: ControlCurve::Trigger, invert: false },
                    );
                }
            }
            s.control.bind(
                ControlSource::Osc { address: "/splicy/fractal/morph".into() },
                ControlTarget { command: "vj.setFractal".into(), params: json!({}), value_key: Some("morph".into()), min: 0.0, max: 1.0, curve: ControlCurve::Linear, invert: false },
            );
            s.control.bind(
                ControlSource::Osc { address: "/splicy/fractal/feedback".into() },
                ControlTarget { command: "vj.setFractal".into(), params: json!({}), value_key: Some("feedbackAmount".into()), min: 0.0, max: 0.95, curve: ControlCurve::Linear, invert: false },
            );
            s.control.bind(
                ControlSource::Osc { address: "/splicy/fractal/fold".into() },
                ControlTarget { command: "vj.setFractal".into(), params: json!({}), value_key: Some("foldScale".into()), min: 1.0, max: 4.0, curve: ControlCurve::Linear, invert: false },
            );
        }
        other => return Err(bad(CMD, format!("unknown preset `{other}` (use midi_keyboard_32, apc40_launchpad, or touchosc_resolume)"))),
    }
    Ok(json!({"preset": preset, "mappings": s.control.mappings.len()}))
}

fn midi_bytes(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.midiBytes";
    let arr = p.get("bytes").and_then(Value::as_array).ok_or_else(|| bad(CMD, "need `bytes`: [u8]"))?;
    let bytes: Vec<u8> = arr.iter().filter_map(|v| v.as_u64().map(|n| (n & 0xFF) as u8)).collect();
    let msg = MidiMessage::parse(&bytes).ok_or_else(|| bad(CMD, "unrecognized MIDI 1.0 channel message"))?;
    let (source, norm, pressed, label) = msg.to_source_and_norm();
    dispatch_incoming(s, source, norm, pressed, label)
}

fn osc_packet(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.oscPacket";
    if let Some(arr) = p.get("bytes").and_then(Value::as_array) {
        let bytes: Vec<u8> = arr.iter().filter_map(|v| v.as_u64().map(|n| (n & 0xFF) as u8)).collect();
        let msgs = OscMessage::parse_packet(&bytes);
        if msgs.is_empty() {
            return Err(bad(CMD, "no valid OSC 1.0 messages in packet"));
        }
        let mut out = Vec::new();
        for m in msgs {
            let lbl = format!("{} = {:.3}", m.address, m.value);
            out.push(dispatch_incoming(s, ControlSource::Osc { address: m.address }, m.value, m.pressed, lbl)?);
        }
        return Ok(json!({"messages": out}));
    }
    let address = str_p(p, "address").ok_or_else(|| bad(CMD, "need `bytes` or `address`"))?.to_string();
    let value = f64_p(p, "value").unwrap_or(1.0);
    let pressed = value > 0.0;
    let lbl = format!("{address} = {value:.3}");
    dispatch_incoming(s, ControlSource::Osc { address }, value, pressed, lbl)
}

fn start_osc(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.startOsc";
    let port = u64_p(p, "port").unwrap_or(7000).clamp(0, 65535) as u16;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sock = UdpSocket::bind(("0.0.0.0", port)).map_err(|e| bad(CMD, format!("bind UDP :{port}: {e}")))?;
        sock.set_nonblocking(true).map_err(|e| bad(CMD, format!("set_nonblocking: {e}")))?;
        let bound_port = sock.local_addr().map(|a| a.port()).unwrap_or(port);
        s.control.osc_socket = Some(sock);
        s.control.osc_port = Some(bound_port);
        Ok(json!({"listening": true, "port": bound_port}))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (s, port);
        Err(bad(CMD, "UDP OSC listener is not available on wasm32"))
    }
}

fn stop_osc(s: &mut Session, _: &Value) -> Result<Value> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        s.control.osc_socket = None;
    }
    s.control.osc_port = None;
    Ok(json!({"listening": false}))
}

fn poll_osc(s: &mut Session, _: &Value) -> Result<Value> {
    let mut processed = 0usize;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut packets: Vec<Vec<u8>> = Vec::new();
        if let Some(sock) = s.control.osc_socket.as_ref() {
            let mut buf = [0u8; 4096];
            for _ in 0..64 {
                match sock.recv(&mut buf) {
                    Ok(n) if n > 0 => packets.push(buf[..n].to_vec()),
                    _ => break,
                }
            }
        }
        for pkt in packets {
            for m in OscMessage::parse_packet(&pkt) {
                let lbl = format!("{} = {:.3}", m.address, m.value);
                let _ = dispatch_incoming(s, ControlSource::Osc { address: m.address }, m.value, m.pressed, lbl);
                processed += 1;
            }
        }
    }
    Ok(json!({"processed": processed}))
}

fn set_osc_out(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.setOscOut";
    let addr = str_p(p, "addr").ok_or_else(|| bad(CMD, "need `addr` (\"host:port\" or \"\" to disable)"))?.trim();
    if addr.is_empty() {
        s.control.osc_out_target = None;
    } else {
        s.control.osc_out_target = Some(addr.to_string());
    }
    Ok(json!({"oscOutTarget": s.control.osc_out_target}))
}

fn send_osc(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.sendOsc";
    let address = str_p(p, "address").ok_or_else(|| bad(CMD, "need `address`"))?;
    if !address.starts_with('/') {
        return Err(bad(CMD, "OSC `address` must start with '/'"));
    }
    let value = f64_p(p, "value").ok_or_else(|| bad(CMD, "need numeric `value`"))?;
    let target = s
        .control
        .osc_out_target
        .as_deref()
        .ok_or_else(|| bad(CMD, "no OSC out target configured; call control.setOscOut first"))?
        .to_string();
    let pkt = OscMessage::encode_float(address, value as f32);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let sock = UdpSocket::bind("0.0.0.0:0").map_err(|e| bad(CMD, format!("bind UDP out: {e}")))?;
        let sent = sock.send_to(&pkt, &target).map_err(|e| bad(CMD, format!("send OSC to {target}: {e}")))?;
        Ok(json!({
            "sent": true,
            "target": target,
            "address": address,
            "value": value,
            "bytes": sent,
        }))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (pkt, target);
        Err(bad(CMD, "UDP OSC out is not available on wasm32"))
    }
}

fn export_map(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({"mappings": s.control.mappings}))
}

fn import_map(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "control.importMap";
    let arr = p.get("mappings").ok_or_else(|| bad(CMD, "need `mappings` array"))?;
    let mappings: Vec<ControlMapping> = serde_json::from_value(arr.clone()).map_err(|e| bad(CMD, format!("invalid mappings: {e}")))?;
    let count = mappings.len();
    s.control.mappings = mappings;
    Ok(json!({"imported": count}))
}
