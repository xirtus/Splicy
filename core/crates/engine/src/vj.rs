//! Live VJ Workstation Mode (`vj.*`): Resolume Arena / ArKaos GrandVJ-style non-linear
//! multi-layer clip mixer, keyboard trigger deck, A/B crossfader, live ChromaKey/LumaKey,
//! live augmentation FX rack, Vidvox ISF shader loader, audio-reactive modulation, and
//! 4-corner projection mapping warp.

use std::collections::BTreeMap;

use filmcraft_project::ItemId;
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
        query("vj.inspect", "Inspect VJ Workstation Deck", "{}", inspect),
        spec("vj.populateDemoDeck", "Populate VJ Demo Deck", &["VJ"], "{}", always, populate_demo_deck),
        spec("vj.triggerClip", "Trigger VJ Clip Pad", &["VJ"], r#"{"layer":n,"col":n}"#, always, trigger_clip),
        spec("vj.triggerColumn", "Launch VJ Column / Scene", &["VJ"], r#"{"col":n}"#, always, trigger_column),
        spec("vj.keyTrigger", "Keyboard Trigger VJ Pad", &["VJ"], r#"{"key":str,"pressed":bool=true}"#, always, key_trigger),
        spec("vj.stopLayer", "Stop VJ Layer", &["VJ"], r#"{"layer":n}"#, always, stop_layer),
        spec("vj.clearAll", "Clear All VJ Layers", &["VJ"], "{}", always, clear_all),
        spec("vj.setCrossfader", "Set VJ A/B Crossfader", &["VJ"], r#"{"value":n}"#, always, set_crossfader),
        spec(
            "vj.setMaster",
            "Set VJ Master Output",
            &["VJ"],
            r#"{"opacity":n?,"blackout":bool?,"strobe":bool?,"freeze":bool?}"#,
            always,
            set_master,
        ),
        spec(
            "vj.setLayer",
            "Configure VJ Layer",
            &["VJ"],
            r#"{"layer":n,"opacity":n?,"blendMode":str?,"bus":"A"|"B"|"Bypass"?,"muted":bool?,"solo":bool?}"#,
            always,
            set_layer,
        ),
        spec(
            "vj.setChromaKey",
            "Live ChromaKey",
            &["VJ", "Keying"],
            r#"{"layer":n,"enabled":bool?,"keyRgb":[r,g,b]?,"similarity":n?,"smoothness":n?,"spill":n?}"#,
            always,
            set_chroma_key,
        ),
        spec(
            "vj.setLumaKey",
            "Live LumaKey",
            &["VJ", "Keying"],
            r#"{"layer":n,"enabled":bool?,"minLuma":n?,"maxLuma":n?,"smoothness":n?,"invert":bool?}"#,
            always,
            set_luma_key,
        ),
        spec(
            "vj.addEffect",
            "Add Live VJ Effect",
            &["VJ", "Effects"],
            r#"{"layer":n?,"kind":"rgb_split"|"crt_vhs"|"kaleidoscope"|"pixelate"|"strobe"|"edge_glow"|"isf","name":str?,"params":obj?}"#,
            always,
            add_effect,
        ),
        spec(
            "vj.setEffectParam",
            "Set Live VJ Effect Parameter",
            &["VJ", "Effects"],
            r#"{"layer":n?,"index":n,"param":str,"value":n}"#,
            always,
            set_effect_param,
        ),
        spec(
            "vj.loadIsf",
            "Load ISF Shader (.fs)",
            &["VJ", "Effects"],
            r#"{"layer":n?,"name":str?,"source":str}"#,
            always,
            load_isf,
        ),
        spec(
            "vj.setWarp",
            "Set 4-Corner Projection Warp",
            &["VJ", "Mapping"],
            r#"{"layer":n,"enabled":bool?,"corners":[[x,y],[x,y],[x,y],[x,y]]?}"#,
            always,
            set_warp,
        ),
        spec("vj.setBpm", "Set VJ BPM", &["VJ", "Tempo"], r#"{"bpm":n}"#, always, set_bpm),
        spec("vj.tapTempo", "VJ Tap Tempo", &["VJ", "Tempo"], r#"{"nowMs":n}"#, always, tap_tempo),
        spec(
            "vj.setAudioLevels",
            "Update Audio-Reactive Bands",
            &["VJ"],
            r#"{"bass":n?,"mid":n?,"high":n?,"rms":n?,"beatPulse":n?}"#,
            always,
            set_audio_levels,
        ),
    ]
}

// ------------------------------------------------------------------------------------- data model

pub const DEFAULT_LAYERS: usize = 4;
pub const DEFAULT_COLS: usize = 8;

/// Default keyboard trigger layout (4 rows × 8 cols, ArKaos GrandVJ / Resolume style).
pub const DEFAULT_KEY_GRID: [[&str; 8]; 4] = [
    ["1", "2", "3", "4", "5", "6", "7", "8"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I"],
    ["A", "S", "D", "F", "G", "H", "J", "K"],
    ["Z", "X", "C", "V", "B", "N", "M", ","],
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VjBus {
    A,
    B,
    #[default]
    Bypass,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VjTriggerMode {
    #[default]
    Latch,
    Momentary,
    BeatQuantized,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VjBlendMode {
    #[default]
    Normal,
    Add,
    Screen,
    Multiply,
    Overlay,
    Difference,
    Exclusion,
    HardLight,
    Lighten,
    Darken,
    ColorDodge,
    SoftLight,
}

impl VjBlendMode {
    pub const ALL: [VjBlendMode; 12] = [
        VjBlendMode::Normal,
        VjBlendMode::Add,
        VjBlendMode::Screen,
        VjBlendMode::Multiply,
        VjBlendMode::Overlay,
        VjBlendMode::Difference,
        VjBlendMode::Exclusion,
        VjBlendMode::HardLight,
        VjBlendMode::Lighten,
        VjBlendMode::Darken,
        VjBlendMode::ColorDodge,
        VjBlendMode::SoftLight,
    ];

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
            "normal" | "over" => Some(Self::Normal),
            "add" | "lineardodge" => Some(Self::Add),
            "screen" => Some(Self::Screen),
            "multiply" => Some(Self::Multiply),
            "overlay" => Some(Self::Overlay),
            "difference" => Some(Self::Difference),
            "exclusion" => Some(Self::Exclusion),
            "hardlight" => Some(Self::HardLight),
            "lighten" => Some(Self::Lighten),
            "darken" => Some(Self::Darken),
            "colordodge" => Some(Self::ColorDodge),
            "softlight" => Some(Self::SoftLight),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Add => "Add",
            Self::Screen => "Screen",
            Self::Multiply => "Multiply",
            Self::Overlay => "Overlay",
            Self::Difference => "Difference",
            Self::Exclusion => "Exclusion",
            Self::HardLight => "Hard Light",
            Self::Lighten => "Lighten",
            Self::Darken => "Darken",
            Self::ColorDodge => "Color Dodge",
            Self::SoftLight => "Soft Light",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjChromaKey {
    pub enabled: bool,
    pub key_rgb: [f32; 3],
    pub similarity: f32,
    pub smoothness: f32,
    pub spill: f32,
}

impl Default for VjChromaKey {
    fn default() -> Self {
        Self { enabled: false, key_rgb: [0.0, 1.0, 0.0], similarity: 0.32, smoothness: 0.12, spill: 0.5 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjLumaKey {
    pub enabled: bool,
    pub min_luma: f32,
    pub max_luma: f32,
    pub smoothness: f32,
    pub invert: bool,
}

impl Default for VjLumaKey {
    fn default() -> Self {
        Self { enabled: false, min_luma: 0.08, max_luma: 1.0, smoothness: 0.06, invert: false }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjQuadWarp {
    pub enabled: bool,
    /// Normalized 4-corner stage mapping quad: TL, TR, BR, BL.
    pub corners: [[f32; 2]; 4],
}

impl Default for VjQuadWarp {
    fn default() -> Self {
        Self { enabled: false, corners: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjEffectSlot {
    pub kind: String,
    pub name: String,
    pub enabled: bool,
    pub params: BTreeMap<String, f32>,
    /// Optional ISF shader source when `kind == "isf"`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub isf_source: String,
}

impl Default for VjEffectSlot {
    fn default() -> Self {
        Self { kind: "rgb_split".into(), name: "RGB Split".into(), enabled: true, params: BTreeMap::new(), isf_source: String::new() }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjClipSlot {
    pub name: String,
    pub item_id: Option<ItemId>,
    pub color_hex: String,
    pub trigger_key: Option<String>,
    pub trigger_mode: VjTriggerMode,
    pub speed: f32,
}

impl Default for VjClipSlot {
    fn default() -> Self {
        Self { name: "Empty".into(), item_id: None, color_hex: "#ff4f9a".into(), trigger_key: None, trigger_mode: VjTriggerMode::Latch, speed: 1.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjLayer {
    pub index: usize,
    pub name: String,
    pub opacity: f32,
    pub blend_mode: VjBlendMode,
    pub bus: VjBus,
    pub muted: bool,
    pub solo: bool,
    pub active_col: Option<usize>,
    pub chroma_key: VjChromaKey,
    pub luma_key: VjLumaKey,
    pub warp: VjQuadWarp,
    pub fx: Vec<VjEffectSlot>,
    pub clips: Vec<Option<VjClipSlot>>,
}

impl Default for VjLayer {
    fn default() -> Self {
        Self::new(0, DEFAULT_COLS)
    }
}

impl VjLayer {
    pub fn new(index: usize, cols: usize) -> Self {
        Self {
            index,
            name: format!("Layer {}", index + 1),
            opacity: 1.0,
            blend_mode: if index == 0 { VjBlendMode::Normal } else { VjBlendMode::Add },
            bus: match index % 2 {
                0 => VjBus::A,
                _ => VjBus::B,
            },
            muted: false,
            solo: false,
            active_col: None,
            chroma_key: VjChromaKey::default(),
            luma_key: VjLumaKey::default(),
            warp: VjQuadWarp::default(),
            fx: Vec::new(),
            clips: vec![None; cols],
        }
    }

    /// Effective opacity after layer mute, A/B crossfader, and master opacity/blackout.
    pub fn effective_opacity(&self, crossfader: f32, master_opacity: f32, blackout: bool, any_solo: bool) -> f32 {
        if blackout || self.muted || (any_solo && !self.solo) || self.active_col.is_none() {
            return 0.0;
        }
        let bus_gain = match self.bus {
            VjBus::A => (1.0 - crossfader).clamp(0.0, 1.0),
            VjBus::B => crossfader.clamp(0.0, 1.0),
            VjBus::Bypass => 1.0,
        };
        (self.opacity * bus_gain * master_opacity).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjAudioLevels {
    pub bass: f32,
    pub mid: f32,
    pub high: f32,
    pub rms: f32,
    pub beat_pulse: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjDeck {
    pub bpm: f64,
    pub crossfader: f32,
    pub master_opacity: f32,
    pub blackout: bool,
    pub strobe: bool,
    pub freeze: bool,
    pub audio_levels: VjAudioLevels,
    pub layers: Vec<VjLayer>,
    pub master_fx: Vec<VjEffectSlot>,
    #[serde(skip)]
    pub tap_history_ms: Vec<f64>,
}

impl Default for VjDeck {
    fn default() -> Self {
        let mut layers = Vec::with_capacity(DEFAULT_LAYERS);
        for i in 0..DEFAULT_LAYERS {
            layers.push(VjLayer::new(i, DEFAULT_COLS));
        }
        Self {
            bpm: 128.0,
            crossfader: 0.5,
            master_opacity: 1.0,
            blackout: false,
            strobe: false,
            freeze: false,
            audio_levels: VjAudioLevels::default(),
            layers,
            master_fx: Vec::new(),
            tap_history_ms: Vec::new(),
        }
    }
}

impl VjDeck {
    pub fn default_effect(kind: &str) -> VjEffectSlot {
        let mut params = BTreeMap::new();
        let name = match kind {
            "rgb_split" => {
                params.insert("offset_px".into(), 6.0);
                params.insert("angle_deg".into(), 0.0);
                "RGB Split / Glitch"
            }
            "crt_vhs" => {
                params.insert("scanlines".into(), 0.45);
                params.insert("tracking".into(), 0.25);
                "CRT / VHS Scanlines"
            }
            "kaleidoscope" => {
                params.insert("segments".into(), 6.0);
                params.insert("rotation_deg".into(), 0.0);
                "Kaleidoscope"
            }
            "pixelate" => {
                params.insert("block_size".into(), 12.0);
                "Pixelate / Mosaic"
            }
            "strobe" => {
                params.insert("intensity".into(), 0.8);
                params.insert("invert".into(), 0.0);
                "Strobe Flash"
            }
            "edge_glow" => {
                params.insert("threshold".into(), 0.25);
                params.insert("mix".into(), 0.75);
                "Neon Edge Glow"
            }
            _ => "ISF Shader",
        };
        VjEffectSlot { kind: kind.into(), name: name.into(), enabled: true, params, isf_source: String::new() }
    }
}

// ------------------------------------------------------------------------------------- commands

fn inspect(s: &mut Session, _: &Value) -> Result<Value> {
    let any_solo = s.vj.layers.iter().any(|l| l.solo);
    let eff: Vec<f32> = s.vj.layers.iter().map(|l| l.effective_opacity(s.vj.crossfader, s.vj.master_opacity, s.vj.blackout, any_solo)).collect();
    Ok(json!({
        "deck": s.vj,
        "effectiveOpacities": eff,
    }))
}

fn populate_demo_deck(s: &mut Session, _: &Value) -> Result<Value> {
    let palette = ["#ff4f9a", "#22d3ee", "#2ed47a", "#a855f7", "#f59e0b", "#3b82f6", "#ec4899", "#14b8a6"];
    let media_items: Vec<(ItemId, String)> = s
        .project
        .items
        .values()
        .filter(|it| it.has_video())
        .map(|it| (it.id, it.name.clone()))
        .collect();
    let mut filled = 0usize;
    for (li, layer) in s.vj.layers.iter_mut().enumerate() {
        for col in 0..layer.clips.len() {
            let key = DEFAULT_KEY_GRID.get(li).and_then(|row| row.get(col)).map(|k| (*k).to_string());
            let (item_id, name) = if !media_items.is_empty() {
                let (id, nm) = &media_items[(li * DEFAULT_COLS + col) % media_items.len()];
                (Some(*id), format!("{nm} #{}{}", li + 1, col + 1))
            } else {
                (None, format!("Loop L{}-C{}", li + 1, col + 1))
            };
            layer.clips[col] = Some(VjClipSlot {
                name,
                item_id,
                color_hex: palette[(li + col) % palette.len()].into(),
                trigger_key: key,
                trigger_mode: VjTriggerMode::Latch,
                speed: 1.0,
            });
            filled += 1;
        }
    }
    if let Some(l0) = s.vj.layers.first_mut() {
        l0.active_col = Some(0);
    }
    Ok(json!({"filledPads": filled, "layers": s.vj.layers.len()}))
}

fn trigger_clip(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.triggerClip";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let col = u64_p(p, "col").ok_or_else(|| bad(CMD, "need `col`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    if col >= layer.clips.len() {
        return Err(bad(CMD, format!("invalid column {col}")));
    }
    layer.active_col = Some(col);
    Ok(json!({"layer": li, "col": col, "clip": layer.clips[col]}))
}

fn trigger_column(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.triggerColumn";
    let col = u64_p(p, "col").ok_or_else(|| bad(CMD, "need `col`"))? as usize;
    let mut launched = 0usize;
    for layer in &mut s.vj.layers {
        if col < layer.clips.len() && layer.clips[col].is_some() {
            layer.active_col = Some(col);
            launched += 1;
        }
    }
    Ok(json!({"col": col, "launchedLayers": launched}))
}

fn key_trigger(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.keyTrigger";
    let key = str_p(p, "key").ok_or_else(|| bad(CMD, "need `key`"))?.to_ascii_uppercase();
    let pressed = bool_p(p, "pressed").unwrap_or(true);
    let mut triggered = Vec::new();
    for (li, layer) in s.vj.layers.iter_mut().enumerate() {
        for (col, slot_opt) in layer.clips.iter().enumerate() {
            if let Some(slot) = slot_opt
                && slot.trigger_key.as_ref().is_some_and(|k| k.eq_ignore_ascii_case(&key))
            {
                match slot.trigger_mode {
                    VjTriggerMode::Momentary => {
                        layer.active_col = if pressed { Some(col) } else { None };
                    }
                    VjTriggerMode::Latch | VjTriggerMode::BeatQuantized => {
                        if pressed {
                            layer.active_col = Some(col);
                        }
                    }
                }
                triggered.push(json!({"layer": li, "col": col, "name": slot.name}));
            }
        }
    }
    Ok(json!({"key": key, "pressed": pressed, "triggered": triggered}))
}

fn stop_layer(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.stopLayer";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    layer.active_col = None;
    Ok(json!({"layer": li, "stopped": true}))
}

fn clear_all(s: &mut Session, _: &Value) -> Result<Value> {
    for layer in &mut s.vj.layers {
        layer.active_col = None;
    }
    Ok(json!({"cleared": s.vj.layers.len()}))
}

fn set_crossfader(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setCrossfader";
    let v = f64_p(p, "value").ok_or_else(|| bad(CMD, "need `value` in 0..1"))?;
    s.vj.crossfader = (v as f32).clamp(0.0, 1.0);
    Ok(json!({"crossfader": s.vj.crossfader}))
}

fn set_master(s: &mut Session, p: &Value) -> Result<Value> {
    if let Some(v) = f64_p(p, "opacity") {
        s.vj.master_opacity = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(b) = bool_p(p, "blackout") {
        s.vj.blackout = b;
    }
    if let Some(st) = bool_p(p, "strobe") {
        s.vj.strobe = st;
    }
    if let Some(fr) = bool_p(p, "freeze") {
        s.vj.freeze = fr;
    }
    Ok(json!({
        "opacity": s.vj.master_opacity,
        "blackout": s.vj.blackout,
        "strobe": s.vj.strobe,
        "freeze": s.vj.freeze,
    }))
}

fn set_layer(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setLayer";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    if let Some(v) = f64_p(p, "opacity") {
        layer.opacity = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(bm) = str_p(p, "blendMode") {
        layer.blend_mode = VjBlendMode::parse(bm).ok_or_else(|| bad(CMD, format!("unknown blend mode `{bm}`")))?;
    }
    if let Some(bus) = str_p(p, "bus") {
        layer.bus = match bus.to_ascii_uppercase().as_str() {
            "A" => VjBus::A,
            "B" => VjBus::B,
            _ => VjBus::Bypass,
        };
    }
    if let Some(m) = bool_p(p, "muted") {
        layer.muted = m;
    }
    if let Some(so) = bool_p(p, "solo") {
        layer.solo = so;
    }
    Ok(json!({"layer": layer}))
}

fn set_chroma_key(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setChromaKey";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    if let Some(en) = bool_p(p, "enabled") {
        layer.chroma_key.enabled = en;
    }
    if let Some(arr) = p.get("keyRgb").and_then(Value::as_array)
        && arr.len() == 3
    {
        for (c, v) in arr.iter().enumerate() {
            if let Some(f) = v.as_f64() {
                layer.chroma_key.key_rgb[c] = (f as f32).clamp(0.0, 1.0);
            }
        }
    }
    if let Some(v) = f64_p(p, "similarity") {
        layer.chroma_key.similarity = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "smoothness") {
        layer.chroma_key.smoothness = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "spill") {
        layer.chroma_key.spill = (v as f32).clamp(0.0, 1.0);
    }
    Ok(json!({"layer": li, "chromaKey": layer.chroma_key}))
}

fn set_luma_key(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setLumaKey";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    if let Some(en) = bool_p(p, "enabled") {
        layer.luma_key.enabled = en;
    }
    if let Some(v) = f64_p(p, "minLuma") {
        layer.luma_key.min_luma = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "maxLuma") {
        layer.luma_key.max_luma = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "smoothness") {
        layer.luma_key.smoothness = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(inv) = bool_p(p, "invert") {
        layer.luma_key.invert = inv;
    }
    Ok(json!({"layer": li, "lumaKey": layer.luma_key}))
}

fn add_effect(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.addEffect";
    let kind = str_p(p, "kind").ok_or_else(|| bad(CMD, "need `kind`"))?;
    let mut slot = VjDeck::default_effect(kind);
    if let Some(name) = str_p(p, "name") {
        slot.name = name.to_string();
    }
    if let Some(obj) = p.get("params").and_then(Value::as_object) {
        for (k, v) in obj {
            if let Some(f) = v.as_f64() {
                slot.params.insert(k.clone(), f as f32);
            }
        }
    }
    let idx = if let Some(li) = u64_p(p, "layer") {
        let layer = s.vj.layers.get_mut(li as usize).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
        layer.fx.push(slot.clone());
        layer.fx.len() - 1
    } else {
        s.vj.master_fx.push(slot.clone());
        s.vj.master_fx.len() - 1
    };
    Ok(json!({"index": idx, "effect": slot}))
}

fn set_effect_param(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setEffectParam";
    let idx = u64_p(p, "index").ok_or_else(|| bad(CMD, "need `index`"))? as usize;
    let param = str_p(p, "param").ok_or_else(|| bad(CMD, "need `param`"))?;
    let val = f64_p(p, "value").ok_or_else(|| bad(CMD, "need numeric `value`"))? as f32;
    let fx_list = if let Some(li) = u64_p(p, "layer") {
        &mut s.vj.layers.get_mut(li as usize).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?.fx
    } else {
        &mut s.vj.master_fx
    };
    let slot = fx_list.get_mut(idx).ok_or_else(|| bad(CMD, format!("no effect at index {idx}")))?;
    slot.params.insert(param.to_string(), val);
    Ok(json!({"index": idx, "param": param, "value": val}))
}

fn load_isf(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.loadIsf";
    let source = str_p(p, "source").ok_or_else(|| bad(CMD, "need ISF shader `source`"))?;
    // Extract leading /*{ ... }*/ JSON metadata block per Vidvox ISF spec.
    let start = source.find("/*").ok_or_else(|| bad(CMD, "ISF shader missing leading /*{...}*/ JSON header"))?;
    let end = source[start + 2..].find("*/").ok_or_else(|| bad(CMD, "unterminated ISF JSON header comment"))?;
    let header_str = source[start + 2..start + 2 + end].trim();
    let header: Value = serde_json::from_str(header_str).map_err(|e| bad(CMD, format!("invalid ISF JSON header: {e}")))?;

    let mut params = BTreeMap::new();
    let mut input_names = Vec::new();
    if let Some(inputs) = header.get("INPUTS").and_then(Value::as_array) {
        for inp in inputs {
            if let Some(name) = inp.get("NAME").and_then(Value::as_str) {
                input_names.push(name.to_string());
                if let Some(def) = inp.get("DEFAULT").and_then(Value::as_f64) {
                    params.insert(name.to_string(), def as f32);
                } else if let Some(def_b) = inp.get("DEFAULT").and_then(Value::as_bool) {
                    params.insert(name.to_string(), if def_b { 1.0 } else { 0.0 });
                }
            }
        }
    }
    let name = str_p(p, "name")
        .or_else(|| header.get("DESCRIPTION").and_then(Value::as_str))
        .unwrap_or("ISF Shader")
        .to_string();

    let slot = VjEffectSlot { kind: "isf".into(), name: name.clone(), enabled: true, params, isf_source: source.to_string() };
    let idx = if let Some(li) = u64_p(p, "layer") {
        let layer = s.vj.layers.get_mut(li as usize).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
        layer.fx.push(slot.clone());
        layer.fx.len() - 1
    } else {
        s.vj.master_fx.push(slot.clone());
        s.vj.master_fx.len() - 1
    };
    Ok(json!({"index": idx, "name": name, "inputs": input_names, "effect": slot}))
}

fn set_warp(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setWarp";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    if let Some(en) = bool_p(p, "enabled") {
        layer.warp.enabled = en;
    }
    if let Some(arr) = p.get("corners").and_then(Value::as_array)
        && arr.len() == 4
    {
        for (i, pt) in arr.iter().enumerate() {
            if let Some(xy) = pt.as_array()
                && xy.len() == 2
                && let (Some(x), Some(y)) = (xy[0].as_f64(), xy[1].as_f64())
            {
                layer.warp.corners[i] = [x as f32, y as f32];
            }
        }
    }
    Ok(json!({"layer": li, "warp": layer.warp}))
}

fn set_bpm(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setBpm";
    let bpm = f64_p(p, "bpm").ok_or_else(|| bad(CMD, "need `bpm`"))?;
    s.vj.bpm = bpm.clamp(20.0, 300.0);
    Ok(json!({"bpm": s.vj.bpm}))
}

fn tap_tempo(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.tapTempo";
    let now_ms = f64_p(p, "nowMs").ok_or_else(|| bad(CMD, "need `nowMs`"))?;
    if let Some(&last) = s.vj.tap_history_ms.last()
        && (now_ms - last > 2500.0 || now_ms <= last)
    {
        s.vj.tap_history_ms.clear();
    }
    s.vj.tap_history_ms.push(now_ms);
    if s.vj.tap_history_ms.len() > 8 {
        s.vj.tap_history_ms.remove(0);
    }
    if s.vj.tap_history_ms.len() >= 2 {
        let span = s.vj.tap_history_ms[s.vj.tap_history_ms.len() - 1] - s.vj.tap_history_ms[0];
        let avg_ms = span / (s.vj.tap_history_ms.len() - 1) as f64;
        if avg_ms > 1.0 {
            s.vj.bpm = (60_000.0 / avg_ms).clamp(20.0, 300.0);
        }
    }
    Ok(json!({"bpm": s.vj.bpm, "taps": s.vj.tap_history_ms.len()}))
}

fn set_audio_levels(s: &mut Session, p: &Value) -> Result<Value> {
    if let Some(v) = f64_p(p, "bass") {
        s.vj.audio_levels.bass = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "mid") {
        s.vj.audio_levels.mid = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "high") {
        s.vj.audio_levels.high = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "rms") {
        s.vj.audio_levels.rms = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "beatPulse") {
        s.vj.audio_levels.beat_pulse = (v as f32).clamp(0.0, 1.0);
    }
    Ok(json!({"audioLevels": s.vj.audio_levels}))
}
