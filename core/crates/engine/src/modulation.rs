//! Universal Modulation Matrix (`mod.*`): routes LFOs, multi-band FFT audio features,
//! MIDI CC, OSC addresses, and user Macro knobs to any Splicy / VJ / Effect parameter
//! with per-route scaling, offset, clamping, and exponential moving average (EMA) smoothing.
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, panic-free in production code.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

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
        spec(
            "mod.addRoute",
            "Add Modulation Route",
            &["VJ", "Modulation"],
            r#"{"id":str?,"source":obj,"targetParam":str,"scale":n=1,"offset":n=0,"min":n=0,"max":n=1,"smoothing":n=0,"enabled":bool=true}"#,
            always,
            add_route_cmd,
        ),
        spec("mod.removeRoute", "Remove Modulation Route", &["VJ", "Modulation"], r#"{"id":str}"#, always, remove_route_cmd),
        query("mod.listRoutes", "List Modulation Routes", "{}", list_routes_cmd),
        spec("mod.clear", "Clear All Modulation Routes", &["VJ", "Modulation"], "{}", always, clear_cmd),
        spec("mod.setMacro", "Set Modulation Macro Knob", &["VJ", "Modulation"], r#"{"index":n,"value":n}"#, always, set_macro_cmd),
        spec(
            "mod.evaluate",
            "Evaluate Modulation Matrix",
            &["VJ", "Modulation"],
            r#"{"timeSec":n=0,"apply":bool=false,"lfoValues":[n]?,"audioBands":[n]?,"macros":[n]?}"#,
            always,
            evaluate_cmd,
        ),
        query("mod.exportJson", "Export Modulation Matrix JSON", "{}", export_json_cmd),
        spec("mod.importJson", "Import Modulation Matrix JSON", &["VJ", "Modulation"], r#"{"json":str}"#, always, import_json_cmd),
    ]
}

// ------------------------------------------------------------------------------------- data model

/// Number of user macro knobs in the modulation matrix (`0..8`).
pub const MOD_MACRO_COUNT: usize = 8;
/// Number of LFO channels available in [`ModContext`] (`0..8`).
pub const MOD_LFO_COUNT: usize = 8;
/// Number of audio feature bands available in [`ModContext`] (`0..10`).
pub const MOD_AUDIO_BAND_COUNT: usize = 10;

/// Audio-reactive feature band selector for [`ModSource::AudioBand`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ModAudioBand {
    #[default]
    SubBass,
    Bass,
    LowMid,
    Mid,
    HighMid,
    High,
    Rms,
    Flux,
    Centroid,
    BeatPulse,
}

impl ModAudioBand {
    /// Fixed slot index in [`ModContext::audio_bands`].
    pub const fn index(self) -> usize {
        match self {
            Self::SubBass => 0,
            Self::Bass => 1,
            Self::LowMid => 2,
            Self::Mid => 3,
            Self::HighMid => 4,
            Self::High => 5,
            Self::Rms => 6,
            Self::Flux => 7,
            Self::Centroid => 8,
            Self::BeatPulse => 9,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
            "subbass" | "sub" => Some(Self::SubBass),
            "bass" | "low" => Some(Self::Bass),
            "lowmid" => Some(Self::LowMid),
            "mid" => Some(Self::Mid),
            "highmid" => Some(Self::HighMid),
            "high" | "treble" => Some(Self::High),
            "rms" | "level" => Some(Self::Rms),
            "flux" | "spectralflux" => Some(Self::Flux),
            "centroid" | "spectralcentroid" => Some(Self::Centroid),
            "beatpulse" | "beat" | "pulse" => Some(Self::BeatPulse),
            _ => None,
        }
    }
}

/// Signal source feeding a [`ModRoute`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ModSource {
    Lfo { index: usize },
    AudioBand { band: ModAudioBand },
    MidiCc { channel: u8, cc: u8 },
    Osc { address: String },
    Macro { index: usize },
}

impl Default for ModSource {
    fn default() -> Self {
        Self::Macro { index: 0 }
    }
}

/// A single modulation patch cable connecting a [`ModSource`] to a named parameter target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ModRoute {
    pub id: String,
    pub source: ModSource,
    pub target_param: String,
    pub scale: f32,
    pub offset: f32,
    pub min: f32,
    pub max: f32,
    /// Exponential moving average smoothing factor in `0.0..=0.98`.
    pub smoothing: f32,
    pub enabled: bool,
    pub last_value: f32,
}

impl Default for ModRoute {
    fn default() -> Self {
        Self {
            id: String::new(),
            source: ModSource::default(),
            target_param: String::new(),
            scale: 1.0,
            offset: 0.0,
            min: 0.0,
            max: 1.0,
            smoothing: 0.0,
            enabled: true,
            last_value: 0.0,
        }
    }
}

mod midi_cc_map_serde {
    use std::collections::BTreeMap;

    use serde::ser::SerializeMap;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(map: &BTreeMap<(u8, u8), f32>, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut s = serializer.serialize_map(Some(map.len()))?;
        for ((ch, cc), val) in map {
            s.serialize_entry(&format!("{ch}:{cc}"), val)?;
        }
        s.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> std::result::Result<BTreeMap<(u8, u8), f32>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = BTreeMap::<String, f32>::deserialize(deserializer)?;
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            if let Some((ch_s, cc_s)) = k.split_once(':')
                && let (Ok(ch), Ok(cc)) = (ch_s.parse::<u8>(), cc_s.parse::<u8>())
            {
                out.insert((ch, cc), v);
            }
        }
        Ok(out)
    }
}

/// Snapshot of per-frame modulation inputs passed to [`ModulationMatrix::evaluate`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ModContext {
    pub lfo_values: [f32; MOD_LFO_COUNT],
    pub audio_bands: [f32; MOD_AUDIO_BAND_COUNT],
    #[serde(with = "midi_cc_map_serde")]
    pub midi_cc: BTreeMap<(u8, u8), f32>,
    pub osc_values: BTreeMap<String, f32>,
    pub macros: [f32; MOD_MACRO_COUNT],
}

impl ModContext {
    pub fn set_audio_band(&mut self, band: ModAudioBand, value: f32) {
        self.audio_bands[band.index()] = sanitize_f32(value);
    }

    pub fn sample(&self, source: &ModSource) -> f32 {
        match source {
            ModSource::Lfo { index } => self.lfo_values.get(*index).copied().unwrap_or(0.0),
            ModSource::AudioBand { band } => self.audio_bands[band.index()],
            ModSource::MidiCc { channel, cc } => self.midi_cc.get(&(*channel, *cc)).copied().unwrap_or(0.0),
            ModSource::Osc { address } => self.osc_values.get(address).copied().unwrap_or(0.0),
            ModSource::Macro { index } => self.macros.get(*index).copied().unwrap_or(0.0),
        }
    }
}

/// Universal Modulation Matrix storing active routes and live macro/MIDI/OSC state.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ModulationMatrix {
    pub routes: Vec<ModRoute>,
    pub macros: [f32; MOD_MACRO_COUNT],
    #[serde(skip)]
    pub midi_cc: BTreeMap<(u8, u8), f32>,
    #[serde(skip)]
    pub osc_values: BTreeMap<String, f32>,
    #[serde(skip)]
    next_id: u64,
}

fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

impl ModulationMatrix {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add or replace a modulation route. Assigns an auto-generated id if `route.id` is empty.
    pub fn add_route(&mut self, mut route: ModRoute) -> String {
        if route.id.trim().is_empty() {
            loop {
                self.next_id = self.next_id.saturating_add(1);
                let candidate = format!("mod-{}", self.next_id);
                if !self.routes.iter().any(|r| r.id == candidate) {
                    route.id = candidate;
                    break;
                }
            }
        }
        route.scale = sanitize_f32(route.scale);
        route.offset = sanitize_f32(route.offset);
        route.min = sanitize_f32(route.min);
        route.max = sanitize_f32(route.max);
        route.smoothing = sanitize_f32(route.smoothing).clamp(0.0, 0.98);
        route.last_value = sanitize_f32(route.last_value);

        let id = route.id.clone();
        if let Some(existing) = self.routes.iter_mut().find(|r| r.id == id) {
            *existing = route;
        } else {
            self.routes.push(route);
        }
        id
    }

    /// Remove a route by id. Returns `true` if a route was removed.
    pub fn remove_route(&mut self, id: &str) -> bool {
        let before = self.routes.len();
        self.routes.retain(|r| r.id != id);
        self.routes.len() != before
    }

    /// Remove all routes.
    pub fn clear(&mut self) {
        self.routes.clear();
    }

    /// Set a user macro knob (`0..8`), clamped to `0.0..=1.0`.
    pub fn set_macro(&mut self, index: usize, value: f32) {
        if let Some(slot) = self.macros.get_mut(index) {
            *slot = sanitize_f32(value).clamp(0.0, 1.0);
        }
    }

    /// Update a live MIDI CC normalized value (`0.0..=1.0`).
    pub fn set_midi_cc(&mut self, channel: u8, cc: u8, value: f32) {
        self.midi_cc.insert((channel, cc), sanitize_f32(value).clamp(0.0, 1.0));
    }

    /// Update a live OSC float value.
    pub fn set_osc_value(&mut self, address: impl Into<String>, value: f32) {
        self.osc_values.insert(address.into(), sanitize_f32(value));
    }

    /// Build a [`ModContext`] pre-populated with this matrix's stored macros, MIDI CC, and OSC values.
    pub fn base_context(&self) -> ModContext {
        ModContext {
            lfo_values: [0.0; MOD_LFO_COUNT],
            audio_bands: [0.0; MOD_AUDIO_BAND_COUNT],
            midi_cc: self.midi_cc.clone(),
            osc_values: self.osc_values.clone(),
            macros: self.macros,
        }
    }

    /// Evaluate all enabled routes against `ctx` with per-route EMA smoothing, summing and
    /// clamping routes that target the same `target_param`.
    pub fn evaluate(&mut self, ctx: &ModContext) -> BTreeMap<String, f32> {
        // target_param -> (sum, min_bound, max_bound)
        let mut accum: BTreeMap<String, (f32, f32, f32)> = BTreeMap::new();

        for route in &mut self.routes {
            if !route.enabled || route.target_param.is_empty() {
                continue;
            }
            let raw = match &route.source {
                ModSource::Lfo { index } => ctx.lfo_values.get(*index).copied().unwrap_or(0.0),
                ModSource::AudioBand { band } => ctx.audio_bands[band.index()],
                ModSource::MidiCc { channel, cc } => ctx
                    .midi_cc
                    .get(&(*channel, *cc))
                    .or_else(|| self.midi_cc.get(&(*channel, *cc)))
                    .copied()
                    .unwrap_or(0.0),
                ModSource::Osc { address } => ctx
                    .osc_values
                    .get(address)
                    .or_else(|| self.osc_values.get(address))
                    .copied()
                    .unwrap_or(0.0),
                ModSource::Macro { index } => {
                    let from_ctx = ctx.macros.get(*index).copied().unwrap_or(0.0);
                    if from_ctx != 0.0 {
                        from_ctx
                    } else {
                        self.macros.get(*index).copied().unwrap_or(0.0)
                    }
                }
            };

            let (lo, hi) = if route.min <= route.max { (route.min, route.max) } else { (route.max, route.min) };
            let scaled = sanitize_f32(sanitize_f32(raw) * route.scale + route.offset).clamp(lo, hi);
            let alpha = route.smoothing.clamp(0.0, 0.98);
            let smoothed = sanitize_f32(route.last_value * alpha + scaled * (1.0 - alpha)).clamp(lo, hi);
            route.last_value = smoothed;

            accum
                .entry(route.target_param.clone())
                .and_modify(|(sum, min_b, max_b)| {
                    *sum += smoothed;
                    *min_b = min_b.min(lo);
                    *max_b = max_b.max(hi);
                })
                .or_insert((smoothed, lo, hi));
        }

        accum
            .into_iter()
            .map(|(k, (sum, min_b, max_b))| (k, sanitize_f32(sum).clamp(min_b, max_b)))
            .collect()
    }

    /// Serialize the modulation matrix to JSON for preset/project persistence.
    pub fn to_json(&self) -> std::result::Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserialize a modulation matrix from JSON.
    pub fn from_json(json: &str) -> std::result::Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
        for route in &mut m.routes {
            route.smoothing = sanitize_f32(route.smoothing).clamp(0.0, 0.98);
            route.scale = sanitize_f32(route.scale);
            route.offset = sanitize_f32(route.offset);
            route.min = sanitize_f32(route.min);
            route.max = sanitize_f32(route.max);
            route.last_value = sanitize_f32(route.last_value);
        }
        for slot in &mut m.macros {
            *slot = sanitize_f32(*slot).clamp(0.0, 1.0);
        }
        Ok(m)
    }
}

/// Apply evaluated modulation outputs onto known `vj.*` deck parameters.
pub fn apply_to_vj(vj: &mut crate::vj::VjDeck, values: &BTreeMap<String, f32>) {
    for (param, &val) in values {
        match param.as_str() {
            "vj.crossfader" => vj.crossfader = val.clamp(0.0, 1.0),
            "vj.master.opacity" => vj.master_opacity = val.clamp(0.0, 1.0),
            "vj.fractal.morph" => vj.fractal.morph = val.clamp(0.0, 1.0),
            "vj.fractal.foldScale" | "vj.fractal.fold_scale" => vj.fractal.fold_scale = val.clamp(1.0, 4.0),
            "vj.fractal.cameraSpeed" | "vj.fractal.camera_speed" => vj.fractal.camera_speed = val.clamp(0.0, 10.0),
            "vj.fractal.orbitShift" | "vj.fractal.orbit_shift" => vj.fractal.orbit_shift = val.clamp(0.0, 1.0),
            "vj.fractal.feedbackAmount" | "vj.fractal.feedback_amount" => vj.fractal.feedback_amount = val.clamp(0.0, 0.95),
            "vj.fractal.feedbackZoom" | "vj.fractal.feedback_zoom" => vj.fractal.feedback_zoom = val.clamp(0.8, 1.25),
            "vj.fractal.feedbackRot" | "vj.fractal.feedback_rot" => vj.fractal.feedback_rot = val.clamp(-1.0, 1.0),
            _ => {
                if let Some(rest) = param.strip_prefix("vj.layer.")
                    && let Some((idx_s, prop)) = rest.split_once('.')
                    && let Ok(li) = idx_s.parse::<usize>()
                    && let Some(layer) = vj.layers.get_mut(li)
                {
                    match prop {
                        "opacity" => layer.opacity = val.clamp(0.0, 1.0),
                        "speed" | "transport.speed" => layer.transport.speed = val.clamp(-16.0, 16.0),
                        "position" | "transport.position" => layer.transport.position = (val as f64).clamp(0.0, 1.0),
                        "chromaKey.similarity" => layer.chroma_key.similarity = val.clamp(0.0, 1.0),
                        "lumaKey.minLuma" => layer.luma_key.min_luma = val.clamp(0.0, 1.0),
                        _ => {}
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------- commands

fn add_route_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "mod.addRoute";
    let source_val = p.get("source").ok_or_else(|| bad(CMD, "need `source` object"))?;
    let source: ModSource = serde_json::from_value(source_val.clone()).map_err(|e| bad(CMD, format!("invalid `source`: {e}")))?;
    let target_param = str_p(p, "targetParam")
        .or_else(|| str_p(p, "target_param"))
        .ok_or_else(|| bad(CMD, "need `targetParam`"))?
        .to_string();
    let route = ModRoute {
        id: str_p(p, "id").unwrap_or_default().to_string(),
        source,
        target_param,
        scale: f64_p(p, "scale").unwrap_or(1.0) as f32,
        offset: f64_p(p, "offset").unwrap_or(0.0) as f32,
        min: f64_p(p, "min").unwrap_or(0.0) as f32,
        max: f64_p(p, "max").unwrap_or(1.0) as f32,
        smoothing: f64_p(p, "smoothing").unwrap_or(0.0) as f32,
        enabled: bool_p(p, "enabled").unwrap_or(true),
        last_value: 0.0,
    };
    let id = s.modulation.add_route(route);
    let stored = s.modulation.routes.iter().find(|r| r.id == id).cloned();
    Ok(json!({
        "id": id,
        "route": stored,
        "count": s.modulation.routes.len(),
    }))
}

fn remove_route_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "mod.removeRoute";
    let id = str_p(p, "id").ok_or_else(|| bad(CMD, "need `id`"))?;
    let removed = s.modulation.remove_route(id);
    Ok(json!({
        "id": id,
        "removed": removed,
        "count": s.modulation.routes.len(),
    }))
}

fn list_routes_cmd(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({
        "routes": s.modulation.routes,
        "macros": s.modulation.macros,
    }))
}

fn clear_cmd(s: &mut Session, _: &Value) -> Result<Value> {
    let cleared = s.modulation.routes.len();
    s.modulation.clear();
    Ok(json!({ "cleared": cleared }))
}

fn set_macro_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "mod.setMacro";
    let index = u64_p(p, "index").ok_or_else(|| bad(CMD, "need `index` in 0..7"))? as usize;
    if index >= MOD_MACRO_COUNT {
        return Err(bad(CMD, format!("invalid macro index {index} (must be 0..7)")));
    }
    let value = f64_p(p, "value").ok_or_else(|| bad(CMD, "need numeric `value`"))? as f32;
    s.modulation.set_macro(index, value);
    Ok(json!({
        "index": index,
        "value": s.modulation.macros[index],
    }))
}

fn evaluate_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let time_sec = f64_p(p, "timeSec").unwrap_or(0.0);
    let apply = bool_p(p, "apply").unwrap_or(false);

    let mut ctx = s.modulation.base_context();
    ctx.audio_bands = s.vj.to_mod_audio_bands();
    for (i, lfo) in s.vj.lfos.iter().take(MOD_LFO_COUNT).enumerate() {
        ctx.lfo_values[i] = lfo.evaluate(time_sec, s.vj.bpm);
    }

    if let Some(arr) = p.get("lfoValues").and_then(Value::as_array) {
        for (i, v) in arr.iter().take(MOD_LFO_COUNT).enumerate() {
            if let Some(f) = v.as_f64() {
                ctx.lfo_values[i] = f as f32;
            }
        }
    }
    if let Some(arr) = p.get("audioBands").and_then(Value::as_array) {
        for (i, v) in arr.iter().take(MOD_AUDIO_BAND_COUNT).enumerate() {
            if let Some(f) = v.as_f64() {
                ctx.audio_bands[i] = f as f32;
            }
        }
    }
    if let Some(arr) = p.get("macros").and_then(Value::as_array) {
        for (i, v) in arr.iter().take(MOD_MACRO_COUNT).enumerate() {
            if let Some(f) = v.as_f64() {
                ctx.macros[i] = f as f32;
            }
        }
    }

    let values = s.modulation.evaluate(&ctx);
    if apply {
        apply_to_vj(&mut s.vj, &values);
    }
    Ok(json!({ "values": values }))
}

fn export_json_cmd(s: &mut Session, _: &Value) -> Result<Value> {
    const CMD: &str = "mod.exportJson";
    let data = s.modulation.to_json().map_err(|e| bad(CMD, format!("serialize failed: {e}")))?;
    Ok(json!({ "json": data }))
}

fn import_json_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "mod.importJson";
    let raw = str_p(p, "json").ok_or_else(|| bad(CMD, "need `json` string"))?;
    let matrix = ModulationMatrix::from_json(raw).map_err(|e| bad(CMD, format!("invalid modulation JSON: {e}")))?;
    let imported = matrix.routes.len();
    s.modulation = matrix;
    Ok(json!({ "imported": imported }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_evaluate_smoothing_sum_and_clamp() {
        let mut m = ModulationMatrix::new();
        m.add_route(ModRoute {
            id: "r1".into(),
            source: ModSource::AudioBand { band: ModAudioBand::Bass },
            target_param: "vj.fractal.morph".into(),
            scale: 1.0,
            offset: 0.0,
            min: 0.0,
            max: 1.0,
            smoothing: 0.5,
            enabled: true,
            last_value: 0.0,
        });
        m.add_route(ModRoute {
            id: "r2".into(),
            source: ModSource::Macro { index: 0 },
            target_param: "vj.fractal.morph".into(),
            scale: 0.5,
            offset: 0.0,
            min: 0.0,
            max: 1.0,
            smoothing: 0.0,
            enabled: true,
            last_value: 0.0,
        });

        let mut ctx = ModContext::default();
        ctx.set_audio_band(ModAudioBand::Bass, 1.0);
        m.set_macro(0, 0.8);

        // Step 1: r1 smoothed = 0.0*0.5 + 1.0*0.5 = 0.5; r2 = 0.8*0.5 = 0.4; sum = 0.9
        let out1 = m.evaluate(&ctx);
        assert!((out1["vj.fractal.morph"] - 0.9).abs() < 1e-4);

        // Step 2: r1 smoothed = 0.5*0.5 + 1.0*0.5 = 0.75; r2 = 0.4; sum = 1.15 -> clamped to 1.0
        let out2 = m.evaluate(&ctx);
        assert!((out2["vj.fractal.morph"] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn json_roundtrip_preserves_routes_and_macros() {
        let mut m = ModulationMatrix::new();
        m.set_macro(2, 0.65);
        m.add_route(ModRoute {
            id: "cc-xf".into(),
            source: ModSource::MidiCc { channel: 0, cc: 1 },
            target_param: "vj.crossfader".into(),
            scale: 1.0,
            offset: 0.0,
            min: 0.0,
            max: 1.0,
            smoothing: 0.2,
            enabled: true,
            last_value: 0.0,
        });
        let s = m.to_json().unwrap();
        let restored = ModulationMatrix::from_json(&s).unwrap();
        assert_eq!(restored.routes.len(), 1);
        assert_eq!(restored.routes[0].id, "cc-xf");
        assert!((restored.macros[2] - 0.65).abs() < 1e-5);
    }
}
