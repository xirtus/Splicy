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
    for (param, &raw_val) in values {
        if !raw_val.is_finite() {
            continue;
        }
        apply_single_vj_param(vj, param, raw_val);
    }
}

fn apply_single_vj_param(vj: &mut crate::vj::VjDeck, param: &str, val: f32) {
    if apply_vj_deck_core(vj, param, val) {
        return;
    }
    if let Some(prop) = param.strip_prefix("vj.interlace.") {
        apply_vj_interlace(&mut vj.analog_glitch, prop, val);
    } else if let Some(prop) = param.strip_prefix("vj.sync.") {
        apply_vj_sync(&mut vj.analog_glitch, prop, val);
    } else if let Some(prop) = param.strip_prefix("vj.analog.") {
        apply_vj_analog(&mut vj.analog_glitch, prop, val);
    } else if let Some(prop) = param.strip_prefix("vj.glitch.") {
        apply_vj_glitch(&mut vj.analog_glitch, prop, val);
    } else if let Some(rest) = param.strip_prefix("vj.masterFx.") {
        apply_fx_slot_path(&mut vj.master_fx, rest, val);
    } else if let Some(rest) = param.strip_prefix("vj.layer.") {
        apply_vj_layer_target(vj, rest, val);
    }
}

fn apply_vj_deck_core(vj: &mut crate::vj::VjDeck, param: &str, val: f32) -> bool {
    match param {
        "vj.crossfader" => vj.crossfader = val.clamp(0.0, 1.0),
        "vj.master.opacity" => vj.master_opacity = val.clamp(0.0, 1.0),
        "vj.fractal.morph" => vj.fractal.morph = val.clamp(0.0, 1.0),
        "vj.fractal.foldScale" | "vj.fractal.fold_scale" => vj.fractal.fold_scale = val.clamp(1.0, 4.0),
        "vj.fractal.cameraSpeed" | "vj.fractal.camera_speed" => vj.fractal.camera_speed = val.clamp(0.0, 10.0),
        "vj.fractal.orbitShift" | "vj.fractal.orbit_shift" => vj.fractal.orbit_shift = val.clamp(0.0, 1.0),
        "vj.fractal.feedbackAmount" | "vj.fractal.feedback_amount" => vj.fractal.feedback_amount = val.clamp(0.0, 0.95),
        "vj.fractal.feedbackZoom" | "vj.fractal.feedback_zoom" => vj.fractal.feedback_zoom = val.clamp(0.8, 1.25),
        "vj.fractal.feedbackRot" | "vj.fractal.feedback_rot" => vj.fractal.feedback_rot = val.clamp(-1.0, 1.0),
        _ => return false,
    }
    true
}

fn apply_vj_interlace(g: &mut crate::vj::VjAnalogGlitchState, prop: &str, val: f32) {
    match prop {
        "mix" => g.interlace_mix = val.clamp(0.0, 1.0),
        "comb" => g.interlace_comb = val.clamp(0.0, 1.0),
        "scanlineSkip" | "scanline_skip" => g.interlace_scanline_skip = val.clamp(0.0, 1.0),
        _ => {}
    }
}

fn apply_vj_sync(g: &mut crate::vj::VjAnalogGlitchState, prop: &str, val: f32) {
    match prop {
        "hsyncTear" | "hsync_tear" => g.hsync_tear = val.clamp(0.0, 1.0),
        "hsyncShear" | "hsync_shear" => g.hsync_shear = val.clamp(-1.0, 1.0),
        "vsyncRoll" | "vsync_roll" => g.vsync_roll = val.clamp(-1.0, 1.0),
        "frameCollapse" | "frame_collapse" => g.frame_collapse = val.clamp(0.0, 1.0),
        "bitCrush" | "bit_crush" | "bitCrushBits" => g.bit_crush_bits = (val.round() as i64).clamp(1, 8) as u32,
        _ => {}
    }
}

fn apply_vj_analog(g: &mut crate::vj::VjAnalogGlitchState, prop: &str, val: f32) {
    match prop {
        "burstPhaseDeg" | "burst_phase_deg" => g.burst_phase_deg = val.clamp(-180.0, 180.0),
        "hueDrift" | "hue_drift" => g.hue_drift = val.clamp(0.0, 1.0),
        "dotCrawl" | "dot_crawl" => g.dot_crawl = val.clamp(0.0, 1.0),
        "crosstalk" | "ycCrosstalk" | "yc_crosstalk" => g.yc_crosstalk = val.clamp(0.0, 1.0),
        "chromaBleed" | "chroma_bleed" => g.chroma_bleed = val.clamp(0.0, 1.0),
        "rgbSplitPx" | "rgb_split_px" => g.rgb_split_px = val.clamp(0.0, 32.0),
        "voltageFold" | "voltage_fold" => g.voltage_fold = val.clamp(0.0, 1.0),
        "foldResonance" | "fold_resonance" => g.fold_resonance = val.clamp(0.0, 1.0),
        "looseSync" | "loose_sync" => g.loose_sync = val.clamp(0.0, 1.0),
        "echoDecay" | "echo_decay" => g.echo_decay = val.clamp(0.0, 0.98),
        "rescanFeedback" | "rescan_feedback" => g.rescan_feedback = val.clamp(0.0, 0.95),
        "rescanZoom" | "rescan_zoom" => g.rescan_zoom = val.clamp(0.85, 1.15),
        "rescanRotateDeg" | "rescan_rotate_deg" => g.rescan_rotate_deg = val.clamp(-15.0, 15.0),
        _ => {}
    }
}

fn apply_vj_glitch(g: &mut crate::vj::VjAnalogGlitchState, prop: &str, val: f32) {
    match prop {
        "pixelSortThreshold" | "pixel_sort_threshold" => g.pixel_sort_low = val.clamp(0.0, 1.0),
        "pixelSortHigh" | "pixel_sort_high" => g.pixel_sort_high = val.clamp(0.0, 1.0),
        "pixelSortMaxSpan" | "pixel_sort_max_span" => g.pixel_sort_max_span = (val.round() as i64).clamp(4, 512) as u32,
        "scrambleAmount" | "scramble_amount" => g.scramble_amount = val.clamp(0.0, 1.0),
        "scrambleXor" | "scramble_xor" | "scrambleXorMask" => g.scramble_xor_mask = (val.round() as i64).clamp(0, 65535) as u32,
        "datamoshAmount" | "datamosh_amount" => g.datamosh_amount = val.clamp(0.0, 1.0),
        "mvWarp" | "mv_warp" | "datamoshMvWarp" => g.datamosh_mv_warp = val.clamp(0.0, 4.0),
        "fbCorrupt" | "fb_corrupt" | "datamoshFbCorrupt" => g.datamosh_fb_corrupt = val.clamp(0.0, 1.0),
        _ => {}
    }
}

fn apply_vj_layer_target(vj: &mut crate::vj::VjDeck, rest: &str, val: f32) {
    let Some((idx_s, prop)) = rest.split_once('.') else { return };
    let Ok(li) = idx_s.parse::<usize>() else { return };
    let Some(layer) = vj.layers.get_mut(li) else { return };
    if let Some(fx_rest) = prop.strip_prefix("fx.") {
        apply_fx_slot_path(&mut layer.fx, fx_rest, val);
        return;
    }
    match prop {
        "opacity" => layer.opacity = val.clamp(0.0, 1.0),
        "speed" | "transport.speed" => layer.transport.speed = val.clamp(-16.0, 16.0),
        "position" | "transport.position" => layer.transport.position = (val as f64).clamp(0.0, 1.0),
        "chromaKey.similarity" => layer.chroma_key.similarity = val.clamp(0.0, 1.0),
        "lumaKey.minLuma" => layer.luma_key.min_luma = val.clamp(0.0, 1.0),
        _ => {}
    }
}

fn clamp_fx_slot_param(param: &str, val: f32) -> f32 {
    match param {
        "burst_phase_deg" => val.clamp(-180.0, 180.0),
        "rescan_rotate_deg" => val.clamp(-15.0, 15.0),
        "hsync_shear" | "vsync_roll" => val.clamp(-1.0, 1.0),
        "stride_skew" => val.clamp(-64.0, 64.0),
        "rescan_zoom" => val.clamp(0.85, 1.15),
        "echo_decay" => val.clamp(0.0, 0.98),
        "rescan_feedback" => val.clamp(0.0, 0.95),
        "bandwidth_14mhz" => val.clamp(0.05, 1.0),
        "seed" | "xor_mask" => val.clamp(0.0, 65535.0),
        "max_span_px" => val.clamp(4.0, 512.0),
        "posterize_levels" => val.clamp(2.0, 64.0),
        "bit_crush_bits" => val.clamp(1.0, 8.0),
        "block_size" | "line_height" => val.clamp(1.0, 128.0),
        "mv_warp" => val.clamp(0.0, 4.0),
        "rgb_split_px" | "offset_px" => val.clamp(0.0, 64.0),
        "angle_deg" | "rotation_deg" => val.clamp(0.0, 360.0),
        "segments" => val.clamp(2.0, 16.0),
        "channel_shift" => val.clamp(0.0, 3.0),
        _ => val.clamp(0.0, 1.0),
    }
}

fn apply_fx_slot_path(fx_list: &mut [crate::vj::VjEffectSlot], rest: &str, val: f32) {
    let Some((slot_s, param_name)) = rest.split_once('.') else { return };
    if param_name.is_empty() {
        return;
    }
    let Ok(slot_idx) = slot_s.parse::<usize>() else { return };
    let Some(slot) = fx_list.get_mut(slot_idx) else { return };
    slot.params.insert(param_name.to_string(), clamp_fx_slot_param(param_name, val));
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

    #[test]
    fn apply_to_vj_routes_analog_glitch_and_fx_slots_with_clamping() {
        let mut vj = crate::vj::VjDeck::default();
        vj.master_fx.push(crate::vj::VjDeck::default_effect("analog_composite"));
        vj.layers[0].fx.push(crate::vj::VjDeck::default_effect("pixel_sort"));

        let mut values = BTreeMap::new();
        values.insert("vj.interlace.mix".into(), 1.5);
        values.insert("vj.interlace.comb".into(), 0.72);
        values.insert("vj.interlace.scanlineSkip".into(), 0.25);
        values.insert("vj.sync.hsyncTear".into(), 0.85);
        values.insert("vj.sync.hsyncShear".into(), -0.6);
        values.insert("vj.sync.vsyncRoll".into(), 2.0);
        values.insert("vj.sync.frameCollapse".into(), 0.3);
        values.insert("vj.sync.bitCrush".into(), 4.2);
        values.insert("vj.analog.burstPhaseDeg".into(), -220.0);
        values.insert("vj.analog.dotCrawl".into(), 0.66);
        values.insert("vj.analog.crosstalk".into(), 0.44);
        values.insert("vj.analog.rescanZoom".into(), 1.5);
        values.insert("vj.analog.rescanRotateDeg".into(), -12.0);
        values.insert("vj.glitch.pixelSortThreshold".into(), 0.35);
        values.insert("vj.glitch.pixelSortMaxSpan".into(), 256.0);
        values.insert("vj.glitch.scrambleXor".into(), 123.0);
        values.insert("vj.glitch.datamoshAmount".into(), 0.8);
        values.insert("vj.glitch.mvWarp".into(), 2.5);
        values.insert("vj.masterFx.0.burst_phase_deg".into(), 95.0);
        values.insert("vj.layer.0.fx.0.max_span_px".into(), 300.0);

        apply_to_vj(&mut vj, &values);

        assert!((vj.analog_glitch.interlace_mix - 1.0).abs() < 1e-6);
        assert!((vj.analog_glitch.interlace_comb - 0.72).abs() < 1e-6);
        assert!((vj.analog_glitch.interlace_scanline_skip - 0.25).abs() < 1e-6);
        assert!((vj.analog_glitch.hsync_tear - 0.85).abs() < 1e-6);
        assert!((vj.analog_glitch.hsync_shear - -0.6).abs() < 1e-6);
        assert!((vj.analog_glitch.vsync_roll - 1.0).abs() < 1e-6);
        assert!((vj.analog_glitch.frame_collapse - 0.3).abs() < 1e-6);
        assert_eq!(vj.analog_glitch.bit_crush_bits, 4);
        assert!((vj.analog_glitch.burst_phase_deg - -180.0).abs() < 1e-6);
        assert!((vj.analog_glitch.dot_crawl - 0.66).abs() < 1e-6);
        assert!((vj.analog_glitch.yc_crosstalk - 0.44).abs() < 1e-6);
        assert!((vj.analog_glitch.rescan_zoom - 1.15).abs() < 1e-6);
        assert!((vj.analog_glitch.rescan_rotate_deg - -12.0).abs() < 1e-6);
        assert!((vj.analog_glitch.pixel_sort_low - 0.35).abs() < 1e-6);
        assert_eq!(vj.analog_glitch.pixel_sort_max_span, 256);
        assert_eq!(vj.analog_glitch.scramble_xor_mask, 123);
        assert!((vj.analog_glitch.datamosh_amount - 0.8).abs() < 1e-6);
        assert!((vj.analog_glitch.datamosh_mv_warp - 2.5).abs() < 1e-6);
        assert!((vj.master_fx[0].params["burst_phase_deg"] - 95.0).abs() < 1e-6);
        assert!((vj.layers[0].fx[0].params["max_span_px"] - 300.0).abs() < 1e-6);
    }
}
