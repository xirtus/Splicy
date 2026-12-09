//! Live VJ Workstation Mode (`vj.*`): Resolume Arena / ArKaos GrandVJ-style non-linear
//! multi-layer clip mixer, keyboard trigger deck, A/B crossfader, live ChromaKey/LumaKey,
//! live augmentation FX rack, Vidvox ISF shader loader, audio-reactive modulation, and
//! 4-corner projection mapping warp.

use std::collections::BTreeMap;

use filmcraft_project::ItemId;
use filmcraft_render::image::Image;
use filmcraft_render::vfx::glitch::{
    self, AddressScrambleConfig, AnalogStandard, CompositeSignalConfig, DatamoshConfig, FieldOrder, InterlaceMode, LineSyncDisruptConfig,
    PixelSortConfig, PixelSortDirection, PixelSortKey, VideoInterlaceConfig,
};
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
            r#"{"opacity":n?,"blackout":bool?,"strobe":bool?,"freeze":bool?,"performanceMode":bool?}"#,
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
            r#"{"layer":n?,"kind":"rgb_split"|"crt_vhs"|"kaleidoscope"|"pixelate"|"strobe"|"edge_glow"|"video_interlace"|"line_sync_disrupt"|"analog_composite"|"pixel_sort"|"address_scramble"|"datamosh"|"isf","name":str?,"params":obj?}"#,
            always,
            add_effect,
        ),
        spec(
            "vj.setInterlace",
            "Configure VJ Video Interlace & Line/Sync",
            &["VJ", "Analog & Glitch"],
            r#"{"enabled":bool?,"mode":"FieldWeave"|"OddEvenInterleave"|"CombEnhance"|"ScanlineSkip"?,"fieldOrder":"TopFirst"|"BottomFirst"?,"lineHeight":n?,"secondLayer":n|null?,"comb":n?,"scanlineSkip":n?,"mix":n?,"syncEnabled":bool?,"hsyncTear":n?,"hsyncShear":n?,"vsyncRoll":n?,"frameCollapse":n?,"bitCrushBits":n?,"posterizeLevels":n?,"syncSeed":n?}"#,
            always,
            set_interlace,
        ),
        spec(
            "vj.setAnalogComposite",
            "Configure VJ Analog Composite Signal",
            &["VJ", "Analog & Glitch"],
            r#"{"enabled":bool?,"standard":"NTSC_358"|"PAL_443"?,"bandwidth14Mhz":n?,"dotCrawl":n?,"ycCrosstalk":n?,"chromaBleed":n?,"burstPhaseDeg":n?,"hueDrift":n?,"rgbSplitPx":n?,"voltageFold":n?,"foldResonance":n?,"looseSync":n?,"echoDecay":n?,"rescanFeedback":n?,"rescanZoom":n?,"rescanRotateDeg":n?,"mix":n?}"#,
            always,
            set_analog_composite,
        ),
        spec(
            "vj.setGlitch",
            "Configure VJ Digital Databending Glitch",
            &["VJ", "Analog & Glitch"],
            r#"{"pixelSortEnabled":bool?,"pixelSortDirection":"Horizontal"|"Vertical"|"Diagonal"?,"pixelSortKey":"Luminance"|"Hue"|"Saturation"|"Red"?,"pixelSortLow":n?,"pixelSortHigh":n?,"pixelSortMaxSpan":n?,"pixelSortReverse":bool?,"pixelSortMix":n?,"scrambleEnabled":bool?,"scrambleAmount":n?,"scrambleBlockSize":n?,"scrambleXorMask":n?,"scrambleStrideSkew":n?,"scrambleChannelShift":n?,"scrambleSeed":n?,"datamoshEnabled":bool?,"datamoshAmount":n?,"datamoshBlockSize":n?,"datamoshMvWarp":n?,"datamoshDropIFrames":bool?,"datamoshFbCorrupt":n?,"datamoshSeed":n?}"#,
            always,
            set_glitch,
        ),
        spec("vj.resetAnalogFeedback", "Reset Analog Rescan Feedback History", &["VJ", "Analog & Glitch"], "{}", always, reset_analog_feedback),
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
        spec(
            "vj.feedAudioPcm",
            "Analyze Live Audio PCM & Drive Modulation Bus",
            &["VJ", "Modulation"],
            r#"{"samples":[n,...],"sampleRate":n=48000,"timeSec":n=0,"applyModulation":bool=true}"#,
            always,
            feed_audio_pcm,
        ),
        spec(
            "vj.setFractal",
            "Configure 3D SDF Fractal Generator",
            &["VJ", "Fractals"],
            r#"{"enabled":bool?,"worldA":str?,"worldB":str?,"morph":n?,"foldScale":n?,"cameraSpeed":n?,"orbitShift":n?,"feedbackAmount":n?,"feedbackZoom":n?,"feedbackRot":n?,"paletteId":n?}"#,
            always,
            set_fractal,
        ),
        spec(
            "vj.fractalPrompt",
            "Apply Vibe Prompt to 3D SDF Fractal",
            &["VJ", "Fractals"],
            r#"{"prompt":str}"#,
            always,
            fractal_prompt,
        ),
        spec(
            "vj.morphFractal",
            "Morph 3D SDF Fractal World",
            &["VJ", "Fractals"],
            r#"{"targetWorld":str,"morph":n}"#,
            always,
            morph_fractal,
        ),
        spec(
            "vj.storeScene",
            "Store VJ Scene Snapshot",
            &["VJ", "Scenes"],
            r#"{"slot":n,"name":str?}"#,
            always,
            store_scene,
        ),
        spec(
            "vj.recallScene",
            "Recall / Morph VJ Scene Snapshot",
            &["VJ", "Scenes"],
            r#"{"slot":n,"morph":n=1}"#,
            always,
            recall_scene,
        ),
        spec(
            "vj.setLfo",
            "Configure BPM-Synced VJ LFO",
            &["VJ", "Modulation"],
            r#"{"index":n=0,"enabled":bool?,"waveform":"sine"|"triangle"|"saw"|"square"|"sh"?,"rateBeats":n?,"amount":n?,"target":"crossfader"|"fractal_morph"|"fractal_fold"|"fractal_feedback"|"layer0_opacity"?}"#,
            always,
            set_lfo,
        ),
        spec(
            "vj.tickLfo",
            "Evaluate Active VJ LFOs",
            &["VJ", "Modulation"],
            r#"{"timeSec":n}"#,
            always,
            tick_lfo,
        ),
        spec(
            "vj.setTransport",
            "Configure VJ Clip Transport",
            &["VJ", "Transport"],
            r#"{"layer":n,"playMode":"forward"|"reverse"|"pingPong"|"scratch"?,"speed":n?,"loopIn":n?,"loopOut":n?,"position":n?,"beatQuantize":bool?}"#,
            always,
            set_transport,
        ),
        spec(
            "vj.scratch",
            "Scratch VJ Clip Position",
            &["VJ", "Transport"],
            r#"{"layer":n,"position":n?,"delta":n?}"#,
            always,
            scratch,
        ),
        spec(
            "vj.setLoop",
            "Set VJ Clip Loop Region",
            &["VJ", "Transport"],
            r#"{"layer":n,"loopIn":n?,"loopOut":n?,"beatQuantize":bool?}"#,
            always,
            set_loop,
        ),
        spec(
            "vj.advanceTransport",
            "Advance VJ Clip Transport",
            &["VJ", "Transport"],
            r#"{"layer":n?,"dtSecs":n,"clipDurationSecs":n=10}"#,
            always,
            advance_transport,
        ),
    ]
    .into_iter()
    .chain(crate::modulation::commands())
    .collect()
}

// ------------------------------------------------------------------------------------- data model

pub const DEFAULT_LAYERS: usize = 4;
pub const DEFAULT_COLS: usize = 8;
pub const DEFAULT_SCENES: usize = 8;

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ClipPlayMode {
    #[default]
    Forward,
    Reverse,
    PingPong,
    Scratch,
}

impl ClipPlayMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
            "forward" | "fwd" => Some(Self::Forward),
            "reverse" | "rev" | "backward" => Some(Self::Reverse),
            "pingpong" | "bounce" | "palindrome" => Some(Self::PingPong),
            "scratch" | "hold" | "scrub" => Some(Self::Scratch),
            _ => None,
        }
    }
}

/// Live clip scratch & loop transport state (`veejay`-style).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ClipTransport {
    pub play_mode: ClipPlayMode,
    pub speed: f32,
    pub loop_in: f64,
    pub loop_out: f64,
    pub position: f64,
    pub beat_quantize: bool,
    pub ping_pong_dir: i8,
}

impl Default for ClipTransport {
    fn default() -> Self {
        Self {
            play_mode: ClipPlayMode::Forward,
            speed: 1.0,
            loop_in: 0.0,
            loop_out: 1.0,
            position: 0.0,
            beat_quantize: false,
            ping_pong_dir: 1,
        }
    }
}

impl ClipTransport {
    /// Advance normalized clip playback `position` (`0.0..=1.0`) by `dt_secs` over a clip of
    /// `clip_duration_secs`, handling Forward wrap, Reverse wrap, PingPong bounce, and Scratch hold.
    pub fn advance(&mut self, dt_secs: f64, clip_duration_secs: f64) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 || !clip_duration_secs.is_finite() || clip_duration_secs <= 0.0 {
            return;
        }
        let a = if self.loop_in.is_finite() { self.loop_in.clamp(0.0, 1.0) } else { 0.0 };
        let b = if self.loop_out.is_finite() { self.loop_out.clamp(0.0, 1.0) } else { 1.0 };
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let span = hi - lo;

        if matches!(self.play_mode, ClipPlayMode::Scratch) {
            self.position = if self.position.is_finite() { self.position.clamp(0.0, 1.0) } else { lo };
            return;
        }

        if span <= 1e-9 {
            self.position = lo;
            return;
        }

        let speed = if self.speed.is_finite() { self.speed as f64 } else { 1.0 };
        let delta = (dt_secs * speed) / clip_duration_secs;
        let cur = if self.position.is_finite() { self.position } else { lo };

        match self.play_mode {
            ClipPlayMode::Forward => {
                let rel = (cur - lo + delta).rem_euclid(span);
                self.position = (lo + rel).clamp(lo, hi);
            }
            ClipPlayMode::Reverse => {
                let rel = (cur - lo - delta).rem_euclid(span);
                self.position = (lo + rel).clamp(lo, hi);
            }
            ClipPlayMode::PingPong => {
                let dir = if self.ping_pong_dir >= 0 { 1i8 } else { -1i8 };
                let clamped = cur.clamp(lo, hi);
                let cycle = 2.0 * span;
                let u = if dir > 0 { clamped - lo } else { cycle - (clamped - lo) };
                let u_next = (u + delta).rem_euclid(cycle);
                if u_next < span {
                    self.position = (lo + u_next).clamp(lo, hi);
                    self.ping_pong_dir = 1;
                } else {
                    self.position = (lo + (cycle - u_next)).clamp(lo, hi);
                    self.ping_pong_dir = -1;
                }
            }
            ClipPlayMode::Scratch => {}
        }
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
    #[serde(default)]
    pub transport: ClipTransport,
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
            transport: ClipTransport::default(),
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
    pub sub_bass: f32,
    pub bass: f32,
    pub low_mid: f32,
    pub mid: f32,
    pub high_mid: f32,
    pub high: f32,
    pub rms: f32,
    pub flux: f32,
    pub centroid: f32,
    pub beat_pulse: f32,
}

/// Supported 3D SDF fractal world identifiers and display labels.
pub const FRACTAL_WORLDS: &[(&str, &str)] = &[
    ("mandelbulb", "Mandelbulb"),
    ("mandelbox", "Mandelbox"),
    ("kifs", "KIFS"),
    ("menger", "Menger"),
    ("apollonian", "Apollonian"),
    ("liquid_tunnel", "Liquid Tunnel"),
];

pub fn normalize_fractal_world(s: &str) -> Option<&'static str> {
    match s.trim().to_ascii_lowercase().replace([' ', '-'], "_").as_str() {
        "mandelbulb" | "bulb" => Some("mandelbulb"),
        "mandelbox" | "box" => Some("mandelbox"),
        "kifs" => Some("kifs"),
        "menger" | "menger_sponge" | "sponge" => Some("menger"),
        "apollonian" | "apollonian_gasket" => Some("apollonian"),
        "liquid_tunnel" | "liquidtunnel" | "tunnel" => Some("liquid_tunnel"),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjFractalState {
    pub enabled: bool,
    pub world_a: String,
    pub world_b: String,
    pub morph: f32,
    pub fold_scale: f32,
    pub camera_speed: f32,
    pub orbit_shift: f32,
    pub feedback_amount: f32,
    pub feedback_zoom: f32,
    pub feedback_rot: f32,
    pub palette_id: u32,
    pub prompt: String,
}

impl Default for VjFractalState {
    fn default() -> Self {
        Self {
            enabled: false,
            world_a: "mandelbulb".into(),
            world_b: "mandelbox".into(),
            morph: 0.0,
            fold_scale: 2.2,
            camera_speed: 1.0,
            orbit_shift: 0.0,
            feedback_amount: 0.35,
            feedback_zoom: 1.02,
            feedback_rot: 0.015,
            palette_id: 0,
            prompt: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjLayerSnapshot {
    pub opacity: f32,
    pub active_col: Option<usize>,
    pub chroma_similarity: f32,
    pub luma_min: f32,
}

impl Default for VjLayerSnapshot {
    fn default() -> Self {
        Self { opacity: 1.0, active_col: None, chroma_similarity: 0.32, luma_min: 0.08 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjSceneSnapshot {
    pub name: String,
    pub crossfader: f32,
    pub master_opacity: f32,
    pub layers: Vec<VjLayerSnapshot>,
    pub fractal: VjFractalState,
}

impl Default for VjSceneSnapshot {
    fn default() -> Self {
        Self {
            name: "Scene".into(),
            crossfader: 0.5,
            master_opacity: 1.0,
            layers: Vec::new(),
            fractal: VjFractalState::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjLfo {
    pub enabled: bool,
    /// Waveform shape: `"sine" | "triangle" | "saw" | "square" | "sh"`.
    pub waveform: String,
    /// Period in beats (BPM-synced).
    pub rate_beats: f32,
    /// Bipolar modulation depth in `-1.0..=1.0`.
    pub amount: f32,
    /// Target parameter: `"crossfader" | "fractal_morph" | "fractal_fold" | "fractal_feedback" | "layer0_opacity"`.
    pub target: String,
}

impl Default for VjLfo {
    fn default() -> Self {
        Self {
            enabled: false,
            waveform: "sine".into(),
            rate_beats: 4.0,
            amount: 0.5,
            target: "crossfader".into(),
        }
    }
}

impl VjLfo {
    /// Evaluate BPM-synced LFO value at `time_sec` (scaled by `amount`, in `-1.0..=1.0`).
    pub fn evaluate(&self, time_sec: f64, bpm: f64) -> f32 {
        if !self.enabled {
            return 0.0;
        }
        let beats_per_sec = bpm.clamp(20.0, 300.0) / 60.0;
        let period_beats = (self.rate_beats as f64).max(0.0625);
        let cycles = (time_sec * beats_per_sec) / period_beats;
        let phase = cycles.rem_euclid(1.0);
        let raw = match self.waveform.to_ascii_lowercase().as_str() {
            "triangle" | "tri" => {
                if phase < 0.25 {
                    phase * 4.0
                } else if phase < 0.75 {
                    2.0 - phase * 4.0
                } else {
                    phase * 4.0 - 4.0
                }
            }
            "saw" | "sawtooth" => 2.0 * phase - 1.0,
            "square" | "sq" => {
                if phase < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            "sh" | "sample_hold" | "samplehold" => {
                let step = cycles.floor() as i64 as u64;
                let mut h = step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                h ^= h >> 31;
                ((h >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
            }
            _ => (phase * std::f64::consts::TAU).sin(),
        };
        (raw as f32) * self.amount.clamp(-1.0, 1.0)
    }
}

fn default_scenes() -> Vec<Option<VjSceneSnapshot>> {
    vec![None; DEFAULT_SCENES]
}

fn default_scene_morph_sec() -> f32 {
    1.0
}

fn default_lfos() -> Vec<VjLfo> {
    vec![
        VjLfo { target: "crossfader".into(), ..VjLfo::default() },
        VjLfo { target: "fractal_morph".into(), ..VjLfo::default() },
        VjLfo { target: "fractal_fold".into(), ..VjLfo::default() },
        VjLfo { target: "fractal_feedback".into(), ..VjLfo::default() },
    ]
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjAnalogGlitchState {
    // R1: Video Interlace
    pub interlace_enabled: bool,
    pub interlace_mode: String,
    pub interlace_field_order: String,
    pub interlace_line_height: u32,
    pub interlace_second_layer: Option<usize>,
    pub interlace_comb: f32,
    pub interlace_scanline_skip: f32,
    pub interlace_mix: f32,

    // R1: Line & Sync Disrupt
    pub sync_enabled: bool,
    pub hsync_tear: f32,
    pub hsync_shear: f32,
    pub vsync_roll: f32,
    pub frame_collapse: f32,
    pub bit_crush_bits: u32,
    pub posterize_levels: u32,
    pub sync_seed: u32,

    // R2: Multi-Pass Analog Composite Signal
    pub analog_enabled: bool,
    pub analog_standard: String,
    pub bandwidth_14mhz: f32,
    pub dot_crawl: f32,
    pub yc_crosstalk: f32,
    pub chroma_bleed: f32,
    pub burst_phase_deg: f32,
    pub hue_drift: f32,
    pub rgb_split_px: f32,
    pub voltage_fold: f32,
    pub fold_resonance: f32,
    pub loose_sync: f32,
    pub echo_decay: f32,
    pub rescan_feedback: f32,
    pub rescan_zoom: f32,
    pub rescan_rotate_deg: f32,
    pub analog_mix: f32,
    pub feedback_reset_epoch: u64,

    // R3: Digital Databending (Pixel Sort, Address Scramble, Datamosh)
    pub pixel_sort_enabled: bool,
    pub pixel_sort_direction: String,
    pub pixel_sort_key: String,
    pub pixel_sort_low: f32,
    pub pixel_sort_high: f32,
    pub pixel_sort_max_span: u32,
    pub pixel_sort_reverse: bool,
    pub pixel_sort_mix: f32,

    pub scramble_enabled: bool,
    pub scramble_amount: f32,
    pub scramble_block_size: u32,
    pub scramble_xor_mask: u32,
    pub scramble_stride_skew: i32,
    pub scramble_channel_shift: u32,
    pub scramble_seed: u32,

    pub datamosh_enabled: bool,
    pub datamosh_amount: f32,
    pub datamosh_block_size: u32,
    pub datamosh_mv_warp: f32,
    pub datamosh_drop_i_frames: bool,
    pub datamosh_fb_corrupt: f32,
    pub datamosh_seed: u32,
}

impl Default for VjAnalogGlitchState {
    fn default() -> Self {
        Self {
            interlace_enabled: false,
            interlace_mode: "FieldWeave".into(),
            interlace_field_order: "TopFirst".into(),
            interlace_line_height: 1,
            interlace_second_layer: None,
            interlace_comb: 0.45,
            interlace_scanline_skip: 0.0,
            interlace_mix: 1.0,

            sync_enabled: false,
            hsync_tear: 0.25,
            hsync_shear: 0.0,
            vsync_roll: 0.0,
            frame_collapse: 0.0,
            bit_crush_bits: 8,
            posterize_levels: 64,
            sync_seed: 1337,

            analog_enabled: false,
            analog_standard: "NTSC_358".into(),
            bandwidth_14mhz: 0.75,
            dot_crawl: 0.25,
            yc_crosstalk: 0.20,
            chroma_bleed: 0.30,
            burst_phase_deg: 0.0,
            hue_drift: 0.15,
            rgb_split_px: 2.0,
            voltage_fold: 0.0,
            fold_resonance: 0.35,
            loose_sync: 0.15,
            echo_decay: 0.45,
            rescan_feedback: 0.25,
            rescan_zoom: 1.015,
            rescan_rotate_deg: 0.5,
            analog_mix: 1.0,
            feedback_reset_epoch: 0,

            pixel_sort_enabled: false,
            pixel_sort_direction: "Horizontal".into(),
            pixel_sort_key: "Luminance".into(),
            pixel_sort_low: 0.20,
            pixel_sort_high: 0.85,
            pixel_sort_max_span: 128,
            pixel_sort_reverse: false,
            pixel_sort_mix: 1.0,

            scramble_enabled: false,
            scramble_amount: 0.40,
            scramble_block_size: 16,
            scramble_xor_mask: 27,
            scramble_stride_skew: 0,
            scramble_channel_shift: 0,
            scramble_seed: 42,

            datamosh_enabled: false,
            datamosh_amount: 0.65,
            datamosh_block_size: 16,
            datamosh_mv_warp: 1.50,
            datamosh_drop_i_frames: true,
            datamosh_fb_corrupt: 0.20,
            datamosh_seed: 777,
        }
    }
}

/// Optional multi-stream and temporal history inputs when applying [`VjDeck::apply_analog_glitch`].
#[derive(Default)]
pub struct VjGlitchRenderInput<'a> {
    pub second_field: Option<&'a Image>,
    pub analog_history: Option<&'a Image>,
    pub next_analog_history: Option<&'a mut Image>,
    pub prev_datamosh: Option<&'a Image>,
    pub time_sec: f32,
    pub frame_idx: u64,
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
    #[serde(default)]
    pub fractal: VjFractalState,
    #[serde(default)]
    pub analog_glitch: VjAnalogGlitchState,
    #[serde(default = "default_scenes")]
    pub scenes: Vec<Option<VjSceneSnapshot>>,
    #[serde(default)]
    pub active_scene: Option<usize>,
    #[serde(default = "default_scene_morph_sec")]
    pub scene_morph_sec: f32,
    #[serde(default)]
    pub performance_mode: bool,
    #[serde(default = "default_lfos")]
    pub lfos: Vec<VjLfo>,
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
            fractal: VjFractalState::default(),
            analog_glitch: VjAnalogGlitchState::default(),
            scenes: default_scenes(),
            active_scene: None,
            scene_morph_sec: default_scene_morph_sec(),
            performance_mode: false,
            lfos: default_lfos(),
            tap_history_ms: Vec::new(),
        }
    }
}

impl VjDeck {
    /// Update live FFT audio features on `self.audio_levels` so both VJ audio-reactive shaders
    /// and [`crate::modulation::ModContext`] stay in sync.
    #[allow(clippy::too_many_arguments)]
    pub fn update_audio_features(
        &mut self,
        sub_bass: f32,
        bass: f32,
        mid: f32,
        high: f32,
        flux: f32,
        centroid: f32,
        beat_pulse: f32,
        rms: f32,
    ) {
        let clamp01 = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let sub_bass = clamp01(sub_bass);
        let bass = clamp01(bass);
        let mid = clamp01(mid);
        let high = clamp01(high);
        let flux = clamp01(flux);
        let centroid = clamp01(centroid);
        let beat_pulse = clamp01(beat_pulse);
        let rms = clamp01(rms);
        self.audio_levels = VjAudioLevels {
            sub_bass,
            bass,
            low_mid: ((bass + mid) * 0.5).clamp(0.0, 1.0),
            mid,
            high_mid: ((mid + high) * 0.5).clamp(0.0, 1.0),
            high,
            rms,
            flux,
            centroid,
            beat_pulse,
        };
    }

    /// Export the 10-band audio feature vector in [`crate::modulation::ModAudioBand`] order.
    pub fn to_mod_audio_bands(&self) -> [f32; crate::modulation::MOD_AUDIO_BAND_COUNT] {
        let a = &self.audio_levels;
        [
            a.sub_bass,
            a.bass,
            a.low_mid,
            a.mid,
            a.high_mid,
            a.high,
            a.rms,
            a.flux,
            a.centroid,
            a.beat_pulse,
        ]
    }

    /// Build a [`crate::modulation::ModContext`] populated from this deck's LFOs and audio bands.
    pub fn to_mod_context(&self, time_sec: f64) -> crate::modulation::ModContext {
        let mut ctx = crate::modulation::ModContext {
            audio_bands: self.to_mod_audio_bands(),
            ..Default::default()
        };
        for (i, lfo) in self.lfos.iter().take(crate::modulation::MOD_LFO_COUNT).enumerate() {
            ctx.lfo_values[i] = lfo.evaluate(time_sec, self.bpm);
        }
        ctx
    }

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
            "video_interlace" => {
                params.insert("line_height".into(), 1.0);
                params.insert("comb_amount".into(), 0.45);
                params.insert("scanline_skip_prob".into(), 0.0);
                params.insert("mix".into(), 1.0);
                "Video Interlace"
            }
            "line_sync_disrupt" => {
                params.insert("hsync_tear".into(), 0.25);
                params.insert("hsync_shear".into(), 0.0);
                params.insert("vsync_roll".into(), 0.0);
                params.insert("frame_collapse".into(), 0.0);
                params.insert("bit_crush_bits".into(), 8.0);
                params.insert("posterize_levels".into(), 64.0);
                params.insert("seed".into(), 1337.0);
                "Line & Sync Disrupt"
            }
            "analog_composite" => {
                params.insert("bandwidth_14mhz".into(), 0.75);
                params.insert("dot_crawl".into(), 0.25);
                params.insert("yc_crosstalk".into(), 0.20);
                params.insert("chroma_bleed".into(), 0.30);
                params.insert("burst_phase_deg".into(), 0.0);
                params.insert("hue_drift".into(), 0.15);
                params.insert("rgb_split_px".into(), 2.0);
                params.insert("voltage_fold".into(), 0.0);
                params.insert("fold_resonance".into(), 0.35);
                params.insert("loose_sync".into(), 0.15);
                params.insert("echo_decay".into(), 0.45);
                params.insert("rescan_feedback".into(), 0.25);
                params.insert("rescan_zoom".into(), 1.015);
                params.insert("rescan_rotate_deg".into(), 0.5);
                params.insert("mix".into(), 1.0);
                "Analog Composite Signal"
            }
            "pixel_sort" => {
                params.insert("threshold_low".into(), 0.20);
                params.insert("threshold_high".into(), 0.85);
                params.insert("max_span_px".into(), 128.0);
                params.insert("reverse".into(), 0.0);
                params.insert("mix".into(), 1.0);
                "Pixel Sort"
            }
            "address_scramble" => {
                params.insert("scramble_amount".into(), 0.40);
                params.insert("block_size".into(), 16.0);
                params.insert("xor_mask".into(), 27.0);
                params.insert("stride_skew".into(), 0.0);
                params.insert("channel_shift".into(), 0.0);
                params.insert("seed".into(), 42.0);
                "Address Scramble"
            }
            "datamosh" => {
                params.insert("amount".into(), 0.65);
                params.insert("block_size".into(), 16.0);
                params.insert("mv_warp".into(), 1.50);
                params.insert("drop_i_frames".into(), 1.0);
                params.insert("fb_corrupt".into(), 0.20);
                params.insert("seed".into(), 777.0);
                "Macroblock Datamosh"
            }
            _ => "ISF Shader",
        };
        VjEffectSlot { kind: kind.into(), name: name.into(), enabled: true, params, isf_source: String::new() }
    }

    pub fn to_interlace_config(&self, time_sec: f32) -> VideoInterlaceConfig {
        let g = &self.analog_glitch;
        VideoInterlaceConfig {
            mode: parse_interlace_mode(&g.interlace_mode).unwrap_or(InterlaceMode::FieldWeave),
            field_order: parse_field_order(&g.interlace_field_order).unwrap_or(FieldOrder::TopFirst),
            line_height: g.interlace_line_height.clamp(1, 16),
            comb_amount: g.interlace_comb.clamp(0.0, 1.0),
            scanline_skip_prob: g.interlace_scanline_skip.clamp(0.0, 1.0),
            time_sec: if time_sec.is_finite() { time_sec } else { 0.0 },
            mix: g.interlace_mix.clamp(0.0, 1.0),
        }
    }

    pub fn to_line_sync_config(&self, time_sec: f32) -> LineSyncDisruptConfig {
        let g = &self.analog_glitch;
        LineSyncDisruptConfig {
            hsync_tear: g.hsync_tear.clamp(0.0, 1.0),
            hsync_shear: g.hsync_shear.clamp(-1.0, 1.0),
            vsync_roll: g.vsync_roll.clamp(-1.0, 1.0),
            frame_collapse: g.frame_collapse.clamp(0.0, 1.0),
            bit_crush_bits: g.bit_crush_bits.clamp(1, 8),
            posterize_levels: g.posterize_levels.clamp(2, 64),
            time_sec: if time_sec.is_finite() { time_sec } else { 0.0 },
            seed: g.sync_seed.min(65535),
        }
    }

    pub fn to_composite_config(&self, time_sec: f32) -> CompositeSignalConfig {
        let g = &self.analog_glitch;
        CompositeSignalConfig {
            standard: parse_analog_standard(&g.analog_standard).unwrap_or(AnalogStandard::Ntsc358),
            bandwidth_14mhz: g.bandwidth_14mhz.clamp(0.05, 1.0),
            dot_crawl: g.dot_crawl.clamp(0.0, 1.0),
            yc_crosstalk: g.yc_crosstalk.clamp(0.0, 1.0),
            chroma_bleed: g.chroma_bleed.clamp(0.0, 1.0),
            burst_phase_deg: g.burst_phase_deg.clamp(-180.0, 180.0),
            hue_drift: g.hue_drift.clamp(0.0, 1.0),
            rgb_split_px: g.rgb_split_px.clamp(0.0, 32.0),
            voltage_fold: g.voltage_fold.clamp(0.0, 1.0),
            fold_resonance: g.fold_resonance.clamp(0.0, 1.0),
            loose_sync: g.loose_sync.clamp(0.0, 1.0),
            echo_decay: g.echo_decay.clamp(0.0, 0.98),
            rescan_feedback: g.rescan_feedback.clamp(0.0, 0.95),
            rescan_zoom: g.rescan_zoom.clamp(0.85, 1.15),
            rescan_rotate_deg: g.rescan_rotate_deg.clamp(-15.0, 15.0),
            time_sec: if time_sec.is_finite() { time_sec } else { 0.0 },
            mix: g.analog_mix.clamp(0.0, 1.0),
        }
    }

    pub fn to_pixel_sort_config(&self) -> PixelSortConfig {
        let g = &self.analog_glitch;
        PixelSortConfig {
            direction: parse_pixel_sort_direction(&g.pixel_sort_direction).unwrap_or(PixelSortDirection::Horizontal),
            sort_key: parse_pixel_sort_key(&g.pixel_sort_key).unwrap_or(PixelSortKey::Luminance),
            threshold_low: g.pixel_sort_low.clamp(0.0, 1.0),
            threshold_high: g.pixel_sort_high.clamp(0.0, 1.0),
            max_span_px: g.pixel_sort_max_span.clamp(4, 512),
            reverse: g.pixel_sort_reverse,
            mix: g.pixel_sort_mix.clamp(0.0, 1.0),
        }
    }

    pub fn to_scramble_config(&self) -> AddressScrambleConfig {
        let g = &self.analog_glitch;
        AddressScrambleConfig {
            scramble_amount: g.scramble_amount.clamp(0.0, 1.0),
            block_size: g.scramble_block_size.clamp(2, 128),
            xor_mask: g.scramble_xor_mask.min(65535),
            stride_skew: g.scramble_stride_skew.clamp(-64, 64),
            channel_shift: g.scramble_channel_shift.min(3),
            seed: g.scramble_seed.min(65535),
        }
    }

    pub fn to_datamosh_config(&self) -> DatamoshConfig {
        let g = &self.analog_glitch;
        DatamoshConfig {
            amount: g.datamosh_amount.clamp(0.0, 1.0),
            block_size: g.datamosh_block_size.clamp(4, 32),
            mv_warp: g.datamosh_mv_warp.clamp(0.0, 4.0),
            drop_i_frames: g.datamosh_drop_i_frames,
            fb_corrupt: g.datamosh_fb_corrupt.clamp(0.0, 1.0),
            seed: g.datamosh_seed.min(65535),
        }
    }

    /// Apply enabled [`VjAnalogGlitchState`] stages to a premultiplied linear RGBA frame in
    /// broadcast signal order: Interlace -> Line/Sync Disrupt -> Pixel Sort -> Address Scramble
    /// -> Datamosh -> 4-pass Analog Composite.
    pub fn apply_analog_glitch(&self, img: &mut Image, input: VjGlitchRenderInput<'_>) {
        let g = &self.analog_glitch;
        if g.interlace_enabled {
            let cfg = self.to_interlace_config(input.time_sec);
            glitch::apply_video_interlace(img, input.second_field, &cfg, input.frame_idx);
        }
        if g.sync_enabled {
            let cfg = self.to_line_sync_config(input.time_sec);
            glitch::apply_line_sync_disrupt(img, &cfg);
        }
        if g.pixel_sort_enabled {
            let cfg = self.to_pixel_sort_config();
            glitch::apply_pixel_sort(img, &cfg);
        }
        if g.scramble_enabled {
            let cfg = self.to_scramble_config();
            glitch::apply_address_scramble(img, &cfg);
        }
        if g.datamosh_enabled {
            let cfg = self.to_datamosh_config();
            glitch::apply_datamosh(img, input.prev_datamosh, &cfg);
        }
        if g.analog_enabled {
            let cfg = self.to_composite_config(input.time_sec);
            glitch::apply_analog_composite(img, input.analog_history, input.next_analog_history, &cfg);
        }
    }
}

fn parse_interlace_mode(s: &str) -> Option<InterlaceMode> {
    match s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
        "fieldweave" | "weave" => Some(InterlaceMode::FieldWeave),
        "oddeveninterleave" | "oddeven" | "interleave" => Some(InterlaceMode::OddEvenInterleave),
        "combenhance" | "comb" => Some(InterlaceMode::CombEnhance),
        "scanlineskip" | "skip" => Some(InterlaceMode::ScanlineSkip),
        _ => None,
    }
}

fn canonical_interlace_mode(m: InterlaceMode) -> &'static str {
    match m {
        InterlaceMode::FieldWeave => "FieldWeave",
        InterlaceMode::OddEvenInterleave => "OddEvenInterleave",
        InterlaceMode::CombEnhance => "CombEnhance",
        InterlaceMode::ScanlineSkip => "ScanlineSkip",
    }
}

fn parse_field_order(s: &str) -> Option<FieldOrder> {
    match s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
        "topfirst" | "tff" | "top" => Some(FieldOrder::TopFirst),
        "bottomfirst" | "bff" | "bottom" => Some(FieldOrder::BottomFirst),
        _ => None,
    }
}

fn canonical_field_order(o: FieldOrder) -> &'static str {
    match o {
        FieldOrder::TopFirst => "TopFirst",
        FieldOrder::BottomFirst => "BottomFirst",
    }
}

fn parse_analog_standard(s: &str) -> Option<AnalogStandard> {
    match s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
        "ntsc" | "ntsc358" | "358" => Some(AnalogStandard::Ntsc358),
        "pal" | "pal443" | "443" => Some(AnalogStandard::Pal443),
        _ => None,
    }
}

fn canonical_analog_standard(std_kind: AnalogStandard) -> &'static str {
    match std_kind {
        AnalogStandard::Ntsc358 => "NTSC_358",
        AnalogStandard::Pal443 => "PAL_443",
    }
}

fn parse_pixel_sort_direction(s: &str) -> Option<PixelSortDirection> {
    match s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
        "horizontal" | "horiz" | "h" => Some(PixelSortDirection::Horizontal),
        "vertical" | "vert" | "v" => Some(PixelSortDirection::Vertical),
        "diagonal" | "diag" | "d" => Some(PixelSortDirection::Diagonal),
        _ => None,
    }
}

fn canonical_pixel_sort_direction(d: PixelSortDirection) -> &'static str {
    match d {
        PixelSortDirection::Horizontal => "Horizontal",
        PixelSortDirection::Vertical => "Vertical",
        PixelSortDirection::Diagonal => "Diagonal",
    }
}

fn parse_pixel_sort_key(s: &str) -> Option<PixelSortKey> {
    match s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "").as_str() {
        "luminance" | "luma" | "y" => Some(PixelSortKey::Luminance),
        "hue" | "h" => Some(PixelSortKey::Hue),
        "saturation" | "sat" | "s" => Some(PixelSortKey::Saturation),
        "red" | "r" => Some(PixelSortKey::Red),
        _ => None,
    }
}

fn canonical_pixel_sort_key(k: PixelSortKey) -> &'static str {
    match k {
        PixelSortKey::Luminance => "Luminance",
        PixelSortKey::Hue => "Hue",
        PixelSortKey::Saturation => "Saturation",
        PixelSortKey::Red => "Red",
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
    if let Some(pm) = bool_p(p, "performanceMode") {
        s.vj.performance_mode = pm;
    }
    Ok(json!({
        "opacity": s.vj.master_opacity,
        "blackout": s.vj.blackout,
        "strobe": s.vj.strobe,
        "freeze": s.vj.freeze,
        "performanceMode": s.vj.performance_mode,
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
    if let Some(v) = f64_p(p, "subBass") {
        s.vj.audio_levels.sub_bass = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "bass") {
        s.vj.audio_levels.bass = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "lowMid") {
        s.vj.audio_levels.low_mid = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "mid") {
        s.vj.audio_levels.mid = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "highMid") {
        s.vj.audio_levels.high_mid = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "high") {
        s.vj.audio_levels.high = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "rms") {
        s.vj.audio_levels.rms = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "flux") {
        s.vj.audio_levels.flux = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "centroid") {
        s.vj.audio_levels.centroid = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "beatPulse") {
        s.vj.audio_levels.beat_pulse = (v as f32).clamp(0.0, 1.0);
    }
    Ok(json!({"audioLevels": s.vj.audio_levels}))
}

fn set_fractal(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setFractal";
    let f = &mut s.vj.fractal;
    if let Some(en) = bool_p(p, "enabled") {
        f.enabled = en;
    }
    if let Some(wa) = str_p(p, "worldA") {
        f.world_a = normalize_fractal_world(wa)
            .ok_or_else(|| bad(CMD, format!("unknown fractal world `{wa}`")))?
            .to_string();
    }
    if let Some(wb) = str_p(p, "worldB") {
        f.world_b = normalize_fractal_world(wb)
            .ok_or_else(|| bad(CMD, format!("unknown fractal world `{wb}`")))?
            .to_string();
    }
    if let Some(v) = f64_p(p, "morph") {
        f.morph = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "foldScale") {
        f.fold_scale = (v as f32).clamp(1.0, 4.0);
    }
    if let Some(v) = f64_p(p, "cameraSpeed") {
        f.camera_speed = (v as f32).clamp(0.0, 10.0);
    }
    if let Some(v) = f64_p(p, "orbitShift") {
        f.orbit_shift = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "feedbackAmount") {
        f.feedback_amount = (v as f32).clamp(0.0, 0.95);
    }
    if let Some(v) = f64_p(p, "feedbackZoom") {
        f.feedback_zoom = (v as f32).clamp(0.8, 1.25);
    }
    if let Some(v) = f64_p(p, "feedbackRot") {
        f.feedback_rot = (v as f32).clamp(-1.0, 1.0);
    }
    if let Some(v) = u64_p(p, "paletteId") {
        f.palette_id = (v as u32).min(5);
    }
    Ok(json!({"fractal": s.vj.fractal}))
}

fn fractal_prompt(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.fractalPrompt";
    let prompt = str_p(p, "prompt").ok_or_else(|| bad(CMD, "need `prompt`"))?;
    let low = prompt.to_ascii_lowercase();

    // Match world keywords in order of earliest appearance in the prompt.
    let world_patterns: &[(&str, &[&str])] = &[
        ("mandelbulb", &["mandelbulb", "bulb", "coral", "organic", "bloom"]),
        ("mandelbox", &["mandelbox", "box", "cyber", "city", "circuit", "architecture"]),
        ("kifs", &["kifs", "crystal", "prism", "kaleid", "origami", "diamond", "shard"]),
        ("menger", &["menger", "sponge", "cathedral", "monolith", "labyrinth", "temple"]),
        ("apollonian", &["apollonian", "gasket", "foam", "bubble", "sphere", "lace"]),
        ("liquid_tunnel", &["liquid_tunnel", "liquid tunnel", "tunnel", "vortex", "wormhole", "portal", "liquid"]),
    ];

    let mut hits: Vec<(usize, &'static str)> = Vec::new();
    for &(world, kws) in world_patterns {
        if let Some(pos) = kws.iter().filter_map(|kw| low.find(kw)).min() {
            hits.push((pos, world));
        }
    }
    hits.sort_by_key(|&(pos, _)| pos);

    let world_a = hits.first().map(|&(_, w)| w).unwrap_or("mandelbulb");
    let world_b = hits.get(1).map(|&(_, w)| w).unwrap_or(match world_a {
        "mandelbulb" => "liquid_tunnel",
        "liquid_tunnel" => "menger",
        "menger" => "kifs",
        "kifs" => "apollonian",
        "apollonian" => "mandelbox",
        _ => "mandelbulb",
    });

    let has_morph_cue = ["melt", "morph", "into", "blend", "fusion", "dissolv", "warp"]
        .iter()
        .any(|kw| low.contains(kw));
    let morph = if hits.len() >= 2 {
        if has_morph_cue { 0.5 } else { 0.35 }
    } else if has_morph_cue {
        0.35
    } else {
        0.0
    };

    let fold_scale: f32 = if ["chaos", "hyper", "glitch", "shatter", "fractal"].iter().any(|k| low.contains(k)) {
        3.2
    } else if ["gothic", "cathedral", "intricate", "sharp", "dense"].iter().any(|k| low.contains(k)) {
        2.75
    } else if ["soft", "smooth", "liquid", "dream", "silk"].iter().any(|k| low.contains(k)) {
        1.75
    } else {
        2.2
    };

    let feedback_amount: f32 = if ["melt", "psychedelic", "acid", "trippy", "echo", "trail", "dmt"].iter().any(|k| low.contains(k)) {
        0.78
    } else if ["dream", "liquid", "haze", "vortex", "tunnel"].iter().any(|k| low.contains(k)) {
        0.62
    } else if ["crisp", "clean", "minimal"].iter().any(|k| low.contains(k)) {
        0.18
    } else {
        0.45
    };

    let palette_id: u32 = if ["gothic", "chrome", "silver", "monochrome", "obsidian", "steel", "metal"].iter().any(|k| low.contains(k)) {
        1
    } else if ["acid", "psychedelic", "rainbow", "trippy", "rave", "dmt"].iter().any(|k| low.contains(k)) {
        2
    } else if ["fire", "solar", "lava", "gold", "amber", "inferno", "molten"].iter().any(|k| low.contains(k)) {
        3
    } else if ["ocean", "abyss", "biolume", "aqua", "emerald", "deep"].iter().any(|k| low.contains(k)) {
        4
    } else if ["violet", "purple", "void", "cosmic", "nebula", "ultraviolet"].iter().any(|k| low.contains(k)) {
        5
    } else {
        0
    };

    let f = &mut s.vj.fractal;
    f.enabled = true;
    f.world_a = world_a.to_string();
    f.world_b = world_b.to_string();
    f.morph = morph;
    f.fold_scale = fold_scale;
    f.feedback_amount = feedback_amount;
    f.palette_id = palette_id;
    f.prompt = prompt.to_string();

    Ok(json!({"fractal": s.vj.fractal}))
}

fn morph_fractal(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.morphFractal";
    let target = str_p(p, "targetWorld").ok_or_else(|| bad(CMD, "need `targetWorld`"))?;
    let morph = f64_p(p, "morph").ok_or_else(|| bad(CMD, "need `morph` in 0..1"))?;
    let world = normalize_fractal_world(target).ok_or_else(|| bad(CMD, format!("unknown fractal world `{target}`")))?;
    s.vj.fractal.enabled = true;
    s.vj.fractal.world_b = world.to_string();
    s.vj.fractal.morph = (morph as f32).clamp(0.0, 1.0);
    Ok(json!({"fractal": s.vj.fractal}))
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn store_scene(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.storeScene";
    let slot = u64_p(p, "slot").ok_or_else(|| bad(CMD, "need `slot` in 0..7"))? as usize;
    if slot >= DEFAULT_SCENES {
        return Err(bad(CMD, format!("invalid scene slot {slot} (must be 0..7)")));
    }
    if s.vj.scenes.len() < DEFAULT_SCENES {
        s.vj.scenes.resize(DEFAULT_SCENES, None);
    }
    let name = str_p(p, "name")
        .map(str::to_string)
        .unwrap_or_else(|| format!("Scene {}", slot + 1));
    let snap = VjSceneSnapshot {
        name,
        crossfader: s.vj.crossfader,
        master_opacity: s.vj.master_opacity,
        layers: s
            .vj
            .layers
            .iter()
            .map(|l| VjLayerSnapshot {
                opacity: l.opacity,
                active_col: l.active_col,
                chroma_similarity: l.chroma_key.similarity,
                luma_min: l.luma_key.min_luma,
            })
            .collect(),
        fractal: s.vj.fractal.clone(),
    };
    s.vj.scenes[slot] = Some(snap.clone());
    s.vj.active_scene = Some(slot);
    Ok(json!({"slot": slot, "scene": snap}))
}

fn recall_scene(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.recallScene";
    let slot = u64_p(p, "slot").ok_or_else(|| bad(CMD, "need `slot` in 0..7"))? as usize;
    if slot >= DEFAULT_SCENES {
        return Err(bad(CMD, format!("invalid scene slot {slot} (must be 0..7)")));
    }
    let morph = f64_p(p, "morph").unwrap_or(1.0).clamp(0.0, 1.0) as f32;
    let snap = s
        .vj
        .scenes
        .get(slot)
        .and_then(|o| o.clone())
        .ok_or_else(|| bad(CMD, format!("scene slot {slot} is empty")))?;

    s.vj.crossfader = lerp_f32(s.vj.crossfader, snap.crossfader, morph).clamp(0.0, 1.0);
    s.vj.master_opacity = lerp_f32(s.vj.master_opacity, snap.master_opacity, morph).clamp(0.0, 1.0);

    for (layer, ls) in s.vj.layers.iter_mut().zip(snap.layers.iter()) {
        layer.opacity = lerp_f32(layer.opacity, ls.opacity, morph).clamp(0.0, 1.0);
        layer.chroma_key.similarity = lerp_f32(layer.chroma_key.similarity, ls.chroma_similarity, morph).clamp(0.0, 1.0);
        layer.luma_key.min_luma = lerp_f32(layer.luma_key.min_luma, ls.luma_min, morph).clamp(0.0, 1.0);
        if morph >= 0.5 {
            layer.active_col = ls.active_col;
        }
    }

    let f = &mut s.vj.fractal;
    let sf = &snap.fractal;
    f.morph = lerp_f32(f.morph, sf.morph, morph).clamp(0.0, 1.0);
    f.fold_scale = lerp_f32(f.fold_scale, sf.fold_scale, morph).clamp(1.0, 4.0);
    f.camera_speed = lerp_f32(f.camera_speed, sf.camera_speed, morph).clamp(0.0, 10.0);
    f.orbit_shift = lerp_f32(f.orbit_shift, sf.orbit_shift, morph).clamp(0.0, 1.0);
    f.feedback_amount = lerp_f32(f.feedback_amount, sf.feedback_amount, morph).clamp(0.0, 0.95);
    f.feedback_zoom = lerp_f32(f.feedback_zoom, sf.feedback_zoom, morph).clamp(0.8, 1.25);
    f.feedback_rot = lerp_f32(f.feedback_rot, sf.feedback_rot, morph).clamp(-1.0, 1.0);
    if morph >= 0.5 {
        f.enabled = sf.enabled;
        f.world_a = sf.world_a.clone();
        f.world_b = sf.world_b.clone();
        f.palette_id = sf.palette_id;
        f.prompt = sf.prompt.clone();
    }

    s.vj.active_scene = Some(slot);
    Ok(json!({
        "slot": slot,
        "name": snap.name,
        "morph": morph,
        "activeScene": s.vj.active_scene,
    }))
}

fn set_lfo(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setLfo";
    let idx = u64_p(p, "index").unwrap_or(0) as usize;
    if idx >= 16 {
        return Err(bad(CMD, format!("invalid LFO index {idx} (must be 0..15)")));
    }
    if s.vj.lfos.len() <= idx {
        s.vj.lfos.resize_with(idx + 1, VjLfo::default);
    }
    let lfo = &mut s.vj.lfos[idx];
    if let Some(en) = bool_p(p, "enabled") {
        lfo.enabled = en;
    }
    if let Some(wf) = str_p(p, "waveform") {
        let norm = match wf.to_ascii_lowercase().as_str() {
            "sine" | "sin" => "sine",
            "triangle" | "tri" => "triangle",
            "saw" | "sawtooth" => "saw",
            "square" | "sq" => "square",
            "sh" | "sample_hold" | "samplehold" => "sh",
            _ => return Err(bad(CMD, format!("unknown LFO waveform `{wf}` (use sine|triangle|saw|square|sh)"))),
        };
        lfo.waveform = norm.to_string();
    }
    if let Some(rb) = f64_p(p, "rateBeats") {
        lfo.rate_beats = (rb as f32).clamp(0.0625, 64.0);
    }
    if let Some(amt) = f64_p(p, "amount") {
        lfo.amount = (amt as f32).clamp(-1.0, 1.0);
    }
    if let Some(tgt) = str_p(p, "target") {
        let norm = match tgt.to_ascii_lowercase().as_str() {
            "crossfader" => "crossfader",
            "fractal_morph" => "fractal_morph",
            "fractal_fold" => "fractal_fold",
            "fractal_feedback" => "fractal_feedback",
            "layer0_opacity" => "layer0_opacity",
            _ => {
                return Err(bad(
                    CMD,
                    format!("unknown LFO target `{tgt}` (use crossfader|fractal_morph|fractal_fold|fractal_feedback|layer0_opacity)"),
                ));
            }
        };
        lfo.target = norm.to_string();
    }
    Ok(json!({"index": idx, "lfo": lfo}))
}

fn tick_lfo(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.tickLfo";
    let time_sec = f64_p(p, "timeSec").ok_or_else(|| bad(CMD, "need `timeSec`"))?;
    let bpm = s.vj.bpm;
    let lfos = s.vj.lfos.clone();
    let mut applied = Vec::new();
    for (idx, lfo) in lfos.iter().enumerate() {
        if !lfo.enabled {
            continue;
        }
        let val = lfo.evaluate(time_sec, bpm);
        let unipolar = (0.5 + 0.5 * val).clamp(0.0, 1.0);
        match lfo.target.as_str() {
            "crossfader" => s.vj.crossfader = unipolar,
            "fractal_morph" => s.vj.fractal.morph = unipolar,
            "fractal_fold" => s.vj.fractal.fold_scale = (2.5 + 1.5 * val).clamp(1.0, 4.0),
            "fractal_feedback" => s.vj.fractal.feedback_amount = (0.475 + 0.475 * val).clamp(0.0, 0.95),
            "layer0_opacity" => {
                if let Some(l0) = s.vj.layers.first_mut() {
                    l0.opacity = unipolar;
                }
            }
            _ => continue,
        }
        applied.push(json!({"index": idx, "target": lfo.target, "value": val}));
    }
    Ok(json!({"timeSec": time_sec, "applied": applied}))
}

fn set_transport(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setTransport";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    if let Some(mode_s) = str_p(p, "playMode") {
        layer.transport.play_mode = ClipPlayMode::parse(mode_s)
            .ok_or_else(|| bad(CMD, format!("unknown playMode `{mode_s}` (use forward|reverse|pingPong|scratch)")))?;
    }
    if let Some(sp) = f64_p(p, "speed") {
        layer.transport.speed = (sp as f32).clamp(-16.0, 16.0);
    }
    if let Some(lo) = f64_p(p, "loopIn") {
        layer.transport.loop_in = lo.clamp(0.0, 1.0);
    }
    if let Some(hi) = f64_p(p, "loopOut") {
        layer.transport.loop_out = hi.clamp(0.0, 1.0);
    }
    if layer.transport.loop_in > layer.transport.loop_out {
        std::mem::swap(&mut layer.transport.loop_in, &mut layer.transport.loop_out);
    }
    if let Some(pos) = f64_p(p, "position") {
        layer.transport.position = pos.clamp(0.0, 1.0);
    }
    if let Some(bq) = bool_p(p, "beatQuantize") {
        layer.transport.beat_quantize = bq;
    }
    Ok(json!({"layer": li, "transport": layer.transport}))
}

fn scratch(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.scratch";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    layer.transport.play_mode = ClipPlayMode::Scratch;
    if let Some(pos) = f64_p(p, "position") {
        layer.transport.position = pos.clamp(0.0, 1.0);
    } else if let Some(delta) = f64_p(p, "delta") {
        layer.transport.position = (layer.transport.position + delta).clamp(0.0, 1.0);
    } else {
        return Err(bad(CMD, "need `position` or `delta`"));
    }
    Ok(json!({"layer": li, "position": layer.transport.position, "transport": layer.transport}))
}

fn set_loop(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.setLoop";
    let li = u64_p(p, "layer").ok_or_else(|| bad(CMD, "need `layer`"))? as usize;
    let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
    if let Some(lo) = f64_p(p, "loopIn") {
        layer.transport.loop_in = lo.clamp(0.0, 1.0);
    }
    if let Some(hi) = f64_p(p, "loopOut") {
        layer.transport.loop_out = hi.clamp(0.0, 1.0);
    }
    if layer.transport.loop_in > layer.transport.loop_out {
        std::mem::swap(&mut layer.transport.loop_in, &mut layer.transport.loop_out);
    }
    layer.transport.position = layer.transport.position.clamp(layer.transport.loop_in, layer.transport.loop_out);
    if let Some(bq) = bool_p(p, "beatQuantize") {
        layer.transport.beat_quantize = bq;
    }
    Ok(json!({
        "layer": li,
        "loopIn": layer.transport.loop_in,
        "loopOut": layer.transport.loop_out,
        "transport": layer.transport,
    }))
}

fn advance_transport(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.advanceTransport";
    let dt_secs = f64_p(p, "dtSecs").ok_or_else(|| bad(CMD, "need `dtSecs`"))?;
    let clip_duration_secs = f64_p(p, "clipDurationSecs").unwrap_or(10.0);
    if clip_duration_secs <= 0.0 || !clip_duration_secs.is_finite() {
        return Err(bad(CMD, "`clipDurationSecs` must be > 0"));
    }
    if let Some(li) = u64_p(p, "layer") {
        let li = li as usize;
        let layer = s.vj.layers.get_mut(li).ok_or_else(|| bad(CMD, format!("invalid layer {li}")))?;
        layer.transport.advance(dt_secs, clip_duration_secs);
        Ok(json!({"layer": li, "position": layer.transport.position, "transport": layer.transport}))
    } else {
        let mut positions = Vec::with_capacity(s.vj.layers.len());
        for layer in &mut s.vj.layers {
            layer.transport.advance(dt_secs, clip_duration_secs);
            positions.push(layer.transport.position);
        }
        Ok(json!({"positions": positions}))
    }
}

fn feed_audio_pcm(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.feedAudioPcm";
    let arr = p
        .get("samples")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(CMD, "need `samples` array of f32 PCM samples"))?;
    let mut pcm = Vec::with_capacity(arr.len());
    for v in arr {
        let f = v.as_f64().ok_or_else(|| bad(CMD, "all `samples` entries must be numbers"))?;
        pcm.push(f as f32);
    }
    let sample_rate = u64_p(p, "sampleRate").unwrap_or(48_000).clamp(8_000, 192_000) as u32;
    let time_sec = f64_p(p, "timeSec").unwrap_or(0.0);
    let apply_mod = bool_p(p, "applyModulation").unwrap_or(true);

    let mut analyzer = filmcraft_audio_dsp::analyzer::LiveAudioAnalyzer::new(sample_rate);
    let feat = analyzer.process_mono(&pcm);
    s.vj.update_audio_features(
        feat.sub_bass,
        feat.bass,
        feat.mid,
        feat.high,
        feat.spectral_flux,
        feat.spectral_centroid,
        feat.beat_pulse,
        feat.rms,
    );
    s.vj.audio_levels.low_mid = feat.low_mid;
    s.vj.audio_levels.high_mid = feat.high_mid;

    let modulated = if apply_mod {
        let mut ctx = s.vj.to_mod_context(time_sec);
        ctx.macros = s.modulation.macros;
        ctx.midi_cc = s.modulation.midi_cc.clone();
        ctx.osc_values = s.modulation.osc_values.clone();
        let out = s.modulation.evaluate(&ctx);
        crate::modulation::apply_to_vj(&mut s.vj, &out);
        out
    } else {
        BTreeMap::new()
    };

    Ok(json!({
        "audioLevels": s.vj.audio_levels,
        "spectralFlatness": feat.spectral_flatness,
        "onsetDetected": feat.onset_detected,
        "estimatedBpm": feat.estimated_bpm,
        "modulated": modulated,
    }))
}

fn clamp_f32(v: f64, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { (v as f32).clamp(lo, hi) } else { lo }
}

fn clamp_u32(v: f64, lo: u32, hi: u32) -> u32 {
    if v.is_finite() { (v.round() as i64).clamp(lo as i64, hi as i64) as u32 } else { lo }
}

fn set_interlace_fields(g: &mut VjAnalogGlitchState, p: &Value, layer_count: usize) -> Result<()> {
    const CMD: &str = "vj.setInterlace";
    if let Some(en) = bool_p(p, "enabled") {
        g.interlace_enabled = en;
    }
    if let Some(m) = str_p(p, "mode") {
        let parsed = parse_interlace_mode(m).ok_or_else(|| bad(CMD, format!("unknown interlace mode `{m}`")))?;
        g.interlace_mode = canonical_interlace_mode(parsed).into();
    }
    if let Some(fo) = str_p(p, "fieldOrder") {
        let parsed = parse_field_order(fo).ok_or_else(|| bad(CMD, format!("unknown fieldOrder `{fo}`")))?;
        g.interlace_field_order = canonical_field_order(parsed).into();
    }
    if let Some(lh) = f64_p(p, "lineHeight") {
        g.interlace_line_height = clamp_u32(lh, 1, 16);
    }
    if let Some(raw_sl) = p.get("secondLayer") {
        if raw_sl.is_null() {
            g.interlace_second_layer = None;
        } else if let Some(idx) = raw_sl.as_u64() {
            let li = idx as usize;
            if li >= layer_count {
                return Err(bad(CMD, format!("invalid secondLayer {li}")));
            }
            g.interlace_second_layer = Some(li);
        }
    }
    if let Some(v) = f64_p(p, "comb") {
        g.interlace_comb = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "scanlineSkip") {
        g.interlace_scanline_skip = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "mix") {
        g.interlace_mix = clamp_f32(v, 0.0, 1.0);
    }
    Ok(())
}

fn set_sync_fields(g: &mut VjAnalogGlitchState, p: &Value) {
    if let Some(en) = bool_p(p, "syncEnabled") {
        g.sync_enabled = en;
    }
    if let Some(v) = f64_p(p, "hsyncTear") {
        g.hsync_tear = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "hsyncShear") {
        g.hsync_shear = clamp_f32(v, -1.0, 1.0);
    }
    if let Some(v) = f64_p(p, "vsyncRoll") {
        g.vsync_roll = clamp_f32(v, -1.0, 1.0);
    }
    if let Some(v) = f64_p(p, "frameCollapse") {
        g.frame_collapse = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "bitCrushBits") {
        g.bit_crush_bits = clamp_u32(v, 1, 8);
    }
    if let Some(v) = f64_p(p, "posterizeLevels") {
        g.posterize_levels = clamp_u32(v, 2, 64);
    }
    if let Some(v) = f64_p(p, "syncSeed") {
        g.sync_seed = clamp_u32(v, 0, 65535);
    }
}

fn set_interlace(s: &mut Session, p: &Value) -> Result<Value> {
    let layer_count = s.vj.layers.len();
    set_interlace_fields(&mut s.vj.analog_glitch, p, layer_count)?;
    set_sync_fields(&mut s.vj.analog_glitch, p);
    Ok(json!({ "analogGlitch": s.vj.analog_glitch }))
}

fn set_analog_signal_fields(g: &mut VjAnalogGlitchState, p: &Value) -> Result<()> {
    const CMD: &str = "vj.setAnalogComposite";
    if let Some(en) = bool_p(p, "enabled") {
        g.analog_enabled = en;
    }
    if let Some(std_str) = str_p(p, "standard") {
        let parsed = parse_analog_standard(std_str).ok_or_else(|| bad(CMD, format!("unknown analog standard `{std_str}`")))?;
        g.analog_standard = canonical_analog_standard(parsed).into();
    }
    if let Some(v) = f64_p(p, "bandwidth14Mhz") {
        g.bandwidth_14mhz = clamp_f32(v, 0.05, 1.0);
    }
    if let Some(v) = f64_p(p, "dotCrawl") {
        g.dot_crawl = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "ycCrosstalk") {
        g.yc_crosstalk = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "chromaBleed") {
        g.chroma_bleed = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "burstPhaseDeg") {
        g.burst_phase_deg = clamp_f32(v, -180.0, 180.0);
    }
    if let Some(v) = f64_p(p, "hueDrift") {
        g.hue_drift = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "rgbSplitPx") {
        g.rgb_split_px = clamp_f32(v, 0.0, 32.0);
    }
    Ok(())
}

fn set_analog_fold_and_feedback_fields(g: &mut VjAnalogGlitchState, p: &Value) {
    if let Some(v) = f64_p(p, "voltageFold") {
        g.voltage_fold = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "foldResonance") {
        g.fold_resonance = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "looseSync") {
        g.loose_sync = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "echoDecay") {
        g.echo_decay = clamp_f32(v, 0.0, 0.98);
    }
    if let Some(v) = f64_p(p, "rescanFeedback") {
        g.rescan_feedback = clamp_f32(v, 0.0, 0.95);
    }
    if let Some(v) = f64_p(p, "rescanZoom") {
        g.rescan_zoom = clamp_f32(v, 0.85, 1.15);
    }
    if let Some(v) = f64_p(p, "rescanRotateDeg") {
        g.rescan_rotate_deg = clamp_f32(v, -15.0, 15.0);
    }
    if let Some(v) = f64_p(p, "mix") {
        g.analog_mix = clamp_f32(v, 0.0, 1.0);
    }
}

fn set_analog_composite(s: &mut Session, p: &Value) -> Result<Value> {
    set_analog_signal_fields(&mut s.vj.analog_glitch, p)?;
    set_analog_fold_and_feedback_fields(&mut s.vj.analog_glitch, p);
    Ok(json!({ "analogGlitch": s.vj.analog_glitch }))
}

fn set_pixel_sort_fields(g: &mut VjAnalogGlitchState, p: &Value) -> Result<()> {
    const CMD: &str = "vj.setGlitch";
    if let Some(en) = bool_p(p, "pixelSortEnabled") {
        g.pixel_sort_enabled = en;
    }
    if let Some(d) = str_p(p, "pixelSortDirection") {
        let parsed = parse_pixel_sort_direction(d).ok_or_else(|| bad(CMD, format!("unknown pixelSortDirection `{d}`")))?;
        g.pixel_sort_direction = canonical_pixel_sort_direction(parsed).into();
    }
    if let Some(k) = str_p(p, "pixelSortKey") {
        let parsed = parse_pixel_sort_key(k).ok_or_else(|| bad(CMD, format!("unknown pixelSortKey `{k}`")))?;
        g.pixel_sort_key = canonical_pixel_sort_key(parsed).into();
    }
    if let Some(v) = f64_p(p, "pixelSortLow") {
        g.pixel_sort_low = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "pixelSortHigh") {
        g.pixel_sort_high = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "pixelSortMaxSpan") {
        g.pixel_sort_max_span = clamp_u32(v, 4, 512);
    }
    if let Some(rev) = bool_p(p, "pixelSortReverse") {
        g.pixel_sort_reverse = rev;
    }
    if let Some(v) = f64_p(p, "pixelSortMix") {
        g.pixel_sort_mix = clamp_f32(v, 0.0, 1.0);
    }
    Ok(())
}

fn set_scramble_fields(g: &mut VjAnalogGlitchState, p: &Value) {
    if let Some(en) = bool_p(p, "scrambleEnabled") {
        g.scramble_enabled = en;
    }
    if let Some(v) = f64_p(p, "scrambleAmount") {
        g.scramble_amount = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "scrambleBlockSize") {
        g.scramble_block_size = clamp_u32(v, 2, 128);
    }
    if let Some(v) = f64_p(p, "scrambleXorMask") {
        g.scramble_xor_mask = clamp_u32(v, 0, 65535);
    }
    if let Some(v) = f64_p(p, "scrambleStrideSkew")
        && v.is_finite()
    {
        g.scramble_stride_skew = (v.round() as i64).clamp(-64, 64) as i32;
    }
    if let Some(v) = f64_p(p, "scrambleChannelShift") {
        g.scramble_channel_shift = clamp_u32(v, 0, 3);
    }
    if let Some(v) = f64_p(p, "scrambleSeed") {
        g.scramble_seed = clamp_u32(v, 0, 65535);
    }
}

fn set_datamosh_fields(g: &mut VjAnalogGlitchState, p: &Value) {
    if let Some(en) = bool_p(p, "datamoshEnabled") {
        g.datamosh_enabled = en;
    }
    if let Some(v) = f64_p(p, "datamoshAmount") {
        g.datamosh_amount = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "datamoshBlockSize") {
        g.datamosh_block_size = clamp_u32(v, 4, 32);
    }
    if let Some(v) = f64_p(p, "datamoshMvWarp") {
        g.datamosh_mv_warp = clamp_f32(v, 0.0, 4.0);
    }
    if let Some(drop_i) = bool_p(p, "datamoshDropIFrames") {
        g.datamosh_drop_i_frames = drop_i;
    }
    if let Some(v) = f64_p(p, "datamoshFbCorrupt") {
        g.datamosh_fb_corrupt = clamp_f32(v, 0.0, 1.0);
    }
    if let Some(v) = f64_p(p, "datamoshSeed") {
        g.datamosh_seed = clamp_u32(v, 0, 65535);
    }
}

fn set_glitch(s: &mut Session, p: &Value) -> Result<Value> {
    set_pixel_sort_fields(&mut s.vj.analog_glitch, p)?;
    set_scramble_fields(&mut s.vj.analog_glitch, p);
    set_datamosh_fields(&mut s.vj.analog_glitch, p);
    Ok(json!({ "analogGlitch": s.vj.analog_glitch }))
}

fn reset_analog_feedback(s: &mut Session, _: &Value) -> Result<Value> {
    s.vj.analog_glitch.feedback_reset_epoch = s.vj.analog_glitch.feedback_reset_epoch.saturating_add(1);
    Ok(json!({
        "reset": true,
        "feedbackResetEpoch": s.vj.analog_glitch.feedback_reset_epoch,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_transport_forward_reverse_pingpong_and_scratch() {
        // Forward wrap within [0.2, 0.8]
        let mut t = ClipTransport {
            play_mode: ClipPlayMode::Forward,
            speed: 1.0,
            loop_in: 0.2,
            loop_out: 0.8,
            position: 0.7,
            beat_quantize: false,
            ping_pong_dir: 1,
        };
        t.advance(2.0, 10.0); // +0.2 -> 0.9 wraps to 0.3
        assert!((t.position - 0.3).abs() < 1e-6);

        // Reverse wrap within [0.2, 0.8]
        t.play_mode = ClipPlayMode::Reverse;
        t.position = 0.25;
        t.advance(1.0, 10.0); // -0.1 -> 0.15 wraps to 0.75
        assert!((t.position - 0.75).abs() < 1e-6);

        // PingPong bounce
        t.play_mode = ClipPlayMode::PingPong;
        t.loop_in = 0.0;
        t.loop_out = 1.0;
        t.position = 0.8;
        t.ping_pong_dir = 1;
        t.advance(5.0, 10.0); // +0.5 -> hits 1.0, bounces to 0.7 moving -1
        assert!((t.position - 0.7).abs() < 1e-6);
        assert_eq!(t.ping_pong_dir, -1);
        t.advance(9.0, 10.0); // -0.9 -> hits 0.0, bounces to 0.2 moving +1
        assert!((t.position - 0.2).abs() < 1e-6);
        assert_eq!(t.ping_pong_dir, 1);

        // Scratch hold
        t.play_mode = ClipPlayMode::Scratch;
        t.position = 0.42;
        t.advance(3.0, 10.0);
        assert!((t.position - 0.42).abs() < 1e-6);
    }

    #[test]
    fn update_audio_features_drives_levels_and_mod_context() {
        let mut deck = VjDeck::default();
        deck.update_audio_features(0.9, 0.8, 0.4, 0.2, 0.6, 0.5, 1.0, 0.7);
        assert!((deck.audio_levels.sub_bass - 0.9).abs() < 1e-6);
        assert!((deck.audio_levels.bass - 0.8).abs() < 1e-6);
        assert!((deck.audio_levels.low_mid - 0.6).abs() < 1e-6);
        assert!((deck.audio_levels.high_mid - 0.3).abs() < 1e-6);
        let ctx = deck.to_mod_context(0.0);
        assert!((ctx.sample(&crate::modulation::ModSource::AudioBand { band: crate::modulation::ModAudioBand::SubBass }) - 0.9).abs() < 1e-6);
        assert!((ctx.sample(&crate::modulation::ModSource::AudioBand { band: crate::modulation::ModAudioBand::Flux }) - 0.6).abs() < 1e-6);
        assert!((ctx.sample(&crate::modulation::ModSource::AudioBand { band: crate::modulation::ModAudioBand::BeatPulse }) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn analog_glitch_state_backwards_compat_and_configs() {
        // Empty JSON deserializes cleanly with #[serde(default)]
        let deck: VjDeck = serde_json::from_str("{}").unwrap();
        assert!(!deck.analog_glitch.analog_enabled);
        assert_eq!(deck.analog_glitch.feedback_reset_epoch, 0);

        let mut img = Image::filled(16, 16, [0.8, 0.3, 0.2, 1.0]);
        let mut s = Session::default();
        s.execute("vj.setInterlace", json!({"enabled": true, "mode": "CombEnhance", "secondLayer": 1, "comb": 0.7, "syncEnabled": true, "hsyncTear": 0.5})).unwrap();
        s.execute("vj.setAnalogComposite", json!({"enabled": true, "standard": "PAL_443", "voltageFold": 0.4, "rescanFeedback": 0.5})).unwrap();
        s.execute("vj.setGlitch", json!({"pixelSortEnabled": true, "scrambleEnabled": true, "scrambleStrideSkew": -8, "datamoshEnabled": true})).unwrap();
        let rst = s.execute("vj.resetAnalogFeedback", json!({})).unwrap();
        assert_eq!(rst["feedbackResetEpoch"], 1);
        assert_eq!(s.vj.analog_glitch.interlace_second_layer, Some(1));
        assert_eq!(s.vj.analog_glitch.scramble_stride_skew, -8);

        let mut next_hist = Image::new(16, 16);
        s.vj.apply_analog_glitch(&mut img, VjGlitchRenderInput {
            next_analog_history: Some(&mut next_hist),
            time_sec: 0.25,
            frame_idx: 3,
            ..Default::default()
        });
        assert!(img.px.iter().all(|v| v.is_finite()));
        assert!(next_hist.px.iter().all(|v| v.is_finite()));
    }
}
