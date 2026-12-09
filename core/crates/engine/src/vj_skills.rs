//! Live VJ Take Recorder (`vj.*Take`) and 6 Specialized VJ-NLE Smart Actions (`skills.vj*`).
//!
//! Bridges Splicy's live VJ Workstation (`s.vj`), Universal Modulation Matrix (`s.modulation`),
//! LookGrade 3D `.cube` LUT synthesizer, and non-destructive multi-track NLE timeline (`s.project`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use filmcraft_audio_dsp::analyzer::{AudioBand, bake_audio_keyframes};
use filmcraft_color::LookGrade;
use filmcraft_project::{
    BrandStyle, ClipId, EffectInstance, ItemId, ItemKind, Label, Marker, MarkerId, MarkerKind, Param, ParamValue, Project, ProjectLut, SequenceSettings,
    TrackItem, TrackKind, find_effect,
};
use filmcraft_time::{FrameRate, Tick, TimeRange};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, str_p, u64_p};
use crate::modulation::{ModAudioBand, ModRoute, ModSource};
use crate::vj::{DEFAULT_SCENES, VjAnalogGlitchState, VjBlendMode, VjDeck, VjFractalState, VjLayerSnapshot, VjLfo, VjSceneSnapshot};
use crate::{EngineError, Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal: true, named: crate::commands::NamedKeys::NONE }
}

fn query(id: &'static str, label: &'static str, params: &'static str, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled: always, run, journal: false, named: crate::commands::NamedKeys::NONE }
}

// ------------------------------------------------------------------------------------- data model

/// A single timestamped live VJ performance event recorded into [`VjTakeRecorder`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjTakeEvent {
    pub time_sec: f64,
    /// Event kind: `"triggerClip" | "crossfader" | "recallScene" | "fractalMorph" | "scratch"`.
    pub kind: String,
    pub layer: Option<usize>,
    pub col: Option<usize>,
    pub value: f32,
    pub label: String,
}

/// Live VJ performance take recorder & Moan stem-to-VJ routing map.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VjTakeRecorder {
    pub recording: bool,
    pub started_at_sec: f64,
    pub events: Vec<VjTakeEvent>,
    pub stem_routing: BTreeMap<String, String>,
}

// ------------------------------------------------------------------------------------- commands

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        spec("vj.startTake", "Start Recording Live VJ Take", &["VJ", "Take"], r#"{"startedAtSec":n=0,"clear":bool=true}"#, always, start_take),
        spec(
            "vj.recordTakeEvent",
            "Record Live VJ Take Event",
            &["VJ", "Take"],
            r#"{"timeSec":n?,"kind":str,"layer":n?,"col":n?,"value":n=0,"label":str?}"#,
            always,
            record_take_event,
        ),
        spec("vj.stopTake", "Stop Recording Live VJ Take", &["VJ", "Take"], "{}", always, stop_take),
        query("vj.inspectTake", "Inspect Live VJ Take", "{}", inspect_take),
        spec(
            "skills.vjBuildSet",
            "Build Complete VJ Live Set (/vj-build-set)",
            &["Skills", "VJ"],
            r#"{"bpm":n=128,"style":"club"|"ambient"|"glitch"|"psychedelic"?}"#,
            always,
            vj_build_set,
        ),
        spec(
            "skills.vjRecordToTimeline",
            "Bake VJ Take to Multi-Track Timeline (/vj-record-to-timeline)",
            &["Skills", "VJ"],
            r#"{"name":str="VJ Live Set","durationSec":n=16,"fps":n=30}"#,
            always,
            vj_record_to_timeline,
        ),
        spec(
            "skills.vjVibeLook",
            "Unify Color LUT, VJ FX & 3D Fractal Vibe (/vj-vibe-look)",
            &["Skills", "VJ"],
            r#"{"prompt":str,"saveBrandStyle":str?}"#,
            always,
            vj_vibe_look,
        ),
        spec(
            "skills.vjAudioReact",
            "Configure Audio-Reactive VJ Modulation (/vj-audio-react)",
            &["Skills", "VJ"],
            r#"{"preset":"club"|"ambient"|"glitch"|"psychedelic"="club","clearExisting":bool=true,"bakeKeyframes":bool=false}"#,
            always,
            vj_audio_react,
        ),
        spec(
            "skills.vjStemReactive",
            "Route Moan Audio Stems to VJ Parameters (/vj-stem-reactive)",
            &["Skills", "VJ"],
            r#"{"drumsTarget":str?,"bassTarget":str?,"vocalsTarget":str?,"synthsTarget":str?}"#,
            always,
            vj_stem_reactive,
        ),
        spec(
            "skills.vjAutoShorts",
            "Create 9:16 Vertical VJ Short (/vj-auto-shorts)",
            &["Skills", "VJ"],
            r#"{"name":str="VJ Vertical Short","durationSec":n=15,"targetLufs":n=-14}"#,
            always,
            vj_auto_shorts,
        ),
        spec(
            "skills.vjAnalogGlitch",
            "Configure Analog Composite & Glitch Rig (/vj-analog-glitch)",
            &["Skills", "VJ"],
            r#"{"preset":"ntsc_bent"|"pal_bleed"|"databend_club"|"interlace_crt"="ntsc_bent","clearExisting":bool=false}"#,
            always,
            vj_analog_glitch,
        ),
    ]
}

/// Dispatch `/vj-*` slash commands called through `skills.run`.
pub(crate) fn run_slash_command(s: &mut Session, head: &str, rest: &str, args: &mut Value) -> Option<Result<Value>> {
    match head {
        "vj-build-set" | "vj-set" => {
            if !rest.is_empty() {
                if let Ok(bpm) = rest.parse::<f64>() {
                    if args.get("bpm").is_none() {
                        args["bpm"] = json!(bpm);
                    }
                } else if args.get("style").is_none() {
                    args["style"] = json!(rest);
                }
            }
            Some(vj_build_set(s, args))
        }
        "vj-record-to-timeline" | "vj-to-timeline" | "vj-bake" => {
            if !rest.is_empty() && args.get("name").is_none() {
                args["name"] = json!(rest);
            }
            Some(vj_record_to_timeline(s, args))
        }
        "vj-vibe-look" | "vj-vibe" | "vj-look" => {
            if !rest.is_empty() && args.get("prompt").is_none() {
                args["prompt"] = json!(rest);
            }
            Some(vj_vibe_look(s, args))
        }
        "vj-audio-react" | "vj-react" => {
            if !rest.is_empty() && args.get("preset").is_none() {
                args["preset"] = json!(rest);
            }
            Some(vj_audio_react(s, args))
        }
        "vj-stem-reactive" | "vj-stems" => Some(vj_stem_reactive(s, args)),
        "vj-auto-shorts" | "vj-shorts" => {
            if !rest.is_empty() && args.get("name").is_none() {
                args["name"] = json!(rest);
            }
            Some(vj_auto_shorts(s, args))
        }
        "vj-analog-glitch" | "vj-analog" | "vj-glitch" => {
            if !rest.is_empty() && args.get("preset").is_none() {
                args["preset"] = json!(rest);
            }
            Some(vj_analog_glitch(s, args))
        }
        _ => None,
    }
}

// ------------------------------------------------------------------------------------- take recorder

fn start_take(s: &mut Session, p: &Value) -> Result<Value> {
    let started_at_sec = f64_p(p, "startedAtSec").unwrap_or(0.0).max(0.0);
    let clear = bool_p(p, "clear").unwrap_or(true);
    s.vj_take.recording = true;
    s.vj_take.started_at_sec = started_at_sec;
    if clear {
        s.vj_take.events.clear();
    }
    Ok(json!({
        "recording": s.vj_take.recording,
        "startedAtSec": s.vj_take.started_at_sec,
        "eventCount": s.vj_take.events.len(),
    }))
}

fn record_take_event(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "vj.recordTakeEvent";
    if !s.vj_take.recording {
        return Err(bad(CMD, "VJ take recorder is not recording (call `vj.startTake` first)"));
    }
    let kind = str_p(p, "kind").map(str::trim).filter(|k| !k.is_empty()).ok_or_else(|| bad(CMD, "need `kind`"))?.to_string();
    let time_sec = match f64_p(p, "timeSec") {
        Some(t) if t.is_finite() => t.max(0.0),
        _ => s.vj_take.events.last().map(|e| e.time_sec + 0.5).unwrap_or(0.0),
    };
    let layer = u64_p(p, "layer").map(|v| v as usize);
    let col = u64_p(p, "col").map(|v| v as usize);
    let value = f64_p(p, "value").map(|v| if v.is_finite() { v as f32 } else { 0.0 }).unwrap_or(0.0);
    let label = str_p(p, "label").map(str::to_string).unwrap_or_else(|| format!("{kind} @{time_sec:.2}s"));
    let ev = VjTakeEvent { time_sec, kind, layer, col, value, label };
    s.vj_take.events.push(ev.clone());
    Ok(json!({
        "recorded": true,
        "event": ev,
        "eventCount": s.vj_take.events.len(),
    }))
}

fn stop_take(s: &mut Session, _: &Value) -> Result<Value> {
    s.vj_take.recording = false;
    let duration_sec = s.vj_take.events.iter().map(|e| e.time_sec).fold(0.0_f64, f64::max);
    Ok(json!({
        "recording": false,
        "eventCount": s.vj_take.events.len(),
        "durationSec": duration_sec,
        "events": s.vj_take.events,
    }))
}

fn inspect_take(s: &mut Session, _: &Value) -> Result<Value> {
    let duration_sec = s.vj_take.events.iter().map(|e| e.time_sec).fold(0.0_f64, f64::max);
    Ok(json!({
        "recording": s.vj_take.recording,
        "startedAtSec": s.vj_take.started_at_sec,
        "eventCount": s.vj_take.events.len(),
        "durationSec": duration_sec,
        "events": s.vj_take.events,
        "stemRouting": s.vj_take.stem_routing,
        "take": s.vj_take,
    }))
}

// ------------------------------------------------------------------------------------- effect helpers

fn new_effect_instance(effect_id: &str) -> EffectInstance {
    let mut params = BTreeMap::new();
    if let Some(def) = find_effect(effect_id) {
        for pd in &def.params {
            params.insert(pd.id.to_string(), Param::new(pd.default.clone()));
        }
    }
    EffectInstance {
        effect: effect_id.into(),
        enabled: true,
        essential: false,
        post_fader: false,
        params,
        masks: Vec::new(),
        layer: None,
    }
}

fn upsert_effect(it: &mut TrackItem, effect_id: &str, params: &[(&str, ParamValue)]) {
    if let Some(existing) = it.effects.iter_mut().find(|e| e.effect == effect_id) {
        existing.enabled = true;
        for (k, v) in params {
            existing.params.entry((*k).into()).or_insert_with(|| Param::new(v.clone())).value = v.clone();
        }
        return;
    }
    let mut inst = new_effect_instance(effect_id);
    for (k, v) in params {
        inst.params.entry((*k).into()).or_insert_with(|| Param::new(v.clone())).value = v.clone();
    }
    it.effects.push(inst);
}

fn add_mod_route(
    s: &mut Session,
    id: &str,
    band: ModAudioBand,
    target_param: &str,
    scale_offset: (f32, f32),
    bounds: (f32, f32),
    smoothing: f32,
) -> String {
    s.modulation.add_route(ModRoute {
        id: id.into(),
        source: ModSource::AudioBand { band },
        target_param: target_param.into(),
        scale: scale_offset.0,
        offset: scale_offset.1,
        min: bounds.0,
        max: bounds.1,
        smoothing,
        enabled: true,
        last_value: 0.0,
    })
}

// ------------------------------------------------------------------------------------- 1. /vj-build-set

fn style_lfos(style: &str) -> (VjLfo, VjLfo) {
    match style {
        "ambient" => (
            VjLfo { enabled: true, waveform: "sine".into(), rate_beats: 8.0, amount: 0.35, target: "crossfader".into() },
            VjLfo { enabled: true, waveform: "triangle".into(), rate_beats: 16.0, amount: 0.45, target: "fractal_morph".into() },
        ),
        "glitch" => (
            VjLfo { enabled: true, waveform: "sh".into(), rate_beats: 1.0, amount: 0.75, target: "fractal_fold".into() },
            VjLfo { enabled: true, waveform: "square".into(), rate_beats: 2.0, amount: 0.6, target: "crossfader".into() },
        ),
        "psychedelic" => (
            VjLfo { enabled: true, waveform: "sine".into(), rate_beats: 4.0, amount: 0.85, target: "fractal_morph".into() },
            VjLfo { enabled: true, waveform: "saw".into(), rate_beats: 8.0, amount: 0.65, target: "fractal_feedback".into() },
        ),
        _ => (
            VjLfo { enabled: true, waveform: "sine".into(), rate_beats: 4.0, amount: 0.5, target: "crossfader".into() },
            VjLfo { enabled: true, waveform: "triangle".into(), rate_beats: 8.0, amount: 0.6, target: "fractal_morph".into() },
        ),
    }
}

fn build_set_scenes(num_layers: usize, style: &str) -> Vec<VjSceneSnapshot> {
    let palette_bias: u32 = match style {
        "ambient" => 4,
        "glitch" => 1,
        "psychedelic" => 2,
        _ => 0,
    };
    let defs: [(&str, f32, &str, &str, f32, f32, f32, u32); DEFAULT_SCENES] = [
        ("Intro", 0.0, "mandelbulb", "liquid_tunnel", 0.10, 1.85, 0.25, palette_bias),
        ("Buildup", 0.25, "liquid_tunnel", "mandelbox", 0.35, 2.25, 0.42, (palette_bias + 1) % 6),
        ("Drop", 0.50, "mandelbox", "kifs", 0.65, 2.95, 0.68, (palette_bias + 2) % 6),
        ("Breakdown", 0.30, "apollonian", "mandelbulb", 0.25, 1.95, 0.48, (palette_bias + 4) % 6),
        ("Acid Peak", 0.75, "kifs", "menger", 0.85, 3.35, 0.82, 2),
        ("Glitch", 0.85, "menger", "mandelbox", 0.55, 3.60, 0.72, 1),
        ("Ambient", 0.20, "apollonian", "liquid_tunnel", 0.40, 1.70, 0.55, 4),
        ("Outro", 0.0, "mandelbulb", "apollonian", 0.15, 1.80, 0.20, 5),
    ];

    defs.iter()
        .enumerate()
        .map(|(slot, &(name, xf, wa, wb, morph, fold, fb, pal))| {
            let layers = (0..num_layers)
                .map(|li| VjLayerSnapshot {
                    opacity: if li == 0 { 1.0 } else if li == 1 { 0.75 } else { 0.45 },
                    active_col: Some((slot + li) % 8),
                    chroma_similarity: 0.32,
                    luma_min: 0.08,
                })
                .collect();
            VjSceneSnapshot {
                name: name.into(),
                crossfader: xf,
                master_opacity: 1.0,
                layers,
                fractal: VjFractalState {
                    enabled: true,
                    world_a: wa.into(),
                    world_b: wb.into(),
                    morph,
                    fold_scale: fold,
                    camera_speed: if name == "Drop" || name == "Acid Peak" { 1.8 } else { 1.0 },
                    orbit_shift: (slot as f32) * 0.12,
                    feedback_amount: fb,
                    feedback_zoom: 1.02,
                    feedback_rot: 0.015,
                    palette_id: pal,
                    prompt: format!("{style} {name}"),
                },
            }
        })
        .collect()
}

pub(crate) fn vj_build_set(s: &mut Session, p: &Value) -> Result<Value> {
    let bpm = f64_p(p, "bpm").unwrap_or(128.0).clamp(20.0, 300.0);
    let style = str_p(p, "style").unwrap_or("club").trim().to_ascii_lowercase();
    let style = match style.as_str() {
        "ambient" | "glitch" | "psychedelic" => style,
        _ => "club".to_string(),
    };

    s.vj.bpm = bpm;
    let deck_res = s.execute("vj.populateDemoDeck", json!({}))?;
    let filled_pads = deck_res.get("filledPads").and_then(Value::as_u64).unwrap_or(0);
    if let Some(l1) = s.vj.layers.get_mut(1) {
        l1.active_col = Some(1);
    }

    // Enable 2 BPM-synced LFOs tailored to the set style.
    let (lfo0, lfo1) = style_lfos(&style);
    if s.vj.lfos.len() < 2 {
        s.vj.lfos.resize_with(2, VjLfo::default);
    }
    s.vj.lfos[0] = lfo0;
    s.vj.lfos[1] = lfo1;

    // Add default modulation routes.
    let bass_target = match style.as_str() {
        "ambient" | "psychedelic" => "vj.fractal.morph",
        _ => "vj.crossfader",
    };
    let r1 = add_mod_route(s, "vj-set-bass", ModAudioBand::Bass, bass_target, (0.65, 0.2), (0.0, 1.0), 0.35);
    let r2 = add_mod_route(s, "vj-set-beat", ModAudioBand::BeatPulse, "vj.layer.0.opacity", (0.35, 0.65), (0.0, 1.0), 0.15);
    let r3 = add_mod_route(s, "vj-set-sub", ModAudioBand::SubBass, "vj.fractal.foldScale", (1.2, 1.8), (1.0, 4.0), 0.25);

    // Store 8 morphing scenes (0..8).
    let scenes = build_set_scenes(s.vj.layers.len(), &style);
    let scene_names: Vec<String> = scenes.iter().map(|sc| sc.name.clone()).collect();
    if s.vj.scenes.len() < DEFAULT_SCENES {
        s.vj.scenes.resize(DEFAULT_SCENES, None);
    }
    for (slot, snap) in scenes.into_iter().enumerate() {
        s.vj.scenes[slot] = Some(snap);
    }
    s.vj.active_scene = Some(0);
    s.vj.fractal.enabled = true;

    Ok(json!({
        "skill": "/vj-build-set",
        "bpm": s.vj.bpm,
        "style": style,
        "filledPads": filled_pads,
        "enabledLfos": 2,
        "modulationRoutes": [r1, r2, r3],
        "scenesStored": DEFAULT_SCENES,
        "sceneNames": scene_names,
    }))
}

// ------------------------------------------------------------------------------------- 2. /vj-record-to-timeline

struct PlannedClip {
    layer: usize,
    item_id: Option<ItemId>,
    start_sec: f64,
    dur_sec: f64,
    label: String,
}

fn plan_clips_from_take(s: &Session, total_dur_sec: f64) -> Vec<PlannedClip> {
    let mut by_layer: BTreeMap<usize, Vec<&VjTakeEvent>> = BTreeMap::new();
    for ev in &s.vj_take.events {
        if ev.kind.eq_ignore_ascii_case("triggerClip") || ev.kind.eq_ignore_ascii_case("trigger_clip") {
            let li = ev.layer.unwrap_or(0).min(3);
            by_layer.entry(li).or_default().push(ev);
        }
    }

    let mut planned = Vec::new();
    for (li, mut evs) in by_layer {
        evs.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        for (idx, ev) in evs.iter().enumerate() {
            let next_t = evs.get(idx + 1).map(|n| n.time_sec).unwrap_or(total_dur_sec);
            let dur = (next_t - ev.time_sec).max(0.25);
            let pad = s.vj.layers.get(li).and_then(|l| ev.col.and_then(|c| l.clips.get(c))).and_then(|o| o.as_ref());
            let item_id = pad.and_then(|slot| slot.item_id);
            let label = if !ev.label.is_empty() {
                ev.label.clone()
            } else {
                pad.map(|slot| slot.name.clone()).unwrap_or_else(|| format!("VJ L{}", li + 1))
            };
            planned.push(PlannedClip { layer: li, item_id, start_sec: ev.time_sec.max(0.0), dur_sec: dur, label });
        }
    }
    planned
}

fn synthesize_beat_clips(s: &Session, duration_sec: f64) -> Vec<PlannedClip> {
    let beat_sec = 60.0 / s.vj.bpm.clamp(20.0, 300.0);
    let step_sec = ((duration_sec / 4.0) / beat_sec).round().max(1.0) * beat_sec;
    let video_items: Vec<(ItemId, String)> = s.project.items.values().filter(|it| it.has_video()).map(|it| (it.id, it.name.clone())).collect();

    let mut planned = Vec::with_capacity(4);
    for idx in 0..4usize {
        let layer = idx % 2;
        let pad = s
            .vj
            .layers
            .get(layer)
            .and_then(|l| l.active_col.and_then(|c| l.clips.get(c)).or_else(|| l.clips.get(idx)))
            .and_then(|o| o.as_ref());
        let (item_id, label) = if let Some(slot) = pad {
            (slot.item_id, slot.name.clone())
        } else if let Some((id, nm)) = video_items.get(idx % video_items.len().max(1)) {
            (Some(*id), nm.clone())
        } else {
            (None, format!("VJ Beat Clip {}", idx + 1))
        };
        let start_sec = idx as f64 * step_sec;
        planned.push(PlannedClip { layer, item_id, start_sec, dur_sec: step_sec, label });
    }
    planned
}

fn attach_vj_layer_effects(vj: &VjDeck, layer_idx: usize, ti: &mut TrackItem) {
    if let Some(layer) = vj.layers.get(layer_idx) {
        if layer.opacity < 0.999 {
            upsert_effect(ti, "opacity", &[("opacity", ParamValue::Float((layer.opacity * 100.0) as f64))]);
        }
        if layer.blend_mode != VjBlendMode::Normal {
            let mode_choice: u32 = match layer.blend_mode {
                VjBlendMode::Normal => 0,
                VjBlendMode::Multiply => 1,
                VjBlendMode::Screen => 2,
                VjBlendMode::Overlay => 3,
                VjBlendMode::Add => 4,
                _ => 2,
            };
            upsert_effect(ti, "opacity", &[("blend_mode", ParamValue::Choice(mode_choice))]);
        }
        if !layer.fx.is_empty() || !vj.master_fx.is_empty() {
            upsert_effect(ti, "lumetri", &[("saturation", ParamValue::Float(115.0))]);
        }
    }
}

pub(crate) fn vj_record_to_timeline(s: &mut Session, p: &Value) -> Result<Value> {
    let name = str_p(p, "name").unwrap_or("VJ Live Set").to_string();
    let duration_sec = f64_p(p, "durationSec").unwrap_or(16.0).clamp(1.0, 3600.0);
    let fps = f64_p(p, "fps").unwrap_or(30.0).clamp(1.0, 120.0);
    let rate = FrameRate::from_f64(fps);

    let max_ev_sec = s.vj_take.events.iter().map(|e| e.time_sec).fold(0.0_f64, f64::max);
    let beat_sec = 60.0 / s.vj.bpm.clamp(20.0, 300.0);
    let total_dur_sec = duration_sec.max(max_ev_sec + beat_sec);

    let mut planned = plan_clips_from_take(s, total_dur_sec);
    if planned.is_empty() {
        planned = synthesize_beat_clips(s, duration_sec);
    }

    let max_layer = planned.iter().map(|c| c.layer).max().unwrap_or(0);
    let num_vtracks = (max_layer + 1).clamp(2, 4);
    let take_events = s.vj_take.events.clone();
    let vj_snapshot = s.vj.clone();

    let (seq_id, clips_placed, events_baked) = s.edit("Bake VJ Take to Timeline (/vj-record-to-timeline)", |pr: &mut Project, st| {
        let mut settings = SequenceSettings::default();
        settings.width = 1920;
        settings.height = 1080;
        settings.frame_rate = rate;
        let seq_id = pr.new_sequence(&name, settings, num_vtracks, 1, None);

        // Find a fallback video item or synthesize a VJ Canvas AdjustmentLayer so clips are always real items.
        let fallback_item = pr.items.values().find(|it| it.has_video()).map(|it| it.id).unwrap_or_else(|| {
            pr.add_item(
                "VJ Live Canvas",
                Label::Iris,
                ItemKind::AdjustmentLayer {
                    width: 1920,
                    height: 1080,
                    rate,
                    duration: Tick::from_seconds_f64(total_dur_sec),
                },
                None,
            )
        });

        let mut built_items: Vec<(usize, TrackItem)> = Vec::with_capacity(planned.len());
        for pc in &planned {
            let item_id = pc.item_id.filter(|id| pr.items.contains_key(id)).unwrap_or(fallback_item);
            let start = rate.snap(Tick::from_seconds_f64(pc.start_sec));
            let dur = rate.snap(Tick::from_seconds_f64(pc.dur_sec)).max(rate.frame_duration());
            if let Some(mut ti) = pr.make_track_item(item_id, TrackKind::Video, start, TimeRange::new(Tick::ZERO, dur), rate) {
                ti.name = pc.label.clone();
                attach_vj_layer_effects(&vj_snapshot, pc.layer, &mut ti);
                built_items.push((pc.layer.min(num_vtracks - 1), ti));
            }
        }

        let marker_ids: Vec<MarkerId> = (0..take_events.len()).map(|_| MarkerId(pr.alloc_id())).collect();
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let mut placed = 0usize;
        for (track_idx, ti) in built_items {
            if let Some(track) = seq.video_tracks.get_mut(track_idx) {
                track.items.push(ti);
                placed += 1;
            }
        }
        for (ev, mid) in take_events.iter().zip(marker_ids) {
            seq.markers.push(Marker {
                url: String::new(),
                author: "Splicy VJ Take".into(),
                custom_color: None,
                id: mid,
                start: rate.snap(Tick::from_seconds_f64(ev.time_sec.max(0.0))),
                duration: Tick::ZERO,
                name: ev.label.clone(),
                comment: format!("{} ({:.2})", ev.kind, ev.value),
                kind: MarkerKind::Comment,
                color: Label::Magenta,
            });
        }
        st.active_sequence = Some(seq_id);
        st.playheads.insert(seq_id, Tick::ZERO);
        Ok((seq_id, placed, take_events.len()))
    })?;

    Ok(json!({
        "skill": "/vj-record-to-timeline",
        "sequenceId": seq_id.0,
        "sequence": seq_id.0,
        "name": name,
        "clipsPlaced": clips_placed,
        "eventsBaked": events_baked,
        "videoTracks": num_vtracks,
        "durationSec": total_dur_sec,
        "fps": fps,
    }))
}

// ------------------------------------------------------------------------------------- 3. /vj-vibe-look

fn select_master_fx_for_prompt(prompt: &str) -> Vec<&'static str> {
    let low = prompt.to_ascii_lowercase();
    let mut kinds = Vec::new();
    if ["vhs", "retro", "crt", "analog", "tape", "lofi", "lo-fi", "synthwave", "80s", "90s"].iter().any(|k| low.contains(k)) {
        kinds.push("crt_vhs");
    }
    if ["glitch", "cyber", "neon", "acid", "rave", "chromatic", "rgb", "club", "vapor"].iter().any(|k| low.contains(k)) {
        kinds.push("rgb_split");
    }
    if ["kaleid", "psychedelic", "mandala", "mirror", "prism", "trippy", "crystal", "fractal"].iter().any(|k| low.contains(k)) {
        kinds.push("kaleidoscope");
    }
    if ["glow", "neon", "cyber", "edge", "laser", "electric", "bloom", "dark", "gothic"].iter().any(|k| low.contains(k)) {
        kinds.push("edge_glow");
    }
    if kinds.is_empty() {
        kinds.push("edge_glow");
    }
    kinds
}

pub(crate) fn vj_vibe_look(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.vjVibeLook";
    let prompt = str_p(p, "prompt").map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| bad(CMD, "need `prompt`"))?.to_string();
    let save_brand = str_p(p, "saveBrandStyle").map(str::trim).filter(|n| !n.is_empty()).map(str::to_string);

    // 1. Synthesize 33^3 .cube LUT from prompt and register on project.
    let grade = LookGrade::from_prompt(&prompt);
    let title = format!("VJ Vibe: {prompt}");
    let lut_text = grade.to_lut3d(&title, 33).to_cube();
    let active_seq = s.state.active_sequence;

    let lut_id = s.edit("Apply VJ Vibe Look (/vj-vibe-look)", |pr, _| {
        let id = format!("lut{}", pr.alloc_id());
        pr.luts.push(ProjectLut {
            id: id.clone(),
            name: title.clone(),
            source_path: None,
            format: "cube".into(),
            text: lut_text.as_str().into(),
        });
        let lut_ref = format!("lib:{id}");
        if let Some(seq_id) = active_seq
            && let Some(seq) = pr.sequence_mut(seq_id)
        {
            seq.settings.color.auto_tone_map = true;
            for it in seq.video_tracks.iter_mut().flat_map(|t| t.items.iter_mut()).filter(|i| i.enabled) {
                upsert_effect(it, "lumetri", &[("look_lut", ParamValue::Text(lut_ref.clone()))]);
            }
        }
        if let Some(ref brand_name) = save_brand {
            let mut style = BrandStyle { name: brand_name.clone(), ..BrandStyle::default() };
            style.look_prompt = prompt.clone();
            style.lut_ref = lut_ref;
            pr.brand_styles.retain(|b| !b.name.eq_ignore_ascii_case(brand_name));
            pr.brand_styles.push(style);
        }
        Ok(id)
    })?;

    // 2. Configure VJ master FX from prompt keywords.
    let fx_kinds = select_master_fx_for_prompt(&prompt);
    s.vj.master_fx.clear();
    for kind in &fx_kinds {
        s.vj.master_fx.push(VjDeck::default_effect(kind));
    }

    // 3. Configure 3D SDF fractal world + palette from prompt.
    s.execute("vj.fractalPrompt", json!({"prompt": prompt}))?;

    Ok(json!({
        "skill": "/vj-vibe-look",
        "prompt": prompt,
        "lutRef": format!("lib:{lut_id}"),
        "lutSize": 33,
        "masterFx": fx_kinds,
        "fractal": s.vj.fractal,
        "brandStyle": save_brand,
        "grade": grade,
    }))
}

// ------------------------------------------------------------------------------------- 4. /vj-audio-react

fn synth_beat_preview_pcm(bpm: f64, duration_sec: f64, sample_rate: u32) -> Vec<f32> {
    let total = ((duration_sec * sample_rate as f64).round() as usize).max(1);
    let beat_samples = (60.0 / bpm.clamp(20.0, 300.0)) * sample_rate as f64;
    let mut samples = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f64 / sample_rate as f64;
        let phase_in_beat = (i as f64) % beat_samples;
        let env = (-phase_in_beat / (sample_rate as f64 * 0.08)).exp();
        let kick = (std::f64::consts::TAU * 65.0 * t).sin() * env;
        samples.push(kick as f32);
    }
    samples
}

pub(crate) fn vj_audio_react(s: &mut Session, p: &Value) -> Result<Value> {
    let preset = str_p(p, "preset").unwrap_or("club").trim().to_ascii_lowercase();
    let preset = match preset.as_str() {
        "ambient" | "glitch" | "psychedelic" => preset,
        _ => "club".to_string(),
    };
    let clear_existing = bool_p(p, "clearExisting").unwrap_or(true);
    let bake_kf = bool_p(p, "bakeKeyframes").unwrap_or(false);

    if clear_existing {
        s.modulation.clear();
    }

    let (fold_scale, morph_scale, xf_scale, smoothing) = match preset.as_str() {
        "ambient" => (0.8_f32, 0.5_f32, 0.35_f32, 0.65_f32),
        "glitch" => (2.4_f32, 1.0_f32, 0.95_f32, 0.05_f32),
        "psychedelic" => (1.8_f32, 0.95_f32, 0.6_f32, 0.30_f32),
        _ => (1.4_f32, 0.75_f32, 0.7_f32, 0.20_f32),
    };

    let route_ids = vec![
        add_mod_route(s, "react-subbass-fold", ModAudioBand::SubBass, "vj.fractal.foldScale", (fold_scale, 1.6), (1.0, 4.0), smoothing),
        add_mod_route(s, "react-bass-xfader", ModAudioBand::Bass, "vj.crossfader", (xf_scale, 0.15), (0.0, 1.0), smoothing),
        add_mod_route(s, "react-mid-morph", ModAudioBand::Mid, "vj.fractal.morph", (morph_scale, 0.0), (0.0, 1.0), smoothing),
        add_mod_route(s, "react-high-layer1", ModAudioBand::High, "vj.layer.1.opacity", (0.85, 0.15), (0.0, 1.0), smoothing),
        add_mod_route(s, "react-centroid-orbit", ModAudioBand::Centroid, "vj.fractal.orbitShift", (0.9, 0.0), (0.0, 1.0), smoothing),
        add_mod_route(s, "react-beat-layer0", ModAudioBand::BeatPulse, "vj.layer.0.opacity", (0.4, 0.6), (0.0, 1.0), (smoothing * 0.5).min(0.98)),
    ];

    let keyframes: Vec<Value> = if bake_kf {
        let pcm = synth_beat_preview_pcm(s.vj.bpm, 2.0, 48_000);
        bake_audio_keyframes(&pcm, 48_000, AudioBand::Bass, 30.0, 0.02)
            .into_iter()
            .map(|(t, v)| json!({"timeSec": t, "value": v}))
            .collect()
    } else {
        Vec::new()
    };

    Ok(json!({
        "skill": "/vj-audio-react",
        "preset": preset,
        "routesAdded": route_ids.len(),
        "routeIds": route_ids,
        "totalRoutes": s.modulation.routes.len(),
        "keyframes": keyframes,
        "keyframeCount": keyframes.len(),
    }))
}

// ------------------------------------------------------------------------------------- 5. /vj-stem-reactive

pub(crate) fn vj_stem_reactive(s: &mut Session, p: &Value) -> Result<Value> {
    let drums = str_p(p, "drumsTarget").unwrap_or("vj.layer.1.opacity").to_string();
    let bass = str_p(p, "bassTarget").unwrap_or("vj.fractal.foldScale").to_string();
    let vocals = str_p(p, "vocalsTarget").unwrap_or("vj.layer.0.opacity").to_string();
    let synths = str_p(p, "synthsTarget").unwrap_or("vj.fractal.orbitShift").to_string();

    let bass_bounds = if bass.contains("foldScale") { (1.0_f32, 4.0_f32) } else { (0.0_f32, 1.0_f32) };
    let bass_offset = if bass.contains("foldScale") { 1.6_f32 } else { 0.0_f32 };
    let bass_scale = if bass.contains("foldScale") { 1.8_f32 } else { 1.0_f32 };

    let route_ids = vec![
        add_mod_route(s, "stem-drums", ModAudioBand::BeatPulse, &drums, (0.8, 0.2), (0.0, 1.0), 0.1),
        add_mod_route(s, "stem-bass", ModAudioBand::SubBass, &bass, (bass_scale, bass_offset), bass_bounds, 0.25),
        add_mod_route(s, "stem-vocals", ModAudioBand::Mid, &vocals, (0.65, 0.35), (0.0, 1.0), 0.3),
        add_mod_route(s, "stem-synths", ModAudioBand::Centroid, &synths, (0.9, 0.0), (0.0, 1.0), 0.35),
    ];

    s.vj_take.stem_routing.insert("drums".into(), drums);
    s.vj_take.stem_routing.insert("bass".into(), bass);
    s.vj_take.stem_routing.insert("vocals".into(), vocals);
    s.vj_take.stem_routing.insert("synths".into(), synths);

    Ok(json!({
        "skill": "/vj-stem-reactive",
        "stemRouting": s.vj_take.stem_routing,
        "routesAdded": route_ids.len(),
        "routeIds": route_ids,
    }))
}

// ------------------------------------------------------------------------------------- 6. /vj-auto-shorts

pub(crate) fn vj_auto_shorts(s: &mut Session, p: &Value) -> Result<Value> {
    let name = str_p(p, "name").unwrap_or("VJ Vertical Short").to_string();
    let duration_sec = f64_p(p, "durationSec").unwrap_or(15.0).clamp(1.0, 180.0);
    let target_lufs = f64_p(p, "targetLufs").unwrap_or(-14.0).clamp(-30.0, -4.0);

    // If no active sequence exists yet, bake the VJ take/deck to a source sequence first.
    if s.active_sequence().is_none() {
        vj_record_to_timeline(s, &json!({"name": format!("{name} Source"), "durationSec": duration_sec}))?;
    }
    let src_seq = s.active_sequence().ok_or(EngineError::NoSequence)?.clone();

    let width = 1080_u32;
    let height = 1920_u32;
    let src_w = src_seq.settings.width.max(1) as f64;
    let src_h = src_seq.settings.height.max(1) as f64;
    let fill_pct = ((width as f64 / src_w).max(height as f64 / src_h) * 100.0).clamp(100.0, 500.0);
    let range_end = Tick::from_seconds_f64(duration_sec);

    let (new_item_id, normalized_clips) = s.edit("Create 9:16 VJ Vertical Short (/vj-auto-shorts)", |pr: &mut Project, st| {
        let mut settings: SequenceSettings = src_seq.settings.clone();
        settings.width = width;
        settings.height = height;
        let item_id = pr.new_sequence(&name, settings, 0, 0, None);

        let mut video_tracks = src_seq.video_tracks.clone();
        for track in &mut video_tracks {
            track.id = filmcraft_project::TrackId(pr.alloc_id());
            track.items.retain(|it| it.start < range_end);
            for it in &mut track.items {
                it.id = ClipId(pr.alloc_id());
                let max_dur = range_end - it.start;
                if it.duration > max_dur && max_dur > Tick::ZERO {
                    it.duration = max_dur;
                }
                upsert_effect(it, "motion", &[("scale", ParamValue::Float(fill_pct))]);
            }
        }

        let norm_params = [
            ("mode", ParamValue::Choice(0)),
            ("target_lufs", ParamValue::Float(target_lufs)),
            ("measured_lufs", ParamValue::Float(target_lufs)),
            ("max_gain_db", ParamValue::Float(12.0)),
            ("true_peak_db", ParamValue::Float(-1.0)),
            ("noise_gate_db", ParamValue::Float(-52.0)),
        ];
        let mut audio_tracks = src_seq.audio_tracks.clone();
        let mut norm_count = 0usize;
        for track in &mut audio_tracks {
            track.id = filmcraft_project::TrackId(pr.alloc_id());
            track.items.retain(|it| it.start < range_end);
            for it in &mut track.items {
                it.id = ClipId(pr.alloc_id());
                let max_dur = range_end - it.start;
                if it.duration > max_dur && max_dur > Tick::ZERO {
                    it.duration = max_dur;
                }
                upsert_effect(it, "normalizer", &norm_params);
                norm_count += 1;
            }
        }

        if let Some(seq) = pr.sequence_mut(item_id) {
            seq.video_tracks = video_tracks;
            seq.audio_tracks = audio_tracks;
            // Also attach normalizer on master_effects so loudness target is always enforced.
            let mut master_norm = new_effect_instance("normalizer");
            for (k, v) in &norm_params {
                master_norm.params.entry((*k).into()).or_insert_with(|| Param::new(v.clone())).value = v.clone();
            }
            seq.master_effects.retain(|e| e.effect != "normalizer");
            seq.master_effects.push(master_norm);
        }
        st.active_sequence = Some(item_id);
        st.playheads.insert(item_id, Tick::ZERO);
        Ok((item_id, norm_count))
    })?;

    Ok(json!({
        "skill": "/vj-auto-shorts",
        "sequenceId": new_item_id.0,
        "sequence": new_item_id.0,
        "name": name,
        "width": width,
        "height": height,
        "durationSec": duration_sec,
        "targetLufs": target_lufs,
        "reframeScalePct": fill_pct,
        "normalizedClips": normalized_clips,
    }))
}

// ------------------------------------------------------------------------------------- 7. /vj-analog-glitch

fn analog_glitch_preset_state(preset: &str) -> (VjAnalogGlitchState, Vec<&'static str>) {
    match preset {
        "pal_bleed" => (
            VjAnalogGlitchState {
                analog_enabled: true,
                analog_standard: "PAL_443".into(),
                bandwidth_14mhz: 0.35,
                dot_crawl: 0.25,
                yc_crosstalk: 0.38,
                chroma_bleed: 0.78,
                burst_phase_deg: -24.0,
                hue_drift: 0.45,
                rgb_split_px: 3.0,
                voltage_fold: 0.18,
                fold_resonance: 0.45,
                loose_sync: 0.25,
                echo_decay: 0.65,
                rescan_feedback: 0.48,
                rescan_zoom: 0.985,
                rescan_rotate_deg: -1.5,
                ..VjAnalogGlitchState::default()
            },
            vec!["analog_composite"],
        ),
        "databend_club" => (
            VjAnalogGlitchState {
                sync_enabled: true,
                hsync_tear: 0.40,
                bit_crush_bits: 5,
                pixel_sort_enabled: true,
                pixel_sort_low: 0.22,
                pixel_sort_high: 0.88,
                pixel_sort_max_span: 192,
                scramble_enabled: true,
                scramble_amount: 0.45,
                scramble_block_size: 16,
                scramble_xor_mask: 27,
                datamosh_enabled: true,
                datamosh_amount: 0.65,
                datamosh_mv_warp: 1.75,
                datamosh_fb_corrupt: 0.28,
                ..VjAnalogGlitchState::default()
            },
            vec!["pixel_sort", "address_scramble", "datamosh"],
        ),
        "interlace_crt" => (
            VjAnalogGlitchState {
                interlace_enabled: true,
                interlace_mode: "CombEnhance".into(),
                interlace_field_order: "TopFirst".into(),
                interlace_line_height: 2,
                interlace_comb: 0.65,
                interlace_scanline_skip: 0.08,
                interlace_mix: 1.0,
                sync_enabled: true,
                hsync_tear: 0.18,
                vsync_roll: 0.08,
                analog_enabled: true,
                analog_standard: "NTSC_358".into(),
                dot_crawl: 0.40,
                rgb_split_px: 2.5,
                rescan_feedback: 0.28,
                ..VjAnalogGlitchState::default()
            },
            vec!["video_interlace", "analog_composite"],
        ),
        _ => (
            VjAnalogGlitchState {
                analog_enabled: true,
                analog_standard: "NTSC_358".into(),
                bandwidth_14mhz: 0.48,
                dot_crawl: 0.55,
                yc_crosstalk: 0.42,
                chroma_bleed: 0.55,
                burst_phase_deg: 18.0,
                hue_drift: 0.35,
                rgb_split_px: 4.5,
                voltage_fold: 0.45,
                fold_resonance: 0.65,
                loose_sync: 0.35,
                echo_decay: 0.58,
                rescan_feedback: 0.40,
                rescan_zoom: 1.02,
                rescan_rotate_deg: 1.2,
                sync_enabled: true,
                hsync_tear: 0.32,
                hsync_shear: 0.18,
                ..VjAnalogGlitchState::default()
            },
            vec!["analog_composite", "line_sync_disrupt"],
        ),
    }
}

pub(crate) fn vj_analog_glitch(s: &mut Session, p: &Value) -> Result<Value> {
    let raw_preset = str_p(p, "preset").unwrap_or("ntsc_bent").trim().to_ascii_lowercase();
    let preset = match raw_preset.as_str() {
        "pal_bleed" | "databend_club" | "interlace_crt" => raw_preset,
        _ => "ntsc_bent".to_string(),
    };
    let clear_existing = bool_p(p, "clearExisting").unwrap_or(false);

    let (state, fx_kinds) = analog_glitch_preset_state(&preset);
    s.vj.analog_glitch = state;

    if clear_existing {
        s.vj.master_fx.clear();
        s.modulation.clear();
    }
    for kind in &fx_kinds {
        if !s.vj.master_fx.iter().any(|slot| slot.kind == *kind) {
            s.vj.master_fx.push(VjDeck::default_effect(kind));
        }
    }

    let route_ids = vec![
        add_mod_route(s, "glitch-bass-hsync", ModAudioBand::Bass, "vj.sync.hsyncTear", (0.75, 0.10), (0.0, 1.0), 0.15),
        add_mod_route(s, "glitch-high-dotcrawl", ModAudioBand::High, "vj.analog.dotCrawl", (0.70, 0.15), (0.0, 1.0), 0.20),
        add_mod_route(s, "glitch-flux-pixelsort", ModAudioBand::Flux, "vj.glitch.pixelSortThreshold", (0.60, 0.15), (0.0, 1.0), 0.15),
        add_mod_route(s, "glitch-beat-datamosh", ModAudioBand::BeatPulse, "vj.glitch.datamoshAmount", (0.75, 0.10), (0.0, 1.0), 0.10),
    ];

    Ok(json!({
        "skill": "/vj-analog-glitch",
        "preset": preset,
        "masterFx": fx_kinds,
        "analogGlitch": s.vj.analog_glitch,
        "routeIds": route_ids,
        "routesAdded": route_ids.len(),
        "totalRoutes": s.modulation.routes.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo;

    #[test]
    fn vj_take_recorder_and_six_vj_smart_actions_roundtrip() {
        let mut s = Session::default();
        let (proj, seq_id) = demo::demo_project(&s.media);
        s.project = std::sync::Arc::new(proj);
        s.state.active_sequence = Some(seq_id);

        // 1. /vj-build-set
        let r = s.execute("skills.run", json!({"command": "/vj-build-set", "args": {"bpm": 134, "style": "psychedelic"}})).unwrap();
        assert_eq!(r["bpm"], 134.0);
        assert_eq!(r["scenesStored"], 8);
        assert_eq!(s.vj.scenes.iter().filter(|sc| sc.is_some()).count(), 8);
        assert!(s.vj.lfos[0].enabled && s.vj.lfos[1].enabled);

        // 2. Live VJ Take Recorder -> /vj-record-to-timeline
        s.execute("vj.startTake", json!({"startedAtSec": 0.0})).unwrap();
        s.execute("vj.recordTakeEvent", json!({"timeSec": 0.0, "kind": "triggerClip", "layer": 0, "col": 0, "value": 1.0, "label": "Intro Loop"})).unwrap();
        s.execute("vj.recordTakeEvent", json!({"timeSec": 4.0, "kind": "triggerClip", "layer": 1, "col": 2, "value": 1.0, "label": "Drop Layer"})).unwrap();
        s.execute("vj.recordTakeEvent", json!({"timeSec": 6.0, "kind": "crossfader", "value": 0.75, "label": "Mix B"})).unwrap();
        let stopped = s.execute("vj.stopTake", json!({})).unwrap();
        assert_eq!(stopped["eventCount"], 3);
        let inspected = s.execute("vj.inspectTake", json!({})).unwrap();
        assert_eq!(inspected["recording"], false);

        let tl = s.execute("skills.run", json!({"command": "/vj-record-to-timeline", "args": {"name": "Club Take", "durationSec": 12, "fps": 30}})).unwrap();
        assert!(tl["clipsPlaced"].as_u64().unwrap() >= 2);
        assert_eq!(tl["eventsBaked"], 3);

        // 3. /vj-vibe-look
        let luts_before = s.project.luts.len();
        let vibe = s
            .execute("skills.run", json!({"command": "/vj-vibe-look", "args": {"prompt": "neon cyber retro vhs kaleidoscope", "saveBrandStyle": "Cyber Rave"}}))
            .unwrap();
        assert_eq!(s.project.luts.len(), luts_before + 1);
        assert_eq!(vibe["lutSize"], 33);
        assert!(!s.vj.master_fx.is_empty());
        assert!(s.project.brand_styles.iter().any(|b| b.name == "Cyber Rave"));

        // 4. /vj-audio-react with bakeKeyframes
        let react = s.execute("skills.run", json!({"command": "/vj-audio-react", "args": {"preset": "club", "bakeKeyframes": true}})).unwrap();
        assert!(react["routesAdded"].as_u64().unwrap() >= 5);
        assert!(react["keyframeCount"].as_u64().unwrap() > 0);

        // 5. /vj-stem-reactive
        let stems = s.execute("skills.run", json!({"command": "/vj-stem-reactive"})).unwrap();
        assert_eq!(stems["routesAdded"], 4);
        assert_eq!(s.vj_take.stem_routing.get("drums").map(String::as_str), Some("vj.layer.1.opacity"));

        // 6. /vj-auto-shorts
        let shorts = s.execute("skills.run", json!({"command": "/vj-auto-shorts", "args": {"name": "Rave Reel", "durationSec": 10, "targetLufs": -14}})).unwrap();
        assert_eq!(shorts["width"], 1080);
        assert_eq!(shorts["height"], 1920);
        assert_eq!(shorts["targetLufs"], -14.0);

        // 7. /vj-analog-glitch
        let ag = s.execute("skills.run", json!({"command": "/vj-analog-glitch", "args": {"preset": "databend_club"}})).unwrap();
        assert_eq!(ag["preset"], "databend_club");
        assert!(s.vj.analog_glitch.pixel_sort_enabled);
        assert!(s.vj.analog_glitch.datamosh_enabled);
        assert!(ag["routesAdded"].as_u64().unwrap() == 4);
    }
}
