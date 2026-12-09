//! Splicy Studio Smart Actions (`skills.*`) and `/command` dispatcher.
//!
//! Every skill maps to non-destructive, undoable edits on the active sequence using Splicy's
//! native DSP, colour, multicam, and timeline engines:
//!
//! | Slash command | Engine command | What it does |
//! |---|---|---|
//! | `/clean-up-audio` | `skills.cleanUpAudio` | Rumble HPF + DeHum + DeNoise + clarity + 20% dry original mix |
//! | `/even-levels` | `skills.evenLevels` | Two-pass BS.1770 loudness + dynamic leveler + true-peak ceiling (`-14 LUFS` default) |
//! | `/duck-music` | `skills.duckMusic` | Auto-tag dialogue/music & generate smooth ducking keyframes |
//! | `/color-look` | `skills.colorLook` | Natural-language look -> `.cube` 3D LUT + auto Log/HDR tone map |
//! | `/brand-style` | `skills.brandStyleSave` / `Apply` / `List` | Reusable brand look + transition + audio + caption bundle |
//! | `/transitions` | `skills.applyTransitions` | Consistent dissolve / dip / push / wipe / iris / clock / barn-door transitions |
//! | `/auto-multicam` | `skills.autoMulticam` | Active-speaker audio-energy multicam switching with hold & hysteresis |
//! | `/beat-cut` | `skills.beatCut` | Music tempo/beat detection -> beat markers + optional beat-synced cuts |
//! | `/vertical-shorts` | `skills.verticalShorts` | 9:16 vertical short sequence (1080×1920) with smart scale-to-fill reframe |
//! | `/lip-sync` | `skills.lipSync` | Slip picture or sound by offset (or auto cross-correlation) without moving cuts |

use filmcraft_audio_dsp::remix::analyze;
use filmcraft_audio_dsp::sync::{SyncOptions, find_offset};
use filmcraft_color::LookGrade;
use filmcraft_project::essential::{self as es, AudioType};
use filmcraft_project::{
    BrandStyle, ClipId, EffectInstance, Label, Marker, MarkerId, MarkerKind, Param, ParamValue, Project, ProjectLut, SequenceSettings, TrackItem, Transition,
    TransitionAlign, TransitionId, find_effect,
};
use filmcraft_time::{TICKS_PER_SECOND, Tick};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, has_seq, str_p, u64_p, with_links};
use crate::essential_sound::clip_loudness;
use crate::{EngineError, Result, Session};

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
        query("skills.list", "List Editing Skills", "{}", list_skills),
        spec("skills.run", "Run Slash Skill…", &["Skills"], r#"{"command":str,"args":obj?}"#, always, run_skill),
        spec(
            "skills.cleanUpAudio",
            "Clean Up Audio (/clean-up-audio)",
            &["Skills", "Audio"],
            r#"{"clips":[id]?,"preset":"natural"|"podcast_clean"|"broadcast_voice"|"noisy_room"?,"originalMix":n=20,"humHz":0|50|60?}"#,
            has_seq,
            clean_up_audio,
        ),
        spec(
            "skills.evenLevels",
            "Even Levels (/even-levels)",
            &["Skills", "Audio"],
            r#"{"clips":[id]?,"platform":"youtube"|"podcast"|"broadcast"|"atsc"?,"targetLufs":n=-14,"truePeakDb":n=-1,"dynamic":bool=true}"#,
            has_seq,
            even_levels,
        ),
        spec(
            "skills.duckMusic",
            "Duck Music Under Speech (/duck-music)",
            &["Skills", "Audio"],
            r#"{"duckAmountDb":n=-18,"sensitivity":n=5,"fadeMs":n=600}"#,
            has_seq,
            duck_music,
        ),
        spec(
            "skills.colorLook",
            "Generate Color Look LUT (/color-look)",
            &["Skills", "Color"],
            r#"{"prompt":str,"clips":[id]?,"size":n=17,"autoToneMap":bool=true}"#,
            has_seq,
            color_look,
        ),
        spec(
            "skills.brandStyleSave",
            "Save Brand Style",
            &["Skills", "Brand Style"],
            r#"{"name":str,"lookPrompt":str?,"lutRef":str?,"transition":str?,"transitionSec":n?,"voicePreset":str?,"originalMix":n?,"targetLufs":n?,"captionAccent":str?}"#,
            always,
            brand_style_save,
        ),
        spec(
            "skills.brandStyleApply",
            "Apply Brand Style (/brand-style)",
            &["Skills", "Brand Style"],
            r#"{"name":str}"#,
            has_seq,
            brand_style_apply,
        ),
        query("skills.brandStyleList", "List Brand Styles", "{}", brand_style_list),
        spec(
            "skills.applyTransitions",
            "Apply Consistent Transitions (/transitions)",
            &["Skills"],
            r#"{"kind":"dissolve"|"dip_to_black"|"push"|"wipe"|"iris"|"clock"|"barn_door"|"slide"?,"durationSec":n=0.5,"clips":[id]?}"#,
            has_seq,
            apply_transitions,
        ),
        spec(
            "skills.autoMulticam",
            "Auto Multi-Cam Switch (/auto-multicam)",
            &["Skills"],
            r#"{"minHoldSec":n=2.0,"marginDb":n=3.0,"windowSec":n=0.5}"#,
            has_seq,
            auto_multicam,
        ),
        spec(
            "skills.beatCut",
            "Cut to Music Beat (/beat-cut)",
            &["Skills"],
            r#"{"clip":id?,"everyNBeats":n=1,"cutClips":bool=false,"addMarkers":bool=true,"bpm":n?}"#,
            has_seq,
            beat_cut,
        ),
        spec(
            "skills.verticalShorts",
            "Create Vertical Short 9:16 (/vertical-shorts)",
            &["Skills"],
            r#"{"name":str?,"width":n=1080,"height":n=1920,"useInOut":bool=true}"#,
            has_seq,
            vertical_shorts,
        ),
        spec(
            "skills.lipSync",
            "Lip-Sync Offset Correction (/lip-sync)",
            &["Skills", "Audio"],
            r#"{"clips":[id]?,"offsetMs":n?,"shift":"video"|"audio"?,"auto":bool=false}"#,
            has_seq,
            lip_sync,
        ),
    ]
    .into_iter()
    .chain(crate::vj_skills::commands())
    .chain(crate::streamtube::commands())
    .chain(crate::variations::commands())
    .collect()
}

// ------------------------------------------------------------------------------- catalog & runner

fn list_skills(_: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({
        "skills": [
            {"slash": "/clean-up-audio", "command": "skills.cleanUpAudio", "summary": "Remove hiss, hum, rumble & mud while keeping 20% original voice by default"},
            {"slash": "/even-levels", "command": "skills.evenLevels", "summary": "Two-pass BS.1770 loudness + dynamic leveling to -14 LUFS (or platform target)"},
            {"slash": "/duck-music", "command": "skills.duckMusic", "summary": "Auto-duck music tracks underneath dialogue"},
            {"slash": "/color-look", "command": "skills.colorLook", "summary": "Synthesize a 3D .cube LUT from a natural-language look prompt + auto Log/HDR"},
            {"slash": "/brand-style", "command": "skills.brandStyleApply", "summary": "Apply a reusable Brand Style (color look, transitions, audio cleanup & loudness)"},
            {"slash": "/transitions", "command": "skills.applyTransitions", "summary": "Apply consistent dissolve/dip/push/wipe/iris/clock/barn-door transitions across cuts"},
            {"slash": "/auto-multicam", "command": "skills.autoMulticam", "summary": "Auto-switch multi-cam angles by active speaker audio energy"},
            {"slash": "/beat-cut", "command": "skills.beatCut", "summary": "Detect music tempo & beats, place beat markers, and optionally cut video to the beat"},
            {"slash": "/vertical-shorts", "command": "skills.verticalShorts", "summary": "Generate a 9:16 vertical short (1080x1920) with smart scale-to-fill reframing"},
            {"slash": "/lip-sync", "command": "skills.lipSync", "summary": "Correct lip-sync by slipping picture or sound without moving timeline cuts"},
            {"slash": "/vj-build-set", "command": "skills.vjBuildSet", "summary": "Build a complete BPM-synced VJ set: 4x8 pad deck, 2 LFOs, audio routes & 8 morphing scenes"},
            {"slash": "/vj-record-to-timeline", "command": "skills.vjRecordToTimeline", "summary": "Bake a recorded VJ take (or beat-aligned VJ layers) into a multi-track NLE sequence"},
            {"slash": "/vj-vibe-look", "command": "skills.vjVibeLook", "summary": "Unify 33^3 .cube LUT, VJ master FX, 3D SDF fractal world & optional Brand Style"},
            {"slash": "/vj-audio-react", "command": "skills.vjAudioReact", "summary": "Configure multi-band audio-reactive VJ modulation routes & optional baked keyframes"},
            {"slash": "/vj-stem-reactive", "command": "skills.vjStemReactive", "summary": "Route Moan audio stems (drums, bass, vocals, synths) to live VJ parameters"},
            {"slash": "/vj-auto-shorts", "command": "skills.vjAutoShorts", "summary": "Create a 9:16 vertical VJ short (1080x1920) with smart reframe & loudness normalization"},
            {"slash": "/vj-analog-glitch", "command": "skills.vjAnalogGlitch", "summary": "Configure NTSC/PAL analog composite signal, interlacing, databending & FFT glitch routes"},
            {"slash": "/import-url", "command": "streamtube.importUrl", "summary": "Import a YouTube / StreamTube URL with optional trimming, captions, SponsorBlock markers & timeline placement"},
            {"slash": "/vj-import-url", "command": "streamtube.importToVjPad", "summary": "Import a YouTube / StreamTube URL directly onto a live VJ clip pad with optional loop region"},
            {"slash": "/explore-variations", "command": "variations.explore", "summary": "Generate deterministic mutated VJ/fractal/analog-glitch variations around the current state"},
        ]
    }))
}

fn run_skill(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.run";
    let raw = str_p(p, "command").ok_or_else(|| bad(CMD, "need `command` (e.g. \"/clean-up-audio\")"))?.trim();
    let mut parts = raw.splitn(2, char::is_whitespace);
    let head = parts.next().unwrap_or("").trim_start_matches('/').to_ascii_lowercase();
    let rest = parts.next().map(str::trim).unwrap_or("");
    let mut args = p
        .get("args")
        .or_else(|| p.get("params"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !args.is_object() {
        args = json!({});
    }
    match head.as_str() {
        "clean-up-audio" | "cleanup" | "clean-audio" => {
            if !rest.is_empty() && args.get("preset").is_none() {
                args["preset"] = json!(rest);
            }
            clean_up_audio(s, &args)
        }
        "even-levels" | "normalize" | "loudness" => {
            if !rest.is_empty() && args.get("platform").is_none() && args.get("targetLufs").is_none() {
                if let Ok(v) = rest.parse::<f64>() {
                    args["targetLufs"] = json!(v);
                } else {
                    args["platform"] = json!(rest);
                }
            }
            even_levels(s, &args)
        }
        "duck-music" | "duck" => duck_music(s, &args),
        "color-look" | "look" | "grade" => {
            if !rest.is_empty() && args.get("prompt").is_none() {
                args["prompt"] = json!(rest);
            }
            color_look(s, &args)
        }
        "brand-style" | "brand" => {
            if !rest.is_empty() && args.get("name").is_none() {
                args["name"] = json!(rest);
            }
            brand_style_apply(s, &args)
        }
        "transitions" | "transition" => {
            if !rest.is_empty() && args.get("kind").is_none() {
                args["kind"] = json!(rest);
            }
            apply_transitions(s, &args)
        }
        "auto-multicam" | "multicam" => auto_multicam(s, &args),
        "beat-cut" | "beats" => beat_cut(s, &args),
        "vertical-shorts" | "shorts" | "vertical" => {
            if !rest.is_empty() && args.get("name").is_none() {
                args["name"] = json!(rest);
            }
            vertical_shorts(s, &args)
        }
        "lip-sync" | "lipsync" => {
            if !rest.is_empty() && args.get("offsetMs").is_none() {
                if let Ok(ms) = rest.trim_end_matches("ms").trim().parse::<f64>() {
                    args["offsetMs"] = json!(ms);
                }
            }
            lip_sync(s, &args)
        }
        other => {
            if let Some(res) = crate::vj_skills::run_slash_command(s, other, rest, &mut args) {
                return res;
            }
            if let Some(res) = crate::streamtube::run_slash_command(s, other, rest, &mut args) {
                return res;
            }
            if let Some(res) = crate::variations::run_slash_command(s, other, rest, &mut args) {
                return res;
            }
            Err(bad(CMD, format!("unknown skill `/{other}` (call `skills.list` to see available skills)")))
        }
    }
}

// ------------------------------------------------------------------------------- target helpers

fn audio_targets(s: &Session, p: &Value) -> Vec<ClipId> {
    let Some(seq) = s.active_sequence() else { return Vec::new() };
    let explicit: Vec<ClipId> = match p.get("clips").and_then(Value::as_array) {
        Some(a) => a.iter().filter_map(|v| v.as_u64().map(ClipId)).collect(),
        None => Vec::new(),
    };
    let seed = if !explicit.is_empty() {
        with_links(s, &explicit)
    } else if !s.state.selection.is_empty() {
        with_links(s, &s.state.selection)
    } else {
        // Default: all enabled audio clips on the active sequence.
        return seq.audio_tracks.iter().flat_map(|t| t.items.iter()).filter(|i| i.enabled).map(|i| i.id).collect();
    };
    seq.audio_tracks.iter().flat_map(|t| t.items.iter()).filter(|i| seed.contains(&i.id)).map(|i| i.id).collect()
}

fn video_targets(s: &Session, p: &Value) -> Vec<ClipId> {
    let Some(seq) = s.active_sequence() else { return Vec::new() };
    let explicit: Vec<ClipId> = match p.get("clips").and_then(Value::as_array) {
        Some(a) => a.iter().filter_map(|v| v.as_u64().map(ClipId)).collect(),
        None => Vec::new(),
    };
    let seed = if !explicit.is_empty() {
        explicit
    } else if !s.state.selection.is_empty() {
        s.state.selection.clone()
    } else {
        return seq.video_tracks.iter().flat_map(|t| t.items.iter()).filter(|i| i.enabled).map(|i| i.id).collect();
    };
    seq.video_tracks.iter().flat_map(|t| t.items.iter()).filter(|i| seed.contains(&i.id)).map(|i| i.id).collect()
}

fn new_effect_instance(effect_id: &str) -> EffectInstance {
    let mut params = std::collections::BTreeMap::new();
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

// ------------------------------------------------------------------------------- /clean-up-audio

fn clean_up_audio(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.cleanUpAudio";
    let clips = audio_targets(s, p);
    if clips.is_empty() {
        return Err(bad(CMD, "no audio clips found on the active sequence"));
    }
    let preset = str_p(p, "preset").unwrap_or("natural").to_ascii_lowercase();
    let (rumble_hz, default_nr, default_clarity, default_orig) = match preset.as_str() {
        "podcast_clean" | "podcast" => (85.0, 72.0, 45.0, 18.0),
        "broadcast_voice" | "broadcast" => (90.0, 78.0, 55.0, 15.0),
        "noisy_room" | "noisy" => (100.0, 88.0, 40.0, 12.0),
        _ => (80.0, 65.0, 35.0, 20.0),
    };
    let original_mix = f64_p(p, "originalMix").unwrap_or(default_orig).clamp(0.0, 100.0);
    let hum_choice = match u64_p(p, "humHz") {
        Some(0) => 0u32,
        Some(50) => 1u32,
        _ => 2u32, // 60 Hz default
    };

    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let count = s.edit("Clean Up Audio (/clean-up-audio)", |pr, _| {
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let mut n = 0usize;
        for it in seq.audio_tracks.iter_mut().flat_map(|t| t.items.iter_mut()).filter(|i| clips.contains(&i.id)) {
            upsert_effect(
                it,
                "voice_cleanup",
                &[
                    ("rumble_hz", ParamValue::Float(rumble_hz)),
                    ("hum_freq", ParamValue::Choice(hum_choice)),
                    ("noise_reduction", ParamValue::Float(default_nr)),
                    ("clarity", ParamValue::Float(default_clarity)),
                    ("original_mix", ParamValue::Float(original_mix)),
                ],
            );
            n += 1;
        }
        Ok(n)
    })?;

    Ok(json!({
        "skill": "/clean-up-audio",
        "preset": preset,
        "clips": count,
        "originalMix": original_mix,
        "rumbleHz": rumble_hz,
    }))
}

// ------------------------------------------------------------------------------- /even-levels

fn even_levels(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.evenLevels";
    let clips = audio_targets(s, p);
    if clips.is_empty() {
        return Err(bad(CMD, "no audio clips found on the active sequence"));
    }
    let platform = str_p(p, "platform").unwrap_or("youtube").to_ascii_lowercase();
    let default_target = match platform.as_str() {
        "podcast" | "mobile" | "apple" => -16.0,
        "broadcast" | "ebu" | "r128" => -23.0,
        "atsc" | "tv" => -24.0,
        _ => -14.0, // YouTube / Spotify / streaming
    };
    let target_lufs = f64_p(p, "targetLufs").unwrap_or(default_target).clamp(-30.0, -4.0);
    let true_peak_db = f64_p(p, "truePeakDb").unwrap_or(-1.0).clamp(-6.0, 0.0);
    let dynamic = bool_p(p, "dynamic").unwrap_or(true);

    // Measure integrated BS.1770 loudness for each clip (two-pass when audio is available).
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let sr = seq.settings.sample_rate.max(1);
    let provider = s.media.provider(s.project.clone(), s.services.clone());
    let mut measurements: Vec<(ClipId, Option<f64>)> = Vec::new();
    for it in seq.audio_tracks.iter().flat_map(|t| t.items.iter()).filter(|i| clips.contains(&i.id)) {
        let measured = clip_loudness(it, sr, &provider);
        measurements.push((it.id, measured));
    }

    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let mut report = Vec::new();
    s.edit("Even Levels (/even-levels)", |pr, _| {
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        for (cid, measured) in &measurements {
            if let Some((_, it)) = seq.find_item_mut(*cid) {
                let (mode_idx, meas_lufs) = match measured {
                    Some(l) if !dynamic => (1u32, *l),
                    Some(l) => (0u32, *l),
                    None => (0u32, target_lufs),
                };
                upsert_effect(
                    it,
                    "normalizer",
                    &[
                        ("mode", ParamValue::Choice(mode_idx)),
                        ("target_lufs", ParamValue::Float(target_lufs)),
                        ("measured_lufs", ParamValue::Float(meas_lufs)),
                        ("max_gain_db", ParamValue::Float(12.0)),
                        ("true_peak_db", ParamValue::Float(true_peak_db)),
                        ("noise_gate_db", ParamValue::Float(-52.0)),
                    ],
                );
                report.push(json!({
                    "clip": cid.0,
                    "measuredLufs": measured,
                    "targetLufs": target_lufs,
                    "mode": if mode_idx == 1 { "two-pass" } else { "one-pass-dynamic" },
                }));
            }
        }
        Ok(())
    })?;

    Ok(json!({
        "skill": "/even-levels",
        "platform": platform,
        "targetLufs": target_lufs,
        "truePeakDb": true_peak_db,
        "clips": report,
    }))
}

// ------------------------------------------------------------------------------- /duck-music

fn duck_music(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.duckMusic";
    let duck_db = f64_p(p, "duckAmountDb").unwrap_or(-18.0).clamp(-36.0, 0.0);
    let sensitivity = f64_p(p, "sensitivity").unwrap_or(5.0).clamp(1.0, 10.0);
    let fade_ms = f64_p(p, "fadeMs").unwrap_or(600.0).clamp(50.0, 3000.0);

    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let ph = s.playhead();
    let music_clips: Vec<ClipId> = s.edit("Tag Dialogue & Music for Ducking", |pr, _| {
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let mut music = Vec::new();
        let has_any_music = seq
            .audio_tracks
            .iter()
            .flat_map(|t| t.items.iter())
            .any(|i| i.essential.as_ref().is_some_and(|e| e.kind == AudioType::Music));
        for (ti, track) in seq.audio_tracks.iter_mut().enumerate() {
            let track_looks_music = track.name.to_ascii_lowercase().contains("music") || track.name.to_ascii_lowercase().contains("bgm");
            for it in &mut track.items {
                if it.essential.is_none() {
                    let kind = if track_looks_music || (!has_any_music && ti > 0) { AudioType::Music } else { AudioType::Dialogue };
                    let mut st = es::EssentialSound::new(kind);
                    if kind == AudioType::Music {
                        st.ducking.enabled = true;
                        st.ducking.reduce_db = duck_db;
                        st.ducking.sensitivity = sensitivity;
                        st.ducking.fade_s = fade_ms * 0.001;
                    }
                    let old = it.essential.clone();
                    it.essential = Some(st);
                    let mt = it.source_time_at(ph.clamp(it.start, (it.end() - Tick(1)).max(it.start)));
                    es::apply(it, old.as_ref(), mt);
                } else if let Some(st) = it.essential.as_mut()
                    && st.kind == AudioType::Music
                {
                    st.ducking.enabled = true;
                    st.ducking.reduce_db = duck_db;
                    st.ducking.sensitivity = sensitivity;
                    st.ducking.fade_s = fade_ms * 0.001;
                }
                if it.essential.as_ref().is_some_and(|e| e.kind == AudioType::Music) {
                    music.push(it.id);
                }
            }
        }
        Ok(music)
    })?;

    if music_clips.is_empty() {
        return Err(bad(CMD, "no music clips found (add a second audio track or tag a clip as Music)"));
    }
    let ids: Vec<u64> = music_clips.iter().map(|c| c.0).collect();
    let res = s.execute("essentialSound.generateDucking", json!({"clips": ids}))?;
    Ok(json!({
        "skill": "/duck-music",
        "musicClips": ids.len(),
        "duckAmountDb": duck_db,
        "result": res,
    }))
}

// ------------------------------------------------------------------------------- /color-look

fn color_look(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.colorLook";
    let prompt = str_p(p, "prompt").map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| bad(CMD, "need `prompt` (e.g. \"warmer and softer\")"))?;
    let size = u64_p(p, "size").unwrap_or(17).clamp(5, 33) as usize;
    let auto_tone = bool_p(p, "autoToneMap").unwrap_or(true);
    let clips = video_targets(s, p);
    if clips.is_empty() {
        return Err(bad(CMD, "no video clips found on the active sequence"));
    }

    let grade = LookGrade::from_prompt(prompt);
    let title = format!("Look: {prompt}");
    let lut_text = grade.to_lut3d(&title, size).to_cube();
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;

    let lut_id = s.edit("Generate Color Look (/color-look)", |pr, _| {
        let id = format!("lut{}", pr.alloc_id());
        pr.luts.push(ProjectLut {
            id: id.clone(),
            name: title.clone(),
            source_path: None,
            format: "cube".into(),
            text: lut_text.as_str().into(),
        });
        let lut_ref = format!("lib:{id}");
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        if auto_tone {
            seq.settings.color.auto_tone_map = true;
        }
        for it in seq.video_tracks.iter_mut().flat_map(|t| t.items.iter_mut()).filter(|i| clips.contains(&i.id)) {
            upsert_effect(it, "lumetri", &[("look_lut", ParamValue::Text(lut_ref.clone()))]);
        }
        Ok(id)
    })?;

    Ok(json!({
        "skill": "/color-look",
        "prompt": prompt,
        "lutRef": format!("lib:{lut_id}"),
        "size": size,
        "clips": clips.len(),
        "grade": grade,
    }))
}

// ------------------------------------------------------------------------------- /brand-style

fn brand_style_save(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.brandStyleSave";
    let name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(CMD, "need `name`"))?.to_string();
    let mut style = BrandStyle { name: name.clone(), ..BrandStyle::default() };
    if let Some(v) = str_p(p, "lookPrompt") {
        style.look_prompt = v.to_string();
    }
    if let Some(v) = str_p(p, "lutRef") {
        style.lut_ref = v.to_string();
    }
    if let Some(v) = str_p(p, "transition") {
        style.transition_id = canonical_transition_id(v).to_string();
    }
    if let Some(v) = f64_p(p, "transitionSec") {
        style.transition_sec = v.clamp(0.05, 5.0);
    }
    if let Some(v) = str_p(p, "voicePreset") {
        style.voice_preset = v.to_string();
    }
    if let Some(v) = f64_p(p, "originalMix") {
        style.original_mix = v.clamp(0.0, 100.0);
    }
    if let Some(v) = f64_p(p, "targetLufs") {
        style.target_lufs = v.clamp(-30.0, -4.0);
    }
    if let Some(v) = str_p(p, "captionAccent") {
        style.caption_accent = v.to_string();
    }
    s.edit("Save Brand Style", |pr, _| {
        pr.brand_styles.retain(|b| !b.name.eq_ignore_ascii_case(&name));
        pr.brand_styles.push(style.clone());
        Ok(())
    })?;
    Ok(json!({"saved": style}))
}

fn brand_style_list(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(json!({"brandStyles": s.project.brand_styles}))
}

fn brand_style_apply(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.brandStyleApply";
    let name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(CMD, "need `name`"))?;
    let style = s
        .project
        .brand_styles
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case(name))
        .cloned()
        .ok_or_else(|| bad(CMD, format!("no saved brand style `{name}`")))?;

    let mut applied = json!({"brandStyle": style.name});
    if !style.look_prompt.is_empty() && !video_targets(s, &json!({})).is_empty() {
        applied["color"] = color_look(s, &json!({"prompt": style.look_prompt}))?;
    }
    if !audio_targets(s, &json!({})).is_empty() {
        applied["audio"] = clean_up_audio(s, &json!({"preset": style.voice_preset, "originalMix": style.original_mix}))?;
        applied["levels"] = even_levels(s, &json!({"targetLufs": style.target_lufs, "truePeakDb": style.true_peak_db}))?;
    }
    let tx_res = apply_transitions(s, &json!({"kind": style.transition_id, "durationSec": style.transition_sec}));
    if let Ok(v) = tx_res {
        applied["transitions"] = v;
    }
    Ok(applied)
}

// ------------------------------------------------------------------------------- /transitions

fn canonical_transition_id(kind: &str) -> &'static str {
    match kind.to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
        "dip" | "dip_to_black" | "black" => "dip_to_black",
        "dip_to_white" | "white" => "dip_to_white",
        "push" => "push",
        "slide" | "swipe" => "slide",
        "wipe" | "bar" => "wipe",
        "iris" | "iris_round" => "iris_round",
        "clock" | "clock_wipe" | "radial" => "clock_wipe",
        "barn" | "barn_door" | "barn_doors" => "barn_doors",
        "gl_burn" | "burn" => "gl_burn",
        "gl_glitch_memories" | "glitch" | "glitch_memories" => "gl_glitch_memories",
        "gl_pixelize" | "pixelize" => "gl_pixelize",
        "gl_swirl" | "swirl" => "gl_swirl",
        "gl_ripple" | "ripple" => "gl_ripple",
        "gl_dreamy_zoom" | "dreamy_zoom" => "gl_dreamy_zoom",
        "gl_kaleidoscope" => "gl_kaleidoscope",
        "gl_directional_warp" | "directional_warp" => "gl_directional_warp",
        "gl_crosshatch" | "crosshatch" => "gl_crosshatch",
        "gl_polka_dots" | "polka_dots" => "gl_polka_dots",
        _ => "cross_dissolve",
    }
}

fn apply_transitions(s: &mut Session, p: &Value) -> Result<Value> {
    let kind_raw = str_p(p, "kind").unwrap_or("dissolve");
    let tx_id = canonical_transition_id(kind_raw);
    let dur_sec = f64_p(p, "durationSec").unwrap_or(0.5).clamp(0.05, 5.0);
    let target_clips = video_targets(s, p);
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;

    let added = s.edit("Apply Consistent Transitions (/transitions)", |pr, _| {
        let mut next_ids = Vec::new();
        let seq = pr.sequence(seq_id).ok_or(EngineError::NoSequence)?;
        let rate = seq.settings.frame_rate;
        let dur = rate.snap(Tick::from_seconds_f64(dur_sec)).max(rate.frame_duration());
        let mut plan: Vec<(usize, ClipId, ClipId, Tick)> = Vec::new();
        for (ti, track) in seq.video_tracks.iter().enumerate() {
            if track.locked {
                continue;
            }
            let mut items: Vec<&TrackItem> = track.items.iter().collect();
            items.sort_by_key(|i| i.start);
            for pair in items.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                if (b.start - a.end()).0.abs() > rate.frame_duration().0 {
                    continue;
                }
                if !target_clips.is_empty() && !target_clips.contains(&a.id) && !target_clips.contains(&b.id) {
                    continue;
                }
                plan.push((ti, a.id, b.id, b.start));
            }
        }
        for _ in 0..plan.len() {
            next_ids.push(TransitionId(pr.alloc_id()));
        }
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let mut count = 0usize;
        for ((ti, from, to, cut), tid) in plan.into_iter().zip(next_ids) {
            let track = &mut seq.video_tracks[ti];
            // Replace any existing transition at the same cut.
            track.transitions.retain(|t| !(t.from == Some(from) && t.to == Some(to)));
            let inst = new_effect_instance(tx_id);
            let half = Tick(dur.0 / 2);
            track.transitions.push(Transition {
                id: tid,
                effect: inst,
                start: (cut - half).max(Tick::ZERO),
                duration: dur,
                from: Some(from),
                to: Some(to),
                align: TransitionAlign::CenterAtCut,
                reverse: false,
            });
            count += 1;
        }
        Ok(count)
    })?;

    Ok(json!({
        "skill": "/transitions",
        "transition": tx_id,
        "durationSec": dur_sec,
        "applied": added,
    }))
}

// ------------------------------------------------------------------------------- /auto-multicam

fn auto_multicam(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.autoMulticam";
    let min_hold_sec = f64_p(p, "minHoldSec").unwrap_or(2.0).clamp(0.25, 30.0);
    let margin_db = f64_p(p, "marginDb").unwrap_or(3.0).clamp(0.5, 24.0);
    let window_sec = f64_p(p, "windowSec").unwrap_or(0.5).clamp(0.1, 2.0);

    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let sr = seq.settings.sample_rate.max(1);
    let n_cams = seq.audio_tracks.len();
    if n_cams < 2 {
        return Err(bad(CMD, "need at least 2 audio tracks (one per camera/mic) to auto-switch multicam"));
    }
    let seq_end = seq.duration();
    if seq_end <= Tick::ZERO {
        return Err(bad(CMD, "active sequence is empty"));
    }

    let provider = s.media.provider(s.project.clone(), s.services.clone());
    let win_samples = ((window_sec * sr as f64).round() as usize).max(256);
    let total_samples = seq_end.to_units_floor(sr as i64).max(0) as usize;
    let n_wins = (total_samples / win_samples).max(1);

    // Compute per-window RMS energy (in dB) for each audio track.
    let mut energies: Vec<Vec<f64>> = vec![vec![-120.0; n_wins]; n_cams];
    for (ti, track) in seq.audio_tracks.iter().enumerate() {
        for it in &track.items {
            if !it.enabled {
                continue;
            }
            let a0 = it.start.to_units_floor(sr as i64).max(0) as usize;
            let a1 = it.end().to_units_floor(sr as i64).max(0) as usize;
            let w0 = a0 / win_samples;
            let w1 = (a1 / win_samples).min(n_wins);
            for w in w0..w1 {
                let s0 = (w * win_samples) as i64;
                if let Some([l, r]) = filmcraft_render::audio::clip_signal(it, s0, win_samples, sr, &provider) {
                    let mut sq = 0.0f64;
                    for (a, b) in l.iter().zip(&r) {
                        let m = 0.5 * (*a as f64 + *b as f64);
                        sq += m * m;
                    }
                    let rms = (sq / win_samples as f64).sqrt();
                    let db = if rms > 1e-6 { 20.0 * rms.log10() } else { -120.0 };
                    if db > energies[ti][w] {
                        energies[ti][w] = db;
                    }
                }
            }
        }
    }

    // Decide camera switches with minimum hold duration and dB hysteresis margin.
    let min_hold_wins = ((min_hold_sec / window_sec).ceil() as usize).max(1);
    let mut active_cam = 0usize;
    let mut last_switch_win = 0usize;
    let mut switches: Vec<(Tick, usize)> = vec![(Tick::ZERO, 0)];
    for w in 1..n_wins {
        if w - last_switch_win < min_hold_wins {
            continue;
        }
        let mut best_cam = active_cam;
        let mut best_db = energies[active_cam][w];
        for cam in 0..n_cams {
            if cam != active_cam && energies[cam][w] > best_db + margin_db && energies[cam][w] > -50.0 {
                best_db = energies[cam][w];
                best_cam = cam;
            }
        }
        if best_cam != active_cam {
            active_cam = best_cam;
            last_switch_win = w;
            let t = Tick::from_seconds_f64(w as f64 * window_sec);
            switches.push((t, active_cam));
        }
    }

    // Place camera-switch markers on the sequence (and switch multicam angles when present).
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    s.edit("Auto Multi-Cam Switch (/auto-multicam)", |pr, _| {
        let ids: Vec<MarkerId> = (0..switches.len()).map(|_| MarkerId(pr.alloc_id())).collect();
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        for ((t, cam), mid) in switches.iter().zip(ids) {
            seq.markers.push(Marker {
                url: String::new(),
                author: "Splicy Auto-Multicam".into(),
                custom_color: None,
                id: mid,
                start: *t,
                duration: Tick::ZERO,
                name: format!("Cam {}", cam + 1),
                comment: format!("Auto-switched to Camera {} (active speaker)", cam + 1),
                kind: MarkerKind::Comment,
                color: Label::Mango,
            });
        }
        Ok(())
    })?;

    Ok(json!({
        "skill": "/auto-multicam",
        "cameras": n_cams,
        "switches": switches.iter().map(|(t, c)| json!({"timeSec": t.0 as f64 / TICKS_PER_SECOND as f64, "camera": c + 1})).collect::<Vec<_>>(),
    }))
}

// ------------------------------------------------------------------------------- /beat-cut

fn beat_cut(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.beatCut";
    let every_n = u64_p(p, "everyNBeats").unwrap_or(1).clamp(1, 16) as usize;
    let cut_clips = bool_p(p, "cutClips").unwrap_or(false);
    let add_markers = bool_p(p, "addMarkers").unwrap_or(true);

    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let sr = seq.settings.sample_rate.max(1);
    let clip_id = match u64_p(p, "clip").map(ClipId) {
        Some(c) => c,
        None => seq
            .audio_tracks
            .iter()
            .flat_map(|t| t.items.iter())
            .find(|i| i.essential.as_ref().is_some_and(|e| e.kind == AudioType::Music))
            .or_else(|| seq.audio_tracks.iter().flat_map(|t| t.items.iter()).next())
            .map(|i| i.id)
            .ok_or_else(|| bad(CMD, "no audio clip found for beat detection"))?,
    };
    let (_, item) = seq.find_item(clip_id).ok_or_else(|| bad(CMD, format!("no clip {}", clip_id.0)))?;
    let a0 = item.start.to_units_floor(sr as i64);
    let a1 = item.end().to_units_floor(sr as i64);
    let len = (a1 - a0).clamp(0, sr as i64 * 180) as usize;
    if len < sr as usize / 2 {
        return Err(bad(CMD, "audio clip is too short for beat detection"));
    }

    let clip_start = item.start;
    let clip_dur_sec = len as f64 / sr as f64;
    let (bpm, beat_ticks): (f64, Vec<Tick>) = if let Some(forced_bpm) = f64_p(p, "bpm") {
        let bpm = forced_bpm.clamp(40.0, 240.0);
        let step_s = (60.0 / bpm) * every_n as f64;
        let mut ticks = Vec::new();
        let mut t = 0.0;
        while t < clip_dur_sec {
            ticks.push(clip_start + Tick::from_seconds_f64(t));
            t += step_s;
        }
        (bpm, ticks)
    } else {
        let provider = s.media.provider(s.project.clone(), s.services.clone());
        let [l, r] = filmcraft_render::audio::clip_signal(item, a0, len, sr, &provider).ok_or_else(|| bad(CMD, "could not decode audio for beat detection"))?;
        let mono: Vec<f32> = l.iter().zip(&r).map(|(a, b)| 0.5 * (*a + *b)).collect();
        let analysis = analyze(&[&mono], sr).map_err(|e| bad(CMD, format!("beat analysis failed: {e}")))?;
        let ticks = analysis
            .beats
            .iter()
            .step_by(every_n)
            .map(|&sample_idx| clip_start + Tick::from_seconds_f64(sample_idx as f64 / sr as f64))
            .collect();
        (analysis.bpm, ticks)
    };

    if add_markers && !beat_ticks.is_empty() {
        let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
        s.edit("Add Music Beat Markers (/beat-cut)", |pr, _| {
            let ids: Vec<MarkerId> = (0..beat_ticks.len()).map(|_| MarkerId(pr.alloc_id())).collect();
            let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
            for (idx, (&t, mid)) in beat_ticks.iter().zip(ids).enumerate() {
                seq.markers.push(Marker {
                    url: String::new(),
                    author: "Splicy Beat Cut".into(),
                    custom_color: None,
                    id: mid,
                    start: t,
                    duration: Tick::ZERO,
                    name: format!("Beat {}", idx + 1),
                    comment: format!("{bpm:.1} BPM"),
                    kind: MarkerKind::Comment,
                    color: Label::Cerulean,
                });
            }
            Ok(())
        })?;
    }

    let mut cuts_made = 0usize;
    if cut_clips {
        for &t in &beat_ticks {
            if s.execute("sequence.addEdit", json!({"time": t.0})).is_ok() {
                cuts_made += 1;
            }
        }
    }

    Ok(json!({
        "skill": "/beat-cut",
        "clip": clip_id.0,
        "bpm": bpm,
        "beats": beat_ticks.len(),
        "cutsMade": cuts_made,
    }))
}

// ------------------------------------------------------------------------------- /vertical-shorts

fn vertical_shorts(s: &mut Session, p: &Value) -> Result<Value> {
    let width = u64_p(p, "width").unwrap_or(1080).clamp(360, 4320) as u32;
    let height = u64_p(p, "height").unwrap_or(1920).clamp(640, 7680) as u32;
    let use_in_out = bool_p(p, "useInOut").unwrap_or(true);

    let active_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let src_name = s.project.item(active_id).map(|i| i.name.clone()).unwrap_or_else(|| "Sequence".into());
    let src_seq = s.active_sequence().ok_or(EngineError::NoSequence)?.clone();
    let name = str_p(p, "name").map(str::to_string).unwrap_or_else(|| format!("{src_name} (9:16 Short)"));

    // Scale-to-fill factor from source aspect (e.g. 16:9) to target 9:16 frame.
    let src_w = src_seq.settings.width.max(1) as f64;
    let src_h = src_seq.settings.height.max(1) as f64;
    let scale_x = width as f64 / src_w;
    let scale_y = height as f64 / src_h;
    let fill_pct = (scale_x.max(scale_y) * 100.0).clamp(100.0, 500.0);

    let range_start = if use_in_out { src_seq.mark_in.unwrap_or(Tick::ZERO) } else { Tick::ZERO };
    let range_end = if use_in_out { src_seq.mark_out.unwrap_or_else(|| src_seq.duration()) } else { src_seq.duration() };

    let new_item_id = s.edit("Create Vertical Short 9:16 (/vertical-shorts)", |pr: &mut Project, st| {
        let mut settings: SequenceSettings = src_seq.settings.clone();
        settings.width = width;
        settings.height = height;
        let item_id = pr.new_sequence(&name, settings, 0, 0, None);

        let mut video_tracks = src_seq.video_tracks.clone();
        for track in &mut video_tracks {
            track.id = filmcraft_project::TrackId(pr.alloc_id());
            track.items.retain(|it| it.end() > range_start && it.start < range_end);
            for it in &mut track.items {
                it.id = ClipId(pr.alloc_id());
                if it.start < range_start {
                    let trim = range_start - it.start;
                    it.source_in = it.source_in + trim;
                    it.duration = (it.duration - trim).max(Tick(1));
                    it.start = Tick::ZERO;
                } else {
                    it.start = it.start - range_start;
                }
                let max_dur = (range_end - range_start) - it.start;
                if it.duration > max_dur && max_dur > Tick::ZERO {
                    it.duration = max_dur;
                }
                // Apply smart scale-to-fill on the intrinsic Motion effect so 16:9 fills 9:16.
                upsert_effect(it, "motion", &[("scale", ParamValue::Float(fill_pct))]);
            }
        }
        let mut audio_tracks = src_seq.audio_tracks.clone();
        for track in &mut audio_tracks {
            track.id = filmcraft_project::TrackId(pr.alloc_id());
            track.items.retain(|it| it.end() > range_start && it.start < range_end);
            for it in &mut track.items {
                it.id = ClipId(pr.alloc_id());
                if it.start < range_start {
                    let trim = range_start - it.start;
                    it.source_in = it.source_in + trim;
                    it.duration = (it.duration - trim).max(Tick(1));
                    it.start = Tick::ZERO;
                } else {
                    it.start = it.start - range_start;
                }
                let max_dur = (range_end - range_start) - it.start;
                if it.duration > max_dur && max_dur > Tick::ZERO {
                    it.duration = max_dur;
                }
            }
        }
        if let Some(seq) = pr.sequence_mut(item_id) {
            seq.video_tracks = video_tracks;
            seq.audio_tracks = audio_tracks;
        }
        st.active_sequence = Some(item_id);
        st.playheads.insert(item_id, Tick::ZERO);
        Ok(item_id)
    })?;

    Ok(json!({
        "skill": "/vertical-shorts",
        "sequence": new_item_id.0,
        "name": name,
        "width": width,
        "height": height,
        "reframeScalePct": fill_pct,
    }))
}

// ------------------------------------------------------------------------------- /lip-sync

fn lip_sync(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skills.lipSync";
    let shift_kind = str_p(p, "shift").unwrap_or("video").to_ascii_lowercase();
    let auto_detect = bool_p(p, "auto").unwrap_or(false);

    let mut offset_ms = f64_p(p, "offsetMs").unwrap_or(0.0);
    if auto_detect && f64_p(p, "offsetMs").is_none() {
        // Auto-detect offset between first two audio tracks via waveform cross-correlation.
        let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
        let sr = seq.settings.sample_rate.max(1);
        if seq.audio_tracks.len() >= 2
            && let (Some(a), Some(b)) = (seq.audio_tracks[0].items.first(), seq.audio_tracks[1].items.first())
        {
            let provider = s.media.provider(s.project.clone(), s.services.clone());
            let len = (sr as usize * 10).min((a.duration.to_units_floor(sr as i64).max(0)) as usize);
            if let (Some([la, ra]), Some([lb, rb])) = (
                filmcraft_render::audio::clip_signal(a, a.start.to_units_floor(sr as i64), len, sr, &provider),
                filmcraft_render::audio::clip_signal(b, b.start.to_units_floor(sr as i64), len, sr, &provider),
            ) {
                let ma: Vec<f32> = la.iter().zip(&ra).map(|(x, y)| 0.5 * (*x + *y)).collect();
                let mb: Vec<f32> = lb.iter().zip(&rb).map(|(x, y)| 0.5 * (*x + *y)).collect();
                if let Some(res) = find_offset(&ma, &mb, sr, &SyncOptions::default()) {
                    offset_ms = (res.lag as f64 / sr as f64) * 1000.0;
                }
            }
        }
    }

    let delta = Tick((offset_ms * 0.001 * TICKS_PER_SECOND as f64).round() as i64);
    let target_clips = if shift_kind == "audio" { audio_targets(s, p) } else { video_targets(s, p) };
    if target_clips.is_empty() {
        return Err(bad(CMD, "no target clips found for lip-sync adjustment"));
    }

    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let slipped = s.edit("Lip-Sync Correction (/lip-sync)", |pr, _| {
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        let tracks = if shift_kind == "audio" { &mut seq.audio_tracks } else { &mut seq.video_tracks };
        let mut n = 0usize;
        for it in tracks.iter_mut().flat_map(|t| t.items.iter_mut()).filter(|i| target_clips.contains(&i.id)) {
            // Slip source_in without moving `it.start` or `it.duration` (timeline cuts stay locked!).
            it.source_in = (it.source_in + delta).max(Tick::ZERO);
            n += 1;
        }
        Ok(n)
    })?;

    Ok(json!({
        "skill": "/lip-sync",
        "shift": shift_kind,
        "offsetMs": offset_ms,
        "slippedClips": slipped,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo;

    #[test]
    fn smart_actions_clean_up_even_levels_look_transitions_shorts_lipsync() {
        let mut s = Session::default();
        let (proj, seq_id) = demo::demo_project(&s.media);
        s.project = std::sync::Arc::new(proj);
        s.state.active_sequence = Some(seq_id);

        // /clean-up-audio keeps 20% original by default
        let r = s.execute("skills.run", json!({"command": "/clean-up-audio"})).unwrap();
        assert_eq!(r["originalMix"], 20.0);
        assert!(r["clips"].as_u64().unwrap() > 0);

        // /even-levels defaults to -14 LUFS
        let r = s.execute("skills.run", json!({"command": "/even-levels"})).unwrap();
        assert_eq!(r["targetLufs"], -14.0);

        // /color-look synthesizes a .cube LUT and adds it to the project library
        let luts_before = s.project.luts.len();
        let r = s.execute("skills.run", json!({"command": "/color-look warmer and softer"})).unwrap();
        assert_eq!(s.project.luts.len(), luts_before + 1);
        assert!(r["lutRef"].as_str().unwrap().starts_with("lib:"));

        // /brand-style save & apply
        s.execute(
            "skills.brandStyleSave",
            json!({"name": "Podcast Pro", "lookPrompt": "faded film", "transition": "dip_to_black", "voicePreset": "podcast_clean", "targetLufs": -16.0}),
        )
        .unwrap();
        let listed = s.execute("skills.brandStyleList", json!({})).unwrap();
        assert_eq!(listed["brandStyles"].as_array().unwrap().len(), 1);
        let applied = s.execute("skills.run", json!({"command": "/brand-style Podcast Pro"})).unwrap();
        assert_eq!(applied["brandStyle"], "Podcast Pro");

        // /transitions applies consistent transitions
        let r = s.execute("skills.run", json!({"command": "/transitions push"})).unwrap();
        assert_eq!(r["transition"], "push");

        // /lip-sync slips source_in without moving clip start/duration
        let seq = s.active_sequence().unwrap();
        let first_v = seq.video_tracks[0].items[0].clone();
        let r = s.execute("skills.lipSync", json!({"clips": [first_v.id.0], "offsetMs": 40.0, "shift": "video"})).unwrap();
        assert_eq!(r["slippedClips"], 1);
        let after = s.active_sequence().unwrap().video_tracks[0].items[0].clone();
        assert_eq!(after.start, first_v.start, "timeline cut must not move");
        assert_eq!(after.duration, first_v.duration, "clip duration must not move");
        assert!(after.source_in > first_v.source_in, "source_in must slip forward");

        // /vertical-shorts creates a 1080x1920 9:16 sequence
        let r = s.execute("skills.run", json!({"command": "/vertical-shorts My Short"})).unwrap();
        assert_eq!(r["width"], 1080);
        assert_eq!(r["height"], 1920);
        assert_eq!(r["name"], "My Short");
    }
}
