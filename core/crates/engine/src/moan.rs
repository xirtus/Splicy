//! Splicy Studio ↔ Moan Audio Integration (`moan.*`).
//!
//! Bridges Splicy Studio with SexOS's Moan DAW & audio restoration engine:
//! - `moan.exportStems`: renders each audio track of the active sequence to WAV stems alongside a
//!   `SXST` v1 manifest (`manifest.sxst`) and `moan_session.json` carrying sample rate, frame
//!   rate, and loudness target (`-14 LUFS` YouTube / `-23 LUFS` Broadcast / custom).
//! - `moan.relinkStems`: imports mastered stems returned from Moan, mutes original tracks as
//!   non-destructive backups, and places the mastered stems aligned to the sequence in one undo
//!   step.
//! - `moan.voiceCleanup`: applies Moan's `VoiceCleanupChain` presets (`podcast_clean`,
//!   `broadcast_voice`, `noisy_room`) directly inside Splicy Studio.

use std::path::Path;

use filmcraft_media::{AudioStreamInfo, MediaInfo, MediaKind};
use filmcraft_project::{ClipId, ItemId, ItemKind, Label, MediaClip, MediaRef, TimeInterpolation, Track, TrackId, TrackItem, TrackKind};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, f64_p, has_seq, str_p};
use crate::{EngineError, Result, Session};

/// 4-byte magic header matching SexOS `apps/splicy/src/stem_roundtrip.rs` (`"SXST"`).
pub const SXST_MAGIC: [u8; 4] = *b"SXST";
pub const SXST_VERSION: u16 = 1;

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal: true, named: crate::commands::NamedKeys::NONE }
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "moan.exportStems",
            "Export Audio Stems to Moan…",
            &["Audio", "Moan"],
            r#"{"dir":str,"target":"youtube"|"broadcast"|"podcast"?,"targetLufs":n?,"truePeakDb":n=-1.0}"#,
            has_seq,
            export_stems,
        ),
        spec(
            "moan.relinkStems",
            "Relink Mastered Moan Stems…",
            &["Audio", "Moan"],
            r#"{"dir":str,"muteOriginals":bool=true}"#,
            has_seq,
            relink_stems,
        ),
        spec(
            "moan.voiceCleanup",
            "Moan Voice Cleanup Preset",
            &["Audio", "Moan"],
            r#"{"clips":[id]?,"preset":"podcast_clean"|"broadcast_voice"|"noisy_room"?,"originalMix":n=20}"#,
            has_seq,
            moan_voice_cleanup,
        ),
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MoanStemEntry {
    pub track_index: usize,
    pub track_name: String,
    pub file: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_frames: u64,
    pub mastered: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MoanSessionManifest {
    pub magic: String,
    pub version: u16,
    pub sequence_name: String,
    pub sample_rate: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub target_lufs: f64,
    pub true_peak_db: f64,
    pub stems: Vec<MoanStemEntry>,
}

/// Encode a minimal `SXST` v1 binary header + JSON payload for SexOS Moan stem interchange.
pub fn encode_sxst_v1(manifest: &MoanSessionManifest) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(manifest).map_err(|e| EngineError::Other(format!("sxst encode: {e}")))?;
    let mut out = Vec::with_capacity(14 + payload.len());
    out.extend_from_slice(&SXST_MAGIC);
    out.extend_from_slice(&SXST_VERSION.to_le_bytes());
    out.extend_from_slice(&manifest.sample_rate.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Write interleaved 16-bit PCM stereo WAV bytes.
fn encode_wav_stereo_i16(left: &[f32], right: &[f32], sample_rate: u32) -> Vec<u8> {
    let n = left.len().min(right.len());
    let data_bytes = (n * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut buf = Vec::with_capacity(44 + n * 4);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&2u16.to_le_bytes()); // stereo
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 4).to_le_bytes()); // byte rate
    buf.extend_from_slice(&4u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..n {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
    }
    buf
}

fn export_stems(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "moan.exportStems";
    let dir_str = str_p(p, "dir").ok_or_else(|| bad(CMD, "need `dir` output directory"))?;
    let target_name = str_p(p, "target").unwrap_or("youtube").to_ascii_lowercase();
    let default_lufs = match target_name.as_str() {
        "broadcast" | "ebu" => -23.0,
        "podcast" => -16.0,
        _ => -14.0,
    };
    let target_lufs = f64_p(p, "targetLufs").unwrap_or(default_lufs).clamp(-30.0, -4.0);
    let true_peak_db = f64_p(p, "truePeakDb").unwrap_or(-1.0).clamp(-6.0, 0.0);

    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let sr = seq.settings.sample_rate.max(1);
    let total_samples = seq.duration().to_units_floor(sr as i64).max(0) as usize;
    let dir = Path::new(dir_str);
    std::fs::create_dir_all(dir).map_err(|e| bad(CMD, format!("create dir {dir_str}: {e}")))?;

    let provider = s.media.provider(s.project.clone(), s.services.clone());
    let mut stems = Vec::new();
    for (ti, track) in seq.audio_tracks.iter().enumerate() {
        if track.items.is_empty() {
            continue;
        }
        let mut mix_l = vec![0.0f32; total_samples];
        let mut mix_r = vec![0.0f32; total_samples];
        for it in &track.items {
            if !it.enabled {
                continue;
            }
            let a0 = it.start.to_units_floor(sr as i64).max(0) as usize;
            let a1 = (it.end().to_units_floor(sr as i64).max(0) as usize).min(total_samples);
            if a1 <= a0 {
                continue;
            }
            let len = a1 - a0;
            if let Some([l, r]) = filmcraft_render::audio::clip_signal(it, a0 as i64, len, sr, &provider) {
                for i in 0..len.min(l.len()).min(r.len()) {
                    mix_l[a0 + i] += l[i];
                    mix_r[a0 + i] += r[i];
                }
            }
        }
        let safe_name: String = track
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let file_name = format!("stem_{:02}_{}.wav", ti + 1, if safe_name.is_empty() { "audio" } else { &safe_name });
        let wav_path = dir.join(&file_name);
        let wav_bytes = encode_wav_stereo_i16(&mix_l, &mix_r, sr);
        std::fs::write(&wav_path, &wav_bytes).map_err(|e| bad(CMD, format!("write {}: {e}", wav_path.display())))?;
        stems.push(MoanStemEntry {
            track_index: ti,
            track_name: track.name.clone(),
            file: file_name,
            sample_rate: sr,
            channels: 2,
            sample_frames: total_samples as u64,
            mastered: false,
        });
    }

    let active_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let seq_name = s.project.item(active_id).map(|i| i.name.clone()).unwrap_or_else(|| "Sequence".into());
    let manifest = MoanSessionManifest {
        magic: "SXST".into(),
        version: SXST_VERSION,
        sequence_name: seq_name,
        sample_rate: sr,
        fps_num: seq.settings.frame_rate.num as u32,
        fps_den: seq.settings.frame_rate.den as u32,
        target_lufs,
        true_peak_db,
        stems: stems.clone(),
    };
    let sxst_bytes = encode_sxst_v1(&manifest)?;
    let sxst_path = dir.join("manifest.sxst");
    std::fs::write(&sxst_path, &sxst_bytes).map_err(|e| bad(CMD, format!("write {}: {e}", sxst_path.display())))?;

    let json_path = dir.join("moan_session.json");
    let json_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| EngineError::Other(e.to_string()))?;
    std::fs::write(&json_path, &json_bytes).map_err(|e| bad(CMD, format!("write {}: {e}", json_path.display())))?;

    Ok(json!({
        "dir": dir_str,
        "manifest": sxst_path.to_string_lossy(),
        "sessionJson": json_path.to_string_lossy(),
        "stems": stems.len(),
        "targetLufs": target_lufs,
        "truePeakDb": true_peak_db,
    }))
}

fn relink_stems(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "moan.relinkStems";
    let dir_str = str_p(p, "dir").ok_or_else(|| bad(CMD, "need `dir` containing moan_session.json"))?;
    let mute_originals = p.get("muteOriginals").and_then(Value::as_bool).unwrap_or(true);
    let dir = Path::new(dir_str);
    let json_path = dir.join("moan_session.json");
    let text = std::fs::read_to_string(&json_path).map_err(|e| bad(CMD, format!("read {}: {e}", json_path.display())))?;
    let manifest: MoanSessionManifest = serde_json::from_str(&text).map_err(|e| bad(CMD, format!("parse manifest: {e}")))?;

    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let relinked = s.edit("Relink Mastered Moan Stems", |pr, _| {
        let mut added_clips = 0usize;
        let mut new_items: Vec<(String, ItemId, Tick)> = Vec::new();
        for stem in &manifest.stems {
            let wav_path = dir.join(&stem.file);
            if !wav_path.exists() {
                continue;
            }
            let dur = Tick::from_seconds_f64(stem.sample_frames as f64 / stem.sample_rate.max(1) as f64).max(Tick(1));
            let clip_name = format!("{} (Moan Master)", stem.track_name);
            let media = MediaClip {
                media: MediaRef::File { path: wav_path.to_string_lossy().to_string() },
                info: MediaInfo {
                    name: clip_name.clone(),
                    kind: MediaKind::AudioOnly,
                    duration: dur,
                    video: None,
                    audio_streams: vec![AudioStreamInfo {
                        sample_rate: stem.sample_rate,
                        channels: stem.channels as u32,
                        codec: "PCM".into(),
                        bits_per_sample: Some(16),
                    }],
                    container: "WAV".into(),
                    start_timecode: None,
                    file_size: std::fs::metadata(&wav_path).ok().map(|m| m.len()),
                },
                interpret: Default::default(),
                mark_in: None,
                mark_out: None,
                markers: Vec::new(),
                offline: false,
                proxy: None,
                identity: None,
            };
            let item_id = pr.add_item(&clip_name, Label::Caribbean, ItemKind::Media(Box::new(media)), None);
            new_items.push((clip_name, item_id, dur));
        }

        let new_track_ids: Vec<(TrackId, ClipId)> = (0..new_items.len()).map(|_| (TrackId(pr.alloc_id()), ClipId(pr.alloc_id()))).collect();
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        if mute_originals {
            for t in &mut seq.audio_tracks {
                t.muted = true;
            }
        }
        let template_item = seq.audio_tracks.iter().flat_map(|t| t.items.iter()).next().cloned();
        for ((name, item_id, dur), (tid, cid)) in new_items.into_iter().zip(new_track_ids) {
            let mut track = Track::new(tid, TrackKind::Audio, name.clone());
            let mut ti = match &template_item {
                Some(base) => {
                    let mut c = base.clone();
                    c.id = cid;
                    c.item = item_id;
                    c.name = name;
                    c.start = Tick::ZERO;
                    c.duration = dur;
                    c.source_in = Tick::ZERO;
                    c.link = None;
                    c.group = None;
                    c.effects.retain(|e| e.def().is_some_and(|d| d.intrinsic));
                    c.essential = None;
                    c
                }
                None => TrackItem {
                    id: cid,
                    item: item_id,
                    name,
                    label: Label::Caribbean,
                    custom_label_color: None,
                    start: Tick::ZERO,
                    duration: dur,
                    source_in: Tick::ZERO,
                    speed: 1.0,
                    reverse: false,
                    enabled: true,
                    link: None,
                    group: None,
                    effects: Vec::new(),
                    markers: Vec::new(),
                    gain_db: 0.0,
                    frame_hold: None,
                    scale_to_frame: false,
                    essential: None,
                    multicam: None,
                    time_interpolation: TimeInterpolation::default(),
                    maintain_pitch: false,
                    hold_filters: false,
                    field_options: None,
                    source_channels: Vec::new(),
                    audio_stream: 0,
                    graphic: None,
                },
            };
            ti.label = Label::Caribbean;
            track.items.push(ti);
            seq.audio_tracks.push(track);
            added_clips += 1;
        }
        Ok(added_clips)
    })?;

    Ok(json!({
        "dir": dir_str,
        "relinkedStems": relinked,
        "originalsMuted": mute_originals,
    }))
}

fn moan_voice_cleanup(s: &mut Session, p: &Value) -> Result<Value> {
    let preset = str_p(p, "preset").unwrap_or("podcast_clean");
    let orig = f64_p(p, "originalMix").unwrap_or(20.0);
    let mut args = json!({"preset": preset, "originalMix": orig});
    if let Some(clips) = p.get("clips") {
        args["clips"] = clips.clone();
    }
    let clean = s.execute("skills.cleanUpAudio", args)?;
    let mut level_args = json!({"platform": if preset == "broadcast_voice" { "broadcast" } else { "youtube" }});
    if let Some(clips) = p.get("clips") {
        level_args["clips"] = clips.clone();
    }
    let levels = s.execute("skills.evenLevels", level_args)?;
    Ok(json!({
        "engine": "moan",
        "preset": preset,
        "cleanup": clean,
        "levels": levels,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo;

    #[test]
    fn moan_export_and_relink_stems_roundtrip() {
        let mut s = Session::default();
        let (proj, seq_id) = demo::demo_project(&s.media);
        s.project = std::sync::Arc::new(proj);
        s.state.active_sequence = Some(seq_id);

        let dir = crate::private_temp_dir().unwrap().join(format!("moan_roundtrip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_s = dir.to_string_lossy().to_string();

        let exported = s.execute("moan.exportStems", json!({"dir": dir_s, "target": "youtube"})).unwrap();
        assert!(exported["stems"].as_u64().unwrap() >= 1);
        assert_eq!(exported["targetLufs"], -14.0);
        assert!(dir.join("manifest.sxst").exists());
        assert!(dir.join("moan_session.json").exists());

        let sxst = std::fs::read(dir.join("manifest.sxst")).unwrap();
        assert_eq!(&sxst[..4], b"SXST");

        let tracks_before = s.active_sequence().unwrap().audio_tracks.len();
        let relinked = s.execute("moan.relinkStems", json!({"dir": dir_s, "muteOriginals": true})).unwrap();
        assert!(relinked["relinkedStems"].as_u64().unwrap() >= 1);
        let seq = s.active_sequence().unwrap();
        assert!(seq.audio_tracks.len() > tracks_before);
        assert!(seq.audio_tracks[0].muted, "original audio track should be muted as non-destructive backup");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
