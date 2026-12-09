use filmcraft_engine::{Session, demo};
use serde_json::json;

#[test]
fn splicy_smart_actions_end_to_end() {
    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);

    // 1. skills.list advertises all Splicy Smart Actions
    let listed = s.execute("skills.list", json!({})).unwrap();
    let skills = listed["skills"].as_array().unwrap();
    assert!(skills.len() >= 10, "expected >= 10 skills, got {}", skills.len());

    // 2. /clean-up-audio keeps 20% original by default and attaches voice_cleanup effect
    let r = s.execute("skills.run", json!({"command": "/clean-up-audio"})).unwrap();
    assert_eq!(r["originalMix"], 20.0);
    assert!(r["clips"].as_u64().unwrap() >= 1);

    // 3. /even-levels targets -14 LUFS by default and attaches normalizer effect
    let r = s.execute("skills.run", json!({"command": "/even-levels"})).unwrap();
    assert_eq!(r["targetLufs"], -14.0);
    let r_cast = s.execute("skills.run", json!({"command": "/even-levels podcast"})).unwrap();
    assert_eq!(r_cast["targetLufs"], -16.0);

    // 4. /duck-music tags dialogue vs music and generates ducking keyframes
    let r = s.execute("skills.run", json!({"command": "/duck-music"})).unwrap();
    assert!(r["musicClips"].as_u64().unwrap() >= 1);

    // 5. /color-look synthesizes a .cube LUT and attaches it to video clips
    let luts_before = s.project.luts.len();
    let r = s.execute("skills.run", json!({"command": "/color-look warmer and softer"})).unwrap();
    assert_eq!(s.project.luts.len(), luts_before + 1);
    assert!(r["lutRef"].as_str().unwrap().starts_with("lib:"));
    assert!(s.active_sequence().unwrap().settings.color.auto_tone_map);

    // 6. Eyedropper white balance (lumetri.whiteBalanceSample)
    let first_v_id = s.active_sequence().unwrap().video_tracks[0].items[0].id;
    let wb = s.execute("lumetri.whiteBalanceSample", json!({"clip": first_v_id.0, "rgb": [0.4, 0.5, 0.7]})).unwrap();
    assert!(wb["temperature"].as_f64().unwrap() > 10.0);

    // 7. Reusable Brand Styles: save, list, apply
    s.execute(
        "skills.brandStyleSave",
        json!({
            "name": "Creator Brand",
            "lookPrompt": "faded film",
            "transition": "dip_to_black",
            "transitionSec": 0.4,
            "voicePreset": "podcast_clean",
            "originalMix": 18.0,
            "targetLufs": -14.0,
        }),
    )
    .unwrap();
    let styles = s.execute("skills.brandStyleList", json!({})).unwrap();
    assert_eq!(styles["brandStyles"].as_array().unwrap().len(), 1);
    let applied = s.execute("skills.run", json!({"command": "/brand-style Creator Brand"})).unwrap();
    assert_eq!(applied["brandStyle"], "Creator Brand");

    // 8. /transitions applies consistent transitions across cuts
    let tx = s.execute("skills.run", json!({"command": "/transitions push"})).unwrap();
    assert_eq!(tx["transition"], "push");

    // 9. /lip-sync slips source_in without moving timeline cut points
    let before = s.active_sequence().unwrap().video_tracks[0].items[0].clone();
    let ls = s.execute("skills.lipSync", json!({"clips": [before.id.0], "offsetMs": 50.0, "shift": "video"})).unwrap();
    assert_eq!(ls["slippedClips"], 1);
    let after = s.active_sequence().unwrap().video_tracks[0].items[0].clone();
    assert_eq!(after.start, before.start);
    assert_eq!(after.duration, before.duration);
    assert!(after.source_in > before.source_in);

    // 10. /auto-multicam runs across multiple audio tracks and emits camera switch markers
    let mc = s.execute("skills.run", json!({"command": "/auto-multicam"})).unwrap();
    assert!(mc["cameras"].as_u64().unwrap() >= 2);
    assert!(!mc["switches"].as_array().unwrap().is_empty());

    // 11. /beat-cut places beat markers (using BPM grid for ambient demo track)
    let bc = s.execute("skills.beatCut", json!({"bpm": 120.0, "everyNBeats": 2, "addMarkers": true})).unwrap();
    assert_eq!(bc["bpm"], 120.0);
    assert!(bc["beats"].as_u64().unwrap() >= 4);

    // 12. 15-band Graphic EQ can be applied directly via effects.apply
    let first_a_id = s.active_sequence().unwrap().audio_tracks[0].items[0].id;
    s.execute("effects.apply", json!({"clips": [first_a_id.0], "effect": "graphic_eq_15"})).unwrap();

    // 13. /vertical-shorts creates a 9:16 1080x1920 sequence with smart scale-to-fill reframe
    let vs = s.execute("skills.run", json!({"command": "/vertical-shorts Promo Short"})).unwrap();
    assert_eq!(vs["width"], 1080);
    assert_eq!(vs["height"], 1920);
    assert_eq!(vs["name"], "Promo Short");
    assert!(vs["reframeScalePct"].as_f64().unwrap() > 150.0);
}

#[test]
fn moan_stem_roundtrip_and_voice_cleanup() {
    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);

    // Moan voice cleanup preset
    let vc = s.execute("moan.voiceCleanup", json!({"preset": "podcast_clean", "originalMix": 20.0})).unwrap();
    assert_eq!(vc["engine"], "moan");
    assert_eq!(vc["preset"], "podcast_clean");

    // Export stems to SXST v1 + WAV + JSON
    let dir = filmcraft_engine::private_temp_dir().unwrap().join(format!("splicy_moan_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dir_s = dir.to_string_lossy().to_string();

    let exported = s.execute("moan.exportStems", json!({"dir": dir_s, "target": "youtube"})).unwrap();
    assert!(exported["stems"].as_u64().unwrap() >= 1);
    assert_eq!(exported["targetLufs"], -14.0);
    let sxst = std::fs::read(dir.join("manifest.sxst")).unwrap();
    assert_eq!(&sxst[..4], b"SXST");

    // Relink mastered stems non-destructively (muting originals as backup)
    let tracks_before = s.active_sequence().unwrap().audio_tracks.len();
    let relinked = s.execute("moan.relinkStems", json!({"dir": dir_s, "muteOriginals": true})).unwrap();
    assert!(relinked["relinkedStems"].as_u64().unwrap() >= 1);
    let seq = s.active_sequence().unwrap();
    assert!(seq.audio_tracks.len() > tracks_before);
    assert!(seq.audio_tracks[0].muted);

    let _ = std::fs::remove_dir_all(&dir);
}
