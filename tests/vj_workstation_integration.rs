use filmcraft_engine::{Session, demo};
use serde_json::json;

#[test]
fn vj_workstation_live_mixing_triggers_keying_fx_isf_warp_and_tempo() {
    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);

    // 1. Populate 4x8 Resolume/ArKaos demo deck from project media
    let pop = s.execute("vj.populateDemoDeck", json!({})).unwrap();
    assert_eq!(pop["filledPads"], 32);
    assert_eq!(pop["layers"], 4);

    // 2. Keyboard trigger ("Q" -> Layer 1, Col 0) & Column scene launch
    let kt = s.execute("vj.keyTrigger", json!({"key": "q", "pressed": true})).unwrap();
    assert_eq!(kt["triggered"].as_array().unwrap().len(), 1);
    assert_eq!(s.vj.layers[1].active_col, Some(0));

    let col = s.execute("vj.triggerColumn", json!({"col": 3})).unwrap();
    assert_eq!(col["launchedLayers"], 4);
    assert!(s.vj.layers.iter().all(|l| l.active_col == Some(3)));

    // 3. A/B Crossfader & Layer blend modes / opacity / solo / mute
    s.execute("vj.setCrossfader", json!({"value": 0.0})).unwrap();
    let insp = s.execute("vj.inspect", json!({})).unwrap();
    let eff = insp["effectiveOpacities"].as_array().unwrap();
    // Layer 0 is Bus A (gain 1.0), Layer 1 is Bus B (gain 0.0)
    assert!((eff[0].as_f64().unwrap() - 1.0).abs() < 1e-4);
    assert!(eff[1].as_f64().unwrap().abs() < 1e-4);

    s.execute("vj.setLayer", json!({"layer": 1, "blendMode": "Screen", "bus": "Bypass", "opacity": 0.8})).unwrap();
    assert_eq!(s.vj.layers[1].blend_mode.label(), "Screen");

    // 4. Live ChromaKey & LumaKey
    let ck = s
        .execute("vj.setChromaKey", json!({"layer": 0, "enabled": true, "keyRgb": [0.0, 1.0, 0.0], "similarity": 0.35, "spill": 0.6}))
        .unwrap();
    assert_eq!(ck["chromaKey"]["enabled"], true);

    let lk = s.execute("vj.setLumaKey", json!({"layer": 1, "enabled": true, "minLuma": 0.12, "invert": true})).unwrap();
    assert_eq!(lk["lumaKey"]["enabled"], true);
    assert_eq!(lk["lumaKey"]["invert"], true);

    // 5. Live VJ Augmentation FX & Parameter control
    let fx0 = s.execute("vj.addEffect", json!({"kind": "rgb_split", "params": {"offset_px": 10.0}})).unwrap();
    assert_eq!(fx0["index"], 0);
    s.execute("vj.addEffect", json!({"layer": 0, "kind": "kaleidoscope", "params": {"segments": 8.0}})).unwrap();
    s.execute("vj.setEffectParam", json!({"index": 0, "param": "offset_px", "value": 14.0})).unwrap();
    assert!((s.vj.master_fx[0].params["offset_px"] - 14.0).abs() < 1e-4);

    // 6. Vidvox ISF (.fs) Shader JSON header ingestion
    let isf_src = r#"/*{
        "DESCRIPTION": "Neon Scanline Pulse",
        "ISFVSN": "2",
        "INPUTS": [
            {"NAME": "intensity", "TYPE": "float", "DEFAULT": 0.75, "MIN": 0.0, "MAX": 1.0},
            {"NAME": "invert", "TYPE": "bool", "DEFAULT": false}
        ]
    }*/
    void main() { gl_FragColor = IMG_THIS_PIXEL(inputImage); }"#;
    let isf = s.execute("vj.loadIsf", json!({"layer": 0, "source": isf_src})).unwrap();
    assert_eq!(isf["name"], "Neon Scanline Pulse");
    assert_eq!(isf["inputs"].as_array().unwrap().len(), 2);

    // 7. 4-Corner Projection Mapping Warp
    let warp = s
        .execute(
            "vj.setWarp",
            json!({"layer": 0, "enabled": true, "corners": [[0.05, 0.05], [0.95, 0.02], [0.98, 0.96], [0.02, 0.95]]}),
        )
        .unwrap();
    assert_eq!(warp["warp"]["enabled"], true);

    // 8. Tap Tempo (500 ms interval = 120 BPM) & Audio-Reactive Bands & Blackout
    s.execute("vj.tapTempo", json!({"nowMs": 1000.0})).unwrap();
    let tap = s.execute("vj.tapTempo", json!({"nowMs": 1500.0})).unwrap();
    assert!((tap["bpm"].as_f64().unwrap() - 120.0).abs() < 0.5);

    s.execute("vj.setAudioLevels", json!({"bass": 0.9, "mid": 0.5, "high": 0.3, "beatPulse": 1.0})).unwrap();
    assert!((s.vj.audio_levels.bass - 0.9).abs() < 1e-4);

    s.execute("vj.setMaster", json!({"blackout": true})).unwrap();
    let insp_blk = s.execute("vj.inspect", json!({})).unwrap();
    assert!(insp_blk["effectiveOpacities"].as_array().unwrap().iter().all(|v| v.as_f64().unwrap() == 0.0));

    // 9. 3D SDF Psychedelic Fractal Conductor (prompt -> morph -> linear timeline -> Metal GPU render)
    let fp = s
        .execute("vj.fractalPrompt", json!({"prompt": "gothic chrome tunnel melting into a menger sponge"}))
        .unwrap();
    assert_eq!(fp["fractal"]["enabled"], true);
    let mf = s.execute("vj.morphFractal", json!({"targetWorld": "mandelbox", "morph": 0.6})).unwrap();
    assert_eq!(mf["fractal"]["worldB"], "mandelbox");

    // Linear timeline sdf_fractal effect
    let first_v = s.active_sequence().unwrap().video_tracks[0].items[0].id;
    s.execute("effects.apply", json!({"clips": [first_v.0], "effect": "sdf_fractal"})).unwrap();

    // Render 2 frames with Pass 2 ping-pong feedback on Metal GPU
    let mut gpu = filmcraft_gpu::GpuEngine::probe();
    let scene = filmcraft_gpu::sdf::generate_sdf_from_prompt("gothic chrome tunnel melting into a menger sponge");
    let f0 = gpu.render_sdf_fractal(64, 64, &scene, None);
    let f1 = gpu.render_sdf_fractal(64, 64, &scene, Some(&f0));
    assert_eq!((f1.w, f1.h), (64, 64));
    assert!(f1.px.iter().all(|v| v.is_finite()));
}

#[test]
fn vj_pixel_fx_and_isf_parser_work_end_to_end() {
    use filmcraft_engine::render::image::Image;
    use filmcraft_engine::render::vj_fx::{
        IsfShaderSpec, apply_chroma_key, apply_crt_vhs, apply_edge_glow, apply_kaleidoscope, apply_luma_key, apply_pixelate, apply_quad_warp, apply_rgb_split,
        apply_strobe,
    };

    // Pure green frame -> chromakey turns it transparent
    let mut green = Image::filled(16, 16, [0.0, 1.0, 0.0, 1.0]);
    apply_chroma_key(&mut green, [0.0, 1.0, 0.0], 0.35, 0.1, 0.5);
    assert!(green.get(8, 8)[3] < 0.05, "green screen pixel should key out");

    // Dark frame -> lumakey turns it transparent
    let mut dark = Image::filled(16, 16, [0.02, 0.02, 0.02, 1.0]);
    apply_luma_key(&mut dark, 0.1, 1.0, 0.05, false);
    assert!(dark.get(8, 8)[3] < 0.05, "dark pixel should luma-key out");

    // Live FX processors preserve dimensions & stay finite
    let src = Image::filled(16, 16, [0.8, 0.2, 0.5, 1.0]);
    let split = apply_rgb_split(&src, 3.0, 0.0);
    let crt = apply_crt_vhs(&split, 0.5, 0.2, 1.0);
    let kal = apply_kaleidoscope(&crt, 6, 30.0);
    let pix = apply_pixelate(&kal, 4);
    let glow = apply_edge_glow(&pix, 0.2, [0.0, 1.0, 1.0], 0.6);
    let mut warped = apply_quad_warp(&glow, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    apply_strobe(&mut warped, 0.5, false);
    assert_eq!((warped.w, warped.h), (16, 16));
    assert!(warped.get(8, 8).iter().all(|v| v.is_finite()));

    // Vidvox ISF JSON header parser
    let isf = IsfShaderSpec::parse(
        r#"/*{
            "DESCRIPTION": "CRT Glitch",
            "ISFVSN": "2",
            "CATEGORIES": ["Retro", "Glitch"],
            "INPUTS": [
                {"NAME": "scanlines", "TYPE": "float", "DEFAULT": 0.5, "MIN": 0.0, "MAX": 1.0}
            ]
        }*/
        void main() {}"#,
    )
    .unwrap();
    assert_eq!(isf.description, "CRT Glitch");
    assert_eq!(isf.inputs.len(), 1);
}

#[test]
fn universal_midi_and_osc_mapping_learn_presets_and_udp_roundtrip() {
    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);
    s.execute("vj.populateDemoDeck", json!({})).unwrap();

    // 1. Load 32-key MIDI keyboard preset (Notes 36..67 -> 4x8 clips, CC 1 -> crossfader, CC 74 -> fractal morph)
    let pr = s.execute("control.loadPreset", json!({"preset": "midi_keyboard_32"})).unwrap();
    assert!(pr["mappings"].as_u64().unwrap() >= 40);

    // Note On Ch1 Note 38 (Layer 0, Col 2) triggers clip pad!
    let r = s.execute("control.midiBytes", json!({"bytes": [0x90, 38, 127]})).unwrap();
    assert_eq!(r["matched"], 1);
    assert_eq!(s.vj.layers[0].active_col, Some(2));

    // CC 1 (Mod Wheel) = 64 (~0.504) moves A/B crossfader!
    s.execute("control.midiBytes", json!({"bytes": [0xB0, 1, 127]})).unwrap();
    assert!((s.vj.crossfader - 1.0).abs() < 0.01);

    // CC 74 (Knob) = 64 moves 3D SDF Fractal Morph!
    s.execute("control.midiBytes", json!({"bytes": [0xB0, 74, 64]})).unwrap();
    assert!((s.vj.fractal.morph - 64.0 / 127.0).abs() < 0.02);

    // 2. One-Click MIDI Learn: arm Layer 2 ChromaKey similarity, twist CC 21 -> auto-binds & updates!
    s.execute(
        "control.learnStart",
        json!({"command": "vj.setChromaKey", "params": {"layer": 2, "enabled": true}, "valueKey": "similarity", "min": 0.1, "max": 0.8}),
    )
    .unwrap();
    let learned = s.execute("control.midiBytes", json!({"bytes": [0xB0, 21, 127]})).unwrap();
    assert_eq!(learned["learned"], true);
    assert!(s.vj.layers[2].chroma_key.enabled);
    assert!((s.vj.layers[2].chroma_key.similarity - 0.8).abs() < 0.02);

    // 3. Export & re-import mapping profile JSON
    let exported = s.execute("control.exportMap", json!({})).unwrap();
    let count = exported["mappings"].as_array().unwrap().len();
    s.execute("control.clear", json!({})).unwrap();
    assert_eq!(s.control.mappings.len(), 0);
    let imported = s.execute("control.importMap", exported).unwrap();
    assert_eq!(imported["imported"], count);

    // 4. TouchOSC / Resolume preset + real local UDP OSC 1.0 packet round-trip!
    s.execute("control.loadPreset", json!({"preset": "touchosc_resolume"})).unwrap();
    let osc = s.execute("control.startOsc", json!({"port": 0})).unwrap();
    let port = osc["port"].as_u64().unwrap() as u16;
    let sender = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let pkt = filmcraft_engine::midi_osc::OscMessage::encode_float("/composition/crossfader/phase", 0.25);
    sender.send_to(&pkt, ("127.0.0.1", port)).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let polled = s.execute("control.pollOsc", json!({})).unwrap();
    assert_eq!(polled["processed"], 1);
    assert!((s.vj.crossfader - 0.25).abs() < 0.01);

    // 5. vbash-style OSC Out -> OSC In UDP loopback
    s.execute("control.setOscOut", json!({"addr": format!("127.0.0.1:{port}")})).unwrap();
    s.execute("control.sendOsc", json!({"address": "/composition/crossfader/phase", "value": 0.75})).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    s.execute("control.pollOsc", json!({})).unwrap();
    assert!((s.vj.crossfader - 0.75).abs() < 0.01);
    s.execute("control.stopOsc", json!({})).unwrap();

    // 6. Relative MIDI Encoder (2's-complement endless rotary knob)
    s.execute(
        "control.bind",
        json!({
            "source": {"kind": "midiCc", "channel": null, "cc": 16},
            "target": {"command": "vj.setCrossfader", "params": {}, "valueKey": "value", "min": 0.0, "max": 1.0, "curve": "relativeEncoder", "invert": false}
        }),
    )
    .unwrap();
    let xf_before = s.vj.crossfader;
    s.execute("control.midiBytes", json!({"bytes": [0xB0, 16, 4]})).unwrap(); // +4 ticks
    assert_ne!(s.vj.crossfader, xf_before);

    // 7. 8 Morphing VJ Scenes + BPM-Synced LFO + Performance Mode + linear Rutt-Etra/LZX effects
    s.execute("vj.setCrossfader", json!({"value": 0.0})).unwrap();
    s.execute("vj.storeScene", json!({"slot": 0, "name": "Intro"})).unwrap();
    s.execute("vj.setCrossfader", json!({"value": 1.0})).unwrap();
    s.execute("vj.recallScene", json!({"slot": 0, "morph": 0.5})).unwrap();
    assert!((s.vj.crossfader - 0.5).abs() < 0.02, "50% scene morph should land halfway");

    s.execute("vj.setLfo", json!({"index": 0, "enabled": true, "waveform": "sine", "rateBeats": 4.0, "amount": 0.5, "target": "fractal_morph"})).unwrap();
    s.execute("vj.tickLfo", json!({"timeSec": 0.5})).unwrap();
    s.execute("vj.setMaster", json!({"performanceMode": true})).unwrap();
    assert!(s.vj.performance_mode);

    let first_v = s.active_sequence().unwrap().video_tracks[0].items[0].id;
    for id in ["rutt_etra", "lzx_colorize", "lzx_plasma"] {
        s.execute("effects.apply", json!({"clips": [first_v.0], "effect": id})).unwrap();
    }
}
