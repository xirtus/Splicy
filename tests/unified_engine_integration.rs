//! End-to-end integration test for Splicy Studio's unified engine:
//! - Live FFT audio PCM analysis (`vj.feedAudioPcm`) -> Universal Modulation Matrix (`mod.*`) -> VJ Deck
//! - Live Clip Scratch / Loop Transport (`vj.setTransport`, `vj.setLoop`, `vj.scratch`, `vj.advanceTransport`)
//! - Runtime ISF GLSL -> WGSL compilation & GPU execution (`naga` + `wgpu`)
//! - Single-shader fused `EffectGraph` GPU execution
//! - Pure-Rust HAP/BC1 frame decode & GPU upload

use filmcraft_engine::Session;
use filmcraft_gpu::GpuCompositor;
use filmcraft_gpu::hap::{HapCompression, HapFormat, encode_hap_frame};
use filmcraft_gpu::isf_compiler::compile_isf_to_wgsl;
use filmcraft_gpu::shader_graph::{EffectGraph, GraphNode};
use serde_json::json;

#[test]
fn unified_fft_modulation_and_scratch_transport() {
    let mut s = Session::default();

    // 1. Add a modulation route: Audio Bass -> vj.crossfader
    let add = s
        .execute(
            "mod.addRoute",
            json!({
                "id": "bass_to_xfader",
                "source": {"kind": "audioBand", "band": "bass"},
                "targetParam": "vj.crossfader",
                "scale": 1.0,
                "offset": 0.0,
                "min": 0.0,
                "max": 1.0,
                "smoothing": 0.0
            }),
        )
        .expect("mod.addRoute");
    assert_eq!(add["route"]["id"], "bass_to_xfader");

    // 2. Feed a strong 120 Hz bass sine wave via vj.feedAudioPcm
    let sr = 48_000usize;
    let samples: Vec<f32> = (0..2048)
        .map(|i| (2.0 * std::f32::consts::PI * 120.0 * (i as f32) / (sr as f32)).sin() * 0.9)
        .collect();
    let feed = s
        .execute(
            "vj.feedAudioPcm",
            json!({
                "samples": samples,
                "sampleRate": sr,
                "timeSec": 0.5,
                "applyModulation": true
            }),
        )
        .expect("vj.feedAudioPcm");
    let bass = feed["audioLevels"]["bass"].as_f64().unwrap_or(0.0);
    assert!(bass > 0.2, "120 Hz sine must excite bass band, got {bass}");
    assert!(
        s.vj.crossfader > 0.2,
        "ModulationMatrix should drive vj.crossfader from live bass, got {}",
        s.vj.crossfader
    );

    // 3. Modulation JSON round-trip
    let exported = s.execute("mod.exportJson", json!({})).expect("mod.exportJson");
    let json_str = exported["json"].as_str().expect("json string");
    s.execute("mod.clear", json!({})).expect("mod.clear");
    assert!(s.modulation.routes.is_empty());
    s.execute("mod.importJson", json!({"json": json_str})).expect("mod.importJson");
    assert_eq!(s.modulation.routes.len(), 1);

    // 4. Live Clip Scratch / Loop Transport
    s.execute("vj.setLoop", json!({"layer": 0, "loopIn": 0.25, "loopOut": 0.75}))
        .expect("vj.setLoop");
    s.execute("vj.setTransport", json!({"layer": 0, "playMode": "pingPong", "speed": 2.0}))
        .expect("vj.setTransport");
    let adv = s
        .execute("vj.advanceTransport", json!({"layer": 0, "dtSecs": 1.0, "clipDurationSecs": 10.0}))
        .expect("vj.advanceTransport");
    let pos = adv["position"].as_f64().unwrap_or(0.0);
    assert!((0.25..=0.75).contains(&pos), "transport position {pos} should stay within loop");
    let scr = s.execute("vj.scratch", json!({"layer": 0, "position": 0.6})).expect("vj.scratch");
    assert!((scr["position"].as_f64().unwrap_or(0.0) - 0.6).abs() < 1e-6);
}

#[test]
fn unified_gpu_isf_graph_fusion_and_hap() {
    let gpu = GpuCompositor::probe();
    let w = 32u32;
    let h = 32u32;
    let src: Vec<u8> = (0..(w * h))
        .flat_map(|i| [(i % 255) as u8, ((i * 3) % 255) as u8, 180u8, 255u8])
        .collect();

    // 1. Single-shader fused EffectGraph (3 nodes -> 1 WGSL dispatch)
    let mut graph = EffectGraph::new();
    graph.push(GraphNode::Grade { exposure: 0.1, contrast: 1.15, saturation: 1.2 });
    graph.push(GraphNode::RgbSplit { amount: 2.0 });
    graph.push(GraphNode::LzxColorize { hue_shift: 0.25, saturation: 1.1 });
    let wgsl = graph.compile_wgsl();
    assert!(wgsl.contains("@compute"), "EffectGraph should emit a fused WGSL compute shader");
    let out = gpu
        .execute_effect_graph(&src, w, h, 1.0, &graph)
        .expect("execute_effect_graph on GPU");
    assert_eq!(out.len(), (w * h * 4) as usize);

    // 2. Runtime ISF GLSL -> WGSL compilation & GPU render
    let isf_src = r#"/*{
        "DESCRIPTION": "Solid pulse test",
        "INPUTS": [{"NAME": "gain", "TYPE": "float", "DEFAULT": 0.8}]
    }*/
    void main() {
        gl_FragColor = vec4(gain, 0.25, 0.75, 1.0);
    }"#;
    let compiled = compile_isf_to_wgsl(isf_src).expect("compile_isf_to_wgsl");
    let isf_out = gpu
        .render_isf_shader(&compiled, None, w, h, 0.5, &[])
        .expect("render_isf_shader on GPU");
    assert_eq!(isf_out.len(), (w * h * 4) as usize);
    assert!(isf_out[0] > 180, "ISF red channel should reflect gain=0.8, got {}", isf_out[0]);

    // 3. Pure-Rust HAP BC1 frame encode -> GPU upload
    let mut bc1 = vec![0u8; 64 * 8];
    for block in bc1.chunks_exact_mut(8) {
        // Pure red RGB565 = 0xF800
        block[0] = 0x00;
        block[1] = 0xF8;
        block[2] = 0x00;
        block[3] = 0xF8;
    }
    let hap_bytes = encode_hap_frame(HapFormat::Hap1Bc1, HapCompression::None, &bc1);
    let hap_rgba = gpu
        .upload_hap_frame_to_rgba(&hap_bytes, w, h)
        .expect("upload_hap_frame_to_rgba");
    assert_eq!(hap_rgba.len(), (w * h * 4) as usize);
    assert!(hap_rgba[0] > 200, "HAP BC1 red channel should decode bright red, got {}", hap_rgba[0]);
}

#[test]
fn vj_nle_smart_actions_and_live_take_to_timeline() {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).expect("openDemoProject");

    // 1. /vj-build-set: populates deck, 8 scenes, LFOs, modulation routes
    let set = s
        .execute("skills.run", json!({"command": "/vj-build-set", "params": {"bpm": 132, "style": "psychedelic"}}))
        .expect("/vj-build-set");
    assert_eq!(set["scenesStored"], 8);
    assert!((s.vj.bpm - 132.0).abs() < 0.01);

    // 2. /vj-vibe-look: generates LUT + master FX + 3D SDF fractal + BrandStyle
    let vibe = s
        .execute(
            "skills.run",
            json!({"command": "/vj-vibe-look", "params": {"prompt": "cyberpunk neon Tokyo VHS cathedral", "saveBrandStyle": "Tokyo Live"}}),
        )
        .expect("/vj-vibe-look");
    assert!(vibe["lutRef"].as_str().is_some());
    assert!(s.vj.fractal.enabled);

    // 3. /vj-audio-react with keyframe baking + /vj-stem-reactive
    let react = s
        .execute(
            "skills.run",
            json!({"command": "/vj-audio-react", "params": {"preset": "club", "bakeKeyframes": true}}),
        )
        .expect("/vj-audio-react");
    assert!(react["keyframes"].as_array().is_some_and(|a| !a.is_empty()));

    let stems = s
        .execute("skills.run", json!({"command": "/vj-stem-reactive", "params": {}}))
        .expect("/vj-stem-reactive");
    assert_eq!(stems["stemRouting"].as_object().map(|m| m.len()), Some(4));

    // 4. Record a live VJ take and bake straight into a multi-track NLE timeline
    s.execute("vj.startTake", json!({"startSec": 0.0})).expect("vj.startTake");
    s.execute("vj.recordTakeEvent", json!({"timeSec": 0.0, "kind": "triggerClip", "layer": 0, "col": 0, "value": 1.0, "label": "Intro"}))
        .expect("recordTakeEvent 1");
    s.execute("vj.recordTakeEvent", json!({"timeSec": 4.0, "kind": "crossfader", "value": 0.75, "label": "Drop Sweep"}))
        .expect("recordTakeEvent 2");
    s.execute("vj.recordTakeEvent", json!({"timeSec": 8.0, "kind": "recallScene", "value": 2.0, "label": "Drop Scene"}))
        .expect("recordTakeEvent 3");
    s.execute("vj.stopTake", json!({})).expect("vj.stopTake");

    let baked = s
        .execute("skills.run", json!({"command": "/vj-record-to-timeline", "params": {"name": "Club Set Live", "durationSec": 16}}))
        .expect("/vj-record-to-timeline");
    assert!(baked["clipsPlaced"].as_u64().unwrap_or(0) >= 1);

    // 5. /vj-auto-shorts: 9:16 vertical short (1080x1920) with -14 LUFS normalizer
    let short = s
        .execute("skills.run", json!({"command": "/vj-auto-shorts", "params": {"name": "Club Drop Short", "durationSec": 12, "targetLufs": -14}}))
        .expect("/vj-auto-shorts");
    assert_eq!(short["width"], 1080);
    assert_eq!(short["height"], 1920);
}

#[test]
fn streamtube_url_import_trim_transcript_sponsorblock_vj_pad_and_sync() {
    use filmcraft_engine::streamtube::{parse_playlist_id, parse_srt_to_words, parse_youtube_id};

    // 1. URL / playlist / SRT parsers
    assert_eq!(parse_youtube_id("https://www.youtube.com/watch?v=aqz-KE-bpKQ&t=12s").as_deref(), Some("aqz-KE-bpKQ"));
    assert_eq!(parse_youtube_id("https://youtu.be/dQw4w9WgXcQ").as_deref(), Some("dQw4w9WgXcQ"));
    assert_eq!(parse_youtube_id("https://youtube.com/shorts/abcdefghijk").as_deref(), Some("abcdefghijk"));
    assert_eq!(parse_playlist_id("https://www.youtube.com/watch?v=aqz-KE-bpKQ&list=PL1234567890").as_deref(), Some("PL1234567890"));
    let srt = "1\n00:00:01,000 --> 00:00:03,000\nHello Splicy VJ\n\n2\n00:00:03,500 --> 00:00:05,000\nDrop the bass\n";
    let words = parse_srt_to_words(srt);
    assert_eq!(words.len(), 6);

    // 2. Create a dummy local media file in a temp directory
    let tmp = std::env::temp_dir().join(format!("splicy-st-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let media_file = tmp.join("aqz-KE-bpKQ.mp4");
    std::fs::write(&media_file, b"dummy mp4 payload").expect("write dummy media");

    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).expect("openDemoProject");

    // 3. /import-url with trim (inSec..outSec), timeline placement, SRT transcript & SponsorBlock markers
    let imp = s
        .execute(
            "skills.run",
            json!({
                "command": "/import-url",
                "params": {
                    "url": "https://www.youtube.com/watch?v=aqz-KE-bpKQ",
                    "localPath": media_file.to_string_lossy(),
                    "title": "Big Buck Bunny Clip",
                    "inSec": 5.0,
                    "outSec": 20.0,
                    "addToTimeline": true,
                    "srt": srt,
                    "sponsorSegments": [[0.0, 4.0, "intro"], [12.0, 15.0, "sponsor"]]
                }
            }),
        )
        .expect("/import-url");
    assert_eq!(imp["videoId"], "aqz-KE-bpKQ");
    assert_eq!(imp["addedToTimeline"], true);
    assert_eq!(imp["captionWords"], 6);
    assert_eq!(imp["sponsorMarkers"], 2);

    // 4. /vj-import-url directly onto VJ Layer 0, Col 2 with loop points
    let vj_imp = s
        .execute(
            "skills.run",
            json!({
                "command": "/vj-import-url",
                "params": {
                    "url": "https://youtu.be/dQw4w9WgXcQ",
                    "localPath": media_file.to_string_lossy(),
                    "vjLayer": 0,
                    "vjCol": 2,
                    "inSec": 2.0,
                    "outSec": 8.0
                }
            }),
        )
        .expect("/vj-import-url");
    assert_eq!(vj_imp["videoId"], "dQw4w9WgXcQ");
    assert!(s.vj.layers[0].clips[2].is_some());

    // 5. streamtube.syncLibrary auto-imports a new file + sibling .srt from a folder
    let sync_dir = tmp.join("sync");
    let _ = std::fs::create_dir_all(&sync_dir);
    std::fs::write(sync_dir.join("synced_clip.mp4"), b"dummy mp4").expect("write synced mp4");
    std::fs::write(sync_dir.join("synced_clip.srt"), srt).expect("write synced srt");
    let synced = s
        .execute("streamtube.syncLibrary", json!({"dir": sync_dir.to_string_lossy()}))
        .expect("streamtube.syncLibrary");
    assert_eq!(synced["synced"], 1);

    let status = s.execute("streamtube.status", json!({})).expect("streamtube.status");
    assert_eq!(status["imported"].as_array().map(|a| a.len()), Some(3));

    let _ = std::fs::remove_dir_all(&tmp);
}
