//! End-to-end black-box acceptance & regression suite for R1–R4:
//! - R1: Video Interlacing (`video_interlace`) & Line/Sync Disruptions (`line_sync_disrupt`)
//! - R2: 4-Pass Physical Analog Composite Signal Pipeline (`analog_composite`, NTSC 3.58 / PAL 4.43)
//! - R3: Digital Databending (`pixel_sort`, `address_scramble`, `datamosh`) & FFT Audio Modulation
//! - R4: Splicy Studio NLE/VJ/Smart-Action/MCP surfaces + Desktop `wgpu` & SexOS SASOS zero-copy pipeline
//!
//! Includes `#[ignore]` empirical 720p / 1080p / 4K CPU vs GPU + SexOS DMA ring microbenchmark.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use filmcraft_engine::modulation::{ModAudioBand, ModContext, ModRoute, ModSource, ModulationMatrix, apply_to_vj};
use filmcraft_engine::project::{EffectInstance, Param, SequenceSettings, find_effect};
use filmcraft_engine::render::effects::FxCtx;
use filmcraft_engine::render::image::Image;
use filmcraft_engine::render::vfx;
use filmcraft_engine::render::vfx::glitch::{
    self, AddressScrambleConfig, AnalogStandard, CompositeSignalConfig, DatamoshConfig, FeedbackRescanConfig, FieldOrder, InterlaceMode,
    LineSyncDisruptConfig, PixelSortConfig, PixelSortDirection, PixelSortKey, VideoInterlaceConfig,
};
use filmcraft_engine::time::{Tick, TICKS_PER_SECOND};
use filmcraft_engine::{Session, demo};
use filmcraft_gpu::sexos_gpu::{
    AnalogChainSlots, DmaLoanState, DmaRingError, FramePixelFormat, MediaPayloadKind, MediaRingEntry, MediaRingError, PacketDecodeError,
    PacingVerdict, RtCadence, SEXGPU_PACKET_BYTES, SexDmaFrameRing, SexGpuComputePacket, SexGpuTarget, SexMediaRing, SexRtPacer,
};
use filmcraft_gpu::shader_graph::{EffectGraph, GraphNode};
use filmcraft_gpu::{CompositeSignalParams, GpuBackendKind, GpuCompositor, GpuEngine, GpuOp};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn srgb_to_linear_scalar(c: f32) -> f32 {
    let v = c.clamp(0.0, 1.0);
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb_scalar(c: f32) -> f32 {
    let v = c.max(0.0);
    if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

fn make_test_frame(w: usize, h: usize, phase: usize) -> Image {
    let mut img = Image::new(w, h);
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let p = phase as f32 * 0.65;
    for y in 0..h {
        let v = y as f32 / hf;
        for x in 0..w {
            let u = x as f32 / wf;
            let bar = if ((x + phase * 5) / 8) % 2 == 0 { 0.88 } else { 0.12 };
            let wave_r = 0.5 + 0.42 * (u * 12.0 + v * 4.0 + p).sin();
            let wave_g = 0.5 + 0.38 * (v * 9.0 - u * 5.0 + p * 0.7).cos();
            let r = srgb_to_linear_scalar((0.6 * wave_r + 0.4 * bar).clamp(0.0, 1.0));
            let g = srgb_to_linear_scalar((0.65 * wave_g + 0.35 * (1.0 - bar)).clamp(0.0, 1.0));
            let b = srgb_to_linear_scalar(bar);
            let i = (y * w + x) * 4;
            img.px[i] = r;
            img.px[i + 1] = g;
            img.px[i + 2] = b;
            img.px[i + 3] = 1.0;
        }
    }
    img
}

fn assert_image_valid(img: &Image, w: usize, h: usize, label: &str) {
    assert_eq!((img.w, img.h), (w, h), "{label}: dimensions mismatch");
    assert!(img.px.iter().all(|v| v.is_finite()), "{label}: non-finite pixel detected");
    for (idx, px) in img.px.chunks_exact(4).enumerate() {
        assert!((0.0..=1.0).contains(&px[3]), "{label}: alpha out of [0,1] at px {idx}: {}", px[3]);
    }
}

fn max_abs_diff(a: &Image, b: &Image) -> f32 {
    assert_eq!((a.w, a.h), (b.w, b.h));
    a.px.iter().zip(&b.px).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn default_effect_instance(id: &str) -> EffectInstance {
    let def = find_effect(id).unwrap_or_else(|| panic!("missing effect definition `{id}`"));
    let mut params = BTreeMap::new();
    for pd in &def.params {
        params.insert(pd.id.to_string(), Param::new(pd.default.clone()));
    }
    EffectInstance {
        effect: id.into(),
        enabled: true,
        essential: false,
        post_fader: false,
        params,
        masks: Vec::new(),
        layer: None,
    }
}

fn test_fx_ctx(seconds: f64) -> FxCtx<'static> {
    FxCtx {
        t: Tick::from_seconds_f64(seconds),
        px_scale: 1.0,
        mask_scale: 1.0,
        seconds,
        timecode: "00:00:01:00",
        clip_name: "TestClip",
        project: None,
        env: None,
        frame_rate: 30.0,
        working: SequenceSettings::default().color.working,
    }
}

fn synth_sine_pcm(freq_hz: f32, amp: f32, sr: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (std::f32::consts::TAU * freq_hz * (i as f32) / (sr as f32)).sin() * amp)
        .collect()
}

// ---------------------------------------------------------------------------
// R1: Video Interlacing & Line/Sync Disruptions
// ---------------------------------------------------------------------------

#[test]
fn r1_interlacing_scanline_provenance_modes_and_nle_dispatch() {
    let (w, h) = (64, 48);
    let frame_a = Image::filled(w, h, [0.9, 0.1, 0.1, 1.0]);
    let frame_b = Image::filled(w, h, [0.1, 0.2, 0.9, 1.0]);

    // 1. Mix = 0.0 -> strict identity pass-through
    let mut pass = frame_a.clone();
    glitch::apply_video_interlace(
        &mut pass,
        Some(&frame_b),
        &VideoInterlaceConfig { mix: 0.0, ..Default::default() },
        0,
    );
    assert!(max_abs_diff(&frame_a, &pass) < 1e-6, "zero mix must be identity");

    // 2. FieldWeave TopFirst vs BottomFirst with line_height = 2
    let mut top_first = frame_a.clone();
    let cfg_tff = VideoInterlaceConfig {
        mode: InterlaceMode::FieldWeave,
        field_order: FieldOrder::TopFirst,
        line_height: 2,
        comb_amount: 0.0,
        scanline_skip_prob: 0.0,
        time_sec: 0.0,
        mix: 1.0,
    };
    glitch::apply_video_interlace(&mut top_first, Some(&frame_b), &cfg_tff, 0);
    assert_image_valid(&top_first, w, h, "FieldWeave TopFirst");
    for y in 0..h {
        let band_odd = (y / 2) % 2 == 1;
        let expected = if band_odd { frame_b.get(10, y) } else { frame_a.get(10, y) };
        let got = top_first.get(10, y);
        assert!((got[0] - expected[0]).abs() < 1e-5 && (got[2] - expected[2]).abs() < 1e-5, "TFF mismatch at row {y}");
    }

    let mut bot_first = frame_a.clone();
    let cfg_bff = VideoInterlaceConfig { field_order: FieldOrder::BottomFirst, ..cfg_tff };
    glitch::apply_video_interlace(&mut bot_first, Some(&frame_b), &cfg_bff, 0);
    for y in 0..h {
        let band_odd = (y / 2) % 2 == 1;
        let expected = if band_odd { frame_a.get(10, y) } else { frame_b.get(10, y) };
        let got = bot_first.get(10, y);
        assert!((got[0] - expected[0]).abs() < 1e-5 && (got[2] - expected[2]).abs() < 1e-5, "BFF mismatch at row {y}");
    }

    // 3. OddEvenInterleave alternates field ownership across frame_idx parity
    let cfg_interleave = VideoInterlaceConfig { mode: InterlaceMode::OddEvenInterleave, ..cfg_tff };
    let mut f0 = frame_a.clone();
    let mut f1 = frame_a.clone();
    glitch::apply_video_interlace(&mut f0, Some(&frame_b), &cfg_interleave, 0);
    glitch::apply_video_interlace(&mut f1, Some(&frame_b), &cfg_interleave, 1);
    assert!(max_abs_diff(&f0, &f1) > 0.5, "OddEvenInterleave must flip fields between even/odd frames");

    // 4. CombEnhance produces distinct comb teeth on differing textured inputs
    let tex_a = make_test_frame(w, h, 0);
    let tex_b = make_test_frame(w, h, 3);
    let mut weave = tex_a.clone();
    let mut comb = tex_a.clone();
    glitch::apply_video_interlace(&mut weave, Some(&tex_b), &VideoInterlaceConfig { comb_amount: 0.0, ..cfg_tff }, 0);
    glitch::apply_video_interlace(
        &mut comb,
        Some(&tex_b),
        &VideoInterlaceConfig { mode: InterlaceMode::CombEnhance, comb_amount: 0.9, ..cfg_tff },
        0,
    );
    assert_image_valid(&comb, w, h, "CombEnhance");
    assert!(max_abs_diff(&weave, &comb) > 1e-2, "CombEnhance should introduce horizontal comb teeth on moving textures");

    // 5. ScanlineSkip blanks dropped scanlines while preserving alpha
    let mut skipped = frame_a.clone();
    glitch::apply_video_interlace(
        &mut skipped,
        Some(&frame_b),
        &VideoInterlaceConfig {
            mode: InterlaceMode::ScanlineSkip,
            scanline_skip_prob: 1.0,
            ..cfg_tff
        },
        0,
    );
    assert_image_valid(&skipped, w, h, "ScanlineSkip");
    assert!(skipped.get(8, 1)[0] < 1e-5 && (skipped.get(8, 1)[3] - 1.0).abs() < 1e-5);

    // 6. NLE vfx::apply + Session::render_program_at (ItemEnv track + temporal frame dispatch)
    assert!(vfx::is_temporal("video_interlace"));
    let mut nle_img = tex_a.clone();
    let inst = default_effect_instance("video_interlace");
    assert!(vfx::apply(&mut nle_img, &inst, &test_fx_ctx(0.5)));
    assert_image_valid(&nle_img, w, h, "vfx::apply video_interlace");

    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = Arc::new(proj);
    s.state.active_sequence = Some(seq_id);
    let t = Tick(2 * TICKS_PER_SECOND + TICKS_PER_SECOND / 2);
    let baseline = s.render_program_at(0.1, t).expect("baseline sequence render");
    let first_clip = s.active_sequence().unwrap().video_tracks[0].items[0].id;
    let apply_v1 = s.execute("effects.apply", json!({"clips": [first_clip.0], "effect": "video_interlace"})).unwrap();
    let v1_idx = apply_v1["applied"][0]["index"].as_u64().unwrap();
    s.execute("effects.setParam", json!({"clip": first_clip.0, "effect": v1_idx, "param": "temporal_offset_frames", "value": 4.0})).unwrap();
    s.execute("effects.setParam", json!({"clip": first_clip.0, "effect": v1_idx, "param": "comb_amount", "value": 0.9})).unwrap();
    s.execute("effects.setParam", json!({"clip": first_clip.0, "effect": v1_idx, "param": "scanline_skip_prob", "value": 0.25})).unwrap();
    let interlaced_render = s.render_program_at(0.1, t).expect("interlaced sequence render");
    assert_image_valid(&interlaced_render, baseline.w, baseline.h, "NLE render_sequence video_interlace");
    assert!(
        max_abs_diff(&baseline, &interlaced_render) > 1e-3,
        "NLE timeline video_interlace must visibly modify rendered sequence frame"
    );

    // Also exercise multi-stream second_track = Video 1 (Choice(1)) when V2 clip exists
    if let Some(v2_clip) = s.active_sequence().unwrap().video_tracks.get(1).and_then(|tr| tr.items.first()).map(|it| it.id) {
        let t_v2 = s.active_sequence().unwrap().video_tracks[1].items[0].start + Tick(TICKS_PER_SECOND);
        let base_v2 = s.render_program_at(0.1, t_v2).expect("v2 baseline");
        let apply_v2 = s.execute("effects.apply", json!({"clips": [v2_clip.0], "effect": "video_interlace"})).unwrap();
        let idx = apply_v2["applied"][0]["index"].as_u64().unwrap();
        s.execute("effects.setParam", json!({"clip": v2_clip.0, "effect": idx, "param": "second_track", "value": 1})).unwrap();
        let dual_render = s.render_program_at(0.1, t_v2).expect("v2 dual-track render");
        assert_image_valid(&dual_render, base_v2.w, base_v2.h, "NLE second_track video_interlace");
        assert!(max_abs_diff(&base_v2, &dual_render) > 1e-3);
    }
}

#[test]
fn r1_bug1_video_interlace_comb_enhance_cpu_vs_gpu_parity() {
    let mut gpu = GpuEngine::probe();
    for (w, h) in [(128usize, 96usize), (17usize, 13usize)] {
        let src_a = make_test_frame(w, h, 0);
        let src_b = make_test_frame(w, h, 3);

        let cfg_comb = VideoInterlaceConfig {
            mode: InterlaceMode::CombEnhance,
            field_order: FieldOrder::TopFirst,
            line_height: 2,
            comb_amount: 0.75,
            scanline_skip_prob: 0.0,
            time_sec: 0.35,
            mix: 1.0,
        };
        let cfg_weave = VideoInterlaceConfig { mode: InterlaceMode::FieldWeave, ..cfg_comb };

        let mut cpu_comb = src_a.clone();
        glitch::apply_video_interlace(&mut cpu_comb, Some(&src_b), &cfg_comb, 0);
        let mut cpu_weave = src_a.clone();
        glitch::apply_video_interlace(&mut cpu_weave, Some(&src_b), &cfg_weave, 0);

        let gpu_comb = gpu.run(
            &src_a,
            Some(&src_b),
            GpuOp::VideoInterlace {
                mode: 2,
                top_first: true,
                line_height: 2,
                comb_amount: 0.75,
                scanline_skip_prob: 0.0,
                time_sec: 0.35,
                mix: 1.0,
            },
        );
        let gpu_weave = gpu.run(
            &src_a,
            Some(&src_b),
            GpuOp::VideoInterlace {
                mode: 0,
                top_first: true,
                line_height: 2,
                comb_amount: 0.75,
                scanline_skip_prob: 0.0,
                time_sec: 0.35,
                mix: 1.0,
            },
        );

        assert_image_valid(&cpu_comb, w, h, "CPU CombEnhance");
        assert_image_valid(&gpu_comb, w, h, "GPU CombEnhance");

        let parity_err = max_abs_diff(&cpu_comb, &gpu_comb);
        assert!(
            parity_err <= 1e-4,
            "BUG-1 regression ({w}x{h}): CombEnhance CPU vs GPU max_abs_diff={parity_err} > 1e-4"
        );
        assert!(
            max_abs_diff(&cpu_comb, &cpu_weave) > 1e-2,
            "CPU CombEnhance ({w}x{h}) must differ from FieldWeave"
        );
        assert!(
            max_abs_diff(&gpu_comb, &gpu_weave) > 1e-2,
            "GPU CombEnhance ({w}x{h}) must differ from FieldWeave"
        );
    }
}

#[test]
fn r1_line_sync_disrupt_identity_geometry_and_bitcrush() {
    let (w, h) = (64, 48);
    let orig = make_test_frame(w, h, 0);

    // 1. Neutral config -> exact identity pass-through
    let neutral = LineSyncDisruptConfig {
        hsync_tear: 0.0,
        hsync_shear: 0.0,
        vsync_roll: 0.0,
        frame_collapse: 0.0,
        bit_crush_bits: 8,
        posterize_levels: 64,
        time_sec: 0.0,
        seed: 1337,
    };
    let mut id_out = orig.clone();
    glitch::apply_line_sync_disrupt(&mut id_out, &neutral);
    assert!(max_abs_diff(&orig, &id_out) < 1e-6, "zeroed line_sync_disrupt must be identity");

    // 2. Parameter-responsive checks for every control
    let mut tear = orig.clone();
    glitch::apply_line_sync_disrupt(&mut tear, &LineSyncDisruptConfig { hsync_tear: 0.85, time_sec: 0.5, ..neutral });
    assert_image_valid(&tear, w, h, "hsync_tear");
    assert!(max_abs_diff(&orig, &tear) > 1e-2);

    // Determinism check
    let mut tear2 = orig.clone();
    glitch::apply_line_sync_disrupt(&mut tear2, &LineSyncDisruptConfig { hsync_tear: 0.85, time_sec: 0.5, ..neutral });
    assert!(max_abs_diff(&tear, &tear2) < 1e-6, "hsync_tear must be deterministic");

    let mut shear = orig.clone();
    glitch::apply_line_sync_disrupt(&mut shear, &LineSyncDisruptConfig { hsync_shear: 0.65, time_sec: 0.4, ..neutral });
    assert_image_valid(&shear, w, h, "hsync_shear");
    assert!(max_abs_diff(&orig, &shear) > 1e-2);

    let mut roll = orig.clone();
    glitch::apply_line_sync_disrupt(&mut roll, &LineSyncDisruptConfig { vsync_roll: 0.5, time_sec: 0.5, ..neutral });
    assert_image_valid(&roll, w, h, "vsync_roll");
    assert!(max_abs_diff(&orig, &roll) > 1e-2);

    let mut collapse = orig.clone();
    glitch::apply_line_sync_disrupt(&mut collapse, &LineSyncDisruptConfig { frame_collapse: 0.7, ..neutral });
    assert_image_valid(&collapse, w, h, "frame_collapse");
    assert!(max_abs_diff(&orig, &collapse) > 1e-2);

    // 3. Bit crush quantization to 2 bits -> sRGB channels snap to {0, 1/3, 2/3, 1}
    let mut crushed = orig.clone();
    glitch::apply_line_sync_disrupt(&mut crushed, &LineSyncDisruptConfig { bit_crush_bits: 2, ..neutral });
    assert_image_valid(&crushed, w, h, "bit_crush_bits=2");
    for y in 0..h {
        for x in 0..w {
            let p = crushed.get(x, y);
            let sr = linear_to_srgb_scalar(p[0]);
            let step_err = ((sr * 3.0).round() / 3.0 - sr).abs();
            assert!(step_err < 1e-4, "2-bit crush sRGB={sr} not quantized to 1/3 grid");
        }
    }

    // 4. Posterize levels = 4
    let mut post = orig.clone();
    glitch::apply_line_sync_disrupt(&mut post, &LineSyncDisruptConfig { posterize_levels: 4, ..neutral });
    assert_image_valid(&post, w, h, "posterize_levels=4");
    assert!(max_abs_diff(&orig, &post) > 1e-2);

    // 5. NLE vfx::apply dispatch
    let mut nle = orig.clone();
    let inst = default_effect_instance("line_sync_disrupt");
    assert!(vfx::apply(&mut nle, &inst, &test_fx_ctx(0.25)));
    assert_image_valid(&nle, w, h, "vfx::apply line_sync_disrupt");
}

// ---------------------------------------------------------------------------
// R2: Multi-Pass Composite Analog Signal Pipeline & Desktop wgpu / EffectGraph
// ---------------------------------------------------------------------------

#[test]
fn r2_analog_composite_physical_stages_ntsc_pal_and_feedback() {
    let (w, h) = (64, 48);
    let src = make_test_frame(w, h, 0);

    // 1. Mix = 0.0 identity
    let mut id_out = src.clone();
    glitch::apply_analog_composite(&mut id_out, None, None, &CompositeSignalConfig { mix: 0.0, ..Default::default() });
    assert!(max_abs_diff(&src, &id_out) < 1e-6);

    // 2. Stage-by-stage verification for NTSC 3.58 and PAL 4.43
    let ntsc_cfg = CompositeSignalConfig {
        standard: AnalogStandard::Ntsc358,
        bandwidth_14mhz: 0.35,
        dot_crawl: 0.65,
        yc_crosstalk: 0.55,
        chroma_bleed: 0.70,
        burst_phase_deg: 35.0,
        hue_drift: 0.40,
        rgb_split_px: 4.0,
        voltage_fold: 0.45,
        fold_resonance: 0.60,
        loose_sync: 0.35,
        echo_decay: 0.70,
        rescan_feedback: 0.60,
        rescan_zoom: 1.03,
        rescan_rotate_deg: 1.5,
        time_sec: 0.42,
        mix: 1.0,
    };
    let pal_cfg = CompositeSignalConfig { standard: AnalogStandard::Pal443, ..ntsc_cfg };

    let p1_ntsc = glitch::pass1_encode_yiq_pal(&src, &ntsc_cfg);
    let p1_pal = glitch::pass1_encode_yiq_pal(&src, &pal_cfg);
    assert_eq!(p1_ntsc.len(), w * h);
    assert_ne!(p1_ntsc, p1_pal, "Pass 1 NTSC YIQ vs PAL YUV V-alternation must differ");

    let p2_ntsc = glitch::pass2_signal_corrupt(&p1_ntsc, w, h, &ntsc_cfg);
    let p2_no_fold = glitch::pass2_signal_corrupt(&p1_ntsc, w, h, &CompositeSignalConfig { voltage_fold: 0.0, ..ntsc_cfg });
    assert_ne!(p2_ntsc, p2_no_fold, "Pass 2 resonant voltage folding must alter composite signal");

    let p3_ntsc = glitch::pass3_loose_sync_decode(&p2_ntsc, w, h, &ntsc_cfg);
    assert_image_valid(&p3_ntsc, w, h, "Pass 3 loose sync decode");
    assert!(max_abs_diff(&src, &p3_ntsc) > 1e-2);

    let mut p4_out = p3_ntsc.clone();
    glitch::pass4_echo_rescan(
        &mut p4_out,
        Some(&src),
        &FeedbackRescanConfig {
            echo_decay: 0.75,
            rescan_feedback: 0.65,
            zoom: 1.03,
            rotate_deg: 1.5,
        },
    );
    assert_image_valid(&p4_out, w, h, "Pass 4 echo rescan");
    assert!(max_abs_diff(&p3_ntsc, &p4_out) > 1e-3, "Pass 4 rescan feedback must alter decoded frame");

    // 3. Full headless GPU pipeline + VramPool reuse + reset_analog_history
    let mut comp = GpuCompositor::probe();
    println!(
        "[r2.gpu] backend={:?} name={} driver={}",
        comp.engine.info().backend,
        comp.engine.info().name,
        comp.engine.info().driver
    );
    #[cfg(target_os = "macos")]
    {
        assert!(comp.engine.is_hardware_gpu(), "macOS must execute on Metal hardware GPU");
        assert_eq!(comp.engine.info().backend, GpuBackendKind::Metal);
    }

    for std_kind in [AnalogStandard::Ntsc358, AnalogStandard::Pal443] {
        comp.reset_analog_history();
        let cfg = CompositeSignalParams { standard: std_kind, ..ntsc_cfg };
        let f1 = comp.run_analog_composite_pipeline(&src, &cfg);
        assert_image_valid(&f1, w, h, "GPU AnalogComposite Frame 1");
        assert!(max_abs_diff(&src, &f1) > 1e-2);

        let misses_after_f1 = comp.engine.pool_misses();
        let hits_before_f2 = comp.engine.pool_hits();

        let f2 = comp.run_analog_composite_pipeline(&src, &cfg);
        assert_image_valid(&f2, w, h, "GPU AnalogComposite Frame 2");
        assert!(
            max_abs_diff(&f1, &f2) > 1e-3,
            "Frame 2 must differ from Frame 1 due to Pass 4 rescan feedback ({std_kind:?})"
        );

        let f3 = comp.run_analog_composite_pipeline(&src, &cfg);
        assert_image_valid(&f3, w, h, "GPU AnalogComposite Frame 3");

        if comp.engine.is_hardware_gpu() {
            assert_eq!(comp.engine.pool_misses(), misses_after_f1, "steady-state frames must incur 0 VRAM pool misses");
            assert!(comp.engine.pool_hits() > hits_before_f2, "VramPool hits must increment across multi-frame runs");
        }

        // Verify reset_analog_history restores cold Frame 1 output
        comp.reset_analog_history();
        let f_reset = comp.run_analog_composite_pipeline(&src, &cfg);
        assert!(
            max_abs_diff(&f1, &f_reset) < 1e-5,
            "reset_analog_history must clear temporal feedback ({std_kind:?})"
        );
    }

    // 4. EffectGraph nodes 10..=14 single-shader WGSL compilation + hardware GPU execution
    let mut graph = EffectGraph::new();
    graph.push(GraphNode::VideoInterlace {
        line_height: 2.0,
        comb_amount: 0.5,
        scanline_skip: 0.05,
        mix: 0.85,
    });
    graph.push(GraphNode::LineSyncDisrupt {
        hsync_tear: 0.25,
        hsync_shear: 0.10,
        vsync_roll: 0.05,
        frame_collapse: 0.0,
        bit_crush_bits: 6.0,
        posterize_levels: 32.0,
    });
    graph.push(GraphNode::AnalogEncodeCorruptDecode {
        burst_phase_deg: 20.0,
        hue_drift: 0.25,
        chroma_bleed: 0.45,
        voltage_fold: 0.20,
        fold_resonance: 0.35,
        loose_sync: 0.20,
        rgb_split_px: 2.0,
        mix: 0.90,
    });
    graph.push(GraphNode::PixelSortSpan {
        threshold_low: 0.15,
        threshold_high: 0.85,
        max_span_px: 32.0,
        reverse: 0.0,
        mix: 0.75,
    });
    graph.push(GraphNode::AddressScramble {
        scramble_amount: 0.30,
        block_size: 8.0,
        xor_mask: 27.0,
        stride_skew: 0.0,
        channel_shift: 1.0,
        seed: 42.0,
    });

    let hash_a = graph.graph_hash();
    let wgsl = graph.compile_wgsl();
    assert!(wgsl.contains("@compute"));
    assert!(wgsl.contains("VideoInterlace"));
    assert!(wgsl.contains("AddressScramble"));

    // Mutating parameters without changing topology preserves graph_hash
    let mut graph_b = graph.clone();
    if let GraphNode::VideoInterlace { comb_amount, .. } = &mut graph_b.nodes[0] {
        *comb_amount = 0.95;
    }
    assert_eq!(hash_a, graph_b.graph_hash(), "same topology must hash identically");

    let rgba_in: Vec<u8> = (0..(w * h))
        .flat_map(|i| [((i * 7) % 255) as u8, ((i * 13) % 255) as u8, ((i * 3) % 255) as u8, 255])
        .collect();
    let graph_out = comp
        .execute_effect_graph(&rgba_in, w as u32, h as u32, 0.5, &graph)
        .expect("EffectGraph nodes 10..=14 must execute on GPU");
    assert_eq!(graph_out.len(), w * h * 4);
    assert_ne!(graph_out, rgba_in);
}

// ---------------------------------------------------------------------------
// R3: Digital Databending & Audio-Rate FFT Modulation
// ---------------------------------------------------------------------------

#[test]
fn r3_digital_databending_cpu_and_gpu() {
    let (w, h) = (64, 48);
    let src_a = make_test_frame(w, h, 0);
    let src_b = make_test_frame(w, h, 4);

    // 1. PixelSort across directions, keys, reverse, and bounded max_span_px
    let mut sort_zero = src_a.clone();
    glitch::apply_pixel_sort(&mut sort_zero, &PixelSortConfig { mix: 0.0, ..Default::default() });
    assert!(max_abs_diff(&src_a, &sort_zero) < 1e-6);

    for (dir, key) in [
        (PixelSortDirection::Horizontal, PixelSortKey::Luminance),
        (PixelSortDirection::Vertical, PixelSortKey::Hue),
        (PixelSortDirection::Diagonal, PixelSortKey::Saturation),
        (PixelSortDirection::Horizontal, PixelSortKey::Red),
    ] {
        let mut asc = src_a.clone();
        let mut desc = src_a.clone();
        glitch::apply_pixel_sort(
            &mut asc,
            &PixelSortConfig {
                direction: dir,
                sort_key: key,
                threshold_low: 0.05,
                threshold_high: 0.95,
                max_span_px: 32,
                reverse: false,
                mix: 1.0,
            },
        );
        glitch::apply_pixel_sort(
            &mut desc,
            &PixelSortConfig {
                direction: dir,
                sort_key: key,
                threshold_low: 0.05,
                threshold_high: 0.95,
                max_span_px: 32,
                reverse: true,
                mix: 1.0,
            },
        );
        assert_image_valid(&asc, w, h, "pixel_sort asc");
        assert_image_valid(&desc, w, h, "pixel_sort desc");
        assert!(max_abs_diff(&src_a, &asc) > 1e-3, "pixel_sort {dir:?}/{key:?} should modify image");
        assert!(max_abs_diff(&asc, &desc) > 1e-3, "pixel_sort reverse must differ from ascending");
    }

    // 2. AddressScramble: zero identity + xor_mask / stride_skew / channel_shift
    let mut scr_id = src_a.clone();
    glitch::apply_address_scramble(
        &mut scr_id,
        &AddressScrambleConfig {
            scramble_amount: 0.0,
            stride_skew: 0,
            channel_shift: 0,
            ..Default::default()
        },
    );
    assert!(max_abs_diff(&src_a, &scr_id) < 1e-6);

    let mut scr = src_a.clone();
    glitch::apply_address_scramble(
        &mut scr,
        &AddressScrambleConfig {
            scramble_amount: 0.65,
            block_size: 8,
            xor_mask: 0x1B,
            stride_skew: 5,
            channel_shift: 2,
            seed: 42,
        },
    );
    assert_image_valid(&scr, w, h, "address_scramble");
    assert!(max_abs_diff(&src_a, &scr) > 1e-2);

    // 3. Datamosh: zero identity + SAD motion vector advection + fb_corrupt
    let mut dm_id = src_b.clone();
    glitch::apply_datamosh(&mut dm_id, Some(&src_a), &DatamoshConfig { amount: 0.0, ..Default::default() });
    assert!(max_abs_diff(&src_b, &dm_id) < 1e-6);

    let mut dm_clean = src_b.clone();
    let mut dm_corrupt = src_b.clone();
    glitch::apply_datamosh(
        &mut dm_clean,
        Some(&src_a),
        &DatamoshConfig {
            amount: 0.85,
            block_size: 16,
            mv_warp: 2.0,
            drop_i_frames: true,
            fb_corrupt: 0.0,
            seed: 777,
        },
    );
    glitch::apply_datamosh(
        &mut dm_corrupt,
        Some(&src_a),
        &DatamoshConfig {
            amount: 0.85,
            block_size: 16,
            mv_warp: 2.0,
            drop_i_frames: true,
            fb_corrupt: 0.75,
            seed: 777,
        },
    );
    assert_image_valid(&dm_clean, w, h, "datamosh clean");
    assert_image_valid(&dm_corrupt, w, h, "datamosh corrupt");
    assert!(max_abs_diff(&src_b, &dm_clean) > 1e-2, "datamosh must advect macroblocks from prev_frame");
    assert!(max_abs_diff(&dm_clean, &dm_corrupt) > 1e-2, "fb_corrupt must add framebuffer artifacts");

    // 4. GPU compute execution for all 3 R3 kernels + datamosh history reset
    let mut gpu = GpuEngine::probe();
    let g_ps = gpu.run(
        &src_a,
        None,
        GpuOp::PixelSort {
            direction: 0,
            sort_key: 0,
            threshold_low: 0.1,
            threshold_high: 0.9,
            max_span_px: 48,
            reverse: false,
            mix: 1.0,
        },
    );
    let g_sc = gpu.run(
        &src_a,
        None,
        GpuOp::AddressScramble {
            scramble_amount: 0.5,
            block_size: 8,
            xor_mask: 27,
            stride_skew: 4,
            channel_shift: 1,
            seed: 42,
        },
    );
    let g_dm1 = gpu.run(
        &src_b,
        Some(&src_a),
        GpuOp::Datamosh {
            amount: 0.75,
            block_size: 16,
            mv_warp: 1.5,
            drop_i_frames: true,
            fb_corrupt: 0.3,
            seed: 777,
        },
    );
    assert_image_valid(&g_ps, w, h, "GPU PixelSort");
    assert_image_valid(&g_sc, w, h, "GPU AddressScramble");
    assert_image_valid(&g_dm1, w, h, "GPU Datamosh");
    gpu.reset_datamosh_history();
}

#[test]
fn r3_live_fft_pcm_modulates_vj_analog_glitch_and_fx_slots() {
    let mut s = Session::default();

    // Add master_fx + layer 0 fx so we can verify vj.masterFx.* and vj.layer.*.fx.* routing too
    s.execute("vj.addEffect", json!({"kind": "analog_composite"})).unwrap();
    s.execute("vj.addEffect", json!({"layer": 0, "kind": "pixel_sort"})).unwrap();

    // Configure /vj-analog-glitch (adds 4 FFT routes: bass->hsyncTear, high->dotCrawl, flux->pixelSortThreshold, beatPulse->datamoshAmount)
    s.execute("skills.run", json!({"command": "/vj-analog-glitch", "params": {"preset": "ntsc_bent", "clearExisting": false}}))
        .unwrap();

    // Add dynamic FX slot routes
    s.execute(
        "mod.addRoute",
        json!({
            "id": "bass_master_burst",
            "source": {"kind": "audioBand", "band": "bass"},
            "targetParam": "vj.masterFx.0.burst_phase_deg",
            "scale": 180.0,
            "offset": 0.0,
            "min": -180.0,
            "max": 180.0,
            "smoothing": 0.0
        }),
    )
    .unwrap();
    s.execute(
        "mod.addRoute",
        json!({
            "id": "high_layer0_span",
            "source": {"kind": "audioBand", "band": "high"},
            "targetParam": "vj.layer.0.fx.0.max_span_px",
            "scale": 400.0,
            "offset": 32.0,
            "min": 4.0,
            "max": 512.0,
            "smoothing": 0.0
        }),
    )
    .unwrap();

    let sr = 48_000u32;

    // 1. Quiet PCM -> minimal modulation
    let quiet_pcm = vec![0.0f32; 2048];
    s.execute("vj.feedAudioPcm", json!({"samples": quiet_pcm, "sampleRate": sr, "timeSec": 0.0, "applyModulation": true}))
        .unwrap();
    let tear_quiet = s.vj.analog_glitch.hsync_tear;
    let crawl_quiet = s.vj.analog_glitch.dot_crawl;
    let burst_quiet = s.vj.master_fx[0].params["burst_phase_deg"];

    // 2. Strong 90 Hz bass PCM -> excites bass band -> alters vj.sync.hsyncTear & vj.masterFx.0.burst_phase_deg
    let bass_pcm = synth_sine_pcm(90.0, 0.95, sr, 2048);
    let bass_res = s
        .execute("vj.feedAudioPcm", json!({"samples": bass_pcm, "sampleRate": sr, "timeSec": 0.1, "applyModulation": true}))
        .unwrap();
    assert!(bass_res["audioLevels"]["bass"].as_f64().unwrap_or(0.0) > 0.25);
    assert!(
        s.vj.analog_glitch.hsync_tear > tear_quiet + 0.1,
        "bass PCM must raise vj.sync.hsyncTear ({} -> {})",
        tear_quiet,
        s.vj.analog_glitch.hsync_tear
    );
    assert!(
        s.vj.master_fx[0].params["burst_phase_deg"] > burst_quiet + 20.0,
        "bass PCM must drive vj.masterFx.0.burst_phase_deg"
    );

    // 3. High-frequency transient PCM (9.5 kHz burst + impulse) -> excites high/flux/beatPulse
    let mut hi_pcm = synth_sine_pcm(9500.0, 0.9, sr, 2048);
    for (i, sample) in hi_pcm.iter_mut().enumerate() {
        if i % 128 < 8 {
            *sample = (*sample + 0.9).clamp(-1.0, 1.0);
        }
    }
    let hi_res = s
        .execute("vj.feedAudioPcm", json!({"samples": hi_pcm, "sampleRate": sr, "timeSec": 0.2, "applyModulation": true}))
        .unwrap();
    assert!(hi_res["audioLevels"]["high"].as_f64().unwrap_or(0.0) > 0.2);
    assert!(
        s.vj.analog_glitch.dot_crawl > crawl_quiet + 0.05,
        "high-hat/transient PCM must raise vj.analog.dotCrawl ({} -> {})",
        crawl_quiet,
        s.vj.analog_glitch.dot_crawl
    );
    assert!(
        s.vj.layers[0].fx[0].params["max_span_px"] > 40.0,
        "high PCM must drive vj.layer.0.fx.0.max_span_px"
    );

    // 4. Direct ModulationMatrix::apply_to_vj verification for pixelSortThreshold & datamoshAmount
    let mut matrix = ModulationMatrix::new();
    matrix.add_route(ModRoute {
        id: "flux_ps".into(),
        source: ModSource::AudioBand { band: ModAudioBand::Flux },
        target_param: "vj.glitch.pixelSortThreshold".into(),
        scale: 0.8,
        offset: 0.1,
        min: 0.0,
        max: 1.0,
        smoothing: 0.0,
        enabled: true,
        last_value: 0.0,
    });
    matrix.add_route(ModRoute {
        id: "beat_dm".into(),
        source: ModSource::AudioBand { band: ModAudioBand::BeatPulse },
        target_param: "vj.glitch.datamoshAmount".into(),
        scale: 0.9,
        offset: 0.05,
        min: 0.0,
        max: 1.0,
        smoothing: 0.0,
        enabled: true,
        last_value: 0.0,
    });
    let mut ctx = ModContext::default();
    ctx.set_audio_band(ModAudioBand::Flux, 0.75);
    ctx.set_audio_band(ModAudioBand::BeatPulse, 0.90);
    let out = matrix.evaluate(&ctx);
    apply_to_vj(&mut s.vj, &out);
    assert!((s.vj.analog_glitch.pixel_sort_low - 0.70).abs() < 1e-4);
    assert!((s.vj.analog_glitch.datamosh_amount - 0.86).abs() < 1e-4);
}

// ---------------------------------------------------------------------------
// R3/R4: Splicy Studio NLE Catalog, VJ Commands, Smart Action, MCP & SexOS SASOS
// ---------------------------------------------------------------------------

#[test]
fn r4_splicy_surfaces_nle_catalog_vj_commands_and_mcp_stdio_roundtrip() {
    // 1. NLE Effect Catalog verification
    let new_ids = [
        ("video_interlace", true),
        ("line_sync_disrupt", false),
        ("analog_composite", true),
        ("pixel_sort", false),
        ("address_scramble", false),
        ("datamosh", true),
    ];
    for (id, expected_temporal) in new_ids {
        let def = find_effect(id).unwrap_or_else(|| panic!("missing NLE effect `{id}`"));
        assert!(def.accelerated, "{id} must be accelerated");
        assert!(def.float32, "{id} must be 32-bit float");
        assert_eq!(vfx::is_temporal(id), expected_temporal, "{id} temporal flag mismatch");
    }

    // 2. Session VJ commands & Smart Action /vj-analog-glitch across all 4 presets
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    let list = s.execute("effects.list", json!({})).unwrap();
    let listed_ids: Vec<&str> = list.as_array().unwrap().iter().filter_map(|e| e["id"].as_str()).collect();
    for (id, _) in new_ids {
        assert!(listed_ids.contains(&id), "effects.list missing `{id}`");
    }

    for preset in ["ntsc_bent", "pal_bleed", "databend_club", "interlace_crt"] {
        let res = s
            .execute("skills.run", json!({"command": "/vj-analog-glitch", "params": {"preset": preset}}))
            .unwrap();
        assert_eq!(res["preset"], preset);
        assert_eq!(res["routesAdded"], 4);
    }

    s.execute(
        "vj.setInterlace",
        json!({"enabled": true, "mode": "CombEnhance", "fieldOrder": "BottomFirst", "lineHeight": 2, "secondLayer": 1, "comb": 0.7, "syncEnabled": true, "hsyncTear": 0.4, "bitCrushBits": 5}),
    )
    .unwrap();
    assert!(s.vj.analog_glitch.interlace_enabled);
    assert_eq!(s.vj.analog_glitch.interlace_second_layer, Some(1));
    assert_eq!(s.vj.analog_glitch.bit_crush_bits, 5);

    s.execute(
        "vj.setAnalogComposite",
        json!({"enabled": true, "standard": "PAL_443", "dotCrawl": 0.55, "voltageFold": 0.4, "rescanFeedback": 0.5}),
    )
    .unwrap();
    assert_eq!(s.vj.analog_glitch.analog_standard, "PAL_443");

    s.execute(
        "vj.setGlitch",
        json!({"pixelSortEnabled": true, "pixelSortDirection": "Diagonal", "scrambleEnabled": true, "datamoshEnabled": true}),
    )
    .unwrap();
    assert_eq!(s.vj.analog_glitch.pixel_sort_direction, "Diagonal");

    let epoch_before = s.vj.analog_glitch.feedback_reset_epoch;
    let rst = s.execute("vj.resetAnalogFeedback", json!({})).unwrap();
    assert_eq!(rst["feedbackResetEpoch"], epoch_before + 1);

    // 3. Black-box MCP stdio JSON-RPC 2.0 round-trip on the compiled `splicy-studio --mcp` binary
    let bin = env!("CARGO_BIN_EXE_splicy-studio");
    let mut child = Command::new(bin)
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn splicy-studio --mcp");

    let mut stdin = child.stdin.take().expect("mcp stdin");
    let mut reader = BufReader::new(child.stdout.take().expect("mcp stdout"));

    let mut rpc = |id: u64, method: &str, params: Value| -> Value {
        let req = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }))
        .unwrap();
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).expect("read mcp response");
        serde_json::from_str(line.trim()).expect("valid JSON-RPC response")
    };

    let init = rpc(1, "initialize", json!({}));
    assert_eq!(init["result"]["serverInfo"]["name"], "splicy-studio");

    // Exact 6-tool invariant
    let tools_resp = rpc(2, "tools/list", json!({}));
    let tools = tools_resp["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 6, "MCP must expose exactly 6 curated tools");
    let tool_names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        tool_names,
        vec![
            "splicy_smart_action",
            "splicy_vj_live",
            "splicy_mod_patch",
            "splicy_gpu_shader",
            "splicy_timeline_audio",
            "splicy_run_command",
        ]
    );

    // list_analog_glitch_ops
    let list_ops = rpc(
        3,
        "tools/call",
        json!({"name": "splicy_gpu_shader", "arguments": {"op": "list_analog_glitch_ops"}}),
    );
    assert_eq!(list_ops["result"]["isError"], false);
    let ops_payload: Value = serde_json::from_str(list_ops["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ops_payload["ops"].as_array().unwrap().len(), 7);

    // run_analog_pipeline (2 frames, PAL 4.43)
    let analog_run = rpc(
        4,
        "tools/call",
        json!({
            "name": "splicy_gpu_shader",
            "arguments": {
                "op": "run_analog_pipeline",
                "width": 64,
                "height": 64,
                "frames": 2,
                "params": {"standard": "PAL_443", "voltageFold": 0.4, "rescanFeedback": 0.5}
            }
        }),
    );
    assert_eq!(analog_run["result"]["isError"], false);
    let analog_payload: Value = serde_json::from_str(analog_run["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(analog_payload["allFinite"], true);
    assert_eq!(analog_payload["frames"], 2);

    // run_glitch_op across all 6 kernels
    for (idx, op_name) in [
        "video_interlace",
        "line_sync_disrupt",
        "pixel_sort",
        "address_scramble",
        "datamosh",
        "feedback_rescan",
    ]
    .iter()
    .enumerate()
    {
        let g = rpc(
            10 + idx as u64,
            "tools/call",
            json!({
                "name": "splicy_gpu_shader",
                "arguments": {"op": "run_glitch_op", "glitchOp": op_name, "width": 64, "height": 64}
            }),
        );
        assert_eq!(g["result"]["isError"], false, "MCP run_glitch_op `{op_name}` failed: {g}");
        let gp: Value = serde_json::from_str(g["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(gp["op"], *op_name);
        assert_eq!(gp["allFinite"], true);
    }

    // Smart Action /vj-analog-glitch via MCP
    let sa = rpc(
        20,
        "tools/call",
        json!({"name": "splicy_smart_action", "arguments": {"command": "/vj-analog-glitch", "params": {"preset": "databend_club"}}}),
    );
    assert_eq!(sa["result"]["isError"], false);

    drop(stdin);
    let status = child.wait().expect("wait mcp child");
    assert!(status.success(), "MCP server exited with {status}");
}

#[test]
fn r4_sexos_sasos_analog_chain_dma_quarantine_and_paced_media_ring() {
    // 1. SexGpuComputePacket::analog_composite_chain across NTSC & PAL
    let src_va = 0x0000_4000_0000_0000u64;
    let scratch_a_va = 0x0000_4000_0100_0000u64;
    let scratch_b_va = 0x0000_4000_0200_0000u64;
    let hist_prev_va = 0x0000_4000_0300_0000u64;
    let dst_va = 0x0000_4000_0400_0000u64;

    for (std_kind, expected_pal) in [(AnalogStandard::Ntsc358, false), (AnalogStandard::Pal443, true)] {
        let params = CompositeSignalParams {
            standard: std_kind,
            voltage_fold: 0.35,
            burst_phase_deg: 24.0,
            rescan_feedback: 0.45,
            ..Default::default()
        };
        let chain = SexGpuComputePacket::analog_composite_chain(
            SexGpuTarget::NvidiaQmd,
            0x05,
            1920,
            1080,
            src_va,
            scratch_a_va,
            scratch_b_va,
            hist_prev_va,
            dst_va,
            200,
            &params,
        );
        for (i, pkt) in chain.iter().enumerate() {
            let wire = pkt.encode();
            assert_eq!(wire.len(), SEXGPU_PACKET_BYTES);
            let decoded = SexGpuComputePacket::decode(&wire).expect("SXGP decode");
            assert_eq!(decoded, *pkt);
            assert_eq!(decoded.op_code, 15);
            assert_eq!(decoded.pass_index() as usize, i);
            assert_eq!(decoded.is_pal_443(), expected_pal);
            assert_eq!(decoded.fence_seq, 200 + i as u64);
            assert_ne!(decoded.src_a_va, decoded.dst_va);
            assert_ne!(decoded.src_b_va, decoded.dst_va);

            // Bit-flip tamper check
            let mut tampered = wire;
            tampered[58] ^= 0x80;
            assert_eq!(SexGpuComputePacket::decode(&tampered).unwrap_err(), PacketDecodeError::ChecksumMismatch);
        }
        assert!(chain[3].has_history());
        assert!(!chain[3].is_multi_pass_cont());
    }

    // 2. SexDmaFrameRing::submit_analog_chain + complete_analog_chain + QuarantinedUncertain permanence
    let mut dma = SexDmaFrameRing::new(1280, 720, FramePixelFormat::Rgba8, 12, 0x0000_5000_0000_0000, Some(10))
        .expect("720p RGBA8 ring");
    let iova_base = 0x0000_0001_0000_0000u64;
    let slots = AnalogChainSlots {
        src_slot: 0,
        scratch_a_slot: 1,
        scratch_b_slot: 2,
        history_prev_slot: 3,
        dst_slot: 4,
    };

    let pkts = dma
        .submit_analog_chain(SexGpuTarget::AmdPm4, 3, slots, iova_base, 10, &CompositeSignalParams::default())
        .expect("submit_analog_chain");
    assert_eq!(pkts[0].src_a_va, dma.slots()[0].host_va);
    assert_eq!(dma.active_loans(), 5);
    dma.complete_analog_chain(slots, true).expect("clean IOMMU flush");
    assert_eq!(dma.active_loans(), 0);
    assert_eq!(dma.lent_bytes(), 0);

    // Timeout / unconfirmed IOMMU flush quarantines all 5 slots permanently
    dma.submit_analog_chain(SexGpuTarget::IntelBlit, 3, slots, iova_base, 20, &CompositeSignalParams::default())
        .expect("resubmit after clean return");
    dma.complete_analog_chain(slots, false).expect("uncertain quarantine");
    assert_eq!(dma.active_loans(), 0);
    assert_eq!(dma.quarantined_loans(), 5);
    for idx in 0..5 {
        assert_eq!(dma.slots()[idx].state, DmaLoanState::QuarantinedUncertain);
    }
    assert_eq!(
        dma.submit_analog_chain(SexGpuTarget::NvidiaQmd, 3, slots, iova_base, 30, &CompositeSignalParams::default()).unwrap_err(),
        DmaRingError::InvalidStateTransition
    );

    // 3. SexMediaRing::push_paced + SexRtPacer + UiIR sequence/epoch invariants
    let mut mring = SexMediaRing::new(8).expect("media ring");
    let mut pacer = SexRtPacer::new(RtCadence::Video60, 2_000);
    assert_eq!(pacer.sched_deadline_period_us(), 16_667);

    let entry = |seq: u64, epoch: u64| MediaRingEntry {
        buffer_va: 0x0000_6000_0000_0000 + seq * 0x1000_0000,
        byte_len: 1920 * 1080 * 4,
        pku_cap_slot: 12,
        kind: MediaPayloadKind::VideoFrame,
        flags: 0,
        sender_domain: 1,
        sequence: seq,
        epoch,
        pts_ns: RtCadence::Video60.tick_deadline_ns(0, seq),
    };

    assert_eq!(mring.push_paced(&mut pacer, entry(0, 1), 4_500).unwrap(), PacingVerdict::OnTime { slack_us: 12_167 });
    assert_eq!(mring.push_paced(&mut pacer, entry(1, 1), 15_500).unwrap(), PacingVerdict::JitterWarning { slack_us: 1_167 });
    assert_eq!(mring.push_paced(&mut pacer, entry(2, 2), 18_000).unwrap(), PacingVerdict::DeadlineMiss { overrun_us: 1_333 });

    // UiIR sequence gap & epoch regression rejected
    assert_eq!(mring.push_paced(&mut pacer, entry(4, 2), 1_000).unwrap_err(), MediaRingError::SequenceGap { expected: 3, got: 4 });
    assert_eq!(mring.push_paced(&mut pacer, entry(3, 1), 1_000).unwrap_err(), MediaRingError::EpochRegression { last: 2, got: 1 });

    for seq in 0..3 {
        assert_eq!(mring.pop().unwrap().unwrap().sequence, seq);
    }
    assert!(mring.pop().unwrap().is_none());
}

// ---------------------------------------------------------------------------
// Empirical CPU vs GPU + SexOS SASOS Microbenchmark (opt-in #[ignore])
// ---------------------------------------------------------------------------

#[test]
#[ignore = "empirical 720p/1080p/4k benchmark for report"]
fn benchmark_analog_glitch_720p_1080p_4k_cpu_vs_gpu() {
    let mut comp = GpuCompositor::probe();
    let info = comp.engine.info().clone();
    println!(
        "\n=== Splicy Studio Analog & Glitch Empirical Benchmark ===\nAdapter: {} | Backend: {:?} | Driver: {} ({}) | Hardware GPU: {}",
        info.name,
        info.backend,
        info.driver,
        info.driver_info,
        comp.engine.is_hardware_gpu()
    );

    let resolutions: [(&str, usize, usize, usize); 3] = [
        ("720p", 1280, 720, 10),
        ("1080p", 1920, 1080, 8),
        ("4K", 3840, 2160, 4),
    ];

    let interlace_cfg = VideoInterlaceConfig {
        mode: InterlaceMode::CombEnhance,
        field_order: FieldOrder::TopFirst,
        line_height: 1,
        comb_amount: 0.45,
        scanline_skip_prob: 0.05,
        time_sec: 0.5,
        mix: 1.0,
    };
    let sync_cfg = LineSyncDisruptConfig {
        hsync_tear: 0.35,
        hsync_shear: 0.15,
        vsync_roll: 0.10,
        frame_collapse: 0.0,
        bit_crush_bits: 6,
        posterize_levels: 32,
        time_sec: 0.5,
        seed: 1337,
    };
    let analog_cfg = CompositeSignalConfig {
        standard: AnalogStandard::Ntsc358,
        voltage_fold: 0.25,
        rescan_feedback: 0.35,
        echo_decay: 0.55,
        time_sec: 0.5,
        ..Default::default()
    };
    let sort_cfg = PixelSortConfig {
        direction: PixelSortDirection::Horizontal,
        sort_key: PixelSortKey::Luminance,
        threshold_low: 0.20,
        threshold_high: 0.85,
        max_span_px: 128,
        reverse: false,
        mix: 1.0,
    };
    let scramble_cfg = AddressScrambleConfig::default();
    let datamosh_cfg = DatamoshConfig::default();

    println!(
        "\n{:<6} | {:<18} | {:>10} | {:>9} | {:>10} | {:>9} | {:>8} | {:>10}",
        "Res", "Operation", "CPU ms/f", "CPU FPS", "GPU ms/f", "GPU FPS", "Speedup", "Pool H/M"
    );
    println!("{}", "-".repeat(96));

    for (res_name, w, h, iters) in resolutions {
        let src_a = make_test_frame(w, h, 0);
        let src_b = make_test_frame(w, h, 2);

        // 1. video_interlace
        {
            let mut img = src_a.clone();
            glitch::apply_video_interlace(&mut img, Some(&src_b), &interlace_cfg, 0);
            let t0 = Instant::now();
            for i in 0..iters {
                let mut f = src_a.clone();
                glitch::apply_video_interlace(&mut f, Some(&src_b), &interlace_cfg, i as u64);
            }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let op = GpuOp::VideoInterlace {
                mode: 2,
                top_first: true,
                line_height: 1,
                comb_amount: 0.45,
                scanline_skip_prob: 0.05,
                time_sec: 0.5,
                mix: 1.0,
            };
            let _ = comp.engine.run(&src_a, Some(&src_b), op);
            let h0 = comp.engine.pool_hits();
            let m0 = comp.engine.pool_misses();
            let tg0 = Instant::now();
            for _ in 0..iters {
                let _ = comp.engine.run(&src_a, Some(&src_b), op);
            }
            let gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let dh = comp.engine.pool_hits() - h0;
            let dm = comp.engine.pool_misses() - m0;
            println!(
                "{:<6} | {:<18} | {:>10.3} | {:>9.1} | {:>10.3} | {:>9.1} | {:>7.2}x | {:>4}/{:<4}",
                res_name,
                "video_interlace",
                cpu_ms,
                1000.0 / cpu_ms,
                gpu_ms,
                1000.0 / gpu_ms,
                cpu_ms / gpu_ms,
                dh,
                dm
            );
        }

        // 2. line_sync_disrupt
        {
            let mut img = src_a.clone();
            glitch::apply_line_sync_disrupt(&mut img, &sync_cfg);
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut f = src_a.clone();
                glitch::apply_line_sync_disrupt(&mut f, &sync_cfg);
            }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let op = GpuOp::LineSyncDisrupt {
                hsync_tear: 0.35,
                hsync_shear: 0.15,
                vsync_roll: 0.10,
                frame_collapse: 0.0,
                bit_crush_bits: 6,
                posterize_levels: 32,
                time_sec: 0.5,
                seed: 1337,
            };
            let _ = comp.engine.run(&src_a, None, op);
            let h0 = comp.engine.pool_hits();
            let m0 = comp.engine.pool_misses();
            let tg0 = Instant::now();
            for _ in 0..iters {
                let _ = comp.engine.run(&src_a, None, op);
            }
            let gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let dh = comp.engine.pool_hits() - h0;
            let dm = comp.engine.pool_misses() - m0;
            println!(
                "{:<6} | {:<18} | {:>10.3} | {:>9.1} | {:>10.3} | {:>9.1} | {:>7.2}x | {:>4}/{:<4}",
                res_name,
                "line_sync_disrupt",
                cpu_ms,
                1000.0 / cpu_ms,
                gpu_ms,
                1000.0 / gpu_ms,
                cpu_ms / gpu_ms,
                dh,
                dm
            );
        }

        // 3. analog_composite (4-pass)
        {
            let mut hist = Image::new(w, h);
            let mut warm = src_a.clone();
            glitch::apply_analog_composite(&mut warm, None, Some(&mut hist), &analog_cfg);
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut f = src_a.clone();
                let mut next_h = Image::new(w, h);
                glitch::apply_analog_composite(&mut f, Some(&hist), Some(&mut next_h), &analog_cfg);
                hist = next_h;
            }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            comp.reset_analog_history();
            let _ = comp.run_analog_composite_pipeline(&src_a, &analog_cfg);
            let h0 = comp.engine.pool_hits();
            let m0 = comp.engine.pool_misses();
            let tg0 = Instant::now();
            for _ in 0..iters {
                let _ = comp.run_analog_composite_pipeline(&src_a, &analog_cfg);
            }
            let gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let dh = comp.engine.pool_hits() - h0;
            let dm = comp.engine.pool_misses() - m0;
            println!(
                "{:<6} | {:<18} | {:>10.3} | {:>9.1} | {:>10.3} | {:>9.1} | {:>7.2}x | {:>4}/{:<4}",
                res_name,
                "analog_composite4p",
                cpu_ms,
                1000.0 / cpu_ms,
                gpu_ms,
                1000.0 / gpu_ms,
                cpu_ms / gpu_ms,
                dh,
                dm
            );
        }

        // 4. pixel_sort
        {
            let mut warm = src_a.clone();
            glitch::apply_pixel_sort(&mut warm, &sort_cfg);
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut f = src_a.clone();
                glitch::apply_pixel_sort(&mut f, &sort_cfg);
            }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let op = GpuOp::PixelSort {
                direction: 0,
                sort_key: 0,
                threshold_low: 0.20,
                threshold_high: 0.85,
                max_span_px: 128,
                reverse: false,
                mix: 1.0,
            };
            let _ = comp.engine.run(&src_a, None, op);
            let h0 = comp.engine.pool_hits();
            let m0 = comp.engine.pool_misses();
            let tg0 = Instant::now();
            for _ in 0..iters {
                let _ = comp.engine.run(&src_a, None, op);
            }
            let gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let dh = comp.engine.pool_hits() - h0;
            let dm = comp.engine.pool_misses() - m0;
            println!(
                "{:<6} | {:<18} | {:>10.3} | {:>9.1} | {:>10.3} | {:>9.1} | {:>7.2}x | {:>4}/{:<4}",
                res_name,
                "pixel_sort",
                cpu_ms,
                1000.0 / cpu_ms,
                gpu_ms,
                1000.0 / gpu_ms,
                cpu_ms / gpu_ms,
                dh,
                dm
            );
        }

        // 5. address_scramble
        {
            let mut warm = src_a.clone();
            glitch::apply_address_scramble(&mut warm, &scramble_cfg);
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut f = src_a.clone();
                glitch::apply_address_scramble(&mut f, &scramble_cfg);
            }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let op = GpuOp::AddressScramble {
                scramble_amount: 0.40,
                block_size: 16,
                xor_mask: 27,
                stride_skew: 0,
                channel_shift: 0,
                seed: 42,
            };
            let _ = comp.engine.run(&src_a, None, op);
            let h0 = comp.engine.pool_hits();
            let m0 = comp.engine.pool_misses();
            let tg0 = Instant::now();
            for _ in 0..iters {
                let _ = comp.engine.run(&src_a, None, op);
            }
            let gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let dh = comp.engine.pool_hits() - h0;
            let dm = comp.engine.pool_misses() - m0;
            println!(
                "{:<6} | {:<18} | {:>10.3} | {:>9.1} | {:>10.3} | {:>9.1} | {:>7.2}x | {:>4}/{:<4}",
                res_name,
                "address_scramble",
                cpu_ms,
                1000.0 / cpu_ms,
                gpu_ms,
                1000.0 / gpu_ms,
                cpu_ms / gpu_ms,
                dh,
                dm
            );
        }

        // 6. datamosh
        {
            let mut warm = src_b.clone();
            glitch::apply_datamosh(&mut warm, Some(&src_a), &datamosh_cfg);
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut f = src_b.clone();
                glitch::apply_datamosh(&mut f, Some(&src_a), &datamosh_cfg);
            }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let op = GpuOp::Datamosh {
                amount: 0.65,
                block_size: 16,
                mv_warp: 1.50,
                drop_i_frames: true,
                fb_corrupt: 0.20,
                seed: 777,
            };
            let _ = comp.engine.run(&src_b, Some(&src_a), op);
            let h0 = comp.engine.pool_hits();
            let m0 = comp.engine.pool_misses();
            let tg0 = Instant::now();
            for _ in 0..iters {
                let _ = comp.engine.run(&src_b, Some(&src_a), op);
            }
            let gpu_ms = tg0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let dh = comp.engine.pool_hits() - h0;
            let dm = comp.engine.pool_misses() - m0;
            println!(
                "{:<6} | {:<18} | {:>10.3} | {:>9.1} | {:>10.3} | {:>9.1} | {:>7.2}x | {:>4}/{:<4}",
                res_name,
                "datamosh",
                cpu_ms,
                1000.0 / cpu_ms,
                gpu_ms,
                1000.0 / gpu_ms,
                cpu_ms / gpu_ms,
                dh,
                dm
            );
        }
    }

    // 7. SexOS SASOS Zero-Copy Chain Submission Throughput
    let chain_iters = 50_000usize;
    let mut dma = SexDmaFrameRing::new(1920, 1080, FramePixelFormat::Rgba8, 8, 0x0000_5000_0000_0000, Some(8)).unwrap();
    let slots = AnalogChainSlots {
        src_slot: 0,
        scratch_a_slot: 1,
        scratch_b_slot: 2,
        history_prev_slot: 3,
        dst_slot: 4,
    };
    let mut mring = SexMediaRing::new(64).unwrap();
    let mut pacer = SexRtPacer::new(RtCadence::Video120, 1_500);
    let params = CompositeSignalParams::default();

    let t_sasos = Instant::now();
    for seq in 0..chain_iters {
        let pkts = dma
            .submit_analog_chain(SexGpuTarget::NvidiaQmd, 5, slots, 0x1_0000_0000, (seq as u64) * 4, &params)
            .unwrap();
        let mut chk_acc = 0u32;
        for p in &pkts {
            let wire = p.encode();
            chk_acc ^= u32::from_le_bytes([wire[28], wire[29], wire[30], wire[31]]);
        }
        std::hint::black_box(chk_acc);
        dma.complete_analog_chain(slots, true).unwrap();
        let entry = MediaRingEntry {
            buffer_va: dma.slots()[4].host_va,
            byte_len: 1920 * 1080 * 4,
            pku_cap_slot: 8,
            kind: MediaPayloadKind::VideoFrame,
            flags: 0,
            sender_domain: 1,
            sequence: seq as u64,
            epoch: 1,
            pts_ns: RtCadence::Video120.tick_deadline_ns(0, seq as u64),
        };
        let _ = mring.push_paced(&mut pacer, entry, 500).unwrap();
        let _ = mring.pop().unwrap();
    }
    let sasos_secs = t_sasos.elapsed().as_secs_f64();
    let chains_per_sec = chain_iters as f64 / sasos_secs;
    let pkts_per_sec = (chain_iters * 4) as f64 / sasos_secs;
    let us_per_frame = (sasos_secs * 1_000_000.0) / chain_iters as f64;
    println!(
        "\nSexOS SASOS 4-Pass Zero-Copy Chain (DMA submit+return + 4x SXGP encode + MediaRing push_paced/pop):\n  iterations={chain_iters} | chains/sec={chains_per_sec:.0} | SXGP packets/sec={pkts_per_sec:.0} | us/frame={us_per_frame:.3}\n"
    );
}
