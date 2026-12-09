use filmcraft_engine::render::image::Image;
use filmcraft_gpu::{GpuBackendKind, GpuEngine, GpuOp};

#[test]
fn real_gpu_wgsl_compute_runs_vj_fx_and_blend_compositing() {
    let mut gpu = GpuEngine::probe();
    let info = gpu.info().clone();
    println!("[splicy.gpu] detected: {} ({:?}, driver: {})", info.name, info.backend, info.driver);

    // On Apple Silicon macOS we expect Metal hardware acceleration!
    #[cfg(target_os = "macos")]
    {
        assert!(gpu.is_hardware_gpu(), "expected Metal hardware GPU on macOS");
        assert_eq!(info.backend, GpuBackendKind::Metal);
    }

    // 1. ChromaKey on GPU: pure green keys out to transparent
    let green = Image::filled(32, 32, [0.0, 1.0, 0.0, 1.0]);
    let keyed = gpu.run(
        &green,
        None,
        GpuOp::ChromaKey { key_rgb: [0.0, 1.0, 0.0], similarity: 0.35, smoothness: 0.10, spill: 0.5 },
    );
    assert!(keyed.get(16, 16)[3] < 0.05, "GPU chromakey failed: {:?}", keyed.get(16, 16));

    // 2. LumaKey on GPU: dark pixel keys out
    let dark = Image::filled(32, 32, [0.02, 0.02, 0.02, 1.0]);
    let luma = gpu.run(&dark, None, GpuOp::LumaKey { min_luma: 0.1, max_luma: 1.0, smoothness: 0.05, invert: false });
    assert!(luma.get(16, 16)[3] < 0.05, "GPU lumakey failed: {:?}", luma.get(16, 16));

    // 3. Multi-layer Blend Composite (Add mode) on GPU
    let base = Image::filled(32, 32, [0.4, 0.1, 0.1, 1.0]);
    let top = Image::filled(32, 32, [0.2, 0.5, 0.1, 1.0]);
    let blended = gpu.run(&base, Some(&top), GpuOp::Blend { blend_mode: 1, opacity: 1.0 });
    let px = blended.get(16, 16);
    assert!((px[0] - 0.6).abs() < 0.02 && (px[1] - 0.6).abs() < 0.02, "GPU Add blend failed: {px:?}");

    // 4. Full VJ FX chain on GPU (RGB Split -> CRT/VHS -> Kaleidoscope -> Pixelate -> Edge Glow -> Strobe)
    let split = gpu.run(&blended, None, GpuOp::RgbSplit { offset_px: 4.0, angle_deg: 0.0 });
    let crt = gpu.run(&split, None, GpuOp::CrtVhs { scanline_strength: 0.5, tracking_jitter: 0.2, time_sec: 1.0 });
    let kal = gpu.run(&crt, None, GpuOp::Kaleidoscope { segments: 6, rotation_deg: 15.0 });
    let pix = gpu.run(&kal, None, GpuOp::Pixelate { block_size: 4 });
    let glow = gpu.run(&pix, None, GpuOp::EdgeGlow { threshold: 0.2, glow_color: [0.0, 1.0, 1.0], mix: 0.6 });
    let strobe = gpu.run(&glow, None, GpuOp::Strobe { intensity: 0.5, invert: false });
    assert_eq!((strobe.w, strobe.h), (32, 32));
    assert!(strobe.px.iter().all(|v| v.is_finite()));

    if gpu.is_hardware_gpu() {
        assert_eq!(gpu.gpu_frames, 9, "all 9 passes should have executed on hardware GPU");
        assert_eq!(gpu.cpu_fallback_frames, 0);
        assert!(gpu.pool_hits() > 0, "VRAM pool should reuse persistent buffers across passes");
    }

    // 5. Phase 1: Fused single-pass Planar YUV420 -> Linear RGB -> Grade -> 3D LUT -> ChromaKey -> Blend megakernel
    let (w, h) = (32usize, 32usize);
    let y = vec![180u8; w * h];
    let u = vec![128u8; (w / 2) * (h / 2)];
    let v = vec![128u8; (w / 2) * (h / 2)];
    let grade = filmcraft_gpu::MegakernelGrade {
        exposure: 0.25,
        contrast: 0.15,
        saturation: 1.1,
        temperature: 0.1,
        ..Default::default()
    };
    let fused = gpu.run_fused_yuv420_grade(&y, &u, &v, w, h, &grade, None);
    assert_eq!((fused.w, fused.h), (w, h));
    assert!(fused.px.iter().all(|x| x.is_finite()));

    // 6. Phase 2 & 3: SexOS SASOS Zero-Copy DMA Ring & SXGP Compute Packet
    let ring = filmcraft_gpu::sexos_gpu::SexDmaFrameRing::new(
        3840,
        2160,
        filmcraft_gpu::sexos_gpu::FramePixelFormat::Yuv420p8,
        0,
        0x1000_0000,
        None,
    )
    .unwrap();
    assert_eq!(ring.slot_count(), 10);

    let pkt = filmcraft_gpu::sexos_gpu::SexGpuComputePacket::from_gpu_op(
        filmcraft_gpu::sexos_gpu::SexGpuTarget::NvidiaQmd,
        7,
        3840,
        2160,
        0x2000_0000,
        0,
        0x3000_0000,
        1,
        GpuOp::RgbSplit { offset_px: 4.0, angle_deg: 0.0 },
    );
    let enc = pkt.encode();
    let dec = filmcraft_gpu::sexos_gpu::SexGpuComputePacket::decode(&enc).unwrap();
    assert_eq!(dec.width, 3840);
    assert_eq!(dec.fence_seq, 1);

    // 7. Phase 4: Content-Addressed PlanCache & Smart GOP Stream-Copy Export Planner
    let cache = filmcraft_engine::render::plan_cache::PlanCache::new(64 * 1024 * 1024);
    let fp = filmcraft_engine::render::plan_cache::PlanFingerprint::from_bytes(b"frame-42-grade-v1");
    assert!(cache.get(fp).is_none());
    cache.insert(fp, std::sync::Arc::new(fused.clone()));
    assert!(cache.get(fp).is_some());
    assert_eq!(cache.hits(), 1);

    let mut s = filmcraft_engine::Session::default();
    let (proj, seq_id) = filmcraft_engine::demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);
    let seq = s.active_sequence().unwrap();
    let smart = filmcraft_engine::export::smart_copy::analyze_smart_copy(seq, &s.project, "h264", 1920, 1080);
    assert!(!smart.spans.is_empty());
    assert!(smart.estimated_speedup() >= 1.0);
}
