use filmcraft_engine::project::{EffectInstance, Param, find_effect};
use filmcraft_engine::render::image::Image;
use filmcraft_engine::render::{luts, transitions};
use filmcraft_engine::{Session, demo};
use serde_json::json;

fn make_instance(id: &str) -> EffectInstance {
    let def = find_effect(id).unwrap_or_else(|| panic!("missing effect definition `{id}`"));
    let mut params = std::collections::BTreeMap::new();
    for p in &def.params {
        params.insert(p.id.to_string(), Param::new(p.default.clone()));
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

#[test]
fn linear_vj_retro_and_frei0r_video_effects_apply_on_timeline() {
    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);

    let first_v = s.active_sequence().unwrap().video_tracks[0].items[0].id;
    let new_vfx = [
        "vj_rgb_split",
        "crt_vhs",
        "vj_kaleidoscope",
        "neon_edge_glow",
        "vj_pixelate",
        "strobe_flash",
        "quad_warp",
        "live_chroma_key",
        "live_luma_key",
        "frei0r_halftone",
    ];
    for id in new_vfx {
        assert!(find_effect(id).is_some(), "missing linear Video Effect `{id}`");
        s.execute("effects.apply", json!({"clips": [first_v.0], "effect": id})).unwrap();
    }
    let item = &s.active_sequence().unwrap().video_tracks[0].items[0];
    for id in new_vfx {
        assert!(item.effects.iter().any(|e| e.effect == id), "clip missing applied `{id}`");
    }
}

#[test]
fn cinematic_20_builtin_luts_generate_and_export_cube() {
    let cine: Vec<_> = luts::builtins().iter().filter(|b| b.id.starts_with("cine-")).collect();
    assert!(cine.len() >= 20, "expected >= 20 built-in cinematic LUTs, got {}", cine.len());
    for b in &cine {
        let key = format!("builtin:{}", b.id);
        let resolved = luts::resolve(None, &key).unwrap_or_else(|| panic!("failed to resolve {key}"));
        let cube = resolved.to_cube();
        assert!(cube.contains("LUT_3D_SIZE 33"), "LUT `{}` missing 33^3 cube header", b.id);
    }
}

#[test]
fn gl_transitions_10_pack_satisfies_endpoint_and_midpoint_contract() {
    let a = Image::filled(24, 16, [1.0, 0.1, 0.1, 1.0]);
    let b = Image::filled(24, 16, [0.1, 0.2, 1.0, 1.0]);
    let gl_ids = [
        "gl_burn",
        "gl_glitch_memories",
        "gl_pixelize",
        "gl_swirl",
        "gl_ripple",
        "gl_dreamy_zoom",
        "gl_kaleidoscope",
        "gl_directional_warp",
        "gl_crosshatch",
        "gl_polka_dots",
    ];
    for id in gl_ids {
        let inst = make_instance(id);
        let at0 = transitions::apply(&inst, &a, &b, 0.0);
        let at1 = transitions::apply(&inst, &a, &b, 1.0);
        let mid = transitions::apply(&inst, &a, &b, 0.5);
        assert_eq!(at0.get(12, 8), a.get(12, 8), "{id} at p=0 must equal A");
        assert_eq!(at1.get(12, 8), b.get(12, 8), "{id} at p=1 must equal B");
        assert!(mid.px.iter().all(|v| v.is_finite()), "{id} at p=0.5 produced non-finite pixel");
    }

    // Verify /transitions skill accepts gl_* names
    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);
    let r = s.execute("skills.run", json!({"command": "/transitions gl_glitch_memories"})).unwrap();
    assert_eq!(r["transition"], "gl_glitch_memories");
}

#[test]
fn cie_1931_chromaticity_scope_reads_and_summarizes() {
    let mut s = Session::default();
    let (proj, seq_id) = demo::demo_project(&s.media);
    s.project = std::sync::Arc::new(proj);
    s.state.active_sequence = Some(seq_id);

    let r = s.execute("scopes.read", json!({"scopes": ["cie"]})).unwrap();
    assert!(r["cie"].is_object(), "expected `cie` summary object, got {r}");
}
