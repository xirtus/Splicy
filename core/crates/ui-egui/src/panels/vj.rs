//! Live VJ Workstation panel (`PanelKind::VjWorkstation`):
//! Resolume Arena / ArKaos GrandVJ-style non-linear clip trigger matrix, column launch,
//! per-layer blend mode / opacity / bus / ChromaKey / LumaKey controls, A/B crossfader,
//! BPM Tap Tempo, Master Blackout/Strobe/Freeze, and Live Augmentation FX Rack.

use egui::{Color32, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use filmcraft_engine::vj::{FRACTAL_WORLDS, VjAnalogGlitchState, VjBlendMode, VjBus};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::theme::Tokens;

const PAD: f32 = 10.0;

#[derive(Clone, Default)]
struct StreamTubeBarState {
    url: String,
    in_sec: f64,
    out_sec: f64,
    vj_layer: usize,
    vj_col: usize,
}

fn streamtube_payload(url: &str, in_sec: f64, out_sec: f64, extra: &[(&str, Value)]) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("url".into(), Value::String(url.to_owned()));
    if in_sec > 0.0 {
        map.insert("inSec".into(), json!(in_sec));
    }
    if out_sec > 0.0 {
        map.insert("outSec".into(), json!(out_sec));
    }
    for (k, v) in extra {
        map.insert((*k).to_owned(), v.clone());
    }
    Value::Object(map)
}

pub fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let mut actions: Vec<(String, Value)> = Vec::new();
    let deck = app.session.vj.clone();
    let mut scene_morph = deck.scene_morph_sec.clamp(0.0, 1.0);
    let mut scene_morph_changed = false;
    let osc_port = app.session.control.osc_port;
    let is_learning = app.session.control.learning.is_some();
    let map_count = app.session.control.mappings.len();
    let last_ctrl = app.session.control.last_message.clone();
    if osc_port.is_some() {
        let _ = app.session.execute("control.pollOsc", json!({}));
    }
    let now_ms = app.now() * 1000.0;

    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink(PAD)).id_salt("vj-workstation"));
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(&mut child, |ui| {
        // ---- Top transport / BPM / Master bar
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(crate::i18n::to_uppercase(tl!("VJ Workstation"))).font(Tokens::semibold(13.0)).color(t.accent));
            ui.separator();
            ui.label(egui::RichText::new(format!("{:.1} BPM", deck.bpm)).font(Tokens::semibold(12.5)).color(t.text));
            if ui.button(tl!("Tap Tempo")).clicked() {
                actions.push(("vj.tapTempo".into(), json!({"nowMs": now_ms})));
            }
            if ui.button(tl!("Populate Deck")).clicked() {
                actions.push(("vj.populateDemoDeck".into(), json!({})));
            }
            if ui.button(tl!("Clear All")).clicked() {
                actions.push(("vj.clearAll".into(), json!({})));
            }
            ui.separator();
            let blackout_lbl = if deck.blackout { format!("{} [ON]", crate::i18n::to_uppercase(tl!("Blackout"))) } else { tl!("Blackout").to_string() };
            if ui.selectable_label(deck.blackout, blackout_lbl).clicked() {
                actions.push(("vj.setMaster".into(), json!({"blackout": !deck.blackout})));
            }
            let strobe_lbl = if deck.strobe { format!("{} [ON]", crate::i18n::to_uppercase(tl!("Strobe"))) } else { tl!("Strobe").to_string() };
            if ui.selectable_label(deck.strobe, strobe_lbl).clicked() {
                actions.push(("vj.setMaster".into(), json!({"strobe": !deck.strobe})));
            }
            let freeze_lbl = if deck.freeze { format!("{} [ON]", crate::i18n::to_uppercase(tl!("Freeze"))) } else { tl!("Freeze").to_string() };
            if ui.selectable_label(deck.freeze, freeze_lbl).clicked() {
                actions.push(("vj.setMaster".into(), json!({"freeze": !deck.freeze})));
            }
        });

        ui.add_space(6.0);

        // ---- Scenes (1–8) + Perf Mode bar
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("{}:", tl!("Scenes"))).font(Tokens::semibold(11.5)).color(t.accent));
            for slot in 0..8usize {
                let has_snap = deck.scenes.get(slot).and_then(|s| s.as_ref()).is_some();
                let is_active = deck.active_scene == Some(slot);
                let lbl = if has_snap { format!("{}*", slot + 1) } else { format!("{}", slot + 1) };
                let resp = ui
                    .selectable_label(is_active, lbl)
                    .on_hover_text(if has_snap {
                        "Click to recall/morph scene; right-click to overwrite"
                    } else {
                        "Empty scene slot; right-click or click Store to capture"
                    });
                if resp.clicked() && has_snap {
                    actions.push(("vj.recallScene".into(), json!({"slot": slot, "morph": scene_morph})));
                } else if resp.secondary_clicked() {
                    actions.push(("vj.storeScene".into(), json!({"slot": slot})));
                }
            }
            if ui.small_button(tl!("Store")).on_hover_text("Store current deck into active/next scene slot").clicked() {
                let target_slot = deck
                    .active_scene
                    .or_else(|| deck.scenes.iter().position(|s| s.is_none()))
                    .unwrap_or(0);
                actions.push(("vj.storeScene".into(), json!({"slot": target_slot})));
            }
            ui.separator();
            if ui.add_sized([90.0, 16.0], egui::Slider::new(&mut scene_morph, 0.0..=1.0).text(tl!("Morph"))).changed() {
                scene_morph_changed = true;
            }
            ui.separator();
            let perf_lbl = if deck.performance_mode {
                format!("{} [ON]", crate::i18n::to_uppercase(tl!("Live Performance")))
            } else {
                tl!("Live Performance").to_string()
            };
            if ui.selectable_label(deck.performance_mode, perf_lbl).clicked() {
                actions.push(("vj.setMaster".into(), json!({"performanceMode": !deck.performance_mode})));
            }
        });

        ui.add_space(6.0);

        // ---- A/B Crossfader & Master Opacity
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(tl!("A/B Crossfader")).color(t.text_dim).size(11.5));
            let mut xf = deck.crossfader;
            if ui.add(egui::Slider::new(&mut xf, 0.0..=1.0).text("A ↔ B")).changed() {
                actions.push(("vj.setCrossfader".into(), json!({"value": xf})));
            }
            ui.separator();
            let mut master = deck.master_opacity;
            if ui.add(egui::Slider::new(&mut master, 0.0..=1.0).text(tl!("Master"))).changed() {
                actions.push(("vj.setMaster".into(), json!({"opacity": master})));
            }
        });

        ui.add_space(6.0);

        // ---- Collapsible StreamTube URL import bar
        let st_id = ui.make_persistent_id("vj-streamtube-bar-state");
        let mut st = ui.data_mut(|d| d.get_temp_mut_or_default::<StreamTubeBarState>(st_id).clone());
        let st_header = egui::RichText::new(tl!("StreamTube URL")).font(Tokens::semibold(11.5)).color(t.accent);
        egui::CollapsingHeader::new(st_header).id_salt("vj-streamtube-url").default_open(false).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut st.url)
                        .hint_text("https://youtube.com/watch?v=...")
                        .desired_width(260.0),
                );
                ui.label(egui::RichText::new("In (s)").color(t.text_dim).size(11.0));
                ui.add(egui::DragValue::new(&mut st.in_sec).range(0.0..=86_400.0).speed(0.5).fixed_decimals(1))
                    .on_hover_text("Optional trim-in seconds (0.0 = start of clip)");
                ui.label(egui::RichText::new("Out (s)").color(t.text_dim).size(11.0));
                ui.add(egui::DragValue::new(&mut st.out_sec).range(0.0..=86_400.0).speed(0.5).fixed_decimals(1))
                    .on_hover_text("Optional trim-out seconds (0.0 = full clip)");
                ui.separator();
                ui.label(egui::RichText::new("Layer").color(t.text_dim).size(11.0));
                ui.add(egui::DragValue::new(&mut st.vj_layer).range(0..=3).speed(0.1));
                ui.label(egui::RichText::new("Col").color(t.text_dim).size(11.0));
                ui.add(egui::DragValue::new(&mut st.vj_col).range(0..=7).speed(0.1));
            });
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                let url_trimmed = st.url.trim();
                let has_url = !url_trimmed.is_empty();
                if ui.add_enabled(has_url, egui::Button::new(tl!("Import URL"))).clicked() {
                    let payload = streamtube_payload(url_trimmed, st.in_sec, st.out_sec, &[("addToTimeline", json!(false))]);
                    actions.push(("streamtube.importUrl".into(), payload));
                }
                if ui.add_enabled(has_url, egui::Button::new(tl!("To Timeline"))).clicked() {
                    let payload = streamtube_payload(url_trimmed, st.in_sec, st.out_sec, &[("addToTimeline", json!(true))]);
                    actions.push(("streamtube.importUrl".into(), payload));
                }
                if ui.add_enabled(has_url, egui::Button::new(tl!("To VJ Pad"))).clicked() {
                    let payload = streamtube_payload(
                        url_trimmed,
                        st.in_sec,
                        st.out_sec,
                        &[("vjLayer", json!(st.vj_layer)), ("vjCol", json!(st.vj_col))],
                    );
                    actions.push(("streamtube.importToVjPad".into(), payload));
                }
                ui.separator();
                if ui.button(tl!("Sync StreamTube")).clicked() {
                    actions.push(("streamtube.syncLibrary".into(), json!({})));
                }
            });
        });
        ui.data_mut(|d| d.insert_temp(st_id, st));

        ui.add_space(8.0);

        // ---- Column Launch Header (Resolume Scene Launch)
        let n_cols = deck.layers.first().map(|l| l.clips.len()).unwrap_or(8).max(1);
        let strip_w = 180.0f32;
        let pad_gap = 4.0f32;
        let grid_w = (ui.available_width() - strip_w - 8.0).max(200.0);
        let pad_w = ((grid_w - pad_gap * (n_cols as f32 - 1.0)) / n_cols as f32).max(48.0);

        ui.horizontal(|ui| {
            ui.allocate_space(vec2(strip_w, 20.0));
            for col in 0..n_cols {
                if ui.add_sized([pad_w, 20.0], egui::Button::new(format!("Col {}", col + 1))).clicked() {
                    actions.push(("vj.triggerColumn".into(), json!({"col": col})));
                }
            }
        });

        ui.add_space(4.0);

        // ---- Layer Strips + Clip Trigger Pad Matrix
        for layer in &deck.layers {
            ui.horizontal(|ui| {
                // Layer mixer strip
                ui.vertical(|ui| {
                    ui.set_width(strip_w);
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(&layer.name).font(Tokens::semibold(11.5)).color(t.text));
                        if ui.small_button("■").on_hover_text("Stop Layer").clicked() {
                            actions.push(("vj.stopLayer".into(), json!({"layer": layer.index})));
                        }
                        if ui.selectable_label(layer.muted, "M").clicked() {
                            actions.push(("vj.setLayer".into(), json!({"layer": layer.index, "muted": !layer.muted})));
                        }
                        if ui.selectable_label(layer.solo, "S").clicked() {
                            actions.push(("vj.setLayer".into(), json!({"layer": layer.index, "solo": !layer.solo})));
                        }
                        let next_bus = match layer.bus {
                            VjBus::A => "B",
                            VjBus::B => "Bypass",
                            VjBus::Bypass => "A",
                        };
                        let bus_lbl = match layer.bus {
                            VjBus::A => "A",
                            VjBus::B => "B",
                            VjBus::Bypass => "—",
                        };
                        if ui.small_button(bus_lbl).on_hover_text("Cycle A / B / Bypass bus").clicked() {
                            actions.push(("vj.setLayer".into(), json!({"layer": layer.index, "bus": next_bus})));
                        }
                    });
                    ui.horizontal(|ui| {
                        let mut op = layer.opacity;
                        if ui.add_sized([86.0, 16.0], egui::Slider::new(&mut op, 0.0..=1.0).show_value(false)).changed() {
                            actions.push(("vj.setLayer".into(), json!({"layer": layer.index, "opacity": op})));
                        }
                        let next_bm_idx = (VjBlendMode::ALL.iter().position(|b| *b == layer.blend_mode).unwrap_or(0) + 1) % VjBlendMode::ALL.len();
                        if ui.small_button(layer.blend_mode.label()).clicked() {
                            actions.push(("vj.setLayer".into(), json!({"layer": layer.index, "blendMode": VjBlendMode::ALL[next_bm_idx].label()})));
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.selectable_label(layer.chroma_key.enabled, "Chroma").clicked() {
                            actions.push(("vj.setChromaKey".into(), json!({"layer": layer.index, "enabled": !layer.chroma_key.enabled})));
                        }
                        if ui.selectable_label(layer.luma_key.enabled, "Luma").clicked() {
                            actions.push(("vj.setLumaKey".into(), json!({"layer": layer.index, "enabled": !layer.luma_key.enabled})));
                        }
                        if ui.selectable_label(layer.warp.enabled, "Warp").clicked() {
                            actions.push(("vj.setWarp".into(), json!({"layer": layer.index, "enabled": !layer.warp.enabled})));
                        }
                    });
                });

                // Clip trigger pads
                for (col, slot_opt) in layer.clips.iter().enumerate() {
                    let active = layer.active_col == Some(col);
                    let (r, resp) = ui.allocate_exact_size(vec2(pad_w, 52.0), Sense::click());
                    let bg = if active {
                        t.accent
                    } else if slot_opt.is_some() {
                        if resp.hovered() { t.hover } else { t.field_bg }
                    } else {
                        t.panel_bg
                    };
                    let p = ui.painter();
                    p.rect_filled(r, 4.0, bg);
                    p.rect_stroke(r, 4.0, Stroke::new(if active { 2.0 } else { 1.0 }, if active { Color32::WHITE } else { t.field_border }), StrokeKind::Inside);
                    if let Some(slot) = slot_opt {
                        if let Some(k) = &slot.trigger_key {
                            p.text(pos2(r.min.x + 4.0, r.min.y + 4.0), egui::Align2::LEFT_TOP, format!("[{k}]"), Tokens::semibold(9.5), if active { Color32::BLACK } else { t.text_dim });
                        }
                        let short: String = slot.name.chars().take(10).collect();
                        p.text(r.center() + vec2(0.0, 5.0), egui::Align2::CENTER_CENTER, short, Tokens::ui(10.0), if active { Color32::BLACK } else { t.text });
                    } else {
                        p.text(r.center(), egui::Align2::CENTER_CENTER, "—", Tokens::ui(10.0), t.text_faint);
                    }
                    if resp.clicked() {
                        actions.push(("vj.triggerClip".into(), json!({"layer": layer.index, "col": col})));
                    }
                }
            });
            ui.add_space(4.0);
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // ---- Live Augmentation FX Rack (Master / Quick Add)
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("{}:", tl!("Live Master FX"))).font(Tokens::semibold(11.5)).color(t.text));
            for (kind, label) in [
                ("rgb_split", "+ RGB Split"),
                ("crt_vhs", "+ CRT / VHS"),
                ("kaleidoscope", "+ Kaleidoscope"),
                ("pixelate", "+ Pixelate"),
                ("strobe", "+ Strobe"),
                ("edge_glow", "+ Edge Glow"),
                ("video_interlace", "+ Interlace"),
                ("line_sync_disrupt", "+ Line/Sync"),
                ("analog_composite", "+ Analog"),
                ("pixel_sort", "+ Pixel Sort"),
                ("address_scramble", "+ Scramble"),
                ("datamosh", "+ Datamosh"),
            ] {
                if ui.small_button(label).clicked() {
                    actions.push(("vj.addEffect".into(), json!({"kind": kind})));
                }
            }
        });

        if !deck.master_fx.is_empty() {
            ui.add_space(4.0);
            for (idx, fx) in deck.master_fx.iter().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new(format!("#{} {}", idx + 1, fx.name)).font(Tokens::semibold(11.0)).color(t.accent));
                    for (k, &v) in &fx.params {
                        let mut val = v;
                        let range = vj_fx_param_range(k);
                        if ui.add(egui::Slider::new(&mut val, range).text(k)).changed() {
                            actions.push(("vj.setEffectParam".into(), json!({"index": idx, "param": k, "value": val})));
                        }
                    }
                });
            }
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // ---- Analog Composite, Interlacing & Digital Glitch Rig
        show_analog_glitch_controls(ui, &t, &deck.analog_glitch, &mut actions);

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // ---- 3D SDF Psychedelic Fractal Generator
        let frac = &deck.fractal;
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("{}:", tl!("3D Fractals"))).font(Tokens::semibold(11.5)).color(t.accent));
            let en_lbl = if frac.enabled { "ENABLED [ON]" } else { "Enable" };
            if ui.selectable_label(frac.enabled, en_lbl).clicked() {
                actions.push(("vj.setFractal".into(), json!({"enabled": !frac.enabled})));
            }
            ui.separator();
            for &(id, label) in FRACTAL_WORLDS {
                let is_active = frac.world_a == id;
                if ui.selectable_label(is_active, label).clicked() {
                    actions.push(("vj.setFractal".into(), json!({"enabled": true, "worldA": id})));
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let mut morph = frac.morph;
            if ui.add(egui::Slider::new(&mut morph, 0.0..=1.0).text(tl!("Morph"))).changed() {
                actions.push(("vj.setFractal".into(), json!({"morph": morph})));
            }
            let mut fold = frac.fold_scale;
            if ui.add(egui::Slider::new(&mut fold, 1.0..=4.0).text("Fold Scale")).changed() {
                actions.push(("vj.setFractal".into(), json!({"foldScale": fold})));
            }
            let mut fb = frac.feedback_amount;
            if ui.add(egui::Slider::new(&mut fb, 0.0..=0.95).text("Feedback")).changed() {
                actions.push(("vj.setFractal".into(), json!({"feedbackAmount": fb})));
            }
            let mut orbit = frac.orbit_shift;
            if ui.add(egui::Slider::new(&mut orbit, 0.0..=1.0).text("Orbit Trap")).changed() {
                actions.push(("vj.setFractal".into(), json!({"orbitShift": orbit})));
            }
        });

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // ---- Universal MIDI 1.0 & OSC 1.0 Controller Mapping + Learn
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("{}:", tl!("MIDI / OSC"))).font(Tokens::semibold(11.5)).color(t.accent));
            let learn_lbl = if is_learning {
                format!("{} [ARMED]", crate::i18n::to_uppercase(tl!("Learn")))
            } else {
                format!("{} ({})", tl!("Learn"), tl!("A/B Crossfader"))
            };
            if ui.selectable_label(is_learning, learn_lbl).clicked() {
                if is_learning {
                    actions.push(("control.learnCancel".into(), json!({})));
                } else {
                    actions.push(("control.learnStart".into(), json!({"command": "vj.setCrossfader", "valueKey": "value", "min": 0.0, "max": 1.0})));
                }
            }
            if ui.small_button("32-Key MIDI").clicked() {
                actions.push(("control.loadPreset".into(), json!({"preset": "midi_keyboard_32"})));
            }
            if ui.small_button("APC40 / Grid").clicked() {
                actions.push(("control.loadPreset".into(), json!({"preset": "apc40_launchpad"})));
            }
            if ui.small_button("TouchOSC").clicked() {
                actions.push(("control.loadPreset".into(), json!({"preset": "touchosc_resolume"})));
            }
            let osc_lbl = match osc_port {
                Some(p) => format!("OSC :{p} [ON]"),
                None => "Start OSC :7000".into(),
            };
            if ui.selectable_label(osc_port.is_some(), osc_lbl).clicked() {
                if osc_port.is_some() {
                    actions.push(("control.stopOsc".into(), json!({})));
                } else {
                    actions.push(("control.startOsc".into(), json!({"port": 7000})));
                }
            }
            ui.label(egui::RichText::new(format!("{map_count} maps")).color(t.text_dim).size(11.0));
            if !last_ctrl.is_empty() {
                ui.label(egui::RichText::new(format!("Last: {last_ctrl}")).color(t.text).size(11.0));
            }
        });
    });

    if scene_morph_changed {
        app.session.vj.scene_morph_sec = scene_morph;
    }
    for (cmd, p) in actions {
        if let Err(e) = app.session.execute(&cmd, p) {
            app.ui.status = e.to_string();
        }
    }
}

/// Physical parameter slider bounds for VJ Master/Layer FX slots (`SPEC.md` §2.3.D).
pub fn vj_fx_param_range(param_name: &str) -> std::ops::RangeInclusive<f32> {
    match param_name {
        "burst_phase_deg" => -180.0..=180.0,
        "rescan_rotate_deg" => -15.0..=15.0,
        "hsync_shear" | "vsync_roll" => -1.0..=1.0,
        "stride_skew" => -64.0..=64.0,
        "rescan_zoom" => 0.85..=1.15,
        "echo_decay" => 0.0..=0.98,
        "rescan_feedback" => 0.0..=0.95,
        "bandwidth_14mhz" => 0.05..=1.0,
        "seed" | "xor_mask" => 0.0..=65535.0,
        "max_span_px" => 4.0..=512.0,
        "posterize_levels" => 2.0..=64.0,
        "bit_crush_bits" => 1.0..=8.0,
        "block_size" | "line_height" => 1.0..=64.0,
        "mv_warp" => 0.0..=4.0,
        "rgb_split_px" | "offset_px" => 0.0..=32.0,
        "angle_deg" | "rotation_deg" => 0.0..=360.0,
        "segments" => 2.0..=16.0,
        "channel_shift" => 0.0..=3.0,
        other if other.contains("deg") => 0.0..=360.0,
        other if other.contains("px") || other.contains("size") => 0.0..=32.0,
        _ => 0.0..=1.0,
    }
}

fn show_analog_glitch_controls(ui: &mut egui::Ui, t: &Tokens, g: &VjAnalogGlitchState, actions: &mut Vec<(String, Value)>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(format!("{}:", tl!("Analog / Glitch"))).font(Tokens::semibold(11.5)).color(t.accent));
        for (preset, label) in [
            ("ntsc_bent", "NTSC Bent"),
            ("pal_bleed", "PAL Bleed"),
            ("databend_club", "Databend"),
            ("interlace_crt", "Interlace CRT"),
        ] {
            if ui.small_button(label).clicked() {
                actions.push(("skills.vjAnalogGlitch".into(), json!({"preset": preset})));
            }
        }
        ui.separator();
        if ui.small_button(tl!("Reset Feedback")).clicked() {
            actions.push(("vj.resetAnalogFeedback".into(), json!({})));
        }
    });
    ui.add_space(3.0);
    show_interlace_sync_row(ui, g, actions);
    show_analog_composite_row(ui, g, actions);
    show_digital_glitch_row(ui, g, actions);
}

fn show_interlace_sync_row(ui: &mut egui::Ui, g: &VjAnalogGlitchState, actions: &mut Vec<(String, Value)>) {
    ui.horizontal_wrapped(|ui| {
        let il_lbl = if g.interlace_enabled { "Interlace [ON]" } else { "Interlace" };
        if ui.selectable_label(g.interlace_enabled, il_lbl).clicked() {
            actions.push(("vj.setInterlace".into(), json!({"enabled": !g.interlace_enabled})));
        }
        let mut il_mix = g.interlace_mix;
        if ui.add(egui::Slider::new(&mut il_mix, 0.0..=1.0).text("Mix")).changed() {
            actions.push(("vj.setInterlace".into(), json!({"mix": il_mix})));
        }
        let mut comb = g.interlace_comb;
        if ui.add(egui::Slider::new(&mut comb, 0.0..=1.0).text("Comb")).changed() {
            actions.push(("vj.setInterlace".into(), json!({"comb": comb})));
        }
        ui.separator();
        let sync_lbl = if g.sync_enabled { "Sync Disrupt [ON]" } else { "Sync Disrupt" };
        if ui.selectable_label(g.sync_enabled, sync_lbl).clicked() {
            actions.push(("vj.setInterlace".into(), json!({"syncEnabled": !g.sync_enabled})));
        }
        let mut tear = g.hsync_tear;
        if ui.add(egui::Slider::new(&mut tear, 0.0..=1.0).text("H-Tear")).changed() {
            actions.push(("vj.setInterlace".into(), json!({"hsyncTear": tear})));
        }
        let mut shear = g.hsync_shear;
        if ui.add(egui::Slider::new(&mut shear, -1.0..=1.0).text("H-Shear")).changed() {
            actions.push(("vj.setInterlace".into(), json!({"hsyncShear": shear})));
        }
        let mut roll = g.vsync_roll;
        if ui.add(egui::Slider::new(&mut roll, -1.0..=1.0).text("V-Roll")).changed() {
            actions.push(("vj.setInterlace".into(), json!({"vsyncRoll": roll})));
        }
        let mut bits = g.bit_crush_bits as f32;
        if ui.add(egui::Slider::new(&mut bits, 1.0..=8.0).step_by(1.0).text("Bits")).changed() {
            actions.push(("vj.setInterlace".into(), json!({"bitCrushBits": bits.round()})));
        }
    });
}

fn show_analog_composite_row(ui: &mut egui::Ui, g: &VjAnalogGlitchState, actions: &mut Vec<(String, Value)>) {
    ui.horizontal_wrapped(|ui| {
        let an_lbl = if g.analog_enabled { "Analog Composite [ON]" } else { "Analog Composite" };
        if ui.selectable_label(g.analog_enabled, an_lbl).clicked() {
            actions.push(("vj.setAnalogComposite".into(), json!({"enabled": !g.analog_enabled})));
        }
        let next_std = if g.analog_standard == "PAL_443" { "NTSC_358" } else { "PAL_443" };
        if ui.small_button(&g.analog_standard).clicked() {
            actions.push(("vj.setAnalogComposite".into(), json!({"standard": next_std})));
        }
        let mut crawl = g.dot_crawl;
        if ui.add(egui::Slider::new(&mut crawl, 0.0..=1.0).text("Dot Crawl")).changed() {
            actions.push(("vj.setAnalogComposite".into(), json!({"dotCrawl": crawl})));
        }
        let mut phase = g.burst_phase_deg;
        if ui.add(egui::Slider::new(&mut phase, -180.0..=180.0).text("Burst °")).changed() {
            actions.push(("vj.setAnalogComposite".into(), json!({"burstPhaseDeg": phase})));
        }
        let mut fold = g.voltage_fold;
        if ui.add(egui::Slider::new(&mut fold, 0.0..=1.0).text("Fold")).changed() {
            actions.push(("vj.setAnalogComposite".into(), json!({"voltageFold": fold})));
        }
        let mut fb = g.rescan_feedback;
        if ui.add(egui::Slider::new(&mut fb, 0.0..=0.95).text("Rescan FB")).changed() {
            actions.push(("vj.setAnalogComposite".into(), json!({"rescanFeedback": fb})));
        }
    });
}

fn show_digital_glitch_row(ui: &mut egui::Ui, g: &VjAnalogGlitchState, actions: &mut Vec<(String, Value)>) {
    ui.horizontal_wrapped(|ui| {
        let ps_lbl = if g.pixel_sort_enabled { "Pixel Sort [ON]" } else { "Pixel Sort" };
        if ui.selectable_label(g.pixel_sort_enabled, ps_lbl).clicked() {
            actions.push(("vj.setGlitch".into(), json!({"pixelSortEnabled": !g.pixel_sort_enabled})));
        }
        let mut ps_lo = g.pixel_sort_low;
        if ui.add(egui::Slider::new(&mut ps_lo, 0.0..=1.0).text("Sort Thresh")).changed() {
            actions.push(("vj.setGlitch".into(), json!({"pixelSortLow": ps_lo})));
        }
        ui.separator();
        let sc_lbl = if g.scramble_enabled { "Scramble [ON]" } else { "Scramble" };
        if ui.selectable_label(g.scramble_enabled, sc_lbl).clicked() {
            actions.push(("vj.setGlitch".into(), json!({"scrambleEnabled": !g.scramble_enabled})));
        }
        let mut sc_amt = g.scramble_amount;
        if ui.add(egui::Slider::new(&mut sc_amt, 0.0..=1.0).text("Scramble")).changed() {
            actions.push(("vj.setGlitch".into(), json!({"scrambleAmount": sc_amt})));
        }
        ui.separator();
        let dm_lbl = if g.datamosh_enabled { "Datamosh [ON]" } else { "Datamosh" };
        if ui.selectable_label(g.datamosh_enabled, dm_lbl).clicked() {
            actions.push(("vj.setGlitch".into(), json!({"datamoshEnabled": !g.datamosh_enabled})));
        }
        let mut dm_amt = g.datamosh_amount;
        if ui.add(egui::Slider::new(&mut dm_amt, 0.0..=1.0).text("Datamosh")).changed() {
            actions.push(("vj.setGlitch".into(), json!({"datamoshAmount": dm_amt})));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::vj_fx_param_range;

    #[test]
    fn vj_fx_param_range_covers_signed_and_wide_bounds() {
        assert_eq!(vj_fx_param_range("burst_phase_deg"), -180.0..=180.0);
        assert_eq!(vj_fx_param_range("rescan_rotate_deg"), -15.0..=15.0);
        assert_eq!(vj_fx_param_range("hsync_shear"), -1.0..=1.0);
        assert_eq!(vj_fx_param_range("vsync_roll"), -1.0..=1.0);
        assert_eq!(vj_fx_param_range("stride_skew"), -64.0..=64.0);
        assert_eq!(vj_fx_param_range("rescan_zoom"), 0.85..=1.15);
        assert_eq!(vj_fx_param_range("seed"), 0.0..=65535.0);
        assert_eq!(vj_fx_param_range("xor_mask"), 0.0..=65535.0);
        assert_eq!(vj_fx_param_range("max_span_px"), 4.0..=512.0);
        assert_eq!(vj_fx_param_range("posterize_levels"), 2.0..=64.0);
        assert_eq!(vj_fx_param_range("bit_crush_bits"), 1.0..=8.0);
        assert_eq!(vj_fx_param_range("block_size"), 1.0..=64.0);
        assert_eq!(vj_fx_param_range("line_height"), 1.0..=64.0);
        assert_eq!(vj_fx_param_range("mv_warp"), 0.0..=4.0);
    }
}
