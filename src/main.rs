//! Splicy Studio: the SexOS video editor. Its editing core (core/: engine and egui
//! interface, which began as FilmCraft's MIT OR Apache-2.0 code) carries only Splicy's name;
//! sex-egui gives it the window, keys, pointer and a CPU painter, the way eframe does on a
//! desktop.
//!
//! On the host, `splicy-studio shot.png [WIDTH HEIGHT]` runs the same app through a few
//! frames and paints the last one with sex-egui's painter: what the window would show.
#[cfg(target_os = "hermit")]
extern crate sex_std;

use eframe::App;
use filmcraft_engine::Session;
use filmcraft_ui_egui::FilmcraftApp;
use serde_json::{Value, json};

#[cfg_attr(target_os = "hermit", allow(dead_code))]
mod mcp;

/// Return the value passed to `--flag VALUE` or `--flag=VALUE`.
#[cfg(not(target_os = "hermit"))]
fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            return iter.next().cloned();
        }
        if let Some(val) = arg.strip_prefix(&prefix) {
            return Some(val.to_string());
        }
    }
    None
}

/// SexOS's mark (the lips), drawn from the same outline as everywhere else in the system.
#[allow(dead_code, unused_imports)]
#[path = "../../../crates/sex-pdx/src/brand.rs"]
mod lips;

/// The lips as the header's mark: 96 pixels wide, sculpted crimson, alpha from coverage.
fn mark() -> egui::ColorImage {
    let w = 96u32;
    let h = lips::height_for(w);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let mut row = [0u8; 96];
    for y in 0..h {
        lips::coverage_row(w, y, &mut row);
        for x in 0..w {
            let c = lips::color_at_sculpted(lips::Tone::Crimson, x, y, w, h, 0);
            let i = ((y * w + x) * 4) as usize;
            rgba[i..i + 4].copy_from_slice(&[(c >> 16) as u8, (c >> 8) as u8, c as u8, row[x as usize]]);
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba)
}

/// The editing session. With `--demo` it holds the demo project. Otherwise each
/// media file named (`run splicy-studio @talk.webm @talk.words`) is imported, the first
/// gets a sequence of its own, and a `.words` transcript (`START_MS END_MS WORD` lines,
/// Splicy's format) becomes that clip's transcript, which the Text panel's
/// Transcript tab edits: select words, then extract (ripple delete) or lift. `--clean-up` removes
/// restarts and filler words; `--fix-word=FIND:REPLACE` corrects a word or phrase in the
/// transcript, keeping word times. `--export=` options
/// ([`exports`]) then export the sequence before the window opens.
fn session() -> Session {
    let mut session = Session::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--demo") {
        match session.execute("file.openDemoProject", json!({})) {
            Ok(_) => say("[splicy.studio.demo] opened"),
            Err(e) => say(&format!("[splicy.studio.demo.failed] {e}")),
        }
        exports(&mut session, &args);
        return session;
    }
    let mut media: Vec<&String> = Vec::new();
    let mut skip_next = false;
    for a in &args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--listen" || a == "--connect" || a == "--mcp-mode" || a == "--mcp-config" {
            skip_next = true;
            continue;
        }
        if !a.starts_with("--") && !a.ends_with(".words") && !a.ends_with(".png") && a.parse::<usize>().is_err() {
            media.push(a);
        }
    }
    if media.is_empty() {
        return session;
    }
    let first = match session.execute("file.import", json!({ "paths": media })) {
        Ok(r) => {
            let items: Vec<u64> = r["items"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
            say(&format!("[splicy.studio.imported] items={} errors={}", items.len(), r["errors"]));
            items.first().copied()
        }
        Err(e) => {
            say(&format!("[splicy.studio.import.failed] {e}"));
            None
        }
    };
    let Some(item) = first else { return session };
    match session.execute("file.newSequenceFromClip", json!({ "items": [item] })) {
        Ok(_) => say("[splicy.studio.sequence] made"),
        Err(e) => say(&format!("[splicy.studio.sequence.failed] {e}")),
    }
    if let Some(words) = args.iter().find(|a| a.ends_with(".words")) {
        match std::fs::read_to_string(words).map(|text| transcript(&text)) {
            Ok(t) => match session.execute("transcript.set", json!({ "item": item, "transcript": t })) {
                Ok(r) => say(&format!("[splicy.studio.transcript] words={}", r["words"])),
                Err(e) => say(&format!("[splicy.studio.transcript.failed] {e}")),
            },
            Err(e) => say(&format!("[splicy.studio.transcript.failed] {words}: {e}")),
        }
    }
    for fix in args.iter().filter_map(|a| a.strip_prefix("--fix-word=")) {
        let Some((find, replace)) = fix.split_once(':') else {
            say(&format!("[splicy.studio.fixword.failed] {fix}: use --fix-word=FIND:REPLACE"));
            continue;
        };
        match session.execute("transcript.fixWord", json!({ "find": find, "replace": replace })) {
            Ok(r) => say(&format!("[splicy.studio.fixword] fixed={}", r["fixed"])),
            Err(e) => say(&format!("[splicy.studio.fixword.failed] {e}")),
        }
    }
    if args.iter().any(|a| a == "--clean-up") {
        clean_up(&mut session);
    }
    exports(&mut session, &args);
    session
}

/// `--clean-up`: the Text panel's Remove Restarts (phrases said twice, the first saying goes)
/// then Remove Filler Words, as one would click them, reporting what each took out.
fn clean_up(session: &mut Session) {
    let found = session.execute("transcript.findRestarts", json!({})).map(|r| r["restarts"].as_array().map_or(0, Vec::len));
    for (cmd, what) in [("transcript.removeRestarts", "restarts"), ("transcript.removeFillers", "fillers")] {
        match session.execute(cmd, json!({})) {
            Ok(r) => say(&format!("[splicy.studio.cleanup] {what}={} ticks={}", r["removed"], r["ticks"])),
            Err(e) => say(&format!("[splicy.studio.cleanup.failed] {what}: {e}")),
        }
    }
    match found {
        Ok(n) => say(&format!("[splicy.studio.cleanup] found_restarts={n}")),
        Err(e) => say(&format!("[splicy.studio.cleanup.failed] find: {e}")),
    }
}

/// `--export=FORMAT:FILE[:SECONDS]` (any number of them): export the sequence's first SECONDS
/// (default 2, `all` for the whole sequence) as FORMAT (`webm`, `av1`, `h264`, `wav`...) before the window opens, the way the
/// Export panel does, and say what was written. Gates and scripts use it.
fn exports(session: &mut Session, args: &[String]) {
    for spec in args.iter().filter_map(|a| a.strip_prefix("--export=")) {
        let mut parts = spec.splitn(3, ':');
        let (Some(format), Some(path)) = (parts.next(), parts.next()) else {
            say(&format!("[splicy.studio.export.failed] {spec}: use --export=FORMAT:FILE[:SECONDS]"));
            continue;
        };
        let start = std::time::Instant::now();
        let request = match parts.next() {
            Some("all") => json!({ "path": path, "format": format, "range": "entire", "wait": true }),
            seconds => {
                let seconds: f64 = seconds.and_then(|s| s.parse().ok()).unwrap_or(2.0);
                json!({ "path": path, "format": format, "range": "custom", "startSeconds": 0, "endSeconds": seconds, "wait": true })
            }
        };
        match session.execute("file.exportMedia", request) {
            Ok(r) if r["result"].is_object() => {
                let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                say(&format!("[splicy.studio.export] format={format} file={path} bytes={bytes} ms={}", start.elapsed().as_millis()));
            }
            Ok(r) => say(&format!("[splicy.studio.export.failed] format={format} file={path}: {r}")),
            Err(e) => say(&format!("[splicy.studio.export.failed] format={format} file={path}: {e}")),
        }
    }
}

/// Splicy's `.words` lines as an engine transcript (times in the engine's ticks).
fn transcript(text: &str) -> Value {
    let tick = |ms: i64| ms * (filmcraft_time::TICKS_PER_SECOND as i64 / 1000);
    let words: Vec<Value> = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let (start, end) = (f.next()?.parse::<i64>().ok()?, f.next()?.parse::<i64>().ok()?);
            let word = f.collect::<Vec<_>>().join(" ");
            (!word.is_empty() && end > start).then(|| json!({ "text": word, "start": tick(start), "end": tick(end) }))
        })
        .collect();
    json!({ "language": "en", "source": "imported", "words": words })
}

fn say(line: &str) {
    println!("{line}");
    #[cfg(target_os = "hermit")]
    sex_std::record(line);
}

/// One eframe pass: input rewrite, logic, then the interface.
fn pass(app: &mut FilmcraftApp, frame: &mut eframe::Frame, ctx: &egui::Context, mut raw: egui::RawInput) -> egui::FullOutput {
    app.raw_input_hook(ctx, &mut raw);
    ctx.run_ui(raw, |ui| {
        app.logic(ui.ctx(), frame);
        app.ui(ui, frame);
    })
}

#[cfg(target_os = "hermit")]
fn main() {
    let gpu = filmcraft_gpu::GpuEngine::probe();
    say(&format!("[splicy.studio.gpu] name={} backend={:?} hw={}", gpu.info().name, gpu.info().backend, gpu.is_hardware_gpu()));
    filmcraft_ui_egui::brand::set_mark(mark());
    let mut app = FilmcraftApp::new(session());
    let mut frame = eframe::Frame::new();
    say("[splicy.studio.ready]");
    sex_egui::run_frames(sex_egui::Options::new("Splicy"), move |ctx, raw| pass(&mut app, &mut frame, ctx, raw))
}

#[cfg(not(target_os = "hermit"))]
fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(client) = flag_value(&raw_args, "--mcp-config") {
        let mode = match flag_value(&raw_args, "--mcp-mode") {
            Some(raw) => match mcp::McpPermissionMode::parse(&raw) {
                Some(m) => m,
                None => {
                    eprintln!("invalid --mcp-mode `{raw}` (expected: observe, edit, full, full_control)");
                    std::process::exit(2);
                }
            },
            None => mcp::McpPermissionMode::FullControl,
        };
        let connect_addr = flag_value(&raw_args, "--connect");
        match mcp::mcp_config_snippet(&client, mode, connect_addr.as_deref()) {
            Ok(snippet) => {
                println!("{snippet}");
                return;
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        }
    }
    if raw_args.iter().any(|a| a == "--mcp") {
        let connect_addr = flag_value(&raw_args, "--connect");
        let mode = match flag_value(&raw_args, "--mcp-mode") {
            Some(raw) => match mcp::McpPermissionMode::parse(&raw) {
                Some(m) => m,
                None => {
                    eprintln!("invalid --mcp-mode `{raw}` (expected: observe, edit, full, full_control)");
                    std::process::exit(2);
                }
            },
            None => mcp::McpPermissionMode::FullControl,
        };
        mcp::run_stdio(connect_addr, mode);
        return;
    }
    if raw_args.iter().any(|a| a == "--gpu-info") {
        let gpu = filmcraft_gpu::GpuEngine::probe();
        println!("{}", serde_json::to_string_pretty(gpu.info()).unwrap_or_default());
        return;
    }
    let bridge = flag_value(&raw_args, "--listen").and_then(|addr| match mcp::LiveBridge::bind(&addr) {
        Ok(b) => {
            say(&format!("[splicy.mcp.listen] listening on {}", b.local_addr()));
            Some(b)
        }
        Err(e) => {
            say(&format!("[splicy.mcp.listen.failed] {addr}: {e}"));
            None
        }
    });
    let args: Vec<String> = raw_args.iter().filter(|a| !a.starts_with("--") && (a.ends_with(".png") || a.parse::<usize>().is_ok())).cloned().collect();
    let out = args.first().cloned().unwrap_or_else(|| "splicy-studio.png".into());
    let width: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(1280);
    let height: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(800);
    filmcraft_ui_egui::brand::set_mark(mark());
    let mut app = FilmcraftApp::new(session());
    let mut frame = eframe::Frame::new();
    let ctx = egui::Context::default();
    let mut painter = sex_egui::Painter::new();
    let start = std::time::Instant::now();
    let mut pixels = vec![0u32; width * height];
    let mut stats = Default::default();
    // The interface loads its fonts and lays its docks out over the first frames.
    for _ in 0..12 {
        if let Some(b) = bridge.as_ref() {
            b.poll(&mut app.session);
        }
        let raw = sex_egui::raw_input(width, height, 1.0, ctx.zoom_factor(), start.elapsed().as_secs_f64(), Vec::new());
        let output = pass(&mut app, &mut frame, &ctx, raw);
        stats = painter.paint(&ctx, output, &mut sex_egui::raster::Target { pixels: &mut pixels, width, height, stride: width });
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    println!("[splicy.studio.frame] w={width} h={height} meshes={} triangles={} ms={}", stats.meshes, stats.triangles, start.elapsed().as_millis());
    let file = std::fs::File::create(&out).expect("create the screenshot");
    let mut png = png::Encoder::new(std::io::BufWriter::new(file), width as u32, height as u32);
    png.set_color(png::ColorType::Rgb);
    png.set_depth(png::BitDepth::Eight);
    let rgb: Vec<u8> = pixels.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]).collect();
    png.write_header().and_then(|mut w| w.write_image_data(&rgb)).expect("write the screenshot");
    println!("[splicy.studio.shot] {out}");
}
