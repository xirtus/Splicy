//! StreamTube YouTube/URL Import, Trimming, Library Auto-Sync & VJ Pad Loader (`streamtube.*`).
//!
//! Supports:
//! - Parsing YouTube video IDs (`watch?v=`, `youtu.be/`, `shorts/`, `embed/`, `live/`, `m.youtube.com/`, raw 11-char ID)
//!   and playlist IDs (`list=`).
//! - Parsing `.srt` captions into word-level `(start_ms, end_ms, word)` tuples and attaching them
//!   to imported media items as native `filmcraft_project::Transcript`s.
//! - Resolving media files in priority order: explicit `localPath` -> local cache (`<cache_dir>/<id>.mp4|.webm`)
//!   -> StreamTube HTTP/1.1 bridge (`/prepare`, `/download`, `/metadata`, `/captions`)
//!   -> optional desktop `yt-dlp` fallback (with `--download-sections` when trimmed).
//! - Native project import into a `"StreamTube"` bin, optional trimmed placement on timeline V1
//!   with SponsorBlock `Marker`s, and direct VJ pad assignment (`s.vj.layers[li].clips[col]`).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use filmcraft_color::ColorInfo;
use filmcraft_media::{MediaInfo, MediaKind, VideoStreamInfo};
use filmcraft_project::{
    BinEntry, BinId, ItemId, ItemKind, Label, Marker, MarkerId, MarkerKind, MediaClip, MediaRef, Project, SequenceSettings, TrackKind, Transcript, Word,
};
use filmcraft_time::{FrameRate, Tick, TimeRange};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, str_p, u64_p};
use crate::vj::{DEFAULT_KEY_GRID, VjClipSlot, VjLayer, VjTriggerMode};
use crate::{EngineError, Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal: true, named: crate::commands::NamedKeys::NONE }
}

fn query(id: &'static str, label: &'static str, params: &'static str, run: Run) -> CommandSpec {
    CommandSpec { id, label, menu: &[], shortcut: None, params, enabled: always, run, journal: false, named: crate::commands::NamedKeys::NONE }
}

// ------------------------------------------------------------------------------------- data model

/// Record of a single StreamTube URL or synced local library import.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct StreamTubeImportRecord {
    pub video_id: String,
    pub url: String,
    pub title: String,
    pub local_path: String,
    pub item_id: Option<ItemId>,
    pub in_sec: Option<f64>,
    pub out_sec: Option<f64>,
    pub vj_layer: Option<usize>,
    pub vj_col: Option<usize>,
    pub caption_words: usize,
    pub sponsor_markers: usize,
}

/// Session-scoped StreamTube configuration and import history.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct StreamTubeState {
    pub bridge_url: Option<String>,
    pub cache_dir: String,
    pub sync_dir: Option<String>,
    pub imported: Vec<StreamTubeImportRecord>,
}

impl Default for StreamTubeState {
    fn default() -> Self {
        let cache_dir = crate::temp_dir().join("splicy-streamtube").to_string_lossy().to_string();
        Self { bridge_url: None, cache_dir, sync_dir: None, imported: Vec::new() }
    }
}

// ------------------------------------------------------------------------------------- commands

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "streamtube.setBridge",
            "Configure StreamTube Bridge & Cache",
            &["File", "StreamTube"],
            r#"{"bridgeUrl":str?,"cacheDir":str?,"syncDir":str?}"#,
            always,
            set_bridge,
        ),
        query("streamtube.status", "StreamTube Status", "{}", status),
        query("streamtube.search", "Search StreamTube Bridge", r#"{"query":str}"#, search),
        spec(
            "streamtube.importUrl",
            "Import YouTube / StreamTube URL (/import-url)",
            &["File", "StreamTube"],
            r#"{"url":str,"inSec":n?,"outSec":n?,"addToTimeline":bool=false,"vjLayer":n?,"vjCol":n?,"localPath":str?,"title":str?,"srt":str?,"sponsorSegments":[[start,end,category],...]?}"#,
            always,
            import_url,
        ),
        spec(
            "streamtube.importToVjPad",
            "Import URL to VJ Pad (/vj-import-url)",
            &["VJ", "StreamTube"],
            r#"{"url":str,"inSec":n?,"outSec":n?,"vjLayer":n=0,"vjCol":n?,"localPath":str?,"title":str?,"srt":str?,"sponsorSegments":[[start,end,category],...]?}"#,
            always,
            import_to_vj_pad,
        ),
        spec(
            "streamtube.syncLibrary",
            "Sync StreamTube Media Folder",
            &["File", "StreamTube"],
            r#"{"dir":str?}"#,
            always,
            sync_library,
        ),
    ]
}

/// Dispatch `/import-url` and `/vj-import-url` slash commands called through `skills.run`.
pub(crate) fn run_slash_command(s: &mut Session, head: &str, rest: &str, args: &mut Value) -> Option<Result<Value>> {
    match head {
        "import-url" | "streamtube" => {
            if !rest.is_empty() && args.get("url").is_none() {
                args["url"] = json!(rest);
            }
            Some(import_url(s, args))
        }
        "vj-import-url" | "vj-import" => {
            if !rest.is_empty() && args.get("url").is_none() {
                args["url"] = json!(rest);
            }
            Some(import_to_vj_pad(s, args))
        }
        _ => None,
    }
}

// ------------------------------------------------------------------------------------- URL & SRT parsers

fn is_valid_yt_id(s: &str) -> bool {
    s.len() == 11 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn strip_scheme(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("https://").or_else(|| s.strip_prefix("http://")) {
        return rest;
    }
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("https://") {
        &s[8..]
    } else if lower.starts_with("http://") {
        &s[7..]
    } else {
        s
    }
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        let mut kv = pair.splitn(2, '=');
        let k = kv.next()?;
        let v = kv.next().unwrap_or("");
        if k == key && !v.is_empty() {
            return Some(v);
        }
    }
    None
}

/// Extract an 11-character YouTube video ID from standard URLs (`watch?v=`, `youtu.be/`,
/// `shorts/`, `embed/`, `live/`, `m.youtube.com/`) or a raw 11-character ID.
pub fn parse_youtube_id(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if is_valid_yt_id(trimmed) {
        return Some(trimmed.to_string());
    }
    let without_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let no_scheme = strip_scheme(without_frag);
    let (host_raw, rest) = no_scheme.split_once('/')?;
    let host = host_raw.split(':').next().unwrap_or(host_raw).to_ascii_lowercase();
    let (path, query) = match rest.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (rest, None),
    };

    if host == "youtu.be" || host == "www.youtu.be" {
        let seg = path.split('/').find(|s| !s.is_empty())?;
        return is_valid_yt_id(seg).then(|| seg.to_string());
    }

    let is_yt_host = matches!(
        host.as_str(),
        "youtube.com" | "www.youtube.com" | "m.youtube.com" | "music.youtube.com" | "youtube-nocookie.com" | "www.youtube-nocookie.com"
    );
    if !is_yt_host {
        return None;
    }

    if let Some(q) = query
        && let Some(v) = query_param(q, "v")
        && is_valid_yt_id(v)
    {
        return Some(v.to_string());
    }

    let mut segs = path.split('/').filter(|s| !s.is_empty());
    let first = segs.next()?;
    if matches!(first, "shorts" | "embed" | "live" | "v") {
        let id = segs.next()?;
        if is_valid_yt_id(id) {
            return Some(id.to_string());
        }
    }
    None
}

/// Extract a YouTube playlist ID (`list=...`) from a URL or query string.
pub fn parse_playlist_id(input: &str) -> Option<String> {
    let trimmed = input.trim();
    let without_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let query = without_frag.split_once('?')?.1;
    let val = query_param(query, "list")?;
    let valid = !val.is_empty() && val.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    valid.then(|| val.to_string())
}

fn parse_srt_timestamp_ms(s: &str) -> Option<u64> {
    let clean = s.trim().split_whitespace().next()?;
    let (hms, ms_str) = clean.split_once(',').or_else(|| clean.split_once('.'))?;
    let mut parts = hms.split(':');
    let h: u64 = parts.next()?.parse().ok()?;
    let m: u64 = parts.next()?.parse().ok()?;
    let sec: u64 = parts.next()?.parse().ok()?;
    let ms_digits = if ms_str.len() >= 3 { &ms_str[..3] } else { ms_str };
    let mut ms: u64 = ms_digits.parse().ok()?;
    if ms_digits.len() == 1 {
        ms *= 100;
    } else if ms_digits.len() == 2 {
        ms *= 10;
    }
    Some(((h * 3600 + m * 60 + sec) * 1000) + ms)
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn push_cue_words(start_ms: u64, end_ms: u64, text: &str, out: &mut Vec<(u64, u64, String)>) {
    let cleaned = strip_html_tags(text);
    let words: Vec<&str> = cleaned.split_whitespace().filter(|w| !w.is_empty()).collect();
    if words.is_empty() {
        return;
    }
    let span = end_ms.saturating_sub(start_ms);
    let count = words.len() as u64;
    for (idx, w) in words.into_iter().enumerate() {
        let i = idx as u64;
        let w_start = start_ms + (span * i) / count;
        let w_end = start_ms + (span * (i + 1)) / count;
        out.push((w_start, w_end.max(w_start), w.to_string()));
    }
}

/// Parse standard `.srt` subtitle cues (`HH:MM:SS,mmm --> HH:MM:SS,mmm`) into word-level
/// `(start_ms, end_ms, word)` tuples distributed evenly across each cue's duration.
pub fn parse_srt_to_words(srt: &str) -> Vec<(u64, u64, String)> {
    let mut out = Vec::new();
    let lines: Vec<&str> = srt.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx].trim().trim_start_matches('\u{feff}');
        if let Some((lhs, rhs)) = line.split_once("-->")
            && let (Some(start_ms), Some(end_ms)) = (parse_srt_timestamp_ms(lhs), parse_srt_timestamp_ms(rhs))
        {
            idx += 1;
            let mut text_parts = Vec::new();
            while idx < lines.len() {
                let tl = lines[idx].trim();
                if tl.is_empty() {
                    break;
                }
                text_parts.push(tl);
                idx += 1;
            }
            push_cue_words(start_ms, end_ms, &text_parts.join(" "), &mut out);
        }
        idx += 1;
    }
    out
}

// ------------------------------------------------------------------------------------- HTTP/1.1 & yt-dlp helpers

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(all(not(target_os = "hermit"), not(target_arch = "wasm32")))]
fn decode_chunked_body(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[pos..pos + rel_end]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        pos += rel_end + 2;
        if chunk_len == 0 || pos + chunk_len > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    out
}

#[cfg(all(not(target_os = "hermit"), not(target_arch = "wasm32")))]
fn parse_http_base(base_url: &str) -> std::result::Result<(String, String, String), String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.to_ascii_lowercase().starts_with("https://") {
        return Err("StreamTube bridge client uses plain HTTP (`http://host:port`)".into());
    }
    let rest = strip_scheme(trimmed);
    let (host_port, base_path) = match rest.split_once('/') {
        Some((h, p)) => (h, format!("/{}", p.trim_matches('/'))),
        None => (rest, String::new()),
    };
    if host_port.is_empty() {
        return Err("empty bridge host".into());
    }
    let connect_addr = if host_port.contains(':') { host_port.to_string() } else { format!("{host_port}:80") };
    Ok((connect_addr, host_port.to_string(), base_path))
}

#[cfg(all(not(target_os = "hermit"), not(target_arch = "wasm32")))]
fn http_get(base_url: &str, path_and_query: &str) -> std::result::Result<(u16, Vec<u8>), String> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    let (addr, host_header, base_path) = parse_http_base(base_url)?;
    let rel = if path_and_query.starts_with('/') { path_and_query.to_string() } else { format!("/{path_and_query}") };
    let full_path = format!("{base_path}{rel}");

    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("bridge connect `{addr}`: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let req = format!("GET {full_path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\nUser-Agent: Splicy-Studio/1.0\r\n\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| format!("bridge write: {e}"))?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| format!("bridge read: {e}"))?;

    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| "malformed HTTP response from StreamTube bridge".to_string())?;
    let header_text = String::from_utf8_lossy(&raw[..sep]);
    let status = header_text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| "missing HTTP status code from StreamTube bridge".to_string())?;

    let body_raw = &raw[sep + 4..];
    let is_chunked = header_text.lines().any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body = if is_chunked { decode_chunked_body(body_raw) } else { body_raw.to_vec() };
    Ok((status, body))
}

#[cfg(any(target_os = "hermit", target_arch = "wasm32"))]
fn http_get(_base_url: &str, _path_and_query: &str) -> std::result::Result<(u16, Vec<u8>), String> {
    Err("StreamTube HTTP bridge is unavailable on this target".into())
}

#[cfg(all(not(target_os = "hermit"), not(target_arch = "wasm32")))]
fn download_via_yt_dlp(url: &str, out_path: &Path, in_sec: Option<f64>, out_sec: Option<f64>) -> std::result::Result<(), String> {
    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut cmd = std::process::Command::new("yt-dlp");
    cmd.arg("-f").arg("best[ext=mp4]/best").arg("-o").arg(out_path);
    if in_sec.is_some() || out_sec.is_some() {
        let start = in_sec.unwrap_or(0.0).max(0.0);
        let section = match out_sec {
            Some(end) if end > start => format!("*{start:.3}-{end:.3}"),
            _ => format!("*{start:.3}-inf"),
        };
        cmd.arg("--download-sections").arg(section);
    }
    cmd.arg(url);
    let output = cmd.output().map_err(|e| format!("yt-dlp unavailable: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("yt-dlp failed: {}", stderr.trim()));
    }
    if out_path.exists() { Ok(()) } else { Err("yt-dlp exited successfully but output file was not created".into()) }
}

#[cfg(any(target_os = "hermit", target_arch = "wasm32"))]
fn download_via_yt_dlp(_url: &str, _out_path: &Path, _in_sec: Option<f64>, _out_sec: Option<f64>) -> std::result::Result<(), String> {
    Err("yt-dlp fallback is unavailable on this target".into())
}

// ------------------------------------------------------------------------------------- command handlers

fn set_bridge(s: &mut Session, p: &Value) -> Result<Value> {
    if let Some(v) = p.get("bridgeUrl") {
        s.streamtube.bridge_url = v.as_str().map(str::trim).filter(|u| !u.is_empty()).map(str::to_string);
    }
    if let Some(dir) = str_p(p, "cacheDir").map(str::trim).filter(|d| !d.is_empty()) {
        s.streamtube.cache_dir = dir.to_string();
    }
    if let Some(v) = p.get("syncDir") {
        s.streamtube.sync_dir = v.as_str().map(str::trim).filter(|d| !d.is_empty()).map(str::to_string);
    }
    status(s, p)
}

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    serde_json::to_value(&s.streamtube).map_err(|e| EngineError::Other(e.to_string()))
}

fn search(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "streamtube.search";
    let q = str_p(p, "query").map(str::trim).filter(|q| !q.is_empty()).ok_or_else(|| bad(CMD, "need `query`"))?;
    let Some(base_url) = s.streamtube.bridge_url.clone() else {
        return Err(EngineError::Other(
            "StreamTube bridge URL is not configured. Call `streamtube.setBridge` with `{\"bridgeUrl\": \"http://127.0.0.1:8787\"}` first.".into(),
        ));
    };
    let path = format!("/search?q={}", url_encode(q));
    let (code, body) = http_get(&base_url, &path).map_err(EngineError::Other)?;
    if !(200..300).contains(&code) {
        return Err(EngineError::Other(format!("StreamTube search failed with HTTP {code}: {}", String::from_utf8_lossy(&body))));
    }
    if let Ok(parsed) = serde_json::from_slice::<Value>(&body) {
        Ok(parsed)
    } else {
        Ok(json!({"status": code, "query": q, "body": String::from_utf8_lossy(&body)}))
    }
}

// ------------------------------------------------------------------------------------- import helpers

struct BridgeExtras {
    title: Option<String>,
    srt: Option<String>,
    sponsor_segments: Vec<(f64, f64, String)>,
}

fn parse_sponsor_segments_val(v: Option<&Value>) -> Vec<(f64, f64, String)> {
    let Some(arr) = v.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in arr {
        if let Some(tuple) = entry.as_array()
            && tuple.len() >= 2
            && let (Some(st), Some(en)) = (tuple[0].as_f64(), tuple[1].as_f64())
        {
            let cat = tuple.get(2).and_then(Value::as_str).unwrap_or("sponsor").to_string();
            if st.is_finite() && en.is_finite() && en > st {
                out.push((st.max(0.0), en.max(0.0), cat));
            }
        } else if let Some(obj) = entry.as_object()
            && let (Some(st), Some(en)) = (obj.get("start").and_then(Value::as_f64), obj.get("end").and_then(Value::as_f64))
        {
            let cat = obj.get("category").and_then(Value::as_str).unwrap_or("sponsor").to_string();
            if st.is_finite() && en.is_finite() && en > st {
                out.push((st.max(0.0), en.max(0.0), cat));
            }
        }
    }
    out
}

fn fetch_bridge_media(base_url: &str, video_id: &str, cache_dir: &str) -> std::result::Result<(String, BridgeExtras), String> {
    let _ = http_get(base_url, &format!("/prepare/{video_id}"));
    let (dl_code, bytes) = http_get(base_url, &format!("/download/{video_id}"))?;
    if !(200..300).contains(&dl_code) || bytes.is_empty() {
        return Err(format!("bridge /download/{video_id} returned HTTP {dl_code}"));
    }
    let dir = Path::new(cache_dir);
    let _ = std::fs::create_dir_all(dir);
    let out_path = dir.join(format!("{video_id}.mp4"));
    std::fs::write(&out_path, &bytes).map_err(|e| format!("write cache `{}`: {e}", out_path.display()))?;

    let mut extras = BridgeExtras { title: None, srt: None, sponsor_segments: Vec::new() };
    if let Ok((200..300, meta_bytes)) = http_get(base_url, &format!("/metadata/{video_id}?segments=1"))
        && let Ok(meta) = serde_json::from_slice::<Value>(&meta_bytes)
    {
        extras.title = meta.get("title").and_then(Value::as_str).map(str::to_string);
        extras.sponsor_segments = parse_sponsor_segments_val(meta.get("sponsorSegments").or_else(|| meta.get("segments")));
    }
    if let Ok((200..300, srt_bytes)) = http_get(base_url, &format!("/captions/{video_id}.srt"))
        && let Ok(text) = String::from_utf8(srt_bytes)
        && !text.trim().is_empty()
    {
        extras.srt = Some(text);
    }
    Ok((out_path.to_string_lossy().to_string(), extras))
}

fn resolve_media_file(
    s: &Session,
    url: &str,
    video_id: &str,
    local_path: Option<&str>,
    in_sec: Option<f64>,
    out_sec: Option<f64>,
) -> Result<(String, Option<BridgeExtras>)> {
    // 1. Explicit localPath
    if let Some(lp) = local_path.map(str::trim).filter(|p| !p.is_empty()) {
        return Ok((lp.to_string(), None));
    }

    // 2. Existing cached file (<cache_dir>/<id>.mp4 or .webm)
    let cache = Path::new(&s.streamtube.cache_dir);
    for ext in ["mp4", "webm"] {
        let candidate = cache.join(format!("{video_id}.{ext}"));
        if candidate.is_file() {
            return Ok((candidate.to_string_lossy().to_string(), None));
        }
    }

    // 3. StreamTube Bridge HTTP download
    let mut bridge_err = None;
    if let Some(base_url) = s.streamtube.bridge_url.as_deref() {
        match fetch_bridge_media(base_url, video_id, &s.streamtube.cache_dir) {
            Ok((path, extras)) => return Ok((path, Some(extras))),
            Err(e) => bridge_err = Some(e),
        }
    }

    // 4. Desktop yt-dlp fallback
    let target = cache.join(format!("{video_id}.mp4"));
    match download_via_yt_dlp(url, &target, in_sec, out_sec) {
        Ok(()) => Ok((target.to_string_lossy().to_string(), None)),
        Err(yt_err) => {
            let detail = match bridge_err {
                Some(be) => format!("bridge error ({be}); {yt_err}"),
                None => format!("no cached file and no bridge configured; {yt_err}"),
            };
            Err(EngineError::Other(format!("failed to resolve media for `{video_id}`: {detail}")))
        }
    }
}

fn find_or_create_streamtube_bin(s: &mut Session) -> Result<BinId> {
    for entry in &s.project.root.children {
        if let BinEntry::Bin(bin) = entry
            && bin.name == "StreamTube"
        {
            return Ok(bin.id);
        }
    }
    s.edit("New StreamTube Bin", |pr, _| Ok(pr.add_bin("StreamTube", None)))
}

fn import_media_into_project(
    s: &mut Session,
    resolved_path: &str,
    display_title: &str,
    bin_id: BinId,
    fallback_dur_sec: f64,
) -> Result<ItemId> {
    if let Ok(res) = s.execute("file.import", json!({"paths": [resolved_path], "bin": bin_id.0}))
        && let Some(raw_id) = res.get("items").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_u64)
    {
        let item_id = ItemId(raw_id);
        let name = display_title.to_string();
        s.edit("Rename StreamTube Item", |pr, _| {
            if let Some(it) = pr.item_mut(item_id) {
                it.name = name;
            }
            Ok(())
        })?;
        return Ok(item_id);
    }

    // Fallback: if the file exists (e.g. a format not natively demuxed by filmcraft-media or a test asset),
    // register a native MediaClip pointing to the file so trimming, transcripts, timeline & VJ pads still work.
    let file_size = s.services.file_size(resolved_path).ok().or_else(|| std::fs::metadata(resolved_path).ok().map(|m| m.len()));
    if file_size.is_none() {
        return Err(EngineError::Other(format!("media file not found: `{resolved_path}`")));
    }
    let dur_sec = fallback_dur_sec.max(1.0);
    let ext = Path::new(resolved_path).extension().and_then(|e| e.to_str()).unwrap_or("mp4").to_ascii_lowercase();
    let info = MediaInfo {
        name: display_title.to_string(),
        kind: MediaKind::Movie,
        duration: Tick::from_seconds_f64(dur_sec),
        video: Some(VideoStreamInfo {
            width: 1920,
            height: 1080,
            frame_rate: FrameRate::from_f64(30.0),
            par: (1, 1),
            codec: if ext == "webm" { "vp9".into() } else { "h264".into() },
            pixel_format: "yuv420p".into(),
            color: ColorInfo::default(),
            has_alpha: false,
            bitrate: None,
            hdr: None,
            color_assumed: None,
        }),
        audio_streams: Vec::new(),
        container: ext,
        start_timecode: None,
        file_size,
    };
    let path_s = resolved_path.to_string();
    let title_s = display_title.to_string();
    s.media.allow(resolved_path);
    s.edit("Import StreamTube Media", |pr, _| {
        Ok(pr.add_item(
            &title_s,
            Label::Iris,
            ItemKind::Media(Box::new(MediaClip {
                media: MediaRef::File { path: path_s },
                info,
                interpret: Default::default(),
                mark_in: None,
                mark_out: None,
                markers: Vec::new(),
                offline: false,
                proxy: None,
                identity: None,
            })),
            Some(bin_id),
        ))
    })
}

fn attach_srt_transcript(s: &mut Session, item_id: ItemId, srt: &str) -> Result<usize> {
    let parsed = parse_srt_to_words(srt);
    let count = parsed.len();
    if count == 0 {
        return Ok(0);
    }
    let words = parsed
        .into_iter()
        .map(|(st_ms, en_ms, text)| {
            let st = Tick::from_seconds_f64(st_ms as f64 / 1000.0);
            let en = Tick::from_seconds_f64(en_ms.max(st_ms + 1) as f64 / 1000.0);
            Word::new(text, st, en)
        })
        .collect();
    let mut transcript = Transcript { language: "en".into(), source: "streamtube".into(), speakers: Vec::new(), words };
    transcript.normalize();
    s.edit("Attach StreamTube Captions", |pr, _| {
        pr.transcripts.insert(item_id, Arc::new(transcript));
        Ok(())
    })?;
    Ok(count)
}

fn item_duration_secs(s: &Session, item_id: ItemId) -> f64 {
    match s.project.item(item_id).map(|i| &i.kind) {
        Some(ItemKind::Media(m)) => m.duration().seconds().max(0.0),
        _ => 0.0,
    }
}

fn place_on_timeline(
    s: &mut Session,
    item_id: ItemId,
    display_title: &str,
    in_sec: Option<f64>,
    out_sec: Option<f64>,
    sponsor_segments: &[(f64, f64, String)],
) -> Result<usize> {
    let item_dur = item_duration_secs(s, item_id);
    let src_in_s = in_sec.unwrap_or(0.0).max(0.0);
    let src_out_s = match out_sec {
        Some(o) if o > src_in_s => o,
        _ if item_dur > src_in_s => item_dur,
        _ => src_in_s + 10.0,
    };
    let clip_dur_s = (src_out_s - src_in_s).max(0.1);
    let title = display_title.to_string();
    let segs = sponsor_segments.to_vec();

    s.edit("Add StreamTube Clip to Timeline", |pr: &mut Project, st| {
        let seq_id = match st.active_sequence.filter(|id| pr.sequence(*id).is_some()) {
            Some(id) => id,
            None => {
                let mut settings = SequenceSettings::default();
                settings.width = 1920;
                settings.height = 1080;
                settings.frame_rate = FrameRate::from_f64(30.0);
                let id = pr.new_sequence("StreamTube Edit", settings, 1, 1, None);
                st.active_sequence = Some(id);
                st.playheads.insert(id, Tick::ZERO);
                id
            }
        };

        let (rate, place_at) = {
            let seq = pr.sequence(seq_id).ok_or(EngineError::NoSequence)?;
            let end_v1 = seq.video_tracks.first().and_then(|t| t.items.iter().map(|it| it.range().end()).max()).unwrap_or(Tick::ZERO);
            (seq.settings.frame_rate, end_v1)
        };

        let src_in = rate.snap(Tick::from_seconds_f64(src_in_s));
        let dur = rate.snap(Tick::from_seconds_f64(clip_dur_s)).max(rate.frame_duration());
        let mut ti = pr
            .make_track_item(item_id, TrackKind::Video, place_at, TimeRange::new(src_in, dur), rate)
            .ok_or_else(|| EngineError::Other("failed to create track item for imported media".into()))?;
        ti.name = title;

        let marker_ids: Vec<MarkerId> = (0..segs.len()).map(|_| MarkerId(pr.alloc_id())).collect();
        let seq = pr.sequence_mut(seq_id).ok_or(EngineError::NoSequence)?;
        if let Some(v1) = seq.video_tracks.first_mut() {
            v1.items.push(ti);
        }
        let mut added_markers = 0usize;
        for ((seg_start, seg_end, category), mid) in segs.iter().zip(marker_ids) {
            let rel_start = (*seg_start - src_in_s).max(0.0);
            let m_start = place_at + rate.snap(Tick::from_seconds_f64(rel_start));
            let m_dur = rate.snap(Tick::from_seconds_f64((*seg_end - *seg_start).max(0.0)));
            seq.markers.push(Marker {
                url: String::new(),
                author: "StreamTube SponsorBlock".into(),
                custom_color: None,
                id: mid,
                start: m_start,
                duration: m_dur,
                name: format!("SponsorBlock: {category}"),
                comment: format!("{category} ({seg_start:.1}s–{seg_end:.1}s)"),
                kind: MarkerKind::Segmentation,
                color: Label::Mango,
            });
            added_markers += 1;
        }
        Ok(added_markers)
    })
}

fn first_empty_col(layer: &VjLayer) -> usize {
    layer.clips.iter().position(|slot| slot.is_none()).unwrap_or(0)
}

fn assign_vj_pad(
    s: &mut Session,
    item_id: ItemId,
    display_title: &str,
    vj_layer: usize,
    vj_col: Option<usize>,
    in_sec: Option<f64>,
    out_sec: Option<f64>,
) -> Option<(usize, usize, Option<String>)> {
    if s.vj.layers.is_empty() {
        return None;
    }
    let li = vj_layer.min(s.vj.layers.len() - 1);
    let dur_secs = item_duration_secs(s, item_id);
    let layer = &mut s.vj.layers[li];
    if layer.clips.is_empty() {
        return None;
    }
    let col = vj_col.unwrap_or_else(|| first_empty_col(layer)).min(layer.clips.len() - 1);
    let trigger_key = DEFAULT_KEY_GRID.get(li).and_then(|row| row.get(col)).map(|k| (*k).to_string());

    layer.clips[col] = Some(VjClipSlot {
        name: display_title.to_string(),
        item_id: Some(item_id),
        color_hex: "#ff3b6b".into(),
        trigger_key: trigger_key.clone(),
        trigger_mode: VjTriggerMode::Latch,
        speed: 1.0,
    });
    layer.active_col = Some(col);

    if in_sec.is_some() || out_sec.is_some() {
        let total = dur_secs.max(out_sec.unwrap_or(0.0)).max(1.0);
        let lo = in_sec.unwrap_or(0.0).max(0.0) / total;
        let hi = match out_sec {
            Some(o) if o > 0.0 => o / total,
            _ => 1.0,
        };
        let lo_c = lo.clamp(0.0, 1.0);
        let hi_c = hi.clamp(lo_c, 1.0);
        layer.transport.loop_in = lo_c;
        layer.transport.loop_out = hi_c;
        layer.transport.position = lo_c;
    }

    Some((li, col, trigger_key))
}

fn derive_video_id(url: &str, local_path: Option<&str>) -> Option<String> {
    if let Some(id) = parse_youtube_id(url) {
        return Some(id);
    }
    if let Some(lp) = local_path
        && let Some(stem) = Path::new(lp).file_stem().and_then(|s| s.to_str())
        && !stem.trim().is_empty()
    {
        return Some(stem.trim().to_string());
    }
    let cleaned: String = url
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(32)
        .collect();
    if cleaned.is_empty() { None } else { Some(cleaned) }
}

fn import_url(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "streamtube.importUrl";
    let url = str_p(p, "url").map(str::trim).unwrap_or("");
    let local_path = str_p(p, "localPath").map(str::trim).filter(|lp| !lp.is_empty());
    if url.is_empty() && local_path.is_none() {
        return Err(bad(CMD, "need `url` or `localPath`"));
    }

    let video_id = derive_video_id(url, local_path).ok_or_else(|| bad(CMD, "could not derive videoId from `url` or `localPath`"))?;
    let in_sec = f64_p(p, "inSec").filter(|v| v.is_finite() && *v >= 0.0);
    let out_sec = f64_p(p, "outSec").filter(|v| v.is_finite() && *v > 0.0);
    let add_to_timeline = bool_p(p, "addToTimeline").unwrap_or(false);
    let vj_layer_param = u64_p(p, "vjLayer").map(|v| v as usize);
    let vj_col_param = u64_p(p, "vjCol").map(|v| v as usize);

    let (resolved_path, bridge_extras) = resolve_media_file(s, url, &video_id, local_path, in_sec, out_sec)?;

    let display_title = str_p(p, "title")
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .or_else(|| bridge_extras.as_ref().and_then(|e| e.title.clone()))
        .unwrap_or_else(|| video_id.clone());

    let srt_text = str_p(p, "srt")
        .map(str::to_string)
        .or_else(|| bridge_extras.as_ref().and_then(|e| e.srt.clone()));

    let mut sponsor_segments = parse_sponsor_segments_val(p.get("sponsorSegments"));
    if sponsor_segments.is_empty()
        && let Some(extras) = &bridge_extras
    {
        sponsor_segments = extras.sponsor_segments.clone();
    }

    let bin_id = find_or_create_streamtube_bin(s)?;
    let fallback_dur = out_sec.unwrap_or(30.0).max(in_sec.unwrap_or(0.0) + 1.0);
    let item_id = import_media_into_project(s, &resolved_path, &display_title, bin_id, fallback_dur)?;

    let caption_words = match srt_text.as_deref() {
        Some(srt) if !srt.trim().is_empty() => attach_srt_transcript(s, item_id, srt)?,
        _ => 0,
    };

    let sponsor_markers = if add_to_timeline {
        place_on_timeline(s, item_id, &display_title, in_sec, out_sec, &sponsor_segments)?
    } else {
        0
    };

    let vj_pad = if vj_layer_param.is_some() || vj_col_param.is_some() {
        assign_vj_pad(s, item_id, &display_title, vj_layer_param.unwrap_or(0), vj_col_param, in_sec, out_sec)
    } else {
        None
    };

    let record = StreamTubeImportRecord {
        video_id: video_id.clone(),
        url: url.to_string(),
        title: display_title.clone(),
        local_path: resolved_path.clone(),
        item_id: Some(item_id),
        in_sec,
        out_sec,
        vj_layer: vj_pad.as_ref().map(|(l, _, _)| *l),
        vj_col: vj_pad.as_ref().map(|(_, c, _)| *c),
        caption_words,
        sponsor_markers,
    };
    s.streamtube.imported.push(record);

    let vj_pad_json = match vj_pad {
        Some((layer, col, trigger_key)) => json!({"layer": layer, "col": col, "triggerKey": trigger_key}),
        None => Value::Null,
    };

    Ok(json!({
        "videoId": video_id,
        "itemId": item_id.0,
        "localPath": resolved_path,
        "title": display_title,
        "addedToTimeline": add_to_timeline,
        "vjPad": vj_pad_json,
        "captionWords": caption_words,
        "sponsorMarkers": sponsor_markers,
    }))
}

fn import_to_vj_pad(s: &mut Session, p: &Value) -> Result<Value> {
    let mut forwarded = if p.is_object() { p.clone() } else { json!({}) };
    let layer = u64_p(&forwarded, "vjLayer").map(|v| v as usize).unwrap_or(0);
    forwarded["vjLayer"] = json!(layer);
    if forwarded.get("vjCol").is_none() {
        let col = s.vj.layers.get(layer).map(first_empty_col).unwrap_or(0);
        forwarded["vjCol"] = json!(col);
    }
    import_url(s, &forwarded)
}

fn is_syncable_media_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(ext.to_ascii_lowercase().as_str(), "mp4" | "webm" | "mkv" | "mov")
}

fn collect_media_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = std::fs::read_dir(dir).map_err(|e| EngineError::Other(format!("cannot scan `{}`: {e}", dir.display())))?;
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_syncable_media_ext(p))
        .collect();
    files.sort();
    Ok(files)
}

fn sync_library(s: &mut Session, p: &Value) -> Result<Value> {
    let dir_str = str_p(p, "dir")
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(str::to_string)
        .or_else(|| s.streamtube.sync_dir.clone())
        .unwrap_or_else(|| s.streamtube.cache_dir.clone());

    let dir = Path::new(&dir_str);
    if !dir.exists() {
        return Ok(json!({"synced": 0, "dir": dir_str, "items": []}));
    }

    let files = collect_media_files(dir)?;
    let mut synced_items = Vec::new();
    for file in files {
        let path_str = file.to_string_lossy().to_string();
        if s.streamtube.imported.iter().any(|r| r.local_path == path_str) {
            continue;
        }
        let stem = file.file_stem().and_then(|st| st.to_str()).unwrap_or("clip");
        let sibling_srt = file.with_extension("srt");
        let srt = std::fs::read_to_string(&sibling_srt).ok();
        let mut params = json!({
            "url": "",
            "localPath": path_str,
            "title": stem,
        });
        if let Some(srt_text) = srt {
            params["srt"] = json!(srt_text);
        }
        let imported = import_url(s, &params)?;
        synced_items.push(imported);
    }

    Ok(json!({
        "synced": synced_items.len(),
        "dir": dir_str,
        "items": synced_items,
    }))
}

// ------------------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_youtube_url_variants() {
        assert_eq!(parse_youtube_id("dQw4w9WgXcQ"), Some("dQw4w9WgXcQ".into()));
        assert_eq!(parse_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s"), Some("dQw4w9WgXcQ".into()));
        assert_eq!(parse_youtube_id("https://youtu.be/dQw4w9WgXcQ?si=abc"), Some("dQw4w9WgXcQ".into()));
        assert_eq!(parse_youtube_id("https://youtube.com/shorts/AbCdEf1234_"), Some("AbCdEf1234_".into()));
        assert_eq!(parse_youtube_id("https://www.youtube.com/embed/1234567890-?autoplay=1"), Some("1234567890-".into()));
        assert_eq!(parse_youtube_id("https://youtube.com/live/abcdefghijk"), Some("abcdefghijk".into()));
        assert_eq!(parse_youtube_id("https://m.youtube.com/watch?list=PL123&v=dQw4w9WgXcQ"), Some("dQw4w9WgXcQ".into()));
        assert_eq!(parse_youtube_id("https://example.com/watch?v=dQw4w9WgXcQ"), None);
        assert_eq!(parse_youtube_id("too_short"), None);
    }

    #[test]
    fn parses_playlist_id() {
        assert_eq!(
            parse_playlist_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL_123-abc#t=5"),
            Some("PL_123-abc".into())
        );
        assert_eq!(parse_playlist_id("https://youtu.be/dQw4w9WgXcQ"), None);
    }

    #[test]
    fn parses_srt_cues_to_word_timings() {
        let srt = "1\r\n00:00:01,000 --> 00:00:03,000\r\n<i>Hello</i> world\r\n\r\n2\n00:00:04,500 --> 00:00:05,500\nStreamTube!\n";
        let words = parse_srt_to_words(srt);
        assert_eq!(words.len(), 3);
        assert_eq!(words[0], (1000, 2000, "Hello".into()));
        assert_eq!(words[1], (2000, 3000, "world".into()));
        assert_eq!(words[2], (4500, 5500, "StreamTube!".into()));
    }

    #[test]
    fn import_url_timeline_vj_pad_captions_and_sync() {
        let mut s = Session::default();
        let tmp = crate::private_temp_dir().unwrap().join("streamtube_unit_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let clip_a = tmp.join("dQw4w9WgXcQ.mp4");
        std::fs::write(&clip_a, b"dummy mp4 bytes").unwrap();

        let st = s.execute("streamtube.setBridge", json!({"cacheDir": tmp.to_string_lossy(), "syncDir": tmp.to_string_lossy()})).unwrap();
        assert_eq!(st["cacheDir"].as_str(), Some(tmp.to_string_lossy().as_ref()));

        let srt = "1\n00:00:00,000 --> 00:00:02,000\nNever gonna give\n";
        let res = s
            .execute(
                "streamtube.importUrl",
                json!({
                    "url": "https://youtu.be/dQw4w9WgXcQ",
                    "inSec": 2.0,
                    "outSec": 10.0,
                    "addToTimeline": true,
                    "vjLayer": 0,
                    "vjCol": 2,
                    "title": "Demo Track",
                    "srt": srt,
                    "sponsorSegments": [[3.0, 5.5, "sponsor"]],
                }),
            )
            .unwrap();

        assert_eq!(res["videoId"], "dQw4w9WgXcQ");
        assert_eq!(res["addedToTimeline"], true);
        assert_eq!(res["captionWords"], 3);
        assert_eq!(res["sponsorMarkers"], 1);
        assert_eq!(res["vjPad"]["layer"], 0);
        assert_eq!(res["vjPad"]["col"], 2);
        assert_eq!(res["vjPad"]["triggerKey"], "3");

        let seq = s.active_sequence().unwrap();
        assert_eq!(seq.video_tracks[0].items.len(), 1);
        assert_eq!(seq.markers.len(), 1);
        assert!(s.vj.layers[0].clips[2].is_some());
        assert!(s.vj.layers[0].transport.loop_in > 0.0);
        assert!(s.vj.layers[0].transport.loop_out <= 1.0);

        // Add a second file + sibling .srt and test syncLibrary
        let clip_b = tmp.join("second_clip.webm");
        std::fs::write(&clip_b, b"dummy webm").unwrap();
        std::fs::write(tmp.join("second_clip.srt"), "1\n00:00:00,000 --> 00:00:01,000\nSynced clip\n").unwrap();

        let synced = s.execute("streamtube.syncLibrary", json!({})).unwrap();
        assert_eq!(synced["synced"], 1);
        assert_eq!(synced["items"][0]["captionWords"], 2);

        // Second sync should be idempotent (0 new items)
        let synced2 = s.execute("streamtube.syncLibrary", json!({})).unwrap();
        assert_eq!(synced2["synced"], 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn slash_commands_import_url_and_vj_import_url() {
        let mut s = Session::default();
        let tmp = crate::private_temp_dir().unwrap().join("streamtube_slash_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("AbCdEf1234_.mp4"), b"dummy").unwrap();
        s.execute("streamtube.setBridge", json!({"cacheDir": tmp.to_string_lossy()})).unwrap();

        let r1 = s.execute("skills.run", json!({"command": "/import-url https://youtube.com/shorts/AbCdEf1234_"})).unwrap();
        assert_eq!(r1["videoId"], "AbCdEf1234_");

        let r2 = s.execute("skills.run", json!({"command": "/vj-import-url https://youtu.be/AbCdEf1234_"})).unwrap();
        assert_eq!(r2["vjPad"]["layer"], 0);
        assert_eq!(r2["vjPad"]["col"], 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
