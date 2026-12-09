<div align="center">

# 🎬 Splicy Studio

### **Two Workstations. One Rust Engine. Linear NLE + Live VJ Performance.**

*A native, zero-bloat non-linear video editor, transcript-driven cutting room, Lumetri-class color suite, Moan-integrated audio mastering rack, and live 8-layer VJ performance workstation — built in pure Rust for **macOS**, **Linux**, **Windows**, and **SexOS**.*

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-2024%20Edition-CE422B?style=for-the-badge&logo=rust&logoColor=white" alt="Rust 2024" /></a>
  <img src="https://img.shields.io/badge/Platforms-macOS%20%7C%20Linux%20%7C%20Windows%20%7C%20SexOS-0A84FF?style=for-the-badge" alt="Platforms: macOS, Linux, Windows, SexOS" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0%20%7C%20Core%20MIT%2FApache--2.0-2EA043?style=for-the-badge" alt="License: GPL-3.0 / Core MIT-Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Modes-Linear%20NLE%20%2B%20Live%20VJ%20Workstation-9B51E0?style=for-the-badge" alt="Modes: Linear NLE + Live VJ Workstation" />
</p>

<p>
  <a href="#-visual-showcase">Showcase</a> •
  <a href="#-two-workstations-in-one-engine">NLE vs. Live VJ</a> •
  <a href="#-ai--mcp-control-splicy-studio---mcp">AI & MCP</a> •
  <a href="#-workspaces--tools-guide">Workspaces & Tools</a> •
  <a href="#-open-ecosystem--compatible-standards">Open Standards</a> •
  <a href="#-releases--downloads">Downloads</a> •
  <a href="#-build-from-source">Build</a>
</p>

</div>

---

## ✨ Visual Showcase

### Linear NLE Workstation — Timeline, Scopes, Lumetri Color & Transcript Editing

![Splicy Studio — Linear NLE Workstation](docs/images/splicy-nle-workstation.png)

### Live VJ Workstation — 8-Layer Clip Matrix, A/B Crossfader, BPM Sync & Live FX

![Splicy Studio — Live VJ Workstation Mode](docs/images/splicy-vj-workstation.png)

---

## ⚡ Two Workstations in One Engine

Splicy Studio unifies **post-production editing** and **live visual performance** inside a single deterministic Rust compositing, color, and audio engine — switch modes in one click without re-encoding or leaving your project.

| Capability | 🎞️ Linear NLE Workstation | 🎛️ Non-Linear Live VJ Workstation |
| :--- | :--- | :--- |
| **Inspiration** | Premiere Pro, Final Cut Pro, Kdenlive, Shotcut | Resolume Arena, ArKaos GrandVJ, openVJ |
| **Core Workflow** | Non-destructive magnetic timeline with ripple, roll, slip, slide, speed ramping & multi-track editing | 4–8 layer clip trigger matrix with keyboard shortcuts, column launch, and instant deck switching |
| **Mixing & Compositing** | Multi-track compositing, 84+ transitions, 111+ video effects, keying, motion stabilization | Hardware-style **A/B crossfader**, per-layer blend modes, live **ChromaKey** & **LumaKey** |
| **Timing & Reactivity** | Frame-accurate timecode, time remapping, optical/keyframe curves | **BPM tap-tempo**, beat-quantized clip triggers, **Live Clip Scratch/Loop**, and **Universal Modulation Matrix** driven by a **6-band Live FFT Bus** |
| **Color & Shaders** | Lumetri 3-way color wheels, RGB/luma curves, HSL Secondary, `.cube`/`.3dl` LUTs, `/color-look`, live scopes | Single-shader fused **`EffectGraph`** GPU pipeline, live **`naga` ISF→WGSL** shader execution, **HAP/BC1/BC3** playback, and 6 **3D SDF Fractals** |
| **Audio & Mastering** | Essential Sound, 55+ audio effects, **Moan `SXST` v1** stem round-trip, Voice Cleanup (20% dry mix), `-14 LUFS` normalizer, 3–30 band EQs | **6-band Live FFT Audio Bus** (`vj.feedAudioPcm`) & Moan stem-reactive modulation driving opacity, shader uniforms, and strobe triggers |
| **Spatial Output** | Broadcast & web mastering (H.264, AV1, WebM VP9/Opus) + NLE interchange + **16-language localization** | **4-corner projection mapping warp** for live stages, LED walls, and architectural surfaces |
| **Automation & AI** | Transcript Polish (Remove Restarts, Fix Word), **16 Splicy Smart Actions**, & native **MCP Server (`--mcp`)** | **Live GUI Stage Bridge (`--listen` / `--connect`)**, 6 hybrid VJ-NLE Smart Actions, and MIDI 1.0 / OSC 1.0 Learn |

---

## 🤖 AI & MCP Control (`splicy-studio --mcp`)

Splicy Studio includes a **native built-in Model Context Protocol (MCP) server** — no sidecars or external plugins required. Let any MCP-compatible AI agent edit timelines, build live VJ sets, patch audio-reactive modulation, compile ISF shaders to WGSL, or run any of Splicy's **16 Smart Actions** directly.

### Drop-In MCP Configuration

```json
{
  "mcpServers": {
    "splicy-studio": {
      "command": "splicy-studio",
      "args": ["--mcp"]
    }
  }
}
```

### Live GUI Stage Bridge (`--listen` / `--connect`)

Drive an interactive Splicy Studio window live on stage or in the cutting room over localhost TCP:

```sh
# 1. Start Splicy Studio GUI with the live control bridge
splicy-studio --listen 127.0.0.1:7070

# 2. Connect the MCP stdio server to your running GUI session
splicy-studio --mcp --connect 127.0.0.1:7070
```

The server exposes **6 curated MCP tools** (`splicy_smart_action`, `splicy_vj_live`, `splicy_mod_patch`, `splicy_gpu_shader`, `splicy_timeline_audio`, `splicy_run_command`), **5 live resources** (including `splicy://streamtube/library`), and **4 workflow prompts**.

### Hybrid VJ-NLE Smart Actions (6 New)

Alongside Splicy's 10 linear NLE Smart Actions (`/clean-up-audio`, `/even-levels`, `/duck-music`, `/color-look`, `/brand-style`, `/transitions`, `/auto-multicam`, `/beat-cut`, `/vertical-shorts`, `/lip-sync`), 6 new hybrid actions bridge live performance and post-production:

| Smart Action | What It Does |
| :--- | :--- |
| **`/vj-build-set`** | Auto-populates a BPM-synced multi-layer VJ clip matrix, column scenes, and blend/keying stack from project media or a vibe prompt |
| **`/vj-record-to-timeline`** | Records live VJ clip triggers, A/B crossfader moves, FX tweaks, and 3D SDF fractal morphs straight into editable NLE timeline clips & keyframes |
| **`/vj-vibe-look`** | Synthesizes a unified stage aesthetic combining a Lumetri color grade/LUT, live Augmentation FX rack, and 3D SDF fractal world |
| **`/vj-audio-react`** | Patches the **6-band Live FFT Bus** through the **Universal Modulation Matrix** to drive crossfader, opacity, FX intensity, and fractal morphs |
| **`/vj-stem-reactive`** | Routes separated **Moan** audio stems (drums, bass, vocals, synth) to dedicated visual modulation targets for instrument-aware stage reactions |
| **`/vj-auto-shorts`** | Finds peak energy drops in a recorded VJ performance and auto-cuts beat-synced 9:16 vertical shorts (`1080×1920`) |
| **`/import-url`** | Downloads and imports a YouTube or web video URL via StreamTube onto the timeline with optional `inSec`/`outSec` trim, SponsorBlock markers, and `.srt` auto-transcripts |
| **`/vj-import-url`** | Fetches a YouTube or web video URL via StreamTube and loads it straight into a live VJ clip pad with optional trim bounds |

---

## 📺 StreamTube YouTube/URL Import (NLE + VJ)

Pull YouTube and web media directly into either workstation through the built-in **StreamTube** bridge — no manual downloading, transcoding, or file juggling:

- **Paste-URL Import (`/import-url` & `streamtube.importUrl`)**: Paste any YouTube or supported web URL to fetch media straight into your Splicy bin and active timeline sequence.
- **Trim-on-Import (`inSec` / `outSec`)**: Clip only the exact segment you need during download so long streams and podcasts stay fast and lightweight.
- **SponsorBlock Markers**: Automatically imports SponsorBlock segment ranges as color-coded timeline markers for instant skipping or one-click removal.
- **`.srt` Auto-Transcripts**: Captions and subtitle tracks (`.srt`) are ingested automatically into Splicy's transcript editor for text-based cutting, **Remove Restarts**, and **Fix Word**.
- **One-Click VJ Pad Loading (`/vj-import-url` & `streamtube.importToVjPad`)**: Send any URL straight to a target layer and pad in the Live VJ clip matrix, ready for BPM-synced triggering and scratching.
- **Auto-Sync from StreamTube's Download Folder (`streamtube.syncLibrary`)**: Keep Splicy synced with your local StreamTube download library, searchable via `streamtube.search` and inspectable over MCP at `splicy://streamtube/library`.

---

## 🧭 Workspaces & Tools Guide

### 1. ✂️ Editing & Magnetic Timeline
Splicy's NLE workspace is built for speed and precision on long-form edits, documentaries, podcasts, and music videos:
- **Non-destructive magnetic timeline** with linked A/V clips, multi-track video/audio layering, markers, and compound edits.
- **84+ transitions** and **111+ video effects**, including transforms, motion stabilization, time remapping, and matte keying.
- **Zero-latency UI** rendered via `egui` / `sex-egui` with deterministic frame evaluation and **16-language localization**.

### 2. 📝 Transcript Polish & Splicy Smart Actions
Edit video like a document — powered by integrated speech alignment and native Splicy Studio slash commands:
- **Remove Restarts** — automatically detects and trims false starts, stumbles, and repeated takes directly from the transcript (`core/crates/edit/src/transcript/restarts.rs`).
- **Fix Word in Transcript** — correct misrecognized words and keep captions and timeline cuts in sync (`core/crates/edit/src/transcript/fix.rs`).
- **Splicy Smart Actions (`/skills`)** — invoke structured Voice Cleanup, Even Levels, Brand Styles, and look-building workflows directly from the command palette (such as `/color-look` for natural-language grade synthesis).

### 3. 🎨 Color Grading & Broadcast Video Scopes
A complete finishing suite built directly into the editor:
- **Lumetri-style Color Panel**: 3-way color wheels (Lift / Gamma / Gain), RGB & Luma curves, HSL Secondary qualification, exposure/temperature/tint/saturation controls, and creative vignettes.
- **LUT Pipeline**: native `.cube` and `.3dl` 1D/3D LUT loading with intensity blending.
- **Natural-Language `/color-look`**: describe a grade in plain English (e.g., *warm 35mm Kodak Portra with lifted shadows*) to dial in starting wheel, curve, and HSL parameters.
- **Real-Time Video Scopes**:
  - **Waveform** (Luma / RGB Overlay)
  - **RGB Parade**
  - **Histogram**
  - **YUV & HLS Vectorscopes** (with skin-tone line reference)

### 4. 🔊 Audio Mastering & Moan Integration
Broadcast-ready audio post-production without leaving Splicy — plus lossless round-trip handoff to **Moan** (the SexOS DAW):

| Audio Tool | Highlights |
| :--- | :--- |
| **Moan `SXST` v1 Round-Trip** | Export and re-import multi-track stems in SexOS's native `SXST` v1 stem container with sample-accurate timeline alignment |
| **Essential Sound** | Role-based dialogue, music, SFX, and ambience strips with one-click ducking and clarity presets |
| **Voice Cleanup** | Neural/spectral noise reduction blended with a **20% original dry mix** to preserve natural vocal air and prevent robotic artifacts |
| **Loudness Normalizer** | **One-Pass** real-time and **Two-Pass** mastering loudness normalization targeting **`-14 LUFS`** (streaming standard) or broadcast targets |
| **Multi-Band Graphic & Parametric EQs** | Precision **3, 8, 10, 15, 20, and 30-band** equalizers plus 55+ built-in audio DSP effects |

### 5. 🎛️ Live VJ Workstation
Switch to **Live VJ Mode** to turn Splicy Studio into a stage-ready visual instrument:
- **4–8 Layer Clip Trigger Matrix**: launch individual loops or entire horizontal columns via mouse or keyboard hotkeys.
- **A/B Crossfader**: assign any layer to Bus A or Bus B and mix smoothly between live visual stacks.
- **BPM Tap-Tempo, Live Clip Scratch/Loop & Audio-Reactive Modulation**: lock the global clock, scratch and ping-pong loop clips in real time (`vj.setTransport` / `vj.scratch`), and patch the **6-band Live FFT Bus** through the **Universal Modulation Matrix** to modulate opacity, zoom, glitch intensity, or shader uniforms.
- **Per-Layer Blending & Keying**: Add, Multiply, Screen, Overlay, Difference, and live **ChromaKey** / **LumaKey** directly on stage layers.
- **GPU-Accelerated FX, HAP & Shaders**:
  - **Single-Shader `EffectGraph` Fusion**: compiles chained Live Augmentation FX (`RGB Split / Glitch`, `CRT / VHS Scanlines`, `Kaleidoscope`, `Pixelate`, `Strobe`, `Edge Glow`) and color grades into a single WGSL compute pass.
  - **Live `naga` ISF → WGSL Execution**: parses Vidvox ISF (`.fs`) metadata headers (`INPUTS`, `PASSES`, `CATEGORIES`) and compiles GLSL directly to native WGSL on the fly.
  - **Pure-Rust HAP / BC1 / BC3 Playback**: low-overhead GPU-compressed texture playback for high-resolution stage loops.
  - **6 Real-Time 3D SDF Fractals**: Mandelbulb, Mandelbox Cathedral, KIFS Kaleidoscope, Menger Sponge Lattice, Apollonian Gasket, and Liquid Chrome Tunnel with audio-reactive morphing and feedback.
- **4-Corner Projection Mapping Warp**: interactively pin output corners to align visuals onto physical screens, stages, and architectural surfaces.

### 6. 🔄 Open Interchange & Delivery Formats
Move timelines seamlessly between Splicy Studio and industry NLEs, DAWs, and finishing suites:

| Category | Supported Formats |
| :--- | :--- |
| **Timeline Interchange** | **OTIO** (OpenTimelineIO), **FCPXML** (Final Cut Pro), **FCP7 XML**, **CMX 3600 EDL**, **AAF**, **OMF**, **ALE** |
| **Video & Web Delivery** | **H.264 MP4**, **AV1 MP4**, **WebM (VP9 + Opus)** |
| **Audio Stem Interchange** | **Moan `SXST` v1**, WAV / PCM stems |
| **Color & Shader Assets** | **`.cube`** & **`.3dl`** LUTs, **Vidvox ISF (`.fs`)** shaders |

---

## 🌐 Open Ecosystem & Compatible Standards

Splicy Studio embraces open, vendor-neutral creative standards so your assets, shaders, grades, and edits stay portable:

| Standard / Ecosystem | Role in Splicy Studio |
| :--- | :--- |
| **Vidvox ISF (`.fs`)** | Interactive Shader Format metadata parsing & live uniform binding for VJ generators and FX |
| **`.cube` / `.3dl` LUTs** | Industry-standard 1D and 3D color lookup tables for camera transforms and creative looks |
| **OTIO / FCPXML / FCP7 / EDL / AAF / OMF / ALE** | Round-trip timeline, cut list, and metadata interchange with DaVinci Resolve, Premiere Pro, Final Cut Pro, Avid, and Kdenlive |
| **Moan `SXST` v1** | Native SexOS multi-stem audio interchange container for lossless DAW round-trips |
| **frei0r** | Compatible open video effect plugin taxonomy and parameter model |
| **gl-transitions** | Compatible open GLSL transition library conventions |
| **OpenFX (OFX)** | Compatible open visual effects host/plugin standard |
| **RNNoise / `nnnoiseless`** | Compatible recurrent neural network speech denoising pipeline for Voice Cleanup |

---

## 📦 Releases & Downloads

Prebuilt binaries and SHA-256 checksums are published on the [**GitHub Releases**](https://github.com/xirtus/Splicy/releases) page for every tagged version (`v*`):

| Platform | Architecture / Target | Package | Download |
| :--- | :--- | :--- | :--- |
| **macOS** (Apple Silicon) | `aarch64-apple-darwin` | `.tar.gz` + `.sha256` | [Latest macOS ARM64](https://github.com/xirtus/Splicy/releases/latest) |
| **Linux** (x86_64) | `x86_64-unknown-linux-gnu` | `.tar.gz` + `.sha256` | [Latest Linux x86_64](https://github.com/xirtus/Splicy/releases/latest) |
| **Linux** (ARM64) | `aarch64-unknown-linux-gnu` | `.tar.gz` + `.sha256` | [Latest Linux ARM64](https://github.com/xirtus/Splicy/releases/latest) |
| **Windows** (x86_64) | `x86_64-pc-windows-msvc` | `.zip` + `.sha256` | [Latest Windows x64](https://github.com/xirtus/Splicy/releases/latest) |
| **Windows** (ARM64) | `aarch64-pc-windows-msvc` | `.zip` + `.sha256` | [Latest Windows ARM64](https://github.com/xirtus/Splicy/releases/latest) |
| **SexOS** (x86_64 PIE) | `x86_64-sex-std` | `.tar.gz` + `.sha256` (≤ 32 MiB PIE) | [Latest SexOS x86_64](https://github.com/xirtus/Splicy/releases/latest) |

> **Verify Downloads:** Every release includes a `SHA256SUMS.txt` file. Verify with `shasum -a 256 -c SHA256SUMS.txt` (macOS/Linux) or `Get-FileHash` (Windows PowerShell).

---

## 🛠️ Build from Source

Splicy Studio lives as the `apps/splicy-studio` submodule inside [SexOS](https://github.com/xirtus/sexos) and links SexOS's `sex-egui` (and `sex-std` on SexOS) by relative path (`../../crates/sex-egui`, `../../crates/sex-std`).

### 1. Clone with Submodules

```sh
git clone --recurse-submodules https://github.com/xirtus/sexos
cd sexos
```

### 2. Platform Build Commands

#### macOS (Apple Silicon & Intel)
```sh
cd apps/splicy-studio
cargo build --release
# Or fast host screenshot build:
cargo build --profile shot
./target/shot/splicy-studio --demo shot.png 1280 800
```

#### Linux (`x86_64` / `aarch64`)
```sh
cd apps/splicy-studio
cargo build --release
```

#### Windows (`x86_64-pc-windows-msvc`)
```powershell
cd apps\splicy-studio
cargo build --release
```

#### SexOS (`x86_64-sex-std` Native PIE Program Image)
```sh
# From the SexOS repository root:
bash scripts/build_splicy_studio.sh
```
SexOS's CI boots and verifies the resulting `x86_64-sex-std` PIE binary in QEMU via `scripts/program_splicy_studio_gate.py`.

---

## 📁 Repository Layout

```text
splicy-studio/
├── src/                  # Splicy Studio application shell (SexOS window + host demo/screenshot runner)
├── core/                 # Editing core: engine, renderer, codecs, color, scopes, audio-dsp,
│   └── crates/           #   edit (transcript/restarts/fix), interchange, export, ui-egui, etc.
├── shims/                # Lightweight stand-ins for desktop-only crates (eframe, filmcraft-gpu, craft-update)
├── docs/images/          # Showcase screenshots for Linear NLE and Live VJ Workstation modes
├── tests/                # Integration and UI verification tests
└── .github/workflows/    # Cross-platform CI & release packaging workflow
```

---

## 📄 Attribution & License

- **Splicy Studio (`src/`, top-level crate):** Licensed under **GPL-3.0-only** — see [`LICENSE`](LICENSE).
- **Editing Core (`core/`):** Began as **FilmCraft's** editing engine, renderer, codecs, export, and interface crates and carries Splicy's name. It remains dual-licensed under **MIT OR Apache-2.0** — see [`core/LICENSE-MIT`](core/LICENSE-MIT), [`core/LICENSE-APACHE`](core/LICENSE-APACHE), and [`core/NOTICE`](core/NOTICE).
- **Transcript Editing (`Remove Restarts` & `Fix Word in Transcript`):** [`core/crates/edit/src/transcript/restarts.rs`](core/crates/edit/src/transcript/restarts.rs) and [`core/crates/edit/src/transcript/fix.rs`](core/crates/edit/src/transcript/fix.rs) are adapted from [**Scarlet**](https://github.com/Forward-Future/scarlet) under the MIT License — see [`core/LICENSE-SCARLET-MIT`](core/LICENSE-SCARLET-MIT).
- **Earlier History:** Commits prior to the standalone submodule split live under `apps/splicy-studio` in [`xirtus/sexos`](https://github.com/xirtus/sexos).
