//! Royalty-free exports from Splicy's own encoders: VP9 (WebM) and AV1 (MP4) pictures, Opus
//! sound, and the WebM writer. All three codecs are pure Rust (craft-libs), so they run wherever
//! Splicy runs, SexOS included, with no hardware encoder.
use super::convert::{rgba_to_yuv420_8, rgba_to_yuv420_8_serial};
use super::format::{ExportSettings, Format};
use super::registry::{AudioEncoder, EncodedPacket, EncoderFrame, PrepareAhead, VideoEncoder};
use super::stats::{Stage, timed};
use super::{ExportError, FrameRate, Out, Result, SampleEntry};
use craft_audio_opus::opus::encoder::Encoder as OpusEncoder;
use craft_media::matroska::{MkvWriter, MuxOptions, TrackKind, TrackSpec};
use filmcraft_isobmff::{CodecConfig, FourCc, OpusConfig};
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};

/// Opus codes 48 kHz only.
pub const OPUS_RATE: u32 = 48_000;
/// Samples per channel in one Opus packet (20 ms).
const OPUS_FRAME: usize = OpusEncoder::FRAME_SIZE;
/// What WebM players decode before a seek point so Opus has settled (RFC 7845 recommends 80 ms).
const OPUS_SEEK_PRE_ROLL_NS: u64 = 80_000_000;

/// Maximum concurrent GOPs in flight for VP9 / AV1 parallel encoding.
const MAX_IN_FLIGHT_GOPS: usize = 10;
/// Memory budget for queued YUV420 frames across in-flight GOPs (2 GiB; workers recycle frames as
/// soon as each frame is coded).
const GOP_MEM_BUDGET: u64 = 2 << 30;
/// Recycled YUV420 plane sets kept in the encoder's buffer pool.
const MAX_YUV_POOL: usize = 32;

type Yuv420 = (Vec<u8>, Vec<u8>, Vec<u8>);

/// Deterministic GOP pipeline depth derived purely from picture size and keyframe interval so
/// output bytes and mux interleaving are identical across any core count.
fn gop_pipeline_depth(w: u32, h: u32, gop_len: usize) -> usize {
    let cw = u64::from(w).div_ceil(2);
    let ch = u64::from(h).div_ceil(2);
    let frame_bytes = u64::from(w).saturating_mul(u64::from(h)).saturating_add(cw.saturating_mul(ch).saturating_mul(2)).max(1);
    let gop_bytes = frame_bytes.saturating_mul(gop_len.max(1) as u64).max(1);
    usize::try_from((GOP_MEM_BUDGET / gop_bytes).clamp(1, MAX_IN_FLIGHT_GOPS as u64)).unwrap_or(1)
}

/// Recycle a YUV420 plane set back into `pool` when it has space.
fn recycle_yuv(pool: &Mutex<Vec<Yuv420>>, planes: Yuv420) {
    let mut g = pool.lock().unwrap_or_else(PoisonError::into_inner);
    if g.len() < MAX_YUV_POOL {
        g.push(planes);
    }
}

/// The Opus bit rate (kbit/s) for the Audio Bitrate setting: at most 96 kbit/s a channel (Opus is
/// transparent well below that) and at least 16.
pub fn opus_kbps(setting: u32, channels: u32) -> u32 {
    let ch = channels.clamp(1, 2);
    setting.clamp(16 * ch, 96 * ch)
}

fn encode_error(e: impl std::fmt::Display) -> ExportError {
    ExportError::Encode(e.to_string())
}

fn keyint(s: &ExportSettings, rate: FrameRate) -> u32 {
    s.keyframe_distance.filter(|k| *k > 0).unwrap_or_else(|| (rate.num as f64 / rate.den as f64 * 2.0).round().max(1.0) as u32)
}

/// One frame sent to a GOP worker.
struct GopFrame {
    index: u64,
    planes: Yuv420,
}

/// Parallel GOP encoder harness shared by VP9 and AV1.
///
/// Both pure-Rust encoders are single-threaded per frame, and every keyframe resets all decoder
/// state (reference frames and probability tables), so each `gop_len`-frame GOP can be coded
/// independently on a worker pool. Each GOP uses a fresh encoder instance and packets are drained
/// at deterministic GOP boundaries (`max_in_flight`), keeping output bit-for-bit identical on any
/// core count.
struct GopPipeline<F> {
    gop_len: usize,
    max_in_flight: usize,
    in_gop: usize,
    current_tx: Option<Sender<GopFrame>>,
    in_flight: VecDeque<Receiver<Result<Vec<EncodedPacket>>>>,
    /// Synchronous fallback state (1-thread / wasm32): accumulates the open GOP and buffers coded
    /// GOPs to drain at the exact same `max_in_flight` boundary as the parallel pool.
    sync_rx: Option<Receiver<GopFrame>>,
    sync_ready: VecDeque<Vec<EncodedPacket>>,
    pool: Option<rayon::ThreadPool>,
    ready: Arc<Mutex<HashMap<u64, Yuv420>>>,
    yuv_pool: Arc<Mutex<Vec<Yuv420>>>,
    encode_gop: Arc<F>,
}

impl<F> GopPipeline<F>
where
    F: Fn(Receiver<GopFrame>, &Mutex<Vec<Yuv420>>) -> Result<Vec<EncodedPacket>> + Send + Sync + 'static,
{
    fn new(w: u32, h: u32, gop_len: usize, encode_gop: F) -> Self {
        let gop_len = gop_len.max(1);
        let max_in_flight = gop_pipeline_depth(w, h, gop_len);
        let threads = if cfg!(target_arch = "wasm32") { 1 } else { rayon::current_num_threads().min(max_in_flight).max(1) };
        let pool = if threads > 1 {
            rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("filmcraft-gop-{i}")).build().ok()
        } else {
            None
        };
        Self {
            gop_len,
            max_in_flight,
            in_gop: 0,
            current_tx: None,
            in_flight: VecDeque::new(),
            sync_rx: None,
            sync_ready: VecDeque::new(),
            pool,
            ready: Arc::new(Mutex::new(HashMap::new())),
            yuv_pool: Arc::new(Mutex::new(Vec::new())),
            encode_gop: Arc::new(encode_gop),
        }
    }

    fn take_planes(&self, f: &EncoderFrame) -> Yuv420 {
        let (w, h) = (f.width as usize, f.height as usize);
        let chroma = w.div_ceil(2) * h.div_ceil(2);
        let prepared = {
            let mut ready = self.ready.lock().unwrap_or_else(PoisonError::into_inner);
            let mine = ready.remove(&f.index);
            ready.retain(|&i, _| i > f.index);
            mine
        };
        if let Some(yuv) = prepared.filter(|(y, u, v)| y.len() == w * h && u.len() == chroma && v.len() == chroma) {
            return yuv;
        }
        let (mut y, mut u, mut v) = self.yuv_pool.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        timed(Stage::Convert, || rgba_to_yuv420_8(f.rgba, w, h, &mut y, &mut u, &mut v));
        (y, u, v)
    }

    fn spawn_gop(&mut self) -> Sender<GopFrame> {
        let (frame_tx, frame_rx) = mpsc::channel();
        if let Some(pool) = &self.pool {
            let (res_tx, res_rx) = mpsc::channel();
            self.in_flight.push_back(res_rx);
            let worker = self.encode_gop.clone();
            let yuv_pool = self.yuv_pool.clone();
            pool.spawn(move || {
                let res = worker(frame_rx, &yuv_pool);
                let _ = res_tx.send(res);
            });
        } else {
            self.sync_rx = Some(frame_rx);
        }
        frame_tx
    }

    fn push(&mut self, f: &EncoderFrame) -> Result<Vec<EncodedPacket>> {
        let planes = self.take_planes(f);
        if self.current_tx.is_none() {
            self.current_tx = Some(self.spawn_gop());
        }
        if let Some(tx) = &self.current_tx {
            tx.send(GopFrame { index: f.index, planes }).map_err(|_| ExportError::Encode("GOP worker stopped unexpectedly".into()))?;
        }
        self.in_gop += 1;
        if self.in_gop >= self.gop_len {
            self.current_tx = None;
            self.in_gop = 0;
            if let Some(rx) = self.sync_rx.take() {
                let packets = (self.encode_gop)(rx, &self.yuv_pool)?;
                self.sync_ready.push_back(packets);
                if self.sync_ready.len() >= self.max_in_flight {
                    return Ok(self.sync_ready.pop_front().unwrap_or_default());
                }
            } else if self.in_flight.len() >= self.max_in_flight {
                return self.recv_next();
            }
        }
        Ok(Vec::new())
    }

    fn recv_next(&mut self) -> Result<Vec<EncodedPacket>> {
        let Some(rx) = self.in_flight.pop_front() else {
            return Ok(Vec::new());
        };
        rx.recv().map_err(|_| ExportError::Encode("GOP worker dropped without result".into()))?
    }

    fn flush(&mut self) -> Result<Vec<EncodedPacket>> {
        self.current_tx = None;
        self.in_gop = 0;
        let mut out = Vec::new();
        if let Some(rx) = self.sync_rx.take() {
            let packets = (self.encode_gop)(rx, &self.yuv_pool)?;
            self.sync_ready.push_back(packets);
        }
        while let Some(packets) = self.sync_ready.pop_front() {
            out.extend(packets);
        }
        while !self.in_flight.is_empty() {
            out.extend(self.recv_next()?);
        }
        Ok(out)
    }

    fn prepare_ahead(&self) -> Option<PrepareAhead> {
        let (ready, yuv_pool) = (self.ready.clone(), self.yuv_pool.clone());
        Some(Arc::new(move |f: &EncoderFrame| {
            let (mut y, mut u, mut v) = yuv_pool.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
            timed(Stage::Convert, || rgba_to_yuv420_8_serial(f.rgba, f.width as usize, f.height as usize, &mut y, &mut u, &mut v));
            ready.lock().unwrap_or_else(PoisonError::into_inner).insert(f.index, (y, u, v));
        }))
    }
}

impl<F> Drop for GopPipeline<F> {
    fn drop(&mut self) {
        // Close the current GOP channel so any in-flight workers finish cleanly on cancellation.
        self.current_tx = None;
    }
}

/// VP9 profile 0 for WebM. One packet per picture, no reordering.
struct Vp9 {
    w: u32,
    h: u32,
    rate: FrameRate,
    vpcc: Vec<u8>,
    pipe: GopPipeline<Box<dyn Fn(Receiver<GopFrame>, &Mutex<Vec<Yuv420>>) -> Result<Vec<EncodedPacket>> + Send + Sync>>,
}

impl VideoEncoder for Vp9 {
    fn sample_entry(&self) -> SampleEntry {
        // WebM needs no codec private data; this entry only describes the stream
        let fourcc = FourCc(*b"vp09");
        SampleEntry::video(fourcc, CodecConfig::Unknown { fourcc, raw: self.vpcc.clone() }, self.w as u16, self.h as u16)
    }
    fn timescale(&self) -> u32 {
        self.rate.num as u32
    }
    fn encode(&mut self, f: &EncoderFrame) -> Result<Vec<EncodedPacket>> {
        self.pipe.push(f)
    }
    fn flush(&mut self) -> Result<Vec<EncodedPacket>> {
        self.pipe.flush()
    }
    fn prepare_ahead(&self) -> Option<PrepareAhead> {
        self.pipe.prepare_ahead()
    }
}

pub(crate) fn vp9_factory(format: Format, w: u32, h: u32, rate: FrameRate, s: &ExportSettings) -> Option<Result<Box<dyn VideoEncoder>>> {
    if format != Format::Webm {
        return None;
    }
    let gop_len = keyint(s, rate);
    let cfg = craft_video::vp9::EncoderConfig {
        width: w,
        height: h,
        keyframe_interval: gop_len,
        target_kbps: Some(s.bitrate_kbps.max(100)),
        frame_rate: rate.num as f64 / rate.den.max(1) as f64,
        ..Default::default()
    };
    let vpcc = craft_video::vp9::Vp9Encoder::new(cfg.clone()).vpcc();
    let duration = rate.den as u32;
    let worker: Box<dyn Fn(Receiver<GopFrame>, &Mutex<Vec<Yuv420>>) -> Result<Vec<EncodedPacket>> + Send + Sync> =
        Box::new(move |rx, yuv_pool| {
            let mut enc = craft_video::vp9::Vp9Encoder::new(cfg.clone());
            let mut packets = Vec::with_capacity(gop_len as usize);
            while let Ok(gf) = rx.recv() {
                let (y, u, v) = gf.planes;
                let coded = enc.encode_frame(&y, &u, &v, false);
                recycle_yuv(yuv_pool, (y, u, v));
                if coded.is_empty() {
                    return Err(ExportError::Encode(format!("VP9: picture {} is not {}x{}", gf.index, w, h)));
                }
                packets.push(EncodedPacket { data: coded.data, key: coded.key, duration, composition_offset: 0 });
            }
            Ok(packets)
        });
    let pipe = GopPipeline::new(w, h, gop_len as usize, worker);
    Some(Ok(Box::new(Vp9 { w, h, rate, vpcc, pipe })))
}

/// AV1 Main (8-bit 4:2:0) for MP4: one temporal unit per picture, the sequence header in `av1C`
/// and in front of every key frame.
struct Av1 {
    w: u32,
    h: u32,
    rate: FrameRate,
    av1c: Vec<u8>,
    pipe: GopPipeline<Box<dyn Fn(Receiver<GopFrame>, &Mutex<Vec<Yuv420>>) -> Result<Vec<EncodedPacket>> + Send + Sync>>,
}

impl VideoEncoder for Av1 {
    fn sample_entry(&self) -> SampleEntry {
        let cfg = filmcraft_isobmff::Av1Config::parse(&self.av1c).unwrap_or_default();
        SampleEntry::av1(cfg, self.w as u16, self.h as u16)
    }
    fn timescale(&self) -> u32 {
        self.rate.num as u32
    }
    fn encode(&mut self, f: &EncoderFrame) -> Result<Vec<EncodedPacket>> {
        self.pipe.push(f)
    }
    fn flush(&mut self) -> Result<Vec<EncodedPacket>> {
        self.pipe.flush()
    }
    fn prepare_ahead(&self) -> Option<PrepareAhead> {
        self.pipe.prepare_ahead()
    }
}

pub(crate) fn av1_factory(format: Format, w: u32, h: u32, rate: FrameRate, s: &ExportSettings) -> Option<Result<Box<dyn VideoEncoder>>> {
    if format != Format::Av1 {
        return None;
    }
    let gop_len = keyint(s, rate);
    let mut cfg = craft_video::av1::EncoderConfig::new(w, h, rate.num as u32, rate.den as u32);
    cfg.rate = craft_video::av1::RateControl::Bitrate { kbps: s.bitrate_kbps.max(100) };
    cfg.keyint = gop_len;
    let probe = match craft_video::av1::Encoder::new(cfg.clone()) {
        Ok(enc) => enc,
        Err(e) => return Some(Err(encode_error(e))),
    };
    let av1c = probe.av1c();
    let duration = rate.den as u32;
    let cw = (w as usize).div_ceil(2);
    let worker: Box<dyn Fn(Receiver<GopFrame>, &Mutex<Vec<Yuv420>>) -> Result<Vec<EncodedPacket>> + Send + Sync> =
        Box::new(move |rx, yuv_pool| {
            let mut enc = craft_video::av1::Encoder::new(cfg.clone()).map_err(encode_error)?;
            let mut wide: [Vec<u16>; 3] = Default::default();
            let mut packets = Vec::with_capacity(gop_len as usize);
            while let Ok(gf) = rx.recv() {
                let (y, u, v) = gf.planes;
                for (dst, src) in wide.iter_mut().zip([&y, &u, &v]) {
                    dst.resize(src.len(), 0);
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = u16::from(s);
                    }
                }
                recycle_yuv(yuv_pool, (y, u, v));
                let frame = craft_video::av1::Frame { y: &wide[0], u: &wide[1], v: &wide[2], y_stride: w as usize, uv_stride: cw };
                let p = enc.encode(&frame).map_err(encode_error)?;
                packets.push(EncodedPacket { data: p.data, key: p.keyframe, duration, composition_offset: 0 });
            }
            Ok(packets)
        });
    let pipe = GopPipeline::new(w, h, gop_len as usize, worker);
    Some(Ok(Box::new(Av1 { w, h, rate, av1c, pipe })))
}

/// Opus, 20 ms packets, for WebM and for AV1 MP4 (`Opus` + `dOps`).
pub(crate) struct OpusAudio {
    enc: OpusEncoder,
    channels: usize,
    /// Interleaved samples not yet coded (less than one packet after each call).
    held: Vec<f32>,
    /// Samples per channel given, and coded, so far.
    given: u64,
    coded: u64,
}

impl OpusAudio {
    pub(crate) fn new(channels: u32, s: &ExportSettings) -> Result<Self> {
        let ch = channels.clamp(1, 2);
        let enc = OpusEncoder::new(ch as u8, opus_kbps(s.audio.bitrate_kbps, ch) * 1000).map_err(encode_error)?;
        Ok(Self { enc, channels: ch as usize, held: Vec::new(), given: 0, coded: 0 })
    }

    fn code_held(&mut self, out: &mut Vec<Vec<u8>>) -> Result<()> {
        let n = OPUS_FRAME * self.channels;
        let mut at = 0;
        while self.held.len() - at >= n {
            out.push(self.enc.encode_float(&self.held[at..at + n]).map_err(encode_error)?);
            at += n;
            self.coded += OPUS_FRAME as u64;
        }
        self.held.drain(..at);
        Ok(())
    }
}

impl AudioEncoder for OpusAudio {
    fn sample_entry(&self) -> SampleEntry {
        let cfg = OpusConfig { output_channels: self.channels as u8, pre_skip: self.enc.pre_skip(), input_sample_rate: OPUS_RATE, ..Default::default() };
        SampleEntry::audio(FourCc(*b"Opus"), CodecConfig::Opus(cfg), self.channels as u32, f64::from(OPUS_RATE), 16)
    }
    fn encode(&mut self, planar: &[Vec<f32>]) -> Result<Vec<Vec<u8>>> {
        let n = planar.first().map_or(0, Vec::len);
        self.held.reserve(n * self.channels);
        for i in 0..n {
            for c in 0..self.channels {
                // mono export of a stereo mix, or the reverse: take what there is
                let s = planar.get(c).or(planar.first()).and_then(|p| p.get(i)).copied().unwrap_or(0.0);
                // a NaN from a broken source must not reach the range coder
                self.held.push(if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 });
            }
        }
        self.given += n as u64;
        let mut out = Vec::new();
        self.code_held(&mut out)?;
        Ok(out)
    }
    fn flush(&mut self) -> Result<Vec<Vec<u8>>> {
        // silence until the encoder's delay is coded too, so the last real sample comes out
        let wanted = (self.given + u64::from(self.enc.pre_skip())).div_ceil(OPUS_FRAME as u64) * OPUS_FRAME as u64;
        let missing = wanted.saturating_sub(self.coded) as usize * self.channels;
        self.held.resize(missing, 0.0);
        let mut out = Vec::new();
        self.code_held(&mut out)?;
        Ok(out)
    }
    fn priming(&self) -> u32 {
        u32::from(self.enc.pre_skip())
    }
    fn frame_size(&self) -> u32 {
        OPUS_FRAME as u32
    }
}

/// One packet waiting for the WebM writer, by presentation time.
struct Queued {
    track: usize,
    pts_ns: i64,
    key: bool,
    data: Vec<u8>,
}

/// The WebM writer: VP9 picture and Opus sound, written in time order (the export hands over a
/// group of pictures, then the sound of that group).
pub(crate) struct WebmMux {
    mux: MkvWriter<Out>,
    rate: FrameRate,
    audio: bool,
    pictures: u64,
    packets: u64,
    pre_skip_ns: i64,
    video: VecDeque<Queued>,
    sound: VecDeque<Queued>,
}

fn ns(units: u64, num: i64, den: i64) -> i64 {
    (i128::from(units) * i128::from(den) * 1_000_000_000 / i128::from(num.max(1))) as i64
}

impl WebmMux {
    /// `audio`: channels and the Opus stream's description (its `OpusHead` is the track's codec
    /// private data).
    pub(crate) fn new(out: Out, w: u32, h: u32, rate: FrameRate, audio: Option<(u32, OpusConfig)>, title: Option<String>) -> Result<Self> {
        let frame_ns = ns(1, rate.num, rate.den) as u64;
        let mut video = TrackSpec::new(TrackKind::Video, "V_VP9");
        video.video_size = Some((w, h));
        video.default_duration_ns = Some(frame_ns);
        let mut tracks = vec![video];
        let mut pre_skip_ns = 0;
        let has_audio = audio.is_some();
        if let Some((channels, cfg)) = audio {
            pre_skip_ns = ns(u64::from(cfg.pre_skip), i64::from(OPUS_RATE), 1);
            let mut a = TrackSpec::new(TrackKind::Audio, "A_OPUS");
            a.codec_private = cfg.opus_head();
            a.audio = Some((f64::from(OPUS_RATE), u64::from(channels.clamp(1, 2)), None));
            a.default_duration_ns = Some(ns(OPUS_FRAME as u64, i64::from(OPUS_RATE), 1) as u64);
            a.codec_delay_ns = pre_skip_ns as u64;
            a.seek_pre_roll_ns = OPUS_SEEK_PRE_ROLL_NS;
            tracks.push(a);
        }
        let opts = MuxOptions { doc_type: "webm".into(), title, writing_app: "Splicy".into(), ..Default::default() };
        let mux = MkvWriter::new(out, tracks, opts).map_err(|e| ExportError::Io(e.to_string()))?;
        Ok(Self { mux, rate, audio: has_audio, pictures: 0, packets: 0, pre_skip_ns, video: VecDeque::new(), sound: VecDeque::new() })
    }

    pub(crate) fn write_video(&mut self, packets: Vec<EncodedPacket>) -> Result<()> {
        for p in packets {
            let pts_ns = ns(self.pictures, self.rate.num, self.rate.den);
            self.pictures += 1;
            self.video.push_back(Queued { track: 0, pts_ns, key: p.key, data: p.data });
        }
        self.drain(false)
    }

    pub(crate) fn write_audio(&mut self, packets: Vec<Vec<u8>>) -> Result<()> {
        for data in packets {
            // the stored time adds the codec delay back: the first packet is stored at 0
            let pts_ns = ns(self.packets * OPUS_FRAME as u64, i64::from(OPUS_RATE), 1) - self.pre_skip_ns;
            self.packets += 1;
            self.sound.push_back(Queued { track: 1, pts_ns, key: true, data });
        }
        self.drain(false)
    }

    /// Write every queued packet that nothing still to come can precede (everything at the end).
    fn drain(&mut self, all: bool) -> Result<()> {
        loop {
            let next = match (self.video.front(), self.sound.front()) {
                (Some(v), Some(a)) => {
                    if v.pts_ns <= a.pts_ns + self.pre_skip_ns {
                        self.video.pop_front()
                    } else {
                        self.sound.pop_front()
                    }
                }
                (Some(_), None) if all || !self.audio => self.video.pop_front(),
                (None, Some(_)) if all => self.sound.pop_front(),
                _ => None,
            };
            let Some(q) = next else { return Ok(()) };
            self.mux.write_frame(q.track, q.pts_ns, q.key, &q.data, None).map_err(|e| ExportError::Io(e.to_string()))?;
        }
    }

    pub(crate) fn finish(mut self, settings: &ExportSettings) -> Result<u64> {
        self.drain(true)?;
        let out = self.mux.finish().map_err(|e| ExportError::Io(e.to_string()))?;
        out.finish(settings)
    }
}
