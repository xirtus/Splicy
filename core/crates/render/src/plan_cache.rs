//! Content-addressed LRU cache for rendered [`FramePlan`] outputs.
//!
//! [`PlanFingerprint`] computes a deterministic 64-bit FNV-1a digest over a frame's [`FramePlan`]
//! (output dimensions, layer/step count, source frame identity and sampled pixels, affine
//! transforms, opacities, blend modes, GPU effect ops, and input colour transforms).
//!
//! [`PlanCache`] maps [`PlanFingerprint`] → `Arc<Image>` within a bounded byte budget (512 MiB by
//! default), evicting least-recently-used entries when over budget. Scrubbing, looping, undo/redo,
//! and multi-pass exports reuse already-rendered frames in O(1).

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::sync::{Arc, Mutex, PoisonError};

use filmcraft_color::{ColorInfo, InputTransform, Matrix, Primaries, Range, Transfer};
use filmcraft_frame::{Chroma, PixelData, VideoFrame};
use filmcraft_geom::Affine;

use crate::gpufx::FxOp;
use crate::plan::{FramePlan, LayerFx, PlanLayer, PlanStep};
use crate::{Blend, Image};

/// Default memory budget for [`PlanCache`] (512 MiB).
pub const DEFAULT_PLAN_CACHE_BYTES: usize = 512 * 1024 * 1024;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const PIXEL_SAMPLE_COUNT: usize = 256;

/// Deterministic 64-bit FNV-1a content fingerprint of a [`FramePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlanFingerprint(pub u64);

impl PlanFingerprint {
    /// Compute the deterministic fingerprint of a [`FramePlan`].
    pub fn from_plan(plan: &FramePlan) -> Self {
        let mut h = Fnv1a64::new();
        hash_frame_plan(&mut h, plan);
        h.finish()
    }

    /// Compute a fingerprint directly from a canonical byte descriptor.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut h = Fnv1a64::new();
        h.write_bytes(bytes);
        h.finish()
    }

    /// Raw 64-bit digest value.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Streaming 64-bit FNV-1a hasher with canonical float encoding.
struct Fnv1a64 {
    state: u64,
}

impl Fnv1a64 {
    const fn new() -> Self {
        Self { state: FNV_OFFSET_BASIS }
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(FNV_PRIME);
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_i64(&mut self, v: i64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    #[inline]
    fn write_f32(&mut self, v: f32) {
        let bits = if v == 0.0 {
            0.0_f32.to_bits()
        } else if v.is_nan() {
            f32::NAN.to_bits()
        } else {
            v.to_bits()
        };
        self.write_u32(bits);
    }

    #[inline]
    fn write_f64(&mut self, v: f64) {
        let bits = if v == 0.0 {
            0.0_f64.to_bits()
        } else if v.is_nan() {
            f64::NAN.to_bits()
        } else {
            v.to_bits()
        };
        self.write_u64(bits);
    }

    fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.write_bytes(s.as_bytes());
    }

    const fn finish(self) -> PlanFingerprint {
        PlanFingerprint(self.state)
    }
}

impl fmt::Write for Fnv1a64 {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_bytes(s.as_bytes());
        Ok(())
    }
}

fn hash_frame_plan(h: &mut Fnv1a64, plan: &FramePlan) {
    match plan {
        FramePlan::Layers { width, height, layers } => {
            h.write_u8(1);
            h.write_usize(*width);
            h.write_usize(*height);
            hash_layers(h, layers);
        }
        FramePlan::Composite { width, height, steps } => {
            h.write_u8(2);
            h.write_usize(*width);
            h.write_usize(*height);
            h.write_usize(steps.len());
            for step in steps {
                hash_step(h, step);
            }
        }
        FramePlan::Image(img) => {
            h.write_u8(3);
            h.write_usize(img.w);
            h.write_usize(img.h);
            hash_f32_slice_sampled(h, &img.px);
        }
    }
}

fn hash_step(h: &mut Fnv1a64, step: &PlanStep) {
    match step {
        PlanStep::Layers(layers) => {
            h.write_u8(1);
            hash_layers(h, layers);
        }
        PlanStep::Transition { inputs, effect, progress, scale } => {
            h.write_u8(2);
            hash_layers(h, &inputs[0]);
            hash_layers(h, &inputs[1]);
            match serde_json::to_vec(effect) {
                Ok(bytes) => {
                    h.write_usize(bytes.len());
                    h.write_bytes(&bytes);
                }
                Err(_) => h.write_str(&effect.effect),
            }
            h.write_f32(*progress);
            h.write_f32(*scale);
        }
        PlanStep::Adjust { ops } => {
            h.write_u8(3);
            hash_fx_ops(h, ops);
        }
    }
}

fn hash_layers(h: &mut Fnv1a64, layers: &[PlanLayer]) {
    h.write_usize(layers.len());
    for layer in layers {
        hash_layer(h, layer);
    }
}

fn hash_layer(h: &mut Fnv1a64, layer: &PlanLayer) {
    hash_video_frame(h, &layer.frame);
    hash_affine(h, &layer.matrix);
    h.write_f32(layer.opacity);
    hash_blend(h, layer.blend);
    match &layer.fx {
        Some(fx) => {
            h.write_u8(1);
            hash_layer_fx(h, fx);
        }
        None => h.write_u8(0),
    }
    match &layer.input {
        Some(input) => {
            h.write_u8(1);
            hash_input_transform(h, input);
        }
        None => h.write_u8(0),
    }
}

fn hash_affine(h: &mut Fnv1a64, m: &Affine) {
    h.write_f64(m.a);
    h.write_f64(m.b);
    h.write_f64(m.c);
    h.write_f64(m.d);
    h.write_f64(m.e);
    h.write_f64(m.f);
}

fn hash_blend(h: &mut Fnv1a64, blend: Blend) {
    h.write_u32(blend.index());
}

fn hash_layer_fx(h: &mut Fnv1a64, fx: &LayerFx) {
    h.write_u32(fx.size.0);
    h.write_u32(fx.size.1);
    h.write_u32(fx.decimation);
    h.write_u8(fx.turns);
    hash_fx_ops(h, &fx.ops);
}

fn hash_fx_ops(h: &mut Fnv1a64, ops: &[FxOp]) {
    h.write_usize(ops.len());
    for op in ops {
        let _ = write!(h, "{op:?}");
        h.write_u8(0xff);
    }
}

fn hash_input_transform(h: &mut Fnv1a64, input: &InputTransform) {
    let _ = write!(h, "{:?}", input.source);
    h.write_f32(input.table.lo);
    h.write_f32(input.table.hi);
    h.write_bool(input.has_pixel_stage());
}

fn hash_color_info(h: &mut Fnv1a64, c: ColorInfo) {
    let matrix = match c.matrix {
        Matrix::Bt601 => 1,
        Matrix::Bt709 => 2,
        Matrix::Bt2020Ncl => 3,
    };
    let transfer = match c.transfer {
        Transfer::Bt709 => 1,
        Transfer::Srgb => 2,
        Transfer::Linear => 3,
        Transfer::Pq => 4,
        Transfer::Hlg => 5,
    };
    let primaries = match c.primaries {
        Primaries::Bt709 => 1,
        Primaries::Bt601_625 => 2,
        Primaries::Bt601_525 => 3,
        Primaries::Bt2020 => 4,
        Primaries::P3D65 => 5,
    };
    let range = match c.range {
        Range::Limited => 1,
        Range::Full => 2,
    };
    h.write_bytes(&[matrix, transfer, primaries, range]);
}

fn hash_chroma(h: &mut Fnv1a64, chroma: Chroma) {
    let tag = match chroma {
        Chroma::C420 => 1,
        Chroma::C422 => 2,
        Chroma::C444 => 3,
    };
    h.write_u8(tag);
}

fn hash_video_frame(h: &mut Fnv1a64, frame: &VideoFrame) {
    h.write_u32(frame.width);
    h.write_u32(frame.height);
    h.write_i64(frame.pts.0);
    h.write_u32(frame.par.0);
    h.write_u32(frame.par.1);
    hash_color_info(h, frame.color);
    match &frame.data {
        PixelData::Rgba8(data) => {
            h.write_u8(1);
            hash_u8_slice_sampled(h, data);
        }
        PixelData::RgbaF32(data) => {
            h.write_u8(2);
            hash_f32_slice_sampled(h, data);
        }
        PixelData::Yuv8 { planes, chroma, alpha } => {
            h.write_u8(3);
            hash_chroma(h, *chroma);
            for plane in planes {
                hash_u8_slice_sampled(h, plane);
            }
            match alpha {
                Some(a) => {
                    h.write_u8(1);
                    hash_u8_slice_sampled(h, a);
                }
                None => h.write_u8(0),
            }
        }
        PixelData::Yuv16 { planes, chroma, bits, alpha } => {
            h.write_u8(4);
            hash_chroma(h, *chroma);
            h.write_u32(*bits);
            for plane in planes {
                hash_u16_slice_sampled(h, plane);
            }
            match alpha {
                Some(a) => {
                    h.write_u8(1);
                    hash_u16_slice_sampled(h, a);
                }
                None => h.write_u8(0),
            }
        }
    }
}

fn hash_u8_slice_sampled(h: &mut Fnv1a64, data: &[u8]) {
    h.write_usize(data.len());
    if data.len() <= PIXEL_SAMPLE_COUNT {
        h.write_bytes(data);
        return;
    }
    let step = data.len() / PIXEL_SAMPLE_COUNT;
    let mut i = 0;
    while i < data.len() {
        h.write_u8(data[i]);
        i += step;
    }
    if let Some(&last) = data.last() {
        h.write_u8(last);
    }
}

fn hash_u16_slice_sampled(h: &mut Fnv1a64, data: &[u16]) {
    h.write_usize(data.len());
    let step = (data.len() / PIXEL_SAMPLE_COUNT).max(1);
    let mut i = 0;
    while i < data.len() {
        h.write_u16(data[i]);
        i += step;
    }
    if let Some(&last) = data.last() {
        h.write_u16(last);
    }
}

fn hash_f32_slice_sampled(h: &mut Fnv1a64, data: &[f32]) {
    h.write_usize(data.len());
    let step = (data.len() / PIXEL_SAMPLE_COUNT).max(1);
    let mut i = 0;
    while i < data.len() {
        h.write_f32(data[i]);
        i += step;
    }
    if let Some(&last) = data.last() {
        h.write_f32(last);
    }
}

fn image_bytes(img: &Image) -> usize {
    img.px.len().saturating_mul(std::mem::size_of::<f32>())
}

struct CacheEntry {
    image: Arc<Image>,
    bytes: usize,
    last_used: u64,
}

struct Inner {
    entries: HashMap<PlanFingerprint, CacheEntry>,
    bytes_used: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

/// Bounded byte-budget LRU cache mapping [`PlanFingerprint`] → `Arc<Image>`.
pub struct PlanCache {
    inner: Mutex<Inner>,
    max_bytes: usize,
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::new(DEFAULT_PLAN_CACHE_BYTES)
    }
}

impl PlanCache {
    /// Create a new cache bounded to `max_bytes` of image pixel storage.
    pub fn new(max_bytes: usize) -> Self {
        Self { inner: Mutex::new(Inner { entries: HashMap::new(), bytes_used: 0, clock: 0, hits: 0, misses: 0 }), max_bytes }
    }

    /// Look up a cached image by fingerprint in O(1), refreshing its LRU timestamp on hit.
    pub fn get(&self, key: PlanFingerprint) -> Option<Arc<Image>> {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        g.clock = g.clock.saturating_add(1);
        let stamp = g.clock;
        match g.entries.get_mut(&key) {
            Some(entry) => {
                entry.last_used = stamp;
                let image = Arc::clone(&entry.image);
                g.hits = g.hits.saturating_add(1);
                Some(image)
            }
            None => {
                g.misses = g.misses.saturating_add(1);
                None
            }
        }
    }

    /// Insert a rendered image for `key`, evicting least-recently-used entries to stay within
    /// `max_bytes`. Images larger than the entire budget are not stored.
    pub fn insert(&self, key: PlanFingerprint, image: Arc<Image>) {
        let bytes = image_bytes(&image);
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(old) = g.entries.remove(&key) {
            g.bytes_used = g.bytes_used.saturating_sub(old.bytes);
        }
        if bytes > self.max_bytes {
            return;
        }
        g.clock = g.clock.saturating_add(1);
        let stamp = g.clock;
        g.entries.insert(key, CacheEntry { image, bytes, last_used: stamp });
        g.bytes_used = g.bytes_used.saturating_add(bytes);
        Self::evict_inner(&mut g, self.max_bytes);
    }

    /// Evict least-recently-used entries until `bytes_used() <= max_bytes()`.
    pub fn evict_to_budget(&self) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        Self::evict_inner(&mut g, self.max_bytes);
    }

    /// Return a cached image for `plan`, or compute, cache, and return it on a miss.
    pub fn get_or_render(&self, plan: &FramePlan, render: impl FnOnce() -> Image) -> Arc<Image> {
        let key = PlanFingerprint::from_plan(plan);
        if let Some(hit) = self.get(key) {
            return hit;
        }
        let img = Arc::new(render());
        self.insert(key, Arc::clone(&img));
        img
    }

    /// Cache hit rate in `0.0..=1.0` (`0.0` before any lookup).
    pub fn hit_rate(&self) -> f64 {
        let g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let total = g.hits.saturating_add(g.misses);
        if total == 0 { 0.0 } else { g.hits as f64 / total as f64 }
    }

    /// Total cache hits recorded.
    pub fn hits(&self) -> u64 {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).hits
    }

    /// Total cache misses recorded.
    pub fn misses(&self) -> u64 {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).misses
    }

    /// Current pixel memory held in the cache, in bytes.
    pub fn bytes_used(&self) -> usize {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).bytes_used
    }

    /// Configured maximum byte budget.
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Number of cached frames.
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).entries.len()
    }

    /// Whether the cache holds no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove all cached frames (retains hit/miss counters).
    pub fn clear(&self) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        g.entries.clear();
        g.bytes_used = 0;
    }

    fn evict_inner(g: &mut Inner, max_bytes: usize) {
        if g.bytes_used <= max_bytes {
            return;
        }
        let mut order: Vec<(u64, PlanFingerprint)> = g.entries.iter().map(|(&k, e)| (e.last_used, k)).collect();
        order.sort_unstable_by_key(|&(stamp, _)| stamp);
        for (_, key) in order {
            if g.bytes_used <= max_bytes {
                break;
            }
            if let Some(removed) = g.entries.remove(&key) {
                g.bytes_used = g.bytes_used.saturating_sub(removed.bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_time::Tick;

    fn sample_plan(r: f32, opacity: f32, blend: Blend) -> FramePlan {
        let frame = Arc::new(VideoFrame::rgba_f32(2, 2, vec![r, 0.25, 0.5, 1.0].repeat(4)).with_pts(Tick(100)));
        FramePlan::Layers { width: 2, height: 2, layers: vec![PlanLayer::new(frame, Affine::IDENTITY, opacity, blend)] }
    }

    #[test]
    fn fingerprint_is_deterministic_and_sensitive() {
        let a = PlanFingerprint::from_plan(&sample_plan(0.5, 1.0, Blend::Normal));
        let b = PlanFingerprint::from_plan(&sample_plan(0.5, 1.0, Blend::Normal));
        let diff_pixel = PlanFingerprint::from_plan(&sample_plan(0.75, 1.0, Blend::Normal));
        let diff_opacity = PlanFingerprint::from_plan(&sample_plan(0.5, 0.5, Blend::Normal));
        let diff_blend = PlanFingerprint::from_plan(&sample_plan(0.5, 1.0, Blend::Multiply));

        assert_eq!(a, b);
        assert_ne!(a, diff_pixel);
        assert_ne!(a, diff_opacity);
        assert_ne!(a, diff_blend);
    }

    #[test]
    fn lru_eviction_and_metrics() {
        // 2x2 RGBA f32 image = 4 * 4 * 4 = 64 bytes
        let cache = PlanCache::new(128);
        let k1 = PlanFingerprint(1);
        let k2 = PlanFingerprint(2);
        let k3 = PlanFingerprint(3);

        assert!(cache.get(k1).is_none());
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.hit_rate(), 0.0);

        cache.insert(k1, Arc::new(Image::new(2, 2)));
        cache.insert(k2, Arc::new(Image::new(2, 2)));
        assert_eq!(cache.bytes_used(), 128);

        // Touch k1 so k2 becomes the LRU entry.
        assert!(cache.get(k1).is_some());
        assert_eq!(cache.hits(), 1);
        assert!((cache.hit_rate() - 0.5).abs() < 1e-9);

        // Inserting k3 evicts k2, keeping k1 and k3 within the 128-byte budget.
        cache.insert(k3, Arc::new(Image::new(2, 2)));
        assert_eq!(cache.bytes_used(), 128);
        assert!(cache.get(k2).is_none());
        assert!(cache.get(k1).is_some());
        assert!(cache.get(k3).is_some());
    }
}
