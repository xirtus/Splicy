//! Real-time audio feature & FFT analyzer inspired by `openvj` and `modV` (Meyda),
//! plus a linear NLE audio-reactive keyframe baker.
//!
//! Pure Rust, allocation-free during streaming analysis, `unsafe`-free, and `wasm32`-clean.

use std::f64::consts::PI;

use crate::fft::Fft;
use crate::flush32;

/// Default FFT window size (samples).
pub const DEFAULT_FFT_SIZE: usize = 1024;
/// Default envelope attack time constant (seconds).
pub const DEFAULT_ATTACK_SECS: f32 = 0.01;
/// Default envelope release time constant (seconds).
pub const DEFAULT_RELEASE_SECS: f32 = 0.15;
/// Default spectral-flux onset detection threshold.
pub const DEFAULT_ONSET_THRESHOLD: f32 = 0.15;

const MIN_FFT_SIZE: usize = 64;
const MAX_FFT_SIZE: usize = 65_536;
const FLUX_HISTORY_LEN: usize = 43;
const IOI_HISTORY_LEN: usize = 8;
const ONSET_ADAPTIVE_MULTIPLIER: f32 = 1.5;
const ONSET_REFRACTORY_SECS: f64 = 0.20;
const BEAT_PULSE_DECAY_SECS: f32 = 0.25;
const MIN_BPM: f32 = 60.0;
const MAX_BPM: f32 = 200.0;

/// Extracted real-time audio features for a single analysis frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AudioFeatures {
    /// Sub-bass band energy (20–60 Hz, normalized `0..1`).
    pub sub_bass: f32,
    /// Bass band energy (60–250 Hz, normalized `0..1`).
    pub bass: f32,
    /// Low-mid band energy (250–500 Hz, normalized `0..1`).
    pub low_mid: f32,
    /// Mid band energy (500–2000 Hz, normalized `0..1`).
    pub mid: f32,
    /// High-mid band energy (2000–6000 Hz, normalized `0..1`).
    pub high_mid: f32,
    /// High band energy (6000–20000 Hz, normalized `0..1`).
    pub high: f32,
    /// Root-mean-square level (`0..1`).
    pub rms: f32,
    /// Peak absolute sample amplitude (`0..1`).
    pub peak: f32,
    /// Spectral centroid normalized `0..1` relative to Nyquist.
    pub spectral_centroid: f32,
    /// Positive half-wave rectified spectral difference (`0..1`).
    pub spectral_flux: f32,
    /// Wiener entropy: geometric mean / arithmetic mean of power spectrum (`0..1`).
    pub spectral_flatness: f32,
    /// Whether a rhythmic onset/transient was detected in this frame.
    pub onset_detected: bool,
    /// Decaying beat envelope (`0..1`) that snaps to `1.0` on onset.
    pub beat_pulse: f32,
    /// Running tempo estimate from inter-onset intervals, clamped `60..200` (0 before lock).
    pub estimated_bpm: f32,
}

impl AudioFeatures {
    /// Extract the scalar value corresponding to the requested [`AudioBand`].
    #[inline]
    pub fn band_value(&self, band: AudioBand) -> f32 {
        match band {
            AudioBand::SubBass => self.sub_bass,
            AudioBand::Bass => self.bass,
            AudioBand::LowMid => self.low_mid,
            AudioBand::Mid => self.mid,
            AudioBand::HighMid => self.high_mid,
            AudioBand::High => self.high,
            AudioBand::Rms => self.rms,
            AudioBand::SpectralFlux => self.spectral_flux,
            AudioBand::BeatPulse => self.beat_pulse,
        }
    }
}

/// Selectable audio feature channel for keyframe baking and parameter modulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioBand {
    SubBass,
    Bass,
    LowMid,
    Mid,
    HighMid,
    High,
    Rms,
    SpectralFlux,
    BeatPulse,
}

/// Real-time streaming FFT and audio feature analyzer.
///
/// Ring-buffers incoming PCM, applies a Hann window, runs an in-place radix-2 FFT,
/// and extracts 6 frequency bands, Meyda-style spectral descriptors, adaptive onset
/// detection, beat pulse envelope, and running BPM estimation.
#[derive(Clone, Debug)]
pub struct LiveAudioAnalyzer {
    sample_rate: u32,
    fft_size: usize,
    hop_size: usize,
    attack: f32,
    release: f32,
    onset_threshold: f32,

    fft: Fft,
    window: Vec<f32>,
    mag_norm: f32,
    band_ranges: [(usize, usize); 6],

    ring: Vec<f32>,
    write_pos: usize,
    re: Vec<f32>,
    im: Vec<f32>,
    magnitudes: Vec<f32>,
    prev_magnitudes: Vec<f32>,
    mono_scratch: Vec<f32>,

    flux_history: [f32; FLUX_HISTORY_LEN],
    flux_hist_pos: usize,
    flux_hist_count: usize,

    total_samples: u64,
    last_onset_sample: Option<u64>,
    ioi_history: [f64; IOI_HISTORY_LEN],
    ioi_pos: usize,
    ioi_count: usize,

    features: AudioFeatures,
}

impl LiveAudioAnalyzer {
    /// Create a new analyzer with default settings (`fft_size = 1024`).
    pub fn new(sample_rate: u32) -> Self {
        Self::with_config(
            sample_rate,
            DEFAULT_FFT_SIZE,
            DEFAULT_ATTACK_SECS,
            DEFAULT_RELEASE_SECS,
            DEFAULT_ONSET_THRESHOLD,
        )
    }

    /// Create a new analyzer with explicit configuration.
    ///
    /// Non-power-of-two `fft_size` values are rounded up to the next power of two
    /// and clamped to `[64, 65536]`.
    pub fn with_config(
        sample_rate: u32,
        fft_size: usize,
        attack: f32,
        release: f32,
        onset_threshold: f32,
    ) -> Self {
        let sample_rate = sample_rate.max(1);
        let fft_size = sanitize_fft_size(fft_size);
        let hop_size = (fft_size / 2).max(1);
        let half_bins = fft_size / 2 + 1;

        let window = build_hann_window(fft_size);
        let sum_w_sq: f64 = window.iter().map(|&w| (w as f64) * (w as f64)).sum();
        let mag_norm = if sum_w_sq > 0.0 {
            (2.0 / (fft_size as f64 * sum_w_sq).sqrt()) as f32
        } else {
            1.0
        };
        let band_ranges = compute_band_ranges(sample_rate, fft_size);

        Self {
            sample_rate,
            fft_size,
            hop_size,
            attack: sanitize_non_negative(attack, DEFAULT_ATTACK_SECS),
            release: sanitize_non_negative(release, DEFAULT_RELEASE_SECS),
            onset_threshold: sanitize_non_negative(onset_threshold, DEFAULT_ONSET_THRESHOLD),
            fft: Fft::new(fft_size),
            window,
            mag_norm,
            band_ranges,
            ring: vec![0.0; fft_size],
            write_pos: 0,
            re: vec![0.0; fft_size],
            im: vec![0.0; fft_size],
            magnitudes: vec![0.0; half_bins],
            prev_magnitudes: vec![0.0; half_bins],
            mono_scratch: vec![0.0; hop_size],
            flux_history: [0.0; FLUX_HISTORY_LEN],
            flux_hist_pos: 0,
            flux_hist_count: 0,
            total_samples: 0,
            last_onset_sample: None,
            ioi_history: [0.0; IOI_HISTORY_LEN],
            ioi_pos: 0,
            ioi_count: 0,
            features: AudioFeatures::default(),
        }
    }

    /// Sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// FFT window size in samples.
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Envelope attack time constant in seconds.
    #[inline]
    pub fn attack(&self) -> f32 {
        self.attack
    }

    /// Envelope release time constant in seconds.
    #[inline]
    pub fn release(&self) -> f32 {
        self.release
    }

    /// Spectral-flux onset detection threshold.
    #[inline]
    pub fn onset_threshold(&self) -> f32 {
        self.onset_threshold
    }

    /// Update envelope attack time constant (seconds).
    pub fn set_attack(&mut self, attack: f32) {
        self.attack = sanitize_non_negative(attack, DEFAULT_ATTACK_SECS);
    }

    /// Update envelope release time constant (seconds).
    pub fn set_release(&mut self, release: f32) {
        self.release = sanitize_non_negative(release, DEFAULT_RELEASE_SECS);
    }

    /// Update spectral-flux onset detection threshold.
    pub fn set_onset_threshold(&mut self, onset_threshold: f32) {
        self.onset_threshold = sanitize_non_negative(onset_threshold, DEFAULT_ONSET_THRESHOLD);
    }

    /// Most recently computed [`AudioFeatures`].
    #[inline]
    pub fn last_features(&self) -> AudioFeatures {
        self.features
    }

    /// Clear all internal ring buffers, spectral history, envelopes, and tempo state.
    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_pos = 0;
        self.re.fill(0.0);
        self.im.fill(0.0);
        self.magnitudes.fill(0.0);
        self.prev_magnitudes.fill(0.0);
        self.flux_history.fill(0.0);
        self.flux_hist_pos = 0;
        self.flux_hist_count = 0;
        self.total_samples = 0;
        self.last_onset_sample = None;
        self.ioi_history.fill(0.0);
        self.ioi_pos = 0;
        self.ioi_count = 0;
        self.features = AudioFeatures::default();
    }

    /// Ingest mono PCM samples and return the updated [`AudioFeatures`].
    pub fn process_mono(&mut self, samples: &[f32]) -> AudioFeatures {
        if samples.is_empty() {
            return self.features;
        }
        let mut any_onset = false;
        let mut offset = 0;
        while offset < samples.len() {
            let end = (offset + self.hop_size).min(samples.len());
            if self.process_hop(&samples[offset..end]) {
                any_onset = true;
            }
            offset = end;
        }
        self.features.onset_detected = any_onset;
        self.features
    }

    /// Ingest interleaved multi-channel PCM samples (downmixed to mono) and return [`AudioFeatures`].
    pub fn process_interleaved(&mut self, samples: &[f32], channels: usize) -> AudioFeatures {
        if channels == 0 || samples.is_empty() {
            return self.features;
        }
        if channels == 1 {
            return self.process_mono(samples);
        }
        let frames = samples.len() / channels;
        if frames == 0 {
            return self.features;
        }
        let inv_ch = 1.0 / channels as f32;
        let mut any_onset = false;
        let mut frame_idx = 0;
        while frame_idx < frames {
            let chunk_frames = (frames - frame_idx).min(self.hop_size);
            for i in 0..chunk_frames {
                let base = (frame_idx + i) * channels;
                let mut sum = 0.0f32;
                for c in 0..channels {
                    let s = samples[base + c];
                    if s.is_finite() {
                        sum += s;
                    }
                }
                self.mono_scratch[i] = sum * inv_ch;
            }
            if self.process_hop_from_scratch(chunk_frames) {
                any_onset = true;
            }
            frame_idx += chunk_frames;
        }
        self.features.onset_detected = any_onset;
        self.features
    }

    fn process_hop_from_scratch(&mut self, count: usize) -> bool {
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for i in 0..count {
            let s = self.mono_scratch[i];
            sum_sq += (s as f64) * (s as f64);
            peak = peak.max(s.abs());
            self.ring[self.write_pos] = s;
            self.write_pos += 1;
            if self.write_pos >= self.fft_size {
                self.write_pos = 0;
            }
        }
        self.finish_hop(count, sum_sq, peak)
    }

    fn process_hop(&mut self, samples: &[f32]) -> bool {
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for &raw in samples {
            let s = if raw.is_finite() { raw } else { 0.0 };
            sum_sq += (s as f64) * (s as f64);
            peak = peak.max(s.abs());
            self.ring[self.write_pos] = s;
            self.write_pos += 1;
            if self.write_pos >= self.fft_size {
                self.write_pos = 0;
            }
        }
        self.finish_hop(samples.len(), sum_sq, peak)
    }

    fn finish_hop(&mut self, count: usize, sum_sq: f64, peak: f32) -> bool {
        self.total_samples = self.total_samples.saturating_add(count as u64);
        let dt = count as f32 / self.sample_rate as f32;
        let rms = ((sum_sq / count.max(1) as f64).sqrt() as f32).clamp(0.0, 1.0);
        let peak = peak.clamp(0.0, 1.0);

        self.compute_fft();
        let bands = self.extract_bands();
        let centroid = self.compute_spectral_centroid();
        let flatness = self.compute_spectral_flatness();
        let raw_flux = self.compute_spectral_flux();
        let onset = self.update_onset_and_bpm(raw_flux, dt);

        let a_att = smoothing_alpha(dt, self.attack);
        let a_rel = smoothing_alpha(dt, self.release);

        self.features.sub_bass = smooth_env(self.features.sub_bass, bands[0], a_att, a_rel);
        self.features.bass = smooth_env(self.features.bass, bands[1], a_att, a_rel);
        self.features.low_mid = smooth_env(self.features.low_mid, bands[2], a_att, a_rel);
        self.features.mid = smooth_env(self.features.mid, bands[3], a_att, a_rel);
        self.features.high_mid = smooth_env(self.features.high_mid, bands[4], a_att, a_rel);
        self.features.high = smooth_env(self.features.high, bands[5], a_att, a_rel);
        self.features.rms = smooth_env(self.features.rms, rms, a_att, a_rel);
        self.features.peak = peak;
        self.features.spectral_centroid = centroid;
        self.features.spectral_flux = raw_flux.clamp(0.0, 1.0);
        self.features.spectral_flatness = flatness;
        self.features.onset_detected = onset;

        onset
    }

    fn compute_fft(&mut self) {
        let n = self.fft_size;
        let start = self.write_pos;
        let tail = n - start;
        for i in 0..tail {
            self.re[i] = self.ring[start + i] * self.window[i];
        }
        for i in 0..start {
            self.re[tail + i] = self.ring[i] * self.window[tail + i];
        }
        self.im.fill(0.0);
        self.fft.forward(&mut self.re, &mut self.im);

        let half_bins = self.magnitudes.len();
        let norm = self.mag_norm;
        for k in 0..half_bins {
            let r = self.re[k];
            let im = self.im[k];
            self.magnitudes[k] = (r * r + im * im).sqrt() * norm;
        }
    }

    fn extract_bands(&self) -> [f32; 6] {
        let mut out = [0.0f32; 6];
        for (idx, &(start, end)) in self.band_ranges.iter().enumerate() {
            let mut energy = 0.0f32;
            for k in start..end {
                let m = self.magnitudes[k];
                energy += m * m;
            }
            out[idx] = energy.sqrt().clamp(0.0, 1.0);
        }
        out
    }

    fn compute_spectral_centroid(&self) -> f32 {
        let nyquist_bin = self.fft_size / 2;
        let mut weighted_sum = 0.0f64;
        let mut mag_sum = 0.0f64;
        for k in 1..=nyquist_bin {
            let m = self.magnitudes[k] as f64;
            weighted_sum += (k as f64) * m;
            mag_sum += m;
        }
        if mag_sum <= 1e-12 {
            return 0.0;
        }
        ((weighted_sum / mag_sum) / nyquist_bin as f64).clamp(0.0, 1.0) as f32
    }

    fn compute_spectral_flatness(&self) -> f32 {
        let nyquist_bin = self.fft_size / 2;
        if nyquist_bin == 0 {
            return 0.0;
        }
        let mut arith_sum = 0.0f64;
        let mut log_sum = 0.0f64;
        for k in 1..=nyquist_bin {
            let m = self.magnitudes[k] as f64;
            let p = m * m;
            arith_sum += p;
            log_sum += p.max(1e-20).ln();
        }
        let inv_m = 1.0 / nyquist_bin as f64;
        let arith_mean = arith_sum * inv_m;
        if arith_mean <= 1e-20 {
            return 0.0;
        }
        let geo_mean = (log_sum * inv_m).exp();
        (geo_mean / arith_mean).clamp(0.0, 1.0) as f32
    }

    fn compute_spectral_flux(&mut self) -> f32 {
        let nyquist_bin = self.fft_size / 2;
        let mut flux_sq = 0.0f32;
        for k in 1..=nyquist_bin {
            let cur = self.magnitudes[k];
            let prev = self.prev_magnitudes[k];
            let diff = cur - prev;
            if diff > 0.0 {
                flux_sq += diff * diff;
            }
            self.prev_magnitudes[k] = cur;
        }
        flux_sq.sqrt()
    }

    fn update_onset_and_bpm(&mut self, raw_flux: f32, dt: f32) -> bool {
        let mean_flux = if self.flux_hist_count > 0 {
            let sum: f32 = self.flux_history[..self.flux_hist_count].iter().sum();
            sum / self.flux_hist_count as f32
        } else {
            0.0
        };

        let adaptive_thresh = (mean_flux * ONSET_ADAPTIVE_MULTIPLIER).max(self.onset_threshold);
        let refractory_samples = (ONSET_REFRACTORY_SECS * self.sample_rate as f64) as u64;
        let past_refractory = match self.last_onset_sample {
            Some(prev) => self.total_samples.saturating_sub(prev) >= refractory_samples,
            None => true,
        };

        let onset = raw_flux > adaptive_thresh && past_refractory;

        self.flux_history[self.flux_hist_pos] = raw_flux;
        self.flux_hist_pos = (self.flux_hist_pos + 1) % FLUX_HISTORY_LEN;
        if self.flux_hist_count < FLUX_HISTORY_LEN {
            self.flux_hist_count += 1;
        }

        if onset {
            self.record_onset_bpm();
            self.features.beat_pulse = 1.0;
        } else {
            let decay = (-dt / BEAT_PULSE_DECAY_SECS).exp();
            self.features.beat_pulse = flush32(self.features.beat_pulse * decay);
        }

        onset
    }

    fn record_onset_bpm(&mut self) {
        if let Some(prev) = self.last_onset_sample {
            let delta = self.total_samples.saturating_sub(prev);
            let ioi_secs = delta as f64 / self.sample_rate as f64;
            if (0.20..=2.0).contains(&ioi_secs) {
                self.ioi_history[self.ioi_pos] = ioi_secs;
                self.ioi_pos = (self.ioi_pos + 1) % IOI_HISTORY_LEN;
                if self.ioi_count < IOI_HISTORY_LEN {
                    self.ioi_count += 1;
                }
                let median_ioi = median_f64(&self.ioi_history[..self.ioi_count]);
                if median_ioi > 0.0 {
                    let mut bpm = (60.0 / median_ioi) as f32;
                    while bpm < MIN_BPM {
                        bpm *= 2.0;
                    }
                    while bpm > MAX_BPM {
                        bpm *= 0.5;
                    }
                    self.features.estimated_bpm = bpm.clamp(MIN_BPM, MAX_BPM);
                }
            }
        }
        self.last_onset_sample = Some(self.total_samples);
    }
}

/// Step through an audio buffer at `fps`, extract the requested [`AudioBand`], and emit
/// `(time_secs, value)` keyframes with flat-region decimation within `threshold` epsilon.
///
/// Ready to drop onto any linear NLE timeline effect parameter.
pub fn bake_audio_keyframes(
    samples: &[f32],
    sample_rate: u32,
    band: AudioBand,
    fps: f64,
    threshold: f32,
) -> Vec<(f64, f32)> {
    if samples.is_empty() || sample_rate == 0 || !fps.is_finite() || fps <= 0.0 {
        return Vec::new();
    }
    let eps = if threshold.is_finite() { threshold.max(0.0) } else { 0.0 };
    let mut analyzer = LiveAudioAnalyzer::new(sample_rate);

    let sr = sample_rate as f64;
    let total_secs = samples.len() as f64 / sr;
    let frame_count = (total_secs * fps).ceil().max(1.0) as usize;
    let mut raw = Vec::with_capacity(frame_count);

    for frame in 0..frame_count {
        let time_secs = frame as f64 / fps;
        let start = (time_secs * sr).round() as usize;
        if start >= samples.len() {
            break;
        }
        let end = (((frame + 1) as f64 / fps) * sr).round() as usize;
        let end = end.min(samples.len()).max(start + 1).min(samples.len());
        let features = analyzer.process_mono(&samples[start..end]);
        raw.push((time_secs, features.band_value(band)));
    }

    decimate_keyframes(&raw, eps)
}

fn decimate_keyframes(points: &[(f64, f32)], threshold: f32) -> Vec<(f64, f32)> {
    if points.len() <= 1 {
        return points.to_vec();
    }
    let mut out = Vec::with_capacity(points.len());
    out.push(points[0]);
    let mut last_val = points[0].1;

    for &(t, v) in &points[1..points.len() - 1] {
        if (v - last_val).abs() > threshold {
            out.push((t, v));
            last_val = v;
        }
    }

    let last = points[points.len() - 1];
    if (last.1 - last_val).abs() > threshold || out.len() == 1 {
        out.push(last);
    }
    out
}

fn sanitize_fft_size(fft_size: usize) -> usize {
    let clamped = fft_size.clamp(MIN_FFT_SIZE, MAX_FFT_SIZE);
    if clamped.is_power_of_two() {
        clamped
    } else {
        clamped.next_power_of_two().min(MAX_FFT_SIZE)
    }
}

fn sanitize_non_negative(value: f32, default: f32) -> f32 {
    if value.is_finite() { value.max(0.0) } else { default }
}

fn build_hann_window(n: usize) -> Vec<f32> {
    let denom = n as f64;
    (0..n).map(|i| (0.5 * (1.0 - (2.0 * PI * i as f64 / denom).cos())) as f32).collect()
}

fn compute_band_ranges(sample_rate: u32, fft_size: usize) -> [(usize, usize); 6] {
    let bin_hz = sample_rate as f64 / fft_size as f64;
    let nyquist_end = fft_size / 2 + 1;
    let bin_of = |hz: f64| -> usize { ((hz / bin_hz).ceil() as usize).clamp(1, nyquist_end) };

    let b0 = bin_of(20.0);
    let b1 = bin_of(60.0).max(b0 + 1).min(nyquist_end);
    let b2 = bin_of(250.0).max(b1 + 1).min(nyquist_end);
    let b3 = bin_of(500.0).max(b2 + 1).min(nyquist_end);
    let b4 = bin_of(2000.0).max(b3 + 1).min(nyquist_end);
    let b5 = bin_of(6000.0).max(b4 + 1).min(nyquist_end);
    let b6 = bin_of(20000.0).max(b5).min(nyquist_end);

    [(b0, b1), (b1, b2), (b2, b3), (b3, b4), (b4, b5), (b5, b6)]
}

#[inline]
fn smoothing_alpha(dt: f32, tau: f32) -> f32 {
    if tau <= 1e-6 || dt <= 0.0 {
        1.0
    } else {
        (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0)
    }
}

#[inline]
fn smooth_env(current: f32, target: f32, alpha_attack: f32, alpha_release: f32) -> f32 {
    let alpha = if target > current { alpha_attack } else { alpha_release };
    flush32(current + alpha * (target - current)).clamp(0.0, 1.0)
}

fn median_f64(values: &[f64]) -> f64 {
    let mut buf = [0.0f64; IOI_HISTORY_LEN];
    let len = values.len().min(IOI_HISTORY_LEN);
    if len == 0 {
        return 0.0;
    }
    buf[..len].copy_from_slice(&values[..len]);
    let slice = &mut buf[..len];
    slice.sort_by(|a, b| a.total_cmp(b));
    if len % 2 == 1 {
        slice[len / 2]
    } else {
        0.5 * (slice[len / 2 - 1] + slice[len / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{Rng, sine};

    const SR: u32 = 48_000;

    fn analyze_tone(freq_hz: f64) -> AudioFeatures {
        let mut analyzer = LiveAudioAnalyzer::new(SR);
        let signal = sine(freq_hz, 0.9, SR as f64, 8192, 0.0);
        analyzer.process_mono(&signal)
    }

    #[test]
    fn frequency_separation_bands() {
        let sub = analyze_tone(50.0);
        assert!(
            sub.sub_bass > sub.bass
                && sub.sub_bass > sub.low_mid
                && sub.sub_bass > sub.mid
                && sub.sub_bass > sub.high_mid
                && sub.sub_bass > sub.high,
            "50 Hz should be dominated by sub_bass: {sub:?}"
        );

        let bass = analyze_tone(120.0);
        assert!(
            bass.bass > bass.sub_bass
                && bass.bass > bass.low_mid
                && bass.bass > bass.mid
                && bass.bass > bass.high_mid
                && bass.bass > bass.high,
            "120 Hz should be dominated by bass: {bass:?}"
        );

        let mid = analyze_tone(1000.0);
        assert!(
            mid.mid > mid.sub_bass
                && mid.mid > mid.bass
                && mid.mid > mid.low_mid
                && mid.mid > mid.high_mid
                && mid.mid > mid.high,
            "1000 Hz should be dominated by mid: {mid:?}"
        );

        let high = analyze_tone(10_000.0);
        assert!(
            high.high > high.sub_bass
                && high.high > high.bass
                && high.high > high.low_mid
                && high.high > high.mid
                && high.high > high.high_mid,
            "10000 Hz should be dominated by high: {high:?}"
        );
    }

    #[test]
    fn spectral_flatness_sine_vs_noise() {
        let sine_features = analyze_tone(1000.0);
        assert!(
            sine_features.spectral_flatness < 0.2,
            "pure sine flatness should be < 0.2, got {}",
            sine_features.spectral_flatness
        );

        let mut rng = Rng::new(42);
        let noise: Vec<f32> = (0..8192).map(|_| rng.uniform()).collect();
        let mut analyzer = LiveAudioAnalyzer::new(SR);
        let noise_features = analyzer.process_mono(&noise);
        assert!(
            noise_features.spectral_flatness > 0.5,
            "noise flatness should be > 0.5, got {}",
            noise_features.spectral_flatness
        );
    }

    #[test]
    fn onset_detection_beat_pulse_and_bpm_120() {
        let mut analyzer = LiveAudioAnalyzer::new(SR);
        let hop = 512;
        let duration_secs = 4;
        let total_samples = SR as usize * duration_secs;
        let beat_period = SR as usize / 2; // 120 BPM = 0.5 s per beat

        // Synthesize periodic 120 BPM kick impulses (short exponentially decaying 80 Hz burst).
        let mut audio = vec![0.0f32; total_samples];
        for beat in 0..(duration_secs * 2) {
            let start = beat * beat_period;
            for i in 0..2400 {
                if start + i < total_samples {
                    let t = i as f64 / SR as f64;
                    let env = (-t * 45.0).exp();
                    let freq = 55.0 + 120.0 * (-t * 80.0).exp();
                    audio[start + i] = (env * (2.0 * PI * freq * t).sin()) as f32;
                }
            }
        }

        let mut onsets = 0usize;
        let mut max_beat_pulse = 0.0f32;
        let mut last = AudioFeatures::default();

        for chunk in audio.chunks(hop) {
            last = analyzer.process_mono(chunk);
            if last.onset_detected {
                onsets += 1;
                max_beat_pulse = max_beat_pulse.max(last.beat_pulse);
            }
        }

        assert!(onsets >= 6, "expected at least 6 onsets for 8 kicks, got {onsets}");
        assert!(
            max_beat_pulse > 0.8,
            "expected beat_pulse > 0.8 on onset, got {max_beat_pulse}"
        );
        assert!(
            (last.estimated_bpm - 120.0).abs() < 6.0,
            "expected estimated_bpm near 120, got {}",
            last.estimated_bpm
        );
    }

    #[test]
    fn bake_audio_keyframes_decimates_and_tracks_signal() {
        let duration_secs = 2;
        let total_samples = SR as usize * duration_secs;
        let mut audio = vec![0.0f32; total_samples];
        // Second half has a 120 Hz bass tone; first half is silence.
        let tone = sine(120.0, 0.9, SR as f64, SR as usize, 0.0);
        audio[SR as usize..].copy_from_slice(&tone);

        let fps = 30.0;
        let dense = bake_audio_keyframes(&audio, SR, AudioBand::Bass, fps, 0.0);
        let decimated = bake_audio_keyframes(&audio, SR, AudioBand::Bass, fps, 0.05);

        assert!(!dense.is_empty());
        assert!(!decimated.is_empty());
        assert!(
            decimated.len() < dense.len(),
            "decimation should reduce keyframe count: decimated={} dense={}",
            decimated.len(),
            dense.len()
        );

        // Timestamps strictly increasing and values in [0, 1].
        for w in decimated.windows(2) {
            assert!(w[1].0 > w[0].0, "timestamps must increase: {w:?}");
        }
        for &(_, v) in &decimated {
            assert!((0.0..=1.0).contains(&v), "keyframe value out of range: {v}");
        }

        // First keyframe (silence) should be near 0, later keyframes (bass tone) should be high.
        assert!(decimated[0].1 < 0.05, "expected silence at start, got {}", decimated[0].1);
        let max_val = decimated.iter().map(|&(_, v)| v).fold(0.0f32, f32::max);
        assert!(max_val > 0.5, "expected high bass value during tone, got {max_val}");
    }

    #[test]
    fn interleaved_and_reset_work() {
        let mut analyzer = LiveAudioAnalyzer::new(SR);
        let mono = sine(1000.0, 0.8, SR as f64, 4096, 0.0);
        let mut stereo = Vec::with_capacity(mono.len() * 2);
        for &s in &mono {
            stereo.push(s);
            stereo.push(s);
        }

        let f_stereo = analyzer.process_interleaved(&stereo, 2);
        assert!(f_stereo.mid > 0.5, "expected strong mid in stereo: {f_stereo:?}");
        assert!(f_stereo.rms > 0.3, "expected positive rms: {f_stereo:?}");

        analyzer.reset();
        assert_eq!(analyzer.last_features(), AudioFeatures::default());
    }
}
