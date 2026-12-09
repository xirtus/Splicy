//! Restoration: DeHum (harmonic notch comb), DeNoise (STFT spectral gating),
//! and VoiceCleanup (unified voice chain with 22-band Perceptual ERB RNNoise-style suppressor).

use super::stft::{Pairing, Plan, Spectral, StftChannel, fft_size, stream};
use crate::biquad::{Biquad, Coeffs, FilterType};
use crate::{AudioEffect, ParamSpec, ParamValues, Smoothed, Unit, block_len, db_to_gain, flush32, param_plumbing};

const MAX_HARMONICS: usize = 10;

/// Removes mains hum: a cascade of notches at the fundamental (50/60 Hz) and its harmonics.
pub struct DeHum {
    pv: ParamValues,
    sr: f32,
    coeffs: [Coeffs; MAX_HARMONICS],
    /// Per-stage enable cross-fade (so changing the harmonic count is click-free).
    stage_mix: [Smoothed; MAX_HARMONICS],
    state: Vec<[Biquad; MAX_HARMONICS]>,
    amount: Smoothed,
}

impl DeHum {
    pub const PARAMS: &'static [ParamSpec] = &[
        ParamSpec::choice("frequency", "Frequency", &["50 Hz", "60 Hz"], 0),
        ParamSpec::new("harmonics", "Harmonics", 1.0, MAX_HARMONICS as f32, 5.0, Unit::None),
        ParamSpec::log("q", "Notch Q", 1.0, 100.0, 30.0, Unit::Q),
        ParamSpec::new("amount", "Amount", 0.0, 100.0, 100.0, Unit::Percent),
    ];

    pub fn new(sample_rate: f32, channels: usize) -> Self {
        let mut s = DeHum {
            pv: ParamValues::new(Self::PARAMS),
            sr: sample_rate,
            coeffs: [Coeffs::IDENTITY; MAX_HARMONICS],
            stage_mix: [Smoothed::with_ms(0.0, sample_rate, 20.0); MAX_HARMONICS],
            state: vec![[Biquad::new(); MAX_HARMONICS]; channels.max(1)],
            amount: Smoothed::with_ms(1.0, sample_rate, 20.0),
        };
        s.apply_params(true);
        s
    }

    fn apply_params(&mut self, snap: bool) {
        let f0 = if self.pv.idx("frequency") == 1 { 60.0 } else { 50.0 };
        let h = self.pv.v("harmonics").round() as usize;
        let q = self.pv.v("q") as f64;
        for k in 0..MAX_HARMONICS {
            let f = f0 * (k + 1) as f64;
            let active = k < h && f < self.sr as f64 * 0.45;
            self.coeffs[k] = Coeffs::design(FilterType::Notch, self.sr as f64, f, q, 0.0);
            self.stage_mix[k].set(if active { 1.0 } else { 0.0 });
            if snap {
                self.stage_mix[k].snap();
            }
        }
        self.amount.set(self.pv.v("amount") / 100.0);
        if snap {
            self.amount.snap();
        }
    }
}

impl AudioEffect for DeHum {
    param_plumbing!("dehum");
    fn reset(&mut self) {
        self.state.iter_mut().for_each(|s| s.iter_mut().for_each(Biquad::reset));
        self.stage_mix.iter_mut().for_each(Smoothed::snap);
        self.amount.snap();
    }
    fn process(&mut self, channels: &mut [&mut [f32]]) {
        let n = block_len(channels);
        let nch = channels.len().min(self.state.len());
        for i in 0..n {
            let mut mix = [0.0f64; MAX_HARMONICS];
            for (m, s) in mix.iter_mut().zip(self.stage_mix.iter_mut()) {
                *m = s.tick() as f64;
            }
            let amt = self.amount.tick() as f64;
            for ch in 0..nch {
                let dry = channels[ch][i] as f64;
                let mut x = dry;
                for k in 0..MAX_HARMONICS {
                    let st = &mut self.state[ch][k];
                    if mix[k] > 0.0 {
                        let y = st.tick(&self.coeffs[k], x);
                        x += mix[k] * (y - x);
                    } else {
                        st.reset();
                    }
                }
                channels[ch][i] = (dry + amt * (x - dry)) as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

/// Minimum-statistics sub-windows.
const MS_SUBWINDOWS: usize = 8;
/// Length of the minimum-statistics search window (seconds).
const MS_WINDOW_S: f32 = 1.5;
/// Bias compensation of the minimum of smoothed periodograms (≈ +4 dB).
const MS_BIAS: f32 = 2.5;
const PSD_SMOOTH: f32 = 0.8;

#[derive(Clone, Debug)]
struct NoiseState {
    psd: Vec<f32>,
    cur_min: Vec<f32>,
    ring: Vec<f32>,
    ring_pos: usize,
    frames_in_sub: usize,
    gains: Vec<f32>,
    started: bool,
}

impl NoiseState {
    fn new(bins: usize) -> Self {
        NoiseState {
            psd: vec![0.0; bins],
            cur_min: vec![f32::INFINITY; bins],
            ring: vec![f32::INFINITY; bins * MS_SUBWINDOWS],
            ring_pos: 0,
            frames_in_sub: 0,
            gains: vec![1.0; bins],
            started: false,
        }
    }
    fn reset(&mut self) {
        self.psd.iter_mut().for_each(|v| *v = 0.0);
        self.cur_min.iter_mut().for_each(|v| *v = f32::INFINITY);
        self.ring.iter_mut().for_each(|v| *v = f32::INFINITY);
        self.gains.iter_mut().for_each(|v| *v = 1.0);
        self.ring_pos = 0;
        self.frames_in_sub = 0;
        self.started = false;
    }
}

/// Broadband noise reduction by spectral gating: the noise floor of every STFT bin is tracked
/// continuously with minimum statistics (so no "learn" step is needed), and bins that do not
/// rise above `floor × threshold` are attenuated by `reduction`, with per-bin attack/release
/// and light frequency smoothing to avoid musical noise.
pub struct DeNoise {
    pv: ParamValues,
    n: usize,
    hop: usize,
    sub_frames: usize,
    spec: Spectral,
    stft: Vec<StftChannel>,
    noise: Vec<NoiseState>,
    smoothed_gains: Vec<f32>,
    floor: f32,
    thr: f32,
    release: f32,
}

impl DeNoise {
    pub const PARAMS: &'static [ParamSpec] = &[
        ParamSpec::new("reduction", "Reduction", 0.0, 40.0, 12.0, Unit::Decibels),
        ParamSpec::new("threshold", "Threshold", 0.0, 20.0, 6.0, Unit::Decibels),
        ParamSpec::new("smoothing", "Smoothing", 0.0, 100.0, 50.0, Unit::Percent),
    ];

    pub fn new(sample_rate: f32, channels: usize) -> Self {
        let n = fft_size(sample_rate);
        let hop = n / 4;
        let bins = n / 2 + 1;
        let sub_frames = ((MS_WINDOW_S * sample_rate / hop as f32 / MS_SUBWINDOWS as f32).round() as usize).max(1);
        let ch = channels.max(1);
        let mut s = DeNoise {
            pv: ParamValues::new(Self::PARAMS),
            n,
            hop,
            sub_frames,
            spec: Spectral::new(n, true),
            stft: vec![StftChannel::new(n); ch],
            noise: vec![NoiseState::new(bins); ch],
            smoothed_gains: vec![1.0; bins],
            floor: 1.0,
            thr: 1.0,
            release: 0.5,
        };
        s.apply_params(true);
        s
    }

    fn apply_params(&mut self, _snap: bool) {
        self.floor = db_to_gain(-self.pv.v("reduction"));
        self.thr = 10f32.powf(self.pv.v("threshold") / 10.0);
        // 0 % → fast (0.6 per frame), 100 % → slow (0.03 per frame).
        self.release = 0.6 - 0.57 * self.pv.v("smoothing") / 100.0;
    }
}

impl AudioEffect for DeNoise {
    param_plumbing!("denoise");
    fn latency(&self) -> usize {
        self.n
    }
    fn reset(&mut self) {
        self.stft.iter_mut().for_each(StftChannel::reset);
        self.noise.iter_mut().for_each(NoiseState::reset);
    }
    fn process(&mut self, channels: &mut [&mut [f32]]) {
        let len = block_len(channels);
        let (n, hop, sub_frames) = (self.n, self.hop, self.sub_frames);
        let (floor, thr, release) = (self.floor, self.thr, self.release);
        let scale = 1.0 / (n as f32 * 2.0);
        let (states, sg) = (&mut self.noise, &mut self.smoothed_gains);
        stream(&mut self.stft, &mut self.spec, channels, len, Plan { hop, scale, pairing: Pairing::SynthesisOnly }, &mut |ch, _, re, im| {
            let st = &mut states[ch];
            let bins = n / 2 + 1;
            let mut accepted = true;
            for k in 0..bins {
                let p = re[k] * re[k] + im[k] * im[k];
                let psd = if st.started { PSD_SMOOTH * st.psd[k] + (1.0 - PSD_SMOOTH) * p } else { p };
                // A frame with a NaN or inf input sample would leave the recursion non-finite
                // for good; skip it instead, also for the minimum statistics (a rejected bin
                // would otherwise record its stale zero as the noise floor).
                if psd.is_finite() {
                    st.psd[k] = psd;
                    st.cur_min[k] = st.cur_min[k].min(psd);
                } else {
                    accepted = false;
                }
            }
            // the recursion starts with the first frame that was accepted
            st.started |= accepted;
            st.frames_in_sub += 1;
            let rotate = st.frames_in_sub == sub_frames;
            for k in 0..bins {
                let mut m = st.cur_min[k];
                for u in 0..MS_SUBWINDOWS {
                    m = m.min(st.ring[u * bins + k]);
                }
                let noise = m * MS_BIAS;
                let target = if st.psd[k] > noise * thr { 1.0 } else { floor };
                let g = &mut st.gains[k];
                let c = if target > *g { 0.7 } else { release };
                *g += (target - *g) * c;
                if rotate {
                    st.ring[st.ring_pos * bins + k] = st.cur_min[k];
                    st.cur_min[k] = f32::INFINITY;
                }
            }
            if rotate {
                st.ring_pos = (st.ring_pos + 1) % MS_SUBWINDOWS;
                st.frames_in_sub = 0;
            }
            // Frequency smoothing (3-tap) to reduce musical noise.
            for k in 0..bins {
                let a = st.gains[k.saturating_sub(1)];
                let b = st.gains[k];
                let c = st.gains[(k + 1).min(bins - 1)];
                sg[k] = 0.25 * a + 0.5 * b + 0.25 * c;
            }
            for k in 0..bins {
                re[k] *= sg[k];
                im[k] *= sg[k];
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------

/// Number of critical bands (RNNoise / Opus 22-band Bark/ERB layout, 0–20 kHz).
const ERB_BANDS: usize = 22;

/// Critical-band edge/center frequencies in Hz (RNNoise 22-band Bark/ERB scale).
const ERB_BAND_HZ: [f32; ERB_BANDS] = [
    0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1400.0, 1600.0, 2000.0, 2400.0, 2800.0, 3200.0,
    4000.0, 4800.0, 5600.0, 6800.0, 8000.0, 9600.0, 12000.0, 15600.0, 20000.0,
];

const ERB_PSD_SMOOTH: f32 = 0.75;
const ERB_MS_BIAS: f32 = 2.0;
const ERB_DD_ALPHA: f32 = 0.88;
const ERB_EPS: f32 = 1e-18;

/// Vocal formant weighting: unity inside 150 Hz–4.5 kHz, smooth roll-off below and above.
fn vocal_formant_weight(hz: f32) -> f32 {
    if hz < 150.0 {
        0.35 + 0.65 * (hz / 150.0).clamp(0.0, 1.0)
    } else if hz <= 4500.0 {
        1.0
    } else {
        let t = ((hz - 4500.0) / (16000.0 - 4500.0)).clamp(0.0, 1.0);
        1.0 - 0.70 * t
    }
}

#[derive(Clone, Debug)]
struct ErbState {
    psd: [f32; ERB_BANDS],
    cur_min: [f32; ERB_BANDS],
    ring: [[f32; ERB_BANDS]; MS_SUBWINDOWS],
    ring_pos: usize,
    frames_in_sub: usize,
    prev_gamma: [f32; ERB_BANDS],
    gains: [f32; ERB_BANDS],
    speech_prob: f32,
    started: bool,
}

impl ErbState {
    fn new() -> Self {
        ErbState {
            psd: [0.0; ERB_BANDS],
            cur_min: [f32::INFINITY; ERB_BANDS],
            ring: [[f32::INFINITY; ERB_BANDS]; MS_SUBWINDOWS],
            ring_pos: 0,
            frames_in_sub: 0,
            prev_gamma: [0.0; ERB_BANDS],
            gains: [1.0; ERB_BANDS],
            speech_prob: 0.0,
            started: false,
        }
    }

    fn reset(&mut self) {
        self.psd = [0.0; ERB_BANDS];
        self.cur_min = [f32::INFINITY; ERB_BANDS];
        self.ring = [[f32::INFINITY; ERB_BANDS]; MS_SUBWINDOWS];
        self.ring_pos = 0;
        self.frames_in_sub = 0;
        self.prev_gamma = [0.0; ERB_BANDS];
        self.gains = [1.0; ERB_BANDS];
        self.speech_prob = 0.0;
        self.started = false;
    }
}

/// Pure zero-dependency 22-band Bark/ERB perceptual speech-probability & Wiener-mask suppressor
/// (RNNoise-inspired critical-band energy tracking, vocal formant weighting 150 Hz–4.5 kHz,
/// minimum-statistics per-band noise floor, and smooth temporal attack/release).
struct PerceptualErbSuppressor {
    n: usize,
    hop: usize,
    sub_frames: usize,
    edge_bin: [usize; ERB_BANDS],
    formant_weights: [f32; ERB_BANDS],
    formant_w_sum: f32,
    spec: Spectral,
    stft: Vec<StftChannel>,
    states: Vec<ErbState>,
    gain_floor: f32,
}

impl PerceptualErbSuppressor {
    fn new(sample_rate: f32, channels: usize) -> Self {
        let n = fft_size(sample_rate);
        let hop = n / 4;
        let bins = n / 2 + 1;
        let sub_frames = ((MS_WINDOW_S * sample_rate / hop as f32 / MS_SUBWINDOWS as f32).round() as usize).max(1);
        let ch = channels.max(1);

        let bin_hz = sample_rate / n as f32;
        let max_bin = bins - 1;
        let mut edge_bin = [0usize; ERB_BANDS];
        let mut formant_weights = [1.0f32; ERB_BANDS];
        let mut formant_w_sum = 0.0f32;
        for b in 0..ERB_BANDS {
            let mut k = (ERB_BAND_HZ[b] / bin_hz).round() as usize;
            if k > max_bin {
                k = max_bin;
            }
            if b > 0 && k < edge_bin[b - 1] {
                k = edge_bin[b - 1];
            }
            edge_bin[b] = k;
            let fw = vocal_formant_weight(ERB_BAND_HZ[b]);
            formant_weights[b] = fw;
            formant_w_sum += fw;
        }

        PerceptualErbSuppressor {
            n,
            hop,
            sub_frames,
            edge_bin,
            formant_weights,
            formant_w_sum: formant_w_sum.max(1e-6),
            spec: Spectral::new(n, true),
            stft: vec![StftChannel::new(n); ch],
            states: vec![ErbState::new(); ch],
            gain_floor: 1.0,
        }
    }

    fn latency(&self) -> usize {
        self.n
    }

    fn set_strength_pct(&mut self, pct: f32) {
        let strength = (pct / 100.0).clamp(0.0, 1.0);
        // 0% → 0 dB (exact unity), 65% → -18.2 dB, 100% → -28 dB floor.
        self.gain_floor = db_to_gain(-strength * 28.0);
    }

    fn reset(&mut self) {
        self.stft.iter_mut().for_each(StftChannel::reset);
        self.states.iter_mut().for_each(ErbState::reset);
    }

    fn process(&mut self, channels: &mut [&mut [f32]]) {
        let len = block_len(channels);
        let (n, hop, sub_frames) = (self.n, self.hop, self.sub_frames);
        let edge_bin = self.edge_bin;
        let formant_weights = self.formant_weights;
        let inv_w_sum = 1.0 / self.formant_w_sum;
        let gain_floor = self.gain_floor;
        let scale = 1.0 / (n as f32 * 2.0);
        let states = &mut self.states;

        stream(
            &mut self.stft,
            &mut self.spec,
            channels,
            len,
            Plan { hop, scale, pairing: Pairing::SynthesisOnly },
            &mut |ch, _, re, im| {
                let st = &mut states[ch];
                let bins = n / 2 + 1;

                // 1. Aggregate power spectrum into 22 overlapping triangular Bark/ERB critical bands.
                let mut band_e = [0.0f32; ERB_BANDS];
                let mut accepted = true;
                for k in 0..edge_bin[0] {
                    let p = re[k] * re[k] + im[k] * im[k];
                    if p.is_finite() {
                        band_e[0] += p;
                    } else {
                        accepted = false;
                    }
                }
                for b in 0..(ERB_BANDS - 1) {
                    let start = edge_bin[b];
                    let end = edge_bin[b + 1];
                    if end > start {
                        let inv_span = 1.0 / (end - start) as f32;
                        for k in start..end {
                            let p = re[k] * re[k] + im[k] * im[k];
                            if p.is_finite() {
                                let frac = (k - start) as f32 * inv_span;
                                band_e[b] += (1.0 - frac) * p;
                                band_e[b + 1] += frac * p;
                            } else {
                                accepted = false;
                            }
                        }
                    }
                }
                for k in edge_bin[ERB_BANDS - 1]..bins {
                    let p = re[k] * re[k] + im[k] * im[k];
                    if p.is_finite() {
                        band_e[ERB_BANDS - 1] += p;
                    } else {
                        accepted = false;
                    }
                }

                // 2. Smooth band PSD and track minimum-statistics noise floor (skipping non-finite frames).
                if accepted {
                    for b in 0..ERB_BANDS {
                        let e = band_e[b];
                        let psd = if st.started {
                            ERB_PSD_SMOOTH * st.psd[b] + (1.0 - ERB_PSD_SMOOTH) * e
                        } else {
                            e
                        };
                        if psd.is_finite() {
                            let psd = flush32(psd);
                            st.psd[b] = psd;
                            if psd < st.cur_min[b] {
                                st.cur_min[b] = psd;
                            }
                        } else {
                            accepted = false;
                        }
                    }
                }
                st.started |= accepted;

                st.frames_in_sub += 1;
                let rotate = st.frames_in_sub == sub_frames;

                // 3. Per-band SNR (Decision-Directed a priori) & vocal-formant-weighted global VAD.
                let mut gamma = [0.0f32; ERB_BANDS];
                let mut xi = [0.0f32; ERB_BANDS];
                let mut formant_excess = 0.0f32;

                for b in 0..ERB_BANDS {
                    let mut m = st.cur_min[b];
                    for u in 0..MS_SUBWINDOWS {
                        m = m.min(st.ring[u][b]);
                    }
                    let noise = if m.is_finite() { m * ERB_MS_BIAS } else { 0.0 };
                    let g_post = if st.psd[b] <= ERB_EPS {
                        0.0
                    } else if noise <= ERB_EPS {
                        100.0
                    } else {
                        (st.psd[b] / noise).min(1000.0)
                    };
                    gamma[b] = g_post;

                    let prev_g = st.gains[b];
                    let dd_prev = prev_g * prev_g * st.prev_gamma[b];
                    let dd_inst = (g_post - 1.0).max(0.0);
                    let xi_b = (ERB_DD_ALPHA * dd_prev + (1.0 - ERB_DD_ALPHA) * dd_inst).clamp(0.0, 1000.0);
                    xi[b] = xi_b;

                    formant_excess += formant_weights[b] * (xi_b / (1.0 + xi_b));

                    if rotate {
                        st.ring[st.ring_pos][b] = st.cur_min[b];
                        st.cur_min[b] = f32::INFINITY;
                    }
                }
                if rotate {
                    st.ring_pos = (st.ring_pos + 1) % MS_SUBWINDOWS;
                    st.frames_in_sub = 0;
                }

                let vad_inst = ((formant_excess * inv_w_sum - 0.03) * 8.0).clamp(0.0, 1.0);
                let vad_c = if vad_inst > st.speech_prob { 0.50 } else { 0.15 };
                st.speech_prob = flush32(st.speech_prob + (vad_inst - st.speech_prob) * vad_c);

                // 4. Per-band speech probability & perceptual Wiener mask with smooth attack/release.
                for b in 0..ERB_BANDS {
                    let snr_db = 10.0 * (xi[b] + 1e-6).log10();
                    let thr_db = 3.0 - 2.0 * formant_weights[b];
                    let p_local = 1.0 / (1.0 + (-0.45 * (snr_db - thr_db)).exp());
                    let p_speech = 1.0 - (1.0 - p_local) * (1.0 - 0.45 * st.speech_prob * formant_weights[b]);
                    let g_wiener = (xi[b] / (1.0 + xi[b])).sqrt();
                    let raw_gain = (p_speech * g_wiener).clamp(0.0, 1.0);
                    let target = gain_floor + (1.0 - gain_floor) * raw_gain;

                    let g = &mut st.gains[b];
                    let c = if target > *g { 0.65 } else { 0.22 };
                    *g = flush32(*g + (target - *g) * c);
                    st.prev_gamma[b] = flush32(gamma[b]);
                }

                // 5. Light 3-band spectral smoothing + triangular interpolation back to FFT bins.
                let mut sg = [1.0f32; ERB_BANDS];
                for b in 0..ERB_BANDS {
                    let lo = st.gains[b.saturating_sub(1)];
                    let mid = st.gains[b];
                    let hi = st.gains[(b + 1).min(ERB_BANDS - 1)];
                    sg[b] = 0.1 * lo + 0.8 * mid + 0.1 * hi;
                }

                for k in 0..edge_bin[0] {
                    let g = sg[0];
                    re[k] = flush32(re[k] * g);
                    im[k] = flush32(im[k] * g);
                }
                for b in 0..(ERB_BANDS - 1) {
                    let start = edge_bin[b];
                    let end = edge_bin[b + 1];
                    if end > start {
                        let inv_span = 1.0 / (end - start) as f32;
                        let g0 = sg[b];
                        let g1 = sg[b + 1];
                        for k in start..end {
                            let frac = (k - start) as f32 * inv_span;
                            let g = g0 + (g1 - g0) * frac;
                            re[k] = flush32(re[k] * g);
                            im[k] = flush32(im[k] * g);
                        }
                    }
                }
                for k in edge_bin[ERB_BANDS - 1]..bins {
                    let g = sg[ERB_BANDS - 1];
                    re[k] = flush32(re[k] * g);
                    im[k] = flush32(im[k] * g);
                }
            },
        );
    }
}

// ---------------------------------------------------------------------------------------------

/// Unified one-click voice cleanup chain (Splicy Studio `/clean-up-audio` + Moan `VoiceCleanupChain`):
/// rumble high-pass, optional 50/60 Hz mains hum removal, selectable noise suppressor
/// (22-band Perceptual ERB RNNoise-style engine or STFT Spectral Gate), voice clarity shaping
/// (de-mud + presence), and latency-compensated dry/wet blending that keeps a portion of the
/// original voice by default (`original_mix = 20%`) so speech stays natural.
pub struct VoiceCleanup {
    pv: ParamValues,
    sr: f32,
    erb_mode: bool,
    hp_coeffs: Coeffs,
    hp_state: Vec<Biquad>,
    mud_coeffs: Coeffs,
    mud_state: Vec<Biquad>,
    pres_coeffs: Coeffs,
    pres_state: Vec<Biquad>,
    dehum: DeHum,
    dehum_on: bool,
    erb: PerceptualErbSuppressor,
    denoise: DeNoise,
    dry_delay: Vec<Vec<f32>>,
    dry_scratch: Vec<Vec<f32>>,
    dry_pos: usize,
    original_mix: Smoothed,
}

impl VoiceCleanup {
    pub const PARAMS: &'static [ParamSpec] = &[
        ParamSpec::choice("mode", "Noise Engine", &["Perceptual ERB (RNNoise-style)", "Spectral Gate"], 0),
        ParamSpec::log("rumble_hz", "Rumble High-Pass", 20.0, 200.0, 80.0, Unit::Hertz),
        ParamSpec::choice("hum_freq", "Mains Hum", &["Off", "50 Hz", "60 Hz"], 2),
        ParamSpec::new("noise_reduction", "Noise Reduction", 0.0, 100.0, 65.0, Unit::Percent),
        ParamSpec::new("clarity", "Voice Clarity", 0.0, 100.0, 35.0, Unit::Percent),
        ParamSpec::new("original_mix", "Original Mix", 0.0, 100.0, 20.0, Unit::Percent),
    ];

    pub fn new(sample_rate: f32, channels: usize) -> Self {
        let ch = channels.max(1);
        let erb = PerceptualErbSuppressor::new(sample_rate, ch);
        let denoise = DeNoise::new(sample_rate, ch);
        debug_assert_eq!(erb.latency(), denoise.latency());
        let lat = denoise.latency().max(1);
        let mut s = VoiceCleanup {
            pv: ParamValues::new(Self::PARAMS),
            sr: sample_rate,
            erb_mode: true,
            hp_coeffs: Coeffs::IDENTITY,
            hp_state: vec![Biquad::new(); ch],
            mud_coeffs: Coeffs::IDENTITY,
            mud_state: vec![Biquad::new(); ch],
            pres_coeffs: Coeffs::IDENTITY,
            pres_state: vec![Biquad::new(); ch],
            dehum: DeHum::new(sample_rate, ch),
            dehum_on: true,
            erb,
            denoise,
            dry_delay: vec![vec![0.0; lat]; ch],
            dry_scratch: vec![Vec::new(); ch],
            dry_pos: 0,
            original_mix: Smoothed::with_ms(0.20, sample_rate, 20.0),
        };
        s.apply_params(true);
        s
    }

    fn apply_params(&mut self, snap: bool) {
        let sr = self.sr as f64;
        self.erb_mode = self.pv.idx("mode") == 0;

        let hp_hz = (self.pv.v("rumble_hz") as f64).clamp(20.0, (sr * 0.4).min(200.0));
        self.hp_coeffs = Coeffs::design(FilterType::HighPass, sr, hp_hz, std::f64::consts::FRAC_1_SQRT_2, 0.0);

        let hum_idx = self.pv.idx("hum_freq");
        self.dehum_on = hum_idx > 0;
        if self.dehum_on {
            self.dehum.set_param("frequency", if hum_idx == 2 { 1.0 } else { 0.0 });
            self.dehum.set_param("harmonics", 4.0);
            self.dehum.set_param("q", 30.0);
            self.dehum.set_param("amount", 100.0);
            if snap {
                self.dehum.reset();
            }
        }

        let nr = self.pv.v("noise_reduction").clamp(0.0, 100.0);
        self.erb.set_strength_pct(nr);
        self.denoise.set_param("reduction", nr * 0.24);
        self.denoise.set_param("threshold", 6.0);
        self.denoise.set_param("smoothing", 55.0);

        let clarity = (self.pv.v("clarity").clamp(0.0, 100.0) / 100.0) as f64;
        self.mud_coeffs = Coeffs::design(FilterType::Peaking, sr, 280.0, 1.2, -3.5 * clarity);
        self.pres_coeffs = Coeffs::design(FilterType::Peaking, sr, 3200.0, 1.0, 3.0 * clarity);

        self.original_mix.set(self.pv.v("original_mix").clamp(0.0, 100.0) / 100.0);
        if snap {
            self.original_mix.snap();
        }
    }
}

impl AudioEffect for VoiceCleanup {
    param_plumbing!("voice_cleanup");
    fn latency(&self) -> usize {
        self.denoise.latency()
    }
    fn reset(&mut self) {
        self.hp_state.iter_mut().for_each(Biquad::reset);
        self.mud_state.iter_mut().for_each(Biquad::reset);
        self.pres_state.iter_mut().for_each(Biquad::reset);
        self.dehum.reset();
        self.erb.reset();
        self.denoise.reset();
        for buf in &mut self.dry_delay {
            buf.fill(0.0);
        }
        self.dry_pos = 0;
        self.original_mix.snap();
    }
    fn process(&mut self, channels: &mut [&mut [f32]]) {
        let len = block_len(channels);
        let nch = channels.len().min(self.hp_state.len());
        if len == 0 || nch == 0 {
            return;
        }
        let dlen = self.dry_delay[0].len();
        for buf in self.dry_scratch.iter_mut().take(nch) {
            if buf.len() < len {
                buf.resize(len, 0.0);
            }
        }
        // Capture dry samples into latency-matched ring buffer and sanitize non-finite inputs.
        let mut pos = self.dry_pos;
        for i in 0..len {
            for ch in 0..nch {
                let raw = channels[ch][i];
                let x = flush32(raw);
                self.dry_scratch[ch][i] = self.dry_delay[ch][pos];
                self.dry_delay[ch][pos] = x;
                // Stage 1: Rumble high-pass
                let y = self.hp_state[ch].tick(&self.hp_coeffs, x as f64) as f32;
                channels[ch][i] = flush32(y);
            }
            pos = (pos + 1) % dlen;
        }
        self.dry_pos = pos;

        // Stage 2: Optional 50/60 Hz mains hum notch cascade
        if self.dehum_on {
            self.dehum.process(channels);
        }

        // Stage 3: Noise suppression (both engines add the exact same STFT `latency()` samples)
        if self.erb_mode {
            self.erb.process(channels);
        } else {
            self.denoise.process(channels);
        }

        // Stage 4: Voice clarity EQ + Stage 5: Latency-aligned dry/wet original mix
        for i in 0..len {
            let orig = self.original_mix.tick();
            let wet_mix = 1.0 - orig;
            for ch in 0..nch {
                let x = flush32(channels[ch][i]) as f64;
                let y = self.mud_state[ch].tick(&self.mud_coeffs, x);
                let y = self.pres_state[ch].tick(&self.pres_coeffs, y) as f32;
                let wet = flush32(y);
                channels[ch][i] = flush32(wet * wet_mix + self.dry_scratch[ch][i] * orig);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const SR: f32 = 48000.0;

    #[test]
    fn dehum_removes_hum_keeps_program() {
        let mut d = DeHum::new(SR, 1);
        d.set_param("frequency", 0.0);
        d.set_param("harmonics", 4.0);
        let n = SR as usize * 2;
        let hum = |f: f64| sine(f, 0.2, SR as f64, n, 0.1);
        let (h1, h3, p) = (hum(50.0), hum(150.0), sine(1000.0, 0.2, SR as f64, n, 0.0));
        let mut x: Vec<f32> = (0..n).map(|i| h1[i] + h3[i] + p[i]).collect();
        d.process(&mut [&mut x]);
        let tail = &x[n / 2..];
        assert!(db(tone_amplitude(tail, 50.0, SR as f64) / 0.2) < -30.0);
        assert!(db(tone_amplitude(tail, 150.0, SR as f64) / 0.2) < -30.0);
        assert!(db(tone_amplitude(tail, 1000.0, SR as f64) / 0.2).abs() < 0.2);
        // 60 Hz mode leaves 50 Hz mostly alone.
        let mut d60 = DeHum::new(SR, 1);
        d60.set_param("frequency", 1.0);
        d60.reset();
        let mut y = hum(50.0);
        d60.process(&mut [&mut y]);
        assert!(db(tone_amplitude(&y[n / 2..], 50.0, SR as f64) / 0.2) > -3.0);
    }

    #[test]
    fn denoise_zero_reduction_is_delayed_identity() {
        let mut d = DeNoise::new(SR, 1);
        d.set_param("reduction", 0.0);
        let lat = d.latency();
        let mut rng = Rng::new(9);
        let x: Vec<f32> = (0..20000).map(|_| rng.uniform() * 0.5).collect();
        let mut y = x.clone();
        d.process(&mut [&mut y]);
        for i in lat..x.len() {
            assert!((y[i] - x[i - lat]).abs() < 1e-4, "i {i}: {} vs {}", y[i], x[i - lat]);
        }
    }

    #[test]
    fn denoise_reduces_noise_and_keeps_bursts() {
        let mut d = DeNoise::new(SR, 1);
        d.set_param("reduction", 20.0);
        let lat = d.latency();
        let n = SR as usize * 8;
        let mut rng = Rng::new(21);
        let noise: Vec<f32> = (0..n).map(|_| rng.uniform() * 0.02).collect();
        let tone = sine(1000.0, 0.3, SR as f64, n, 0.0);
        // Tone bursts: on for 0.5 s, off for 0.5 s.
        let on = |i: usize| (i / (SR as usize / 2)) % 2 == 1;
        let x: Vec<f32> = (0..n).map(|i| noise[i] + if on(i) { tone[i] } else { 0.0 }).collect();
        let mut y = x.clone();
        d.process(&mut [&mut y]);
        let half = SR as usize / 2;
        // Evaluate the last seconds (after warm-up), aligned for latency, away from edges.
        let seg = |k: usize| {
            let s = k * half + lat + half / 4;
            s..s + half / 2
        };
        let (off, onn) = (seg(14), seg(15));
        let red = db(rms(&y[off.clone()]) / rms(&x[off.start - lat..off.end - lat]));
        assert!(red < -10.0, "noise reduction only {red} dB");
        let kept = db(tone_amplitude(&y[onn.clone()], 1000.0, SR as f64) / 0.3);
        assert!(kept.abs() < 1.0, "tone changed by {kept} dB");
    }

    #[test]
    fn denoise_recovers_from_a_non_finite_first_frame() {
        let mut d = DeNoise::new(SR, 1);
        d.set_param("reduction", 20.0);
        let n = SR as usize * 4;
        let mut rng = Rng::new(21);
        let mut y: Vec<f32> = (0..n).map(|_| rng.uniform() * 0.02).collect();
        let x = y.clone();
        y[10] = f32::NAN;
        d.process(&mut [&mut y]);
        // the stale zero of the rejected first frame must not become the noise floor: the steady
        // noise is still reduced once the estimate has settled
        let tail = n - SR as usize / 2..n;
        assert!(y[tail.clone()].iter().all(|v| v.is_finite()));
        let red = db(rms(&y[tail.clone()]) / rms(&x[tail]));
        assert!(red < -10.0, "noise reduction only {red} dB");
    }

    #[test]
    fn voice_cleanup_keeps_original_mix_and_reduces_hum_and_rumble() {
        let mut vc = VoiceCleanup::new(SR, 1);
        assert!((vc.param("original_mix").unwrap() - 20.0).abs() < 1e-4);
        let n = SR as usize * 2;
        let rumble = sine(35.0, 0.25, SR as f64, n, 0.0);
        let hum = sine(60.0, 0.25, SR as f64, n, 0.2);
        let voice = sine(1000.0, 0.25, SR as f64, n, 0.5);
        let mut x: Vec<f32> = (0..n).map(|i| rumble[i] + hum[i] + voice[i]).collect();
        vc.set_param("original_mix", 0.0);
        vc.reset();
        vc.process(&mut [&mut x]);
        let tail = &x[n / 2..];
        assert!(db(tone_amplitude(tail, 35.0, SR as f64) / 0.25) < -10.0);
        assert!(db(tone_amplitude(tail, 60.0, SR as f64) / 0.25) < -20.0);
        assert!(tone_amplitude(tail, 1000.0, SR as f64) > 0.15);

        // With 100% original_mix, signal matches delayed input.
        let lat = vc.latency();
        let mut vc_dry = VoiceCleanup::new(SR, 1);
        vc_dry.set_param("original_mix", 100.0);
        vc_dry.reset();
        let dry_in = sine(440.0, 0.3, SR as f64, 16000, 0.0);
        let mut y = dry_in.clone();
        vc_dry.process(&mut [&mut y]);
        for i in (lat + 64)..dry_in.len() {
            assert!((y[i] - dry_in[i - lat]).abs() < 1e-4);
        }
    }

    #[test]
    fn voice_cleanup_perceptual_erb_suppresses_noise_and_keeps_speech_tones() {
        let mut vc = VoiceCleanup::new(SR, 1);
        assert_eq!(vc.param("mode"), Some(0.0), "Perceptual ERB should be the default mode");
        let lat_erb = vc.latency();
        vc.set_param("mode", 1.0);
        assert_eq!(vc.latency(), lat_erb, "latency must be constant across noise engines");
        vc.set_param("mode", 0.0);
        vc.set_param("hum_freq", 0.0); // Off so we isolate ERB noise suppression
        vc.set_param("noise_reduction", 80.0);
        vc.set_param("clarity", 0.0);
        vc.set_param("original_mix", 0.0);
        vc.reset();

        let n = SR as usize * 8;
        let mut rng = Rng::new(77);
        let noise: Vec<f32> = (0..n).map(|_| rng.uniform() * 0.02).collect();
        let f1 = sine(1000.0, 0.25, SR as f64, n, 0.0);
        let f2 = sine(2500.0, 0.15, SR as f64, n, 0.7);
        // Speech-band bursts: on for 0.5 s, off for 0.5 s.
        let on = |i: usize| (i / (SR as usize / 2)) % 2 == 1;
        let x: Vec<f32> = (0..n).map(|i| noise[i] + if on(i) { f1[i] + f2[i] } else { 0.0 }).collect();
        let mut y = x.clone();
        vc.process(&mut [&mut y]);

        let half = SR as usize / 2;
        let seg = |k: usize| {
            let s = k * half + lat_erb + half / 4;
            s..s + half / 2
        };
        let (off, onn) = (seg(14), seg(15));
        let red = db(rms(&y[off.clone()]) / rms(&x[off.start - lat_erb..off.end - lat_erb]));
        assert!(red < -12.0, "Perceptual ERB noise reduction only {red:.2} dB");
        let kept_1k = db(tone_amplitude(&y[onn.clone()], 1000.0, SR as f64) / 0.25);
        let kept_2k5 = db(tone_amplitude(&y[onn.clone()], 2500.0, SR as f64) / 0.15);
        assert!(kept_1k.abs() < 1.5, "1 kHz speech tone changed by {kept_1k:.2} dB");
        assert!(kept_2k5.abs() < 1.5, "2.5 kHz speech tone changed by {kept_2k5:.2} dB");
    }

    #[test]
    fn voice_cleanup_perceptual_erb_original_mix_and_nan_recovery() {
        // 100% original_mix in Perceptual ERB mode is an exact delayed identity.
        let mut vc = VoiceCleanup::new(SR, 1);
        vc.set_param("mode", 0.0);
        vc.set_param("noise_reduction", 100.0);
        vc.set_param("original_mix", 100.0);
        vc.reset();
        let lat = vc.latency();
        let mut rng = Rng::new(13);
        let x: Vec<f32> = (0..16000).map(|_| rng.uniform() * 0.4).collect();
        let mut y = x.clone();
        vc.process(&mut [&mut y]);
        for i in lat..x.len() {
            assert!((y[i] - x[i - lat]).abs() < 1e-6, "i {i}: {} vs {}", y[i], x[i - lat]);
        }

        // NaN/Inf inputs recover cleanly and still suppress steady noise afterward.
        let mut vc_nan = VoiceCleanup::new(SR, 1);
        vc_nan.set_param("mode", 0.0);
        vc_nan.set_param("hum_freq", 0.0);
        vc_nan.set_param("noise_reduction", 80.0);
        vc_nan.set_param("clarity", 0.0);
        vc_nan.set_param("original_mix", 0.0);
        vc_nan.reset();
        let n = SR as usize * 4;
        let mut rng2 = Rng::new(31);
        let mut sig: Vec<f32> = (0..n).map(|_| rng2.uniform() * 0.02).collect();
        let clean = sig.clone();
        sig[10] = f32::NAN;
        sig[20] = f32::INFINITY;
        vc_nan.process(&mut [&mut sig]);
        let tail = n - SR as usize / 2..n;
        assert!(sig[tail.clone()].iter().all(|v| v.is_finite() && !v.is_subnormal()));
        let red = db(rms(&sig[tail.clone()]) / rms(&clean[tail]));
        assert!(red < -12.0, "Perceptual ERB NaN recovery noise reduction only {red:.2} dB");
    }
}
