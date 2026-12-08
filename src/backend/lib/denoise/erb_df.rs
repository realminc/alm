//! Two-stage 48 kHz ERB full-band gain + low-band 5-tap Complex Deep Filtering
//! (`DenoiseFrontend::ErbDf5_48k`) and SOTA training utilities:
//!
//! - Glasberg–Moore 32-band ERB analysis/synthesis matrices (`[32, 513]` forward,
//!   `[513, 32]` smooth normalized inverse with exact flat-gain invariance).
//! - Stage 1 full-band ERB real gain (`0–24 kHz`, all `513` bins) + Stage 2
//!   low-band (`0–5.25 kHz`, `112` bins) 5-tap multi-frame complex FIR filter
//!   with DeepFilterNet3-style per-frame `alpha` gating.
//! - Bandwidth-aware Nyquist spectral validity masking (`M_nyq`) so 16/24 kHz
//!   and 48 kHz clean speech train jointly without brick-walling upper bands.
//! - Perceptual 32-band ERB magnitude loss balancing vocal formants (80 Hz–4 kHz)
//!   against upper-band studio air (4–24 kHz).
//! - Deterministic full-band 48 kHz synthetic RIR generator with discrete early
//!   reflections and frequency-dependent air-absorbed diffuse late tail.

use std::f32::consts::PI;

use oa::matrix::PadMode;
use oa::{Audio, Matrix, Result, Runtime};

use crate::ml::nn::{Alm, DenoiseFrontend};

/// Number of perceptual ERB bands spanning `[0, sample_rate / 2]`.
pub const ERB_BANDS: usize = 32;
/// Number of low-frequency complex bins enhanced by Stage 2 Deep Filtering
/// (`112` bins at `46.875 Hz/bin` → `0–5,250 Hz`).
pub const DF_BINS: usize = 112;
/// Multi-frame Complex Deep Filter order (`N = 5` taps: `[t-2, t-1, t, t+1, t+2]`).
pub const DF_ORDER: usize = 5;
/// Symmetric temporal lookahead for the 5-tap filter (`l = 2` frames = `±20 ms`).
pub const DF_LOOKAHEAD: usize = 2;
/// Minimum FFT bins per ERB band (matching DeepFilterNet's `min_nb_freqs = 2`).
const ERB_MIN_BINS: usize = 2;

/// `atanh(0.5)`: shifts `2 * tanh(raw + CRM_REAL_BIAS)` to exact `1.0` at `raw = 0`.
const CENTER_TAP_REAL_BIAS: f32 = 0.549_306_15;
/// Stage 1 ERB logit bias: `sigmoid(1.0) ≈ 0.7311` (gentle passthrough, 2× live grad).
const ERB_GAIN_BIAS: f32 = 1.0;
/// Stage 2 DeepFilterNet3 `alpha` logit bias: `sigmoid(0.0) = 0.50` at step 0 so
/// Stage 2 DF taps receive strong gradients while still starting at exact Stage 1 output.
const DF_ALPHA_BIAS: f32 = 0.0;
/// Soft waveform SNR / SI-SDR ceiling (`10^(-25/10) ≈ 3.162e-3`, `+25 dB`).
///
/// Caps `-log(err / clean)` and `+SI-SDR` so near-clean or `clean_only` clips
/// produce smoothly vanishing gradients as `err -> 0` instead of a `1 / err`
/// singularity that traps the model in identity passthrough (`Y = X`).
pub const WAVE_SNR_FLOOR: f32 = 3.162_277_7e-3;

/// Glasberg & Moore (1990) ERB-rate scale in Cam units.
fn hz_to_erb(hz: f64) -> f64 {
	21.4 * (1.0 + 0.004_37 * hz).log10()
}

fn erb_to_hz(erb: f64) -> f64 {
	(10.0_f64.powf(erb / 21.4) - 1.0) / 0.004_37
}

/// Partition `bins = fft_size / 2 + 1` into `bands` ERB band widths summing to
/// exact `bins`, with every band at least `ERB_MIN_BINS` wide.
pub fn erb_band_widths(sample_rate: u32, fft_size: u32, bands: usize) -> Vec<usize> {
	let bins = (fft_size / 2 + 1) as usize;
	assert!(
		bands > 0 && bands * ERB_MIN_BINS <= bins,
		"invalid ERB partition: {bands} bands over {bins} bins"
	);
	let nyq = f64::from(sample_rate) * 0.5;
	let erb_lo = hz_to_erb(0.0);
	let erb_hi = hz_to_erb(nyq);
	let bin_hz = f64::from(sample_rate) / f64::from(fft_size);

	let mut widths = vec![0usize; bands];
	let mut prev_bin = 0usize;
	for (b, slot) in widths.iter_mut().enumerate() {
		let frac_hi = (b + 1) as f64 / bands as f64;
		let f_hi = erb_to_hz(erb_lo + frac_hi * (erb_hi - erb_lo));
		let next_bin = if b + 1 == bands {
			bins
		} else {
			(f_hi / bin_hz).round() as usize
		};
		let w = next_bin.saturating_sub(prev_bin).max(ERB_MIN_BINS);
		*slot = w;
		prev_bin = prev_bin.saturating_add(w);
	}

	// Adjust exact total sum to `bins` by trimming/adding on the widest upper bands.
	let mut total: usize = widths.iter().sum();
	while total > bins {
		if let Some((idx, _)) = widths
			.iter()
			.enumerate()
			.rev()
			.max_by_key(|&(_, &w)| w)
			.filter(|&(_, &w)| w > ERB_MIN_BINS)
		{
			widths[idx] -= 1;
			total -= 1;
		} else {
			break;
		}
	}
	while total < bins {
		widths[bands - 1] += 1;
		total += 1;
	}
	widths
}

/// Build smooth ERB analysis (`[bands, bins]`) and synthesis (`[bins, bands]`)
/// weight matrices stored in row-major order ready for OA's `matmul(left, right)`:
///
/// - Forward: `matmul(power [N, bins], w_fwd [bands, bins]) -> [N, bands]`
///   Every row of `w_fwd` sums to `1.0` (mean power per ERB band).
/// - Inverse: `matmul(g_erb [N, bands], w_inv [bins, bands]) -> [N, bins]`
///   Every row of `w_inv` sums to `1.0`, so `g_erb = 1.0 => g_full = 1.0`
///   identically with smooth triangular transitions between adjacent bands.
pub fn erb_filterbank_matrices(
	sample_rate: u32,
	fft_size: u32,
	bands: usize,
) -> (Vec<f32>, Vec<f32>) {
	let bins = (fft_size / 2 + 1) as usize;
	let widths = erb_band_widths(sample_rate, fft_size, bands);

	// Band center bin positions on `[0, bins - 1]`.
	let mut centers = Vec::with_capacity(bands);
	let mut cursor = 0usize;
	for &w in &widths {
		centers.push(cursor as f64 + 0.5 * (w as f64 - 1.0));
		cursor += w;
	}

	// Triangular membership matrix `m[b, k]` spanning `[center[b-1], center[b+1]]`,
	// pinned flat to `1.0` at the DC edge (`k <= center[0]`) and Nyquist edge
	// (`k >= center[bands - 1]`) so every bin has strictly positive support and
	// adjacent bands crossfade smoothly with zero staircase discontinuities.
	let mut raw = vec![0.0_f64; bands * bins];
	for k in 0..bins {
		let kf = k as f64;
		if kf <= centers[0] {
			raw[k] = 1.0;
		} else if kf >= centers[bands - 1] {
			raw[(bands - 1) * bins + k] = 1.0;
		} else {
			let mut left = 0usize;
			while left + 1 < bands && centers[left + 1] < kf {
				left += 1;
			}
			let right = (left + 1).min(bands - 1);
			let span = (centers[right] - centers[left]).max(1.0e-9);
			let t = ((kf - centers[left]) / span).clamp(0.0, 1.0);
			raw[left * bins + k] = 1.0 - t;
			raw[right * bins + k] = t;
		}
	}

	// Forward `[bands, bins]`: each ERB band row sums to 1.0.
	let mut w_fwd = vec![0.0_f32; bands * bins];
	for b in 0..bands {
		let row_sum: f64 = (0..bins).map(|k| raw[b * bins + k]).sum();
		let inv = if row_sum > 0.0 { 1.0 / row_sum } else { 0.0 };
		for k in 0..bins {
			w_fwd[b * bins + k] = (raw[b * bins + k] * inv) as f32;
		}
	}

	// Inverse `[bins, bands]`: each FFT bin row sums to 1.0.
	let mut w_inv = vec![0.0_f32; bins * bands];
	for k in 0..bins {
		let col_sum: f64 = (0..bands).map(|b| raw[b * bins + k]).sum();
		let inv = if col_sum > 0.0 { 1.0 / col_sum } else { 0.0 };
		for b in 0..bands {
			w_inv[k * bands + b] = (raw[b * bins + k] * inv) as f32;
		}
	}

	(w_fwd, w_inv)
}

/// Build a `[bins]` raised-cosine Nyquist spectral validity mask for a clip whose
/// native sample rate was `native_rate` resampled into a `model_rate` pipeline.
///
/// - Returns all `1.0` when `native_rate == 0 || native_rate >= model_rate`.
/// - Returns `1.0` up to `0.92 * (native_rate / 2)`, smooth raised-cosine taper
///   to `0.0` at `0.98 * (native_rate / 2)`, and `0.0` above.
pub fn nyquist_bin_mask(native_rate: u32, model_rate: u32, fft_size: u32) -> Vec<f32> {
	let bins = (fft_size / 2 + 1) as usize;
	if native_rate == 0 || native_rate >= model_rate {
		return vec![1.0_f32; bins];
	}
	let f_nyq = 0.5 * native_rate as f32;
	let f_lo = 0.92 * f_nyq;
	let f_hi = 0.98 * f_nyq;
	let span = (f_hi - f_lo).max(1.0);
	let bin_hz = model_rate as f32 / fft_size as f32;
	(0..bins)
		.map(|k| {
			let f = k as f32 * bin_hz;
			if f <= f_lo {
				1.0
			} else if f >= f_hi {
				0.0
			} else {
				0.5 * (1.0 + (PI * (f - f_lo) / span).cos())
			}
		})
		.collect()
}

/// Project a `[bins]` Nyquist validity mask through `w_fwd [bands, bins]` into
/// `[bands]` ERB validity weights.
pub fn nyquist_erb_mask(bin_mask: &[f32], w_fwd: &[f32], bands: usize) -> Vec<f32> {
	let bins = bin_mask.len();
	(0..bands)
		.map(|b| {
			let mut acc = 0.0_f32;
			for (k, &m) in bin_mask.iter().enumerate() {
				acc += w_fwd[b * bins + k] * m;
			}
			acc.clamp(0.0, 1.0)
		})
		.collect()
}

fn splitmix_next_u64(state: &mut u64) -> u64 {
	*state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
	let mut z = *state;
	z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	z ^ (z >> 31)
}

fn splitmix_next_f64(state: &mut u64) -> f64 {
	(splitmix_next_u64(state) >> 11) as f64 / ((1_u64 << 53) as f64)
}

/// Deterministic full-band synthetic Room Impulse Response (`0.5 s`, unit-L2
/// normalized, direct arrival locked at index `0`) with discrete early
/// reflections and frequency-dependent air-absorbed diffuse late tail.
///
/// Closes the 16 kHz OADS RIR bandwidth gap so 48 kHz models train on realistic
/// `0–24 kHz` reverberation tails.
pub fn synthetic_rir(draw: u64, sample_rate: u32) -> Vec<f32> {
	let len = (sample_rate as usize / 2).max(256);
	let fs = sample_rate as f64;
	let mut state = draw ^ 0xA076_1D64_78BD_642F;

	let rt60 = 0.12 + 0.58 * splitmix_next_f64(&mut state);
	let drr_db = 12.0 * splitmix_next_f64(&mut state); // Direct-to-reverberant ratio in [0, 12] dB
	let decay_rate = 6.907_755_278_982_137 / rt60; // ln(1000) / RT60

	let mut tail = vec![0.0_f64; len];

	// Discrete early reflections in [3 ms, 50 ms].
	let early_count = 8 + (splitmix_next_u64(&mut state) % 7) as usize;
	let early_min = ((0.003 * fs) as usize).max(1);
	let early_max = ((0.050 * fs) as usize).min(len - 1).max(early_min + 1);
	for _ in 0..early_count {
		let delay = early_min + ((splitmix_next_u64(&mut state) as usize) % (early_max - early_min));
		let t = delay as f64 / fs;
		let sign = if (splitmix_next_u64(&mut state) & 1) == 0 {
			1.0
		} else {
			-1.0
		};
		let amp = (0.35 + 0.65 * splitmix_next_f64(&mut state)) * (-decay_rate * t).exp();
		tail[delay] += sign * amp;
	}

	// Diffuse late tail starting at 15 ms with smooth time-increasing one-pole
	// low-pass air absorption so upper frequencies damp naturally faster.
	let late_start = ((0.015 * fs) as usize).min(len);
	let damp_strength = 0.25 + 0.50 * splitmix_next_f64(&mut state);
	let mut lp_state = 0.0_f64;
	for (i, slot) in tail.iter_mut().enumerate().skip(late_start) {
		let t = i as f64 / fs;
		// Sum of 3 uniforms approximates zero-mean Gaussian noise cleanly.
		let g = (splitmix_next_f64(&mut state)
			+ splitmix_next_f64(&mut state)
			+ splitmix_next_f64(&mut state))
			- 1.5;
		let alpha = (damp_strength * (t / rt60).min(1.0)).clamp(0.0, 0.85);
		lp_state = (1.0 - alpha) * g + alpha * lp_state;
		let ramp = ((i - late_start) as f64 / (0.010 * fs).max(1.0)).min(1.0);
		*slot += 0.25 * ramp * (-decay_rate * t).exp() * lp_state;
	}

	// Match target Direct-to-Reverberant Ratio and unit-L2 normalize.
	let rev_energy: f64 = tail.iter().map(|&v| v * v).sum();
	let target_rev_energy = 10.0_f64.powf(-drr_db / 10.0);
	let rev_scale = if rev_energy > 1.0e-12 {
		(target_rev_energy / rev_energy).sqrt()
	} else {
		0.0
	};
	let mut h = Vec::with_capacity(len);
	h.push(1.0_f64);
	for &v in tail.iter().skip(1) {
		h.push(v * rev_scale);
	}
	let total_energy: f64 = h.iter().map(|&v| v * v).sum();
	let inv_norm = total_energy.sqrt().recip();
	h.into_iter().map(|v| (v * inv_norm) as f32).collect()
}

/// Precomputed device-resident ERB matrices for `ErbDf5_48k` (or empty for `Crm16k`).
pub struct DenoiseDsp {
	pub frontend: DenoiseFrontend,
	/// `[32, 513]` row-normalized ERB analysis matrix on device (for `ErbDf5_48k`).
	pub w_fwd: Option<Matrix>,
	/// `[513, 32]` normalized ERB synthesis matrix on device (for `ErbDf5_48k`).
	pub w_inv: Option<Matrix>,
	/// Host copy of `w_fwd` for projecting per-clip Nyquist masks onto ERB bands.
	pub w_fwd_host: Vec<f32>,
}

impl DenoiseDsp {
	/// Build cached DSP filterbanks on `runtime` for `frontend`.
	pub fn new(runtime: &Runtime, frontend: DenoiseFrontend) -> Result<Self> {
		match frontend {
			DenoiseFrontend::Crm16k => Ok(Self {
				frontend,
				w_fwd: None,
				w_inv: None,
				w_fwd_host: Vec::new(),
			}),
			DenoiseFrontend::ErbDf5_48k => {
				let bins = frontend.bins();
				let (w_fwd_host, w_inv_host) =
					erb_filterbank_matrices(frontend.sample_rate(), frontend.fft_size(), ERB_BANDS);
				let w_fwd = Matrix::new_from_slice_on(runtime, [ERB_BANDS, bins], &w_fwd_host)?;
				let w_inv = Matrix::new_from_slice_on(runtime, [bins, ERB_BANDS], &w_inv_host)?;
				Ok(Self {
					frontend,
					w_fwd: Some(w_fwd),
					w_inv: Some(w_inv),
					w_fwd_host,
				})
			}
		}
	}
}

/// Apply the 48 kHz two-stage ERB + 5-tap Complex Deep Filter + DeepFilterNet3
/// per-frame `alpha` gate predicted by `model` to `noisy_c [B, T, 513, 2]`.
///
/// Pipeline:
/// 1. **Per-band standardized 32-ERB log-energy** (`32` ch, exact `0` at silence)
///    and **gain-invariant low-band complex (`0–5.25 kHz`)** (`224` ch, exact `0`
///    at silence) → `256`-ch stem features (`3×` narrower than v1's `771`).
/// 2. **Stage 1 (0–24 kHz full-band ERB real gain):** `32` sigmoid gains
///    (`bias = +1.0`, starting near `0.73` passthrough) smoothly expanded via
///    `w_inv [513, 32]` across all `513` bins.
/// 3. **Stage 2 (0–5.25 kHz low-band 5-tap Complex Deep Filter):** 5-frame FIR
///    (`t-2..t+2`, center tap identity-centered at `(1, 0)`, neighbor taps
///    zero-centered at `(0, 0)`) blended with Stage 1 via per-frame `alpha(t)`
///    so clean/unvoiced frames stay artifact-free while voiced/noisy/reverberant
///    frames receive full multi-frame harmonic & dereverb filtering.
pub fn apply_erb_df5(model: &Alm, dsp: &DenoiseDsp, noisy_c: &Matrix) -> Result<Matrix> {
	let &[batch, frames, bins, _] = noisy_c.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"denoise apply_erb_df5 expects [B, T, 513, 2]; found {:?}",
			noisy_c.shape()
		)));
	};
	let w_fwd = dsp
		.w_fwd
		.as_ref()
		.ok_or_else(|| oa::Error::internal("apply_erb_df5 requires ErbDf5_48k DenoiseDsp"))?;
	let w_inv = dsp
		.w_inv
		.as_ref()
		.ok_or_else(|| oa::Error::internal("apply_erb_df5 requires ErbDf5_48k DenoiseDsp"))?;

	// 1. Gain-invariant, per-band-balanced input features (256 ch, exact 0 at silence).
	let power = oa::matrix::sum(&oa::matrix::mul(noisy_c, noisy_c)?, 3)?; // [B, T, 513, 1]
	let clip_rms = oa::matrix::sqrt(&oa::matrix::add_scalar(
		&oa::matrix::mean(&oa::matrix::mean(&power, 2)?, 1)?,
		1.0e-8,
	)?)?; // [B, 1, 1, 1]

	let power_2d = power.reshape([batch * frames, bins])?;
	let erb_power = oa::matrix::matmul(&power_2d, w_fwd)?.reshape([batch, frames, ERB_BANDS])?;
	let erb_band_rms = oa::matrix::sqrt(&oa::matrix::add_scalar(
		&oa::matrix::mean(&erb_power, 1)?,
		1.0e-8,
	)?)?;
	let clip_rms_3d = clip_rms.reshape([batch, 1, 1])?;
	let erb_scale = oa::matrix::add_scalar(
		&oa::matrix::add(
			&oa::matrix::scale(&erb_band_rms, 0.5)?,
			&oa::matrix::scale(&clip_rms_3d, 0.5)?,
		)?,
		1.0e-4,
	)?;
	let erb_mag = oa::matrix::sqrt(&oa::matrix::add_scalar(&erb_power, 1.0e-8)?)?;
	let erb_feat = oa::matrix::log(&oa::matrix::add_scalar(
		&oa::matrix::div(&erb_mag, &erb_scale)?,
		1.0,
	)?)?; // [B, T, 32]

	let low_c = oa::matrix::slice(noisy_c, 2, 0, DF_BINS as i64)?; // [B, T, 112, 2]
	let low_power = oa::matrix::sum(&oa::matrix::mul(&low_c, &low_c)?, 3)?; // [B, T, 112, 1]
	let low_mag = oa::matrix::sqrt(&oa::matrix::add_scalar(&low_power, 1.0e-8)?)?;
	let low_rms = oa::matrix::sqrt(&oa::matrix::add_scalar(
		&oa::matrix::mean(&oa::matrix::mean(&low_power, 2)?, 1)?,
		1.0e-8,
	)?)?;
	let low_log = oa::matrix::log(&oa::matrix::add_scalar(
		&oa::matrix::div(&low_mag, &low_rms)?,
		1.0,
	)?)?;
	let low_feat = oa::matrix::mul(&oa::matrix::div(&low_c, &low_mag)?, &low_log)?.reshape([
		batch,
		frames,
		DF_BINS * 2,
	])?; // [B, T, 224]

	let features = oa::matrix::concat(&[erb_feat, low_feat], 2)?; // [B, T, 256]

	// 2. Shared ConvLookahead(k=5) + Empyrealm trunk + 1,153-ch head.
	let raw = model.forward_head("denoise", &features)?; // [B, T, 1153]

	// 3. Stage 1 — Full-band 32-ERB real gain (0–24 kHz).
	let raw_erb = oa::matrix::slice(&raw, 2, 0, ERB_BANDS as i64)?; // [B, T, 32]
	let g_erb = oa::ml::matrix::sigmoid(&oa::matrix::add_scalar(&raw_erb, ERB_GAIN_BIAS)?)?;
	let g_full = oa::matrix::matmul(&g_erb.reshape([batch * frames, ERB_BANDS])?, w_inv)?
		.reshape([batch, frames, bins, 1])?;
	let s1_c = oa::matrix::mul(noisy_c, &g_full)?; // [B, T, 513, 2]

	// 4. Stage 2 — Low-band 5-tap Complex Deep Filter (0–5.25 kHz) + alpha gate.
	let s1_low = oa::matrix::slice(&s1_c, 2, 0, DF_BINS as i64)?; // [B, T, 112, 2]
	let s1_high = oa::matrix::slice(&s1_c, 2, DF_BINS as i64, bins as i64)?; // [B, T, 401, 2]
	let padded_low = s1_low.pad(
		&[0, 0, DF_LOOKAHEAD, DF_LOOKAHEAD, 0, 0, 0, 0],
		PadMode::Constant,
		0.0,
	)?; // [B, T + 4, 112, 2]

	let df_offset = ERB_BANDS;
	let tap_width = DF_BINS * 2;
	let mut acc_r: Option<Matrix> = None;
	let mut acc_i: Option<Matrix> = None;

	for tap in 0..DF_ORDER {
		let x_t = oa::matrix::slice(&padded_low, 1, tap as i64, (tap + frames) as i64)?;
		let x_r = oa::matrix::slice(&x_t, 3, 0, 1)?;
		let x_i = oa::matrix::slice(&x_t, 3, 1, 2)?;

		let start = (df_offset + tap * tap_width) as i64;
		let end = start + tap_width as i64;
		let raw_t = oa::matrix::slice(&raw, 2, start, end)?.reshape([batch, frames, DF_BINS, 2])?;
		let raw_r = oa::matrix::slice(&raw_t, 3, 0, 1)?;
		let raw_i = oa::matrix::slice(&raw_t, 3, 1, 2)?;

		let (c_r, c_i) = if tap == DF_LOOKAHEAD {
			(
				oa::matrix::scale(
					&oa::ml::matrix::tanh(&oa::matrix::add_scalar(&raw_r, CENTER_TAP_REAL_BIAS)?)?,
					2.0,
				)?,
				oa::matrix::scale(&oa::ml::matrix::tanh(&raw_i)?, 2.0)?,
			)
		} else {
			(
				oa::matrix::scale(&oa::ml::matrix::tanh(&raw_r)?, 1.5)?,
				oa::matrix::scale(&oa::ml::matrix::tanh(&raw_i)?, 1.5)?,
			)
		};

		let tr = oa::matrix::sub(&oa::matrix::mul(&c_r, &x_r)?, &oa::matrix::mul(&c_i, &x_i)?)?;
		let ti = oa::matrix::add(&oa::matrix::mul(&c_r, &x_i)?, &oa::matrix::mul(&c_i, &x_r)?)?;

		acc_r = Some(match acc_r {
			Some(prev) => oa::matrix::add(&prev, &tr)?,
			None => tr,
		});
		acc_i = Some(match acc_i {
			Some(prev) => oa::matrix::add(&prev, &ti)?,
			None => ti,
		});
	}

	let df_low = oa::matrix::concat(&[acc_r.unwrap(), acc_i.unwrap()], 3)?; // [B, T, 112, 2]
	let alpha_offset = (df_offset + DF_ORDER * tap_width) as i64;
	let raw_alpha =
		oa::matrix::slice(&raw, 2, alpha_offset, alpha_offset + 1)?.reshape([batch, frames, 1, 1])?;
	let alpha = oa::ml::matrix::sigmoid(&oa::matrix::add_scalar(&raw_alpha, DF_ALPHA_BIAS)?)?;
	let delta = oa::matrix::sub(&df_low, &s1_low)?;
	let out_low = oa::matrix::add(&s1_low, &oa::matrix::mul(&alpha, &delta)?)?;

	oa::matrix::concat(&[out_low, s1_high], 2)
}

/// Masked mean squared error over `[B, T, F, C]` weighted by `mask [B, 1, F, 1]`.
fn masked_mse(pred: &Matrix, target: &Matrix, mask: &Matrix) -> Result<Matrix> {
	let diff = oa::matrix::sub(pred, target)?;
	let sq = oa::matrix::mul(&diff, &diff)?;
	let weighted = oa::matrix::mul(&sq, mask)?;
	let num = oa::matrix::mean(&weighted, -1)?;
	let den = oa::matrix::add_scalar(&oa::matrix::mean(mask, -1)?, 1.0e-6)?;
	oa::matrix::div(&num, &den)?.reshape([])
}

/// Per-clip spectral RMS `[B, 1, 1, 1]` over `[B, T, F, 2]`.
fn spectral_rms(complex: &Matrix) -> Result<Matrix> {
	let power = oa::matrix::sum(&oa::matrix::mul(complex, complex)?, 3)?;
	let frame_mean = oa::matrix::mean(&power, 2)?;
	let clip_mean = oa::matrix::mean(&frame_mean, 1)?;
	oa::matrix::sqrt(&oa::matrix::add_scalar(&clip_mean, 1.0e-8)?)
}

/// Gain-invariant sqrt-compressed complex+magnitude MSE masked by `nyq_mask [B, 1, F, 1]`.
pub fn compressed_spectral_loss_masked(
	enhanced_c: &Matrix,
	clean_c: &Matrix,
	nyq_mask: &Matrix,
) -> Result<Matrix> {
	let &[batch, frames, bins, _] = enhanced_c.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"compressed_spectral_loss_masked expects [B, T, F, 2]; found {:?}",
			enhanced_c.shape()
		)));
	};
	let rms = spectral_rms(clean_c)?;
	let enh_norm = oa::matrix::div(enhanced_c, &rms)?;
	let cln_norm = oa::matrix::div(clean_c, &rms)?;

	let compress = |x: &Matrix| -> Result<(Matrix, Matrix)> {
		let power = oa::matrix::sum(&oa::matrix::mul(x, x)?, 3)?;
		let mag = oa::matrix::sqrt(&oa::matrix::add_scalar(&power, 1.0e-6)?)?;
		let mag_c = oa::matrix::sqrt(&mag)?;
		let scale = oa::matrix::div(&mag_c, &mag)?;
		let comp = oa::matrix::mul(x, &scale.reshape([batch, frames, bins, 1])?)?;
		Ok((mag_c, comp))
	};
	let (enh_mag, enh_comp) = compress(&enh_norm)?;
	let (cln_mag, cln_comp) = compress(&cln_norm)?;

	let mag_loss = masked_mse(&enh_mag, &cln_mag, nyq_mask)?;
	let comp_loss = masked_mse(&enh_comp, &cln_comp, nyq_mask)?;
	oa::matrix::add(
		&oa::matrix::scale(&mag_loss, 0.5)?,
		&oa::matrix::scale(&comp_loss, 0.5)?,
	)
}

/// Perceptual 32-band ERB compressed magnitude MSE masked by `erb_mask [B, 1, 32, 1]`.
///
/// Balances vocal fundamentals & formants (`0–4 kHz`) against high-frequency
/// studio air (`4–24 kHz`), preventing 513-bin linear MSE from starving speech.
pub fn erb_perceptual_loss(
	enhanced_c: &Matrix,
	clean_c: &Matrix,
	dsp: &DenoiseDsp,
	erb_mask: &Matrix,
) -> Result<Matrix> {
	let &[batch, frames, bins, _] = enhanced_c.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"erb_perceptual_loss expects [B, T, F, 2]; found {:?}",
			enhanced_c.shape()
		)));
	};
	let w_fwd = dsp
		.w_fwd
		.as_ref()
		.ok_or_else(|| oa::Error::internal("erb_perceptual_loss requires ErbDf5_48k DenoiseDsp"))?;
	let rms = spectral_rms(clean_c)?;
	let enh_norm = oa::matrix::div(enhanced_c, &rms)?;
	let cln_norm = oa::matrix::div(clean_c, &rms)?;

	let erb_mag_c = |x: &Matrix| -> Result<Matrix> {
		let p = oa::matrix::sum(&oa::matrix::mul(x, x)?, 3)?.reshape([batch * frames, bins])?;
		let e = oa::matrix::matmul(&p, w_fwd)?.reshape([batch, frames, ERB_BANDS, 1])?;
		let m = oa::matrix::sqrt(&oa::matrix::add_scalar(&e, 1.0e-6)?)?;
		oa::matrix::sqrt(&m)
	};
	let enh_erb = erb_mag_c(&enh_norm)?;
	let cln_erb = erb_mag_c(&cln_norm)?;
	masked_mse(&enh_erb, &cln_erb, erb_mask)
}

/// Multi-resolution 48 kHz Nyquist-masked spectral + ERB perceptual loss:
/// - `1024/480` (`0.45`, reused directly from enhanced STFT output)
/// - `512/240` (`0.20`, 10.7 ms consonant/transient scale via `istft -> stft`)
/// - `256/120` (`0.15`, 5.3 ms plosive/sibilant scale via `istft -> stft`)
/// - `32-band ERB perceptual` (`0.20`, equal perceptual octave weighting)
#[allow(clippy::too_many_arguments)]
pub fn multi_res_48k_loss(
	enhanced_c: &Matrix,
	clean_c: &Matrix,
	enhanced_audio: &Audio,
	clean_audio: &Audio,
	dsp: &DenoiseDsp,
	mask_1024: &Matrix,
	mask_512: &Matrix,
	mask_256: &Matrix,
	mask_erb: &Matrix,
) -> Result<Matrix> {
	let loss_1024 = compressed_spectral_loss_masked(enhanced_c, clean_c, mask_1024)?;
	let loss_erb = erb_perceptual_loss(enhanced_c, clean_c, dsp, mask_erb)?;

	let stft_512 = oa::audio::StftConfig {
		fft_size: 512,
		hop_size: 240,
		win_size: 480,
		center: true,
		..Default::default()
	};
	let enh_512 = oa::audio::stft_complex(enhanced_audio, stft_512)?;
	let cln_512 = oa::audio::stft_complex(clean_audio, stft_512)?;
	let loss_512 = compressed_spectral_loss_masked(&enh_512, &cln_512, mask_512)?;

	let stft_256 = oa::audio::StftConfig {
		fft_size: 256,
		hop_size: 120,
		win_size: 240,
		center: true,
		..Default::default()
	};
	let enh_256 = oa::audio::stft_complex(enhanced_audio, stft_256)?;
	let cln_256 = oa::audio::stft_complex(clean_audio, stft_256)?;
	let loss_256 = compressed_spectral_loss_masked(&enh_256, &cln_256, mask_256)?;

	let primary = oa::matrix::add(
		&oa::matrix::scale(&loss_1024, 0.45)?,
		&oa::matrix::scale(&loss_erb, 0.20)?,
	)?;
	let aux = oa::matrix::add(
		&oa::matrix::scale(&loss_512, 0.20)?,
		&oa::matrix::scale(&loss_256, 0.15)?,
	)?;
	oa::matrix::add(&primary, &aux)
}

/// Bandwidth-safe, soft-capped per-clip waveform SNR penalty (in nats) and
/// SI-SDR (in dB) over `[B, samples]` weighted by `wave_mask [B, 1]`.
///
/// - Soft `+25 dB` ceiling ([`WAVE_SNR_FLOOR`]) prevents `1 / err` gradient
///   explosions on clean or high-SNR clips.
/// - Normalizes by `batch` (not `sum(wave_mask)`) so a single full-band clip in
///   a mixed-bandwidth batch never receives amplified gradient weight and an
///   all-zero mask cleanly contributes `0.0`.
/// - Callers set `wave_mask = 1.0` for noisy full-band (`>= 44.1 kHz`) clips
///   and `0.0` for narrowband or `clean_only` clips.
pub fn masked_waveform_terms(
	enhanced_wave: &Matrix,
	clean_wave: &Matrix,
	wave_mask: &Matrix,
) -> Result<(Matrix, Matrix)> {
	// Per-clip soft-capped waveform SNR penalty: log(||y_hat - y||^2 / ||y||^2 + WAVE_SNR_FLOOR)
	let error = oa::matrix::sub(enhanced_wave, clean_wave)?;
	let err_power = oa::matrix::sum(&oa::matrix::mul(&error, &error)?, 1)?;
	let clean_power = oa::matrix::sum(&oa::matrix::mul(clean_wave, clean_wave)?, 1)?;
	let snr_per_clip = oa::matrix::log(&oa::matrix::add_scalar(
		&oa::matrix::div(&err_power, &oa::matrix::add_scalar(&clean_power, 1.0e-8)?)?,
		WAVE_SNR_FLOOR,
	)?)?; // [B, 1]

	// Per-clip zero-mean soft-capped SI-SDR in dB (ceiling +25 dB).
	let enh_zm = oa::matrix::sub(enhanced_wave, &oa::matrix::mean(enhanced_wave, 1)?)?;
	let cln_zm = oa::matrix::sub(clean_wave, &oa::matrix::mean(clean_wave, 1)?)?;
	let dot = oa::matrix::sum(&oa::matrix::mul(&enh_zm, &cln_zm)?, 1)?;
	let cln_e = oa::matrix::add_scalar(
		&oa::matrix::sum(&oa::matrix::mul(&cln_zm, &cln_zm)?, 1)?,
		1.0e-8,
	)?;
	let proj = oa::matrix::mul(&cln_zm, &oa::matrix::div(&dot, &cln_e)?)?;
	let sdr_err = oa::matrix::sub(&enh_zm, &proj)?;
	let proj_e = oa::matrix::add_scalar(
		&oa::matrix::sum(&oa::matrix::mul(&proj, &proj)?, 1)?,
		1.0e-8,
	)?;
	let err_e = oa::matrix::add_scalar(
		&oa::matrix::sum(&oa::matrix::mul(&sdr_err, &sdr_err)?, 1)?,
		1.0e-8,
	)?;
	let capped_err_e = oa::matrix::add(&err_e, &oa::matrix::scale(&proj_e, WAVE_SNR_FLOOR)?)?;
	let si_sdr_per_clip = oa::matrix::scale(
		&oa::matrix::log(&oa::matrix::div(&proj_e, &capped_err_e)?)?,
		10.0 / std::f32::consts::LN_10,
	)?; // [B, 1]

	let inv_batch = 1.0 / enhanced_wave.shape()[0].max(1) as f32;
	let wave_snr = oa::matrix::scale(
		&oa::matrix::sum(&oa::matrix::mul(&snr_per_clip, wave_mask)?, 0)?,
		inv_batch,
	)?
	.reshape([])?;
	let si_sdr = oa::matrix::scale(
		&oa::matrix::sum(&oa::matrix::mul(&si_sdr_per_clip, wave_mask)?, 0)?,
		inv_batch,
	)?
	.reshape([])?;
	Ok((wave_snr, si_sdr))
}
