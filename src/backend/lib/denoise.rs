//! `alm-train denoise` / `alm denoise` — Speech enhancement & dereverberation
//! on the shared [`Alm`](crate::ml::nn::Alm) trunk.
//!
//! Supports two signal-rate frontends selected by `alm.model.v1`
//! (`"denoise": { "frontend": ... }`):
//!
//! - **`crm_16k` (`DenoiseFrontend::Crm16k`, default / v1):**
//!   16 kHz mono → centered 512-pt (32 ms) Hann STFT at 160-sample (10 ms /
//!   100 Hz) hop (`257` bins) → 771-ch gain-invariant magnitude+complex
//!   features → `ConvLookahead(k=5)` → `Empyrealm` trunk → 514-ch
//!   identity-centered bounded Complex Ratio Mask (`m_r = 2 tanh(r + atanh(0.5))`,
//!   `m_i = 2 tanh(i)`).
//! - **`erb_df5_48k` (`DenoiseFrontend::ErbDf5_48k`, v2):**
//!   48 kHz mono → centered 1024-pt (960-sample 20 ms Hann window, 480-sample
//!   10 ms / 100 Hz hop, `513` bins) STFT → 256-ch per-band standardized 32-ERB
//!   and low-band (`0–5.25 kHz`, `112` bins) complex features → `ConvLookahead(k=5)`
//!   → `Empyrealm` trunk → 1,153-ch two-stage head:
//!   - Stage 1: full-band (`0–24 kHz`) 32-ERB real gain.
//!   - Stage 2: low-band (`0–5.25 kHz`) 5-tap (`t-2..t+2`) Complex Deep Filter
//!     with DeepFilterNet3 per-frame `alpha(t)` residual gate.
//!
//!   Trained end-to-end with bandwidth-aware Nyquist masking, perceptual 32-ERB
//!   plus multi-resolution (`1024/512/256`) compressed spectral loss, masked
//!   full-band waveform SNR + SI-SDR, real + synthetic 48 kHz GPU RIR
//!   dereverberation, rate-scaled RBJ biquad EQ, soft-clipping, clean/noise
//!   corpus weighting, device gradient-norm clipping (`5.0`), and warmup-cosine
//!   LR scheduling.

pub mod erb_df;

use std::error::Error;
use std::path::{Path, PathBuf};

use oa::audio::{
	AudioChannelLayout, AugmentationPipeline, AugmentationTransform, BiquadCoefficients,
	DenoiseClipKind, IstftConfig, ResampleConfig, StftConfig, biquad, convolve, decode_file_on,
	decode_memory_on, encode_wav_f32, resample, saturate, save_wav_f32, to_mono,
};
use oa::ml::optim::clip_parameter_grad_norm;
use oa::ml::training::{
	CheckpointCallback, LearningRateCallback, LinearWarmupCosineScheduler, LossMetric, PhaseCallback,
	ProgressBarCallback, SummaryCallback, Training, TrainingCallback, TrainingCallbackContext,
	TrainingControl,
};
use oa::ml::{AdamW, CheckpointManager, CheckpointManagerConfig, Module};
use oa::{Audio, DeviceSelection, Matrix, Runtime};

use erb_df::{DenoiseDsp, ERB_BANDS};

use crate::ml::nn::{Alm, AlmConfig, DenoiseFrontend, InputStem, RATE};
use crate::ml::train::MetricsWriter;

/// 512-point (32 ms) Hann STFT — 31.25 Hz/bin, unified with `alm::stt` (`crm_16k` v1).
pub const DENOISE_FFT: u32 = 512;
/// 160-sample (10 ms / 100 Hz) STFT hop (`crm_16k` v1).
pub const DENOISE_HOP: u32 = 160;
/// Positive-frequency bins of a `DENOISE_FFT`-point real STFT (`257`, `crm_16k` v1).
pub const DENOISE_BINS: usize = (DENOISE_FFT / 2 + 1) as usize;
/// Gain-invariant compressed magnitude + complex input channels (`3 * 257 = 771`, `crm_16k` v1).
pub const DENOISE_INPUT_CHANNELS: usize = DENOISE_BINS * 3;
/// Complex Ratio Mask (CRM) output channels (`2 * 257 = 514`, `[Mr, Mi]`, `crm_16k` v1).
pub const DENOISE_CHANNELS: usize = DENOISE_BINS * 2;
/// Symmetric temporal lookahead kernel (`k = 5` → ±2 frames = ±20 ms at 100 Hz).
pub const DENOISE_LOOKAHEAD_KERNEL: usize = 5;
/// Default 16 kHz training window: `255 * 160 = 40,800` samples (`2.55 s`) →
/// `256` centered STFT frames = exactly one `seq = 256` trunk window with
/// zero chunk-padding waste.
pub const DEFAULT_FRAME: usize = 255 * DENOISE_HOP as usize;
/// Interior raised-cosine crossfade width for long-clip 16 kHz overlap-add
/// inference (`127 * 160 = 20,320` samples ≈ `1.27 s`).
pub const OVERLAP_SAMPLES: usize = 127 * DENOISE_HOP as usize;

const GRAD_CLIP_NORM: f32 = 5.0;
/// `atanh(0.5)`: shifts `2 * tanh(raw_r + CRM_REAL_BIAS)` to exact `1.0` when `raw_r == 0`.
const CRM_REAL_BIAS: f32 = 0.549_306_15;
/// Fraction of training items kept noise-free (clean passthrough identity anchor).
const CLEAN_ONLY_PROBABILITY: f32 = 0.08;
/// Fraction of training items given random RBJ biquad EQ (applied identically to target & input).
const EQ_PROBABILITY: f32 = 0.30;
/// Fraction of degraded speech items given mild soft saturation on input only (de-clipping).
const SATURATE_PROBABILITY: f32 = 0.10;
/// Fraction of noisy mixtures whose noise track is convolved with an independent room RIR.
const NOISE_RIR_PROBABILITY: f32 = 0.25;

const DEFAULT_PACK: &str = "denoise/v1";

/// Resolve the staged denoise pack root under `ALM_DATA_DIR`, `OA_DATA_DIR`,
/// `oa::audio::pack_root()`, or workspace sibling `../oa-dev/var/data`.
fn pack_root(pack: &str) -> oa::Result<PathBuf> {
	let rel = if pack.is_empty() { DEFAULT_PACK } else { pack };
	for variable in ["ALM_DATA_DIR", "OA_DATA_DIR"] {
		if let Some(root) = std::env::var_os(variable).filter(|v| !v.is_empty()) {
			let candidate = PathBuf::from(root).join(rel);
			if candidate.join("manifest.json").exists() {
				return Ok(candidate);
			}
		}
	}
	if let Ok(root) = oa::audio::pack_root() {
		if rel == "denoise/v1" && root.join("manifest.json").exists() {
			return Ok(root);
		}
		if let Some(data_dir) = root.parent().and_then(Path::parent) {
			let candidate = data_dir.join(rel);
			if candidate.join("manifest.json").exists() {
				return Ok(candidate);
			}
		}
	}
	let sibling = PathBuf::from("../oa-dev/var/data").join(rel);
	if sibling.join("manifest.json").exists() {
		return Ok(sibling);
	}
	if rel == "denoise/v1" {
		return oa::audio::pack_root();
	}
	Err(oa::Error::invalid_argument(format!(
		"staged pack {rel:?} not found (expected manifest.json under ALM_DATA_DIR, OA_DATA_DIR, or ../oa-dev/var/data)"
	)))
}

fn stft_with(fft_size: u32, hop_size: u32) -> StftConfig {
	StftConfig {
		fft_size,
		hop_size,
		win_size: fft_size,
		center: true,
		..Default::default()
	}
}

fn stft_for(frontend: DenoiseFrontend) -> StftConfig {
	StftConfig {
		fft_size: frontend.fft_size(),
		hop_size: frontend.hop_size(),
		win_size: frontend.win_size(),
		center: true,
		..Default::default()
	}
}

fn istft_for(frontend: DenoiseFrontend) -> IstftConfig {
	IstftConfig {
		fft_size: frontend.fft_size(),
		hop_size: frontend.hop_size(),
		win_size: frontend.win_size(),
		center: true,
		sample_rate: frontend.sample_rate(),
		..Default::default()
	}
}

/// Construct the shared trunk on `runtime` with the frontend's `ConvLookahead`
/// stem and `denoise` head (`771 -> 514` for `crm_16k`, `256 -> 1153` for
/// `erb_df5_48k`).
pub fn build_model(runtime: &Runtime, config: &AlmConfig) -> oa::Result<Alm> {
	let frontend = config.denoise_frontend;
	let in_ch = frontend.input_channels();
	let out_ch = frontend.head_channels();
	let mut config = config.clone();
	config.stem = InputStem::ConvLookahead {
		bins: in_ch,
		kernel: DENOISE_LOOKAHEAD_KERNEL,
	};
	// One task head per built model: the captured optimizer requires a stable
	// gradient for every registered parameter, so sibling heads stay out of
	// the graph and rejoin other stages' checkpoints via partial warm-start.
	config.heads.retain(|(name, _)| name == "denoise");
	if let Some((_, width)) = config.heads.first_mut() {
		*width = out_ch;
	} else {
		config.heads.push(("denoise".to_string(), out_ch));
	}
	let model = Alm::new_on(runtime, &config)?;
	let params: usize = model
		.all_parameters()?
		.iter()
		.map(|p| p.data().num_elements())
		.sum();
	match frontend {
		DenoiseFrontend::Crm16k => println!(
			"alm: denoise model {params} parameters (16 kHz 512/160 100 Hz CRM k={DENOISE_LOOKAHEAD_KERNEL}, {in_ch}->{out_ch} ch)"
		),
		DenoiseFrontend::ErbDf5_48k => println!(
			"alm: denoise model {params} parameters (48 kHz 1024/960/480 100 Hz ERB32+DF5 k={DENOISE_LOOKAHEAD_KERNEL}, {in_ch}->{out_ch} ch)"
		),
	}
	Ok(model)
}

/// Per-clip spectral RMS (`[B, 1, 1, 1]`) for gain-invariant feature and loss
/// normalization across `[B, T, F, 2]` complex STFT tensors.
fn spectral_rms(complex: &Matrix) -> oa::Result<Matrix> {
	let power = oa::matrix::sum(&oa::matrix::mul(complex, complex)?, 3)?;
	let frame_mean = oa::matrix::mean(&power, 2)?;
	let clip_mean = oa::matrix::mean(&frame_mean, 1)?;
	oa::matrix::sqrt(&oa::matrix::add_scalar(&clip_mean, 1.0e-8)?)
}

/// Compute STFT magnitude `|X|` and sqrt-compressed complex spectrum
/// (`|X|^0.5 * X / |X|`) for `[B, T, F, 2]`.
///
/// Using `sqrt` compression avoids `pow` singularities near silence while
/// balancing quiet consonants against loud vowels.
fn compress_spectrum(complex: &Matrix) -> oa::Result<(Matrix, Matrix, Matrix)> {
	let &[batch, frames, bins, _] = complex.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"denoise compress_spectrum expects [B, T, F, 2]; found {:?}",
			complex.shape()
		)));
	};
	let power = oa::matrix::sum(&oa::matrix::mul(complex, complex)?, 3)?;
	let mag = oa::matrix::sqrt(&oa::matrix::add_scalar(&power, 1.0e-6)?)?;
	let mag_c = oa::matrix::sqrt(&mag)?;
	let scale = oa::matrix::div(&mag_c, &mag)?;
	let comp = oa::matrix::mul(complex, &scale.reshape([batch, frames, bins, 1])?)?;
	Ok((mag, mag_c, comp))
}

/// Apply the identity-centered Complex Ratio Mask (CRM) predicted by `model` to
/// `noisy_c [B, T, F, 2]`, returning `enhanced_c [B, T, F, 2]` in one STFT pass.
fn apply_crm(model: &Alm, noisy_c: &Matrix) -> oa::Result<Matrix> {
	let &[batch, frames, bins, _] = noisy_c.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"denoise apply_crm expects [B, T, F, 2]; found {:?}",
			noisy_c.shape()
		)));
	};
	let power = oa::matrix::sum(&oa::matrix::mul(noisy_c, noisy_c)?, 3)?;
	let mag = oa::matrix::sqrt(&oa::matrix::add_scalar(&power, 1.0e-8)?)?;
	let rms = oa::matrix::sqrt(&oa::matrix::add_scalar(
		&oa::matrix::mean(&oa::matrix::mean(&power, 2)?, 1)?,
		1.0e-8,
	)?)?;
	let norm_mag = oa::matrix::div(&mag, &rms)?;
	let log_mag = oa::matrix::log(&oa::matrix::add_scalar(&norm_mag, 1.0)?)?;
	let scaled_c = oa::matrix::mul(&oa::matrix::div(noisy_c, &mag)?, &log_mag)?;
	let features = oa::matrix::concat(
		&[
			log_mag.reshape([batch, frames, bins])?,
			scaled_c.reshape([batch, frames, bins * 2])?,
		],
		2,
	)?;
	let raw = model
		.forward_head("denoise", &features)?
		.reshape([batch, frames, bins, 2])?;
	let raw_r = oa::matrix::slice(&raw, 3, 0, 1)?;
	let raw_i = oa::matrix::slice(&raw, 3, 1, 2)?;
	let m_r = oa::matrix::scale(
		&oa::ml::matrix::tanh(&oa::matrix::add_scalar(&raw_r, CRM_REAL_BIAS)?)?,
		2.0,
	)?;
	let m_i = oa::matrix::scale(&oa::ml::matrix::tanh(&raw_i)?, 2.0)?;
	let x_r = oa::matrix::slice(noisy_c, 3, 0, 1)?;
	let x_i = oa::matrix::slice(noisy_c, 3, 1, 2)?;
	let enh_r = oa::matrix::sub(&oa::matrix::mul(&m_r, &x_r)?, &oa::matrix::mul(&m_i, &x_i)?)?;
	let enh_i = oa::matrix::add(&oa::matrix::mul(&m_r, &x_i)?, &oa::matrix::mul(&m_i, &x_r)?)?;
	oa::matrix::concat(&[enh_r, enh_i], 3)
}

fn apply_frontend(model: &Alm, dsp: &DenoiseDsp, noisy_c: &Matrix) -> oa::Result<Matrix> {
	match dsp.frontend {
		DenoiseFrontend::Crm16k => apply_crm(model, noisy_c),
		DenoiseFrontend::ErbDf5_48k => erb_df::apply_erb_df5(model, dsp, noisy_c),
	}
}

/// Gain-invariant sqrt-compressed complex + magnitude MSE (`c = 0.5`).
fn compressed_spectral_loss(enhanced_c: &Matrix, clean_c: &Matrix) -> oa::Result<Matrix> {
	let rms = spectral_rms(clean_c)?;
	let enh_norm = oa::matrix::div(enhanced_c, &rms)?;
	let cln_norm = oa::matrix::div(clean_c, &rms)?;
	let (_, enh_mag, enh_comp) = compress_spectrum(&enh_norm)?;
	let (_, cln_mag, cln_comp) = compress_spectrum(&cln_norm)?;
	let mag_loss = oa::ml::loss::mse(&enh_mag, &cln_mag)?;
	let comp_loss = oa::ml::loss::mse(&enh_comp, &cln_comp)?;
	oa::matrix::add(
		&oa::matrix::scale(&mag_loss, 0.5)?,
		&oa::matrix::scale(&comp_loss, 0.5)?,
	)
}

/// Multi-resolution 16 kHz compressed complex+magnitude spectral loss across
/// `512/160` (0.50), `256/128` (0.25), and `1024/512` (0.25).
fn multi_res_spectral_loss(
	enhanced_c: &Matrix,
	clean_c: &Matrix,
	enhanced_audio: &Audio,
	clean_audio: &Audio,
) -> oa::Result<Matrix> {
	let loss_512 = compressed_spectral_loss(enhanced_c, clean_c)?;
	let stft_256 = stft_with(256, 128);
	let enh_256 = oa::audio::stft_complex(enhanced_audio, stft_256)?;
	let cln_256 = oa::audio::stft_complex(clean_audio, stft_256)?;
	let loss_256 = compressed_spectral_loss(&enh_256, &cln_256)?;
	let stft_1024 = stft_with(1024, 512);
	let enh_1024 = oa::audio::stft_complex(enhanced_audio, stft_1024)?;
	let cln_1024 = oa::audio::stft_complex(clean_audio, stft_1024)?;
	let loss_1024 = compressed_spectral_loss(&enh_1024, &cln_1024)?;
	let aux = oa::matrix::add(
		&oa::matrix::scale(&loss_256, 0.25)?,
		&oa::matrix::scale(&loss_1024, 0.25)?,
	)?;
	oa::matrix::add(&oa::matrix::scale(&loss_512, 0.50)?, &aux)
}

/// Run the denoise head in one STFT pass: `stft_complex` → frontend → `istft`.
fn enhance(model: &Alm, dsp: &DenoiseDsp, input: &Audio) -> oa::Result<(Audio, Matrix)> {
	let noisy_c = oa::audio::stft_complex(input, stft_for(dsp.frontend))?;
	let enhanced_c = apply_frontend(model, dsp, &noisy_c)?;
	let audio = oa::audio::istft(&enhanced_c, istft_for(dsp.frontend))?;
	Ok((audio, enhanced_c))
}

/// Seamlessly enhance a mono signal longer than one trunk window using
/// raised-cosine overlap-add crossfading.
///
/// Requires `chunk_samples > 0` and `overlap_samples * 2 <= chunk_samples` so
/// adjacent chunks overlap pairwise with an exact unity partition across the
/// full clip (no fade-in at sample `0`, no fade-out at the final sample).
pub fn overlap_add_chunks<F>(
	samples: &[f32],
	chunk_samples: usize,
	overlap_samples: usize,
	mut process: F,
) -> oa::Result<Vec<f32>>
where
	F: FnMut(&[f32]) -> oa::Result<Vec<f32>>,
{
	if chunk_samples == 0 || overlap_samples.saturating_mul(2) > chunk_samples {
		return Err(oa::Error::invalid_argument(format!(
			"overlap_add_chunks requires chunk > 0 and 2*overlap <= chunk (got chunk={chunk_samples}, overlap={overlap_samples})"
		)));
	}
	if samples.is_empty() {
		return Ok(Vec::new());
	}
	if samples.len() <= chunk_samples {
		let out = process(samples)?;
		if out.len() != samples.len() {
			return Err(oa::Error::internal(format!(
				"overlap_add_chunks chunk length mismatch: expected {}, got {}",
				samples.len(),
				out.len()
			)));
		}
		return Ok(out);
	}

	let stride = chunk_samples - overlap_samples;
	let mut out = vec![0.0_f32; samples.len()];
	let mut chunk_buf = vec![0.0_f32; chunk_samples];
	let mut start = 0usize;
	loop {
		let end = (start + chunk_samples).min(samples.len());
		let valid = end - start;
		chunk_buf[..valid].copy_from_slice(&samples[start..end]);
		chunk_buf[valid..].fill(0.0);

		let enhanced = process(&chunk_buf)?;
		if enhanced.len() != chunk_samples {
			return Err(oa::Error::internal(format!(
				"overlap_add_chunks expected {chunk_samples} samples, got {}",
				enhanced.len()
			)));
		}

		let has_prev = start > 0;
		let has_next = end < samples.len();
		let fade_out_start = chunk_samples - overlap_samples;
		for (j, &sample) in enhanced[..valid].iter().enumerate() {
			let weight = if has_prev && j < overlap_samples {
				let phase = std::f32::consts::PI * (j as f32 + 0.5) / overlap_samples as f32;
				0.5 * (1.0 - phase.cos())
			} else if has_next && j >= fade_out_start {
				let k = j - fade_out_start;
				let phase = std::f32::consts::PI * (k as f32 + 0.5) / overlap_samples as f32;
				0.5 * (1.0 + phase.cos())
			} else {
				1.0
			};
			out[start + j] += sample * weight;
		}

		if !has_next {
			break;
		}
		start += stride;
	}
	Ok(out)
}

fn enhance_single_window(model: &Alm, dsp: &DenoiseDsp, input: &Audio) -> oa::Result<Audio> {
	let samples = input.samples();
	let hop = dsp.frontend.hop_size() as usize;
	if samples.is_multiple_of(hop) {
		return Ok(enhance(model, dsp, input)?.0);
	}
	// Centered iSTFT reconstructs a whole number of hops. Give the
	// model one more analysis frame so the partial hop is enhanced too.
	let padded_samples = samples
		.div_ceil(hop)
		.checked_mul(hop)
		.ok_or_else(|| oa::Error::out_of_range("alm denoise: padded sample count exceeds usize"))?;
	let padded = oa::audio::pad_to(input, padded_samples)?;
	oa::audio::crop_to(&enhance(model, dsp, &padded)?.0, samples)
}

fn denoise_clip(
	runtime: &Runtime,
	model: &Alm,
	dsp: &DenoiseDsp,
	input: &Audio,
) -> oa::Result<Audio> {
	let chunk = dsp.frontend.default_frame();
	let overlap = dsp.frontend.overlap_samples();
	let rate = dsp.frontend.sample_rate();
	if input.samples() <= chunk {
		return enhance_single_window(model, dsp, input);
	}
	let raw = input.as_matrix().read_f32()?;
	let blended = overlap_add_chunks(&raw, chunk, overlap, |slice| {
		let clip = mono_clip_rate(runtime, slice, rate)?;
		enhance_single_window(model, dsp, &clip)?
			.as_matrix()
			.read_f32()
	})?;
	mono_clip_rate(runtime, &blended, rate)
}

/// Deterministic speech-like clip: harmonic stack under a syllabic envelope.
fn speech_like(count: usize, rate: u32, base_hz: f32, phase: f32) -> Vec<f32> {
	(0..count)
		.map(|i| {
			let t = i as f32 / rate as f32;
			let envelope = ((t * 3.5 + phase).sin() * 0.5 + 0.5).powi(2);
			envelope
				* (0.5 * (std::f32::consts::TAU * base_hz * t).sin()
					+ 0.3 * (std::f32::consts::TAU * 2.0 * base_hz * t).sin()
					+ 0.2 * (std::f32::consts::TAU * 3.0 * base_hz * t).sin())
		})
		.collect()
}

/// Deterministic noise in `[-1, 1]` from a SplitMix64-style stream.
fn noise_values(count: usize, seed: u64) -> Vec<f32> {
	let mut state = seed;
	(0..count)
		.map(|_| {
			state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
			((state >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
		})
		.collect()
}

fn mono_clip_rate(runtime: &Runtime, samples: &[f32], rate: u32) -> oa::Result<Audio> {
	Audio::new_from_planar_f32(runtime, samples, 1, rate, AudioChannelLayout::Mono)
}

/// SplitMix64-style keyed draw — deterministic per (seed, epoch, id, salt),
/// matching the `AugmentationSample` key discipline for corpus mixing.
pub(crate) fn keyed_draw(seed: u64, epoch: u32, id: u64, salt: u64) -> u64 {
	let mut z = seed
		.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
		.wrapping_add(u64::from(epoch).wrapping_mul(0xD1B5_4A32_D192_ED03))
		.wrapping_add(id.wrapping_mul(0x94D0_49BB_1331_11EB));
	z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
	z ^ (z >> 31)
}

/// Decode, mono-mix, capture native sample rate, resample to `rate`, and take
/// a `frame`-long window at `offset` (zero-padding short tails).
fn frame_clip_with_rate(
	runtime: &Runtime,
	path: &Path,
	rate: u32,
	frame: usize,
	offset: u64,
) -> oa::Result<(Audio, u32)> {
	let decoded = decode_file_on(runtime, path)?;
	let mono = to_mono(&decoded)?;
	let native_rate = mono.sample_rate();
	let clip = if native_rate == rate {
		mono
	} else {
		resample(
			&mono,
			ResampleConfig {
				out_rate: rate,
				..Default::default()
			},
		)?
	};
	if clip.samples() <= frame {
		return Ok((oa::audio::pad_to(&clip, frame)?, native_rate));
	}
	let start = offset % (clip.samples() - frame + 1) as u64;
	let cropped = AugmentationPipeline::new([AugmentationTransform::Crop {
		offset: start,
		samples: frame as u64,
	}])?
	.prepare(&clip, None)?;
	Ok((cropped, native_rate))
}

/// Decode, mono-mix, capture native sample rate, and resample to `rate` without windowing.
fn full_clip_with_rate(runtime: &Runtime, path: &Path, rate: u32) -> oa::Result<(Audio, u32)> {
	let decoded = decode_file_on(runtime, path)?;
	let mono = to_mono(&decoded)?;
	let native_rate = mono.sample_rate();
	let clip = if native_rate == rate {
		mono
	} else {
		resample(
			&mono,
			ResampleConfig {
				out_rate: rate,
				..Default::default()
			},
		)?
	};
	Ok((clip, native_rate))
}

fn full_clip_rate(runtime: &Runtime, path: &Path, rate: u32) -> oa::Result<Audio> {
	Ok(full_clip_with_rate(runtime, path, rate)?.0)
}

/// Decode, mono-mix, and resample to 16 kHz without windowing (`stt`/`tts` contract).
pub(crate) fn full_clip(runtime: &Runtime, path: &Path) -> oa::Result<Audio> {
	full_clip_rate(runtime, path, RATE)
}

/// Convolve mono `signal` (`[1, frame]`) with raw RIR samples `raw` at `rate`
/// on GPU via `oa::audio::convolve`, peak-aligned at `argmax |h|` so direct
/// arrival stays sample-locked to the dry speech.
fn convolve_rir_samples_aligned(
	runtime: &Runtime,
	raw: &[f32],
	signal: &Audio,
	rate: u32,
	keep_early_target: bool,
) -> oa::Result<(Audio, Audio)> {
	let frame = signal.samples();
	if raw.is_empty() {
		return Ok((signal.clone(), signal.clone()));
	}
	let rir_max = (rate as usize / 2).max(256);
	let early_samples = (rate as usize / 20).max(1);
	let early_fade = (rate as usize / 100).max(1);
	let pre_peak = 512 * ((rate / 16_000).max(1) as usize);

	let raw_peak = raw
		.iter()
		.enumerate()
		.max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
		.map_or(0, |(i, _)| i);
	let trim_start = raw_peak.saturating_sub(pre_peak);
	let trim_end = (trim_start + rir_max).min(raw.len());
	let mut h_full = raw[trim_start..trim_end].to_vec();
	let energy: f64 = h_full.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
	if !energy.is_finite() || energy <= 1.0e-12 {
		return Ok((signal.clone(), signal.clone()));
	}
	let inv_norm = (energy.sqrt() as f32).recip();
	for sample in &mut h_full {
		*sample *= inv_norm;
	}
	let peak = h_full
		.iter()
		.enumerate()
		.max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
		.map_or(0, |(i, _)| i);
	let rir_full = mono_clip_rate(runtime, &h_full, rate)?;
	let conv_full = convolve(signal, &rir_full)?;
	let rev_slice = oa::matrix::slice(conv_full.as_matrix(), 1, peak as i64, (peak + frame) as i64)?;
	let reverberant = Audio::new(rev_slice, rate, AudioChannelLayout::Mono)?;
	if !keep_early_target {
		return Ok((signal.clone(), reverberant));
	}
	let early_end = (peak + early_samples).min(h_full.len());
	let mut h_early = h_full[..early_end].to_vec();
	let fade = early_fade.min(h_early.len().saturating_sub(peak + 1));
	if fade > 0 {
		let fade_start = h_early.len() - fade;
		for (i, sample) in h_early[fade_start..].iter_mut().enumerate() {
			let t = (i + 1) as f32 / (fade + 1) as f32;
			*sample *= 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
		}
	}
	let rir_early = mono_clip_rate(runtime, &h_early, rate)?;
	let conv_early = convolve(signal, &rir_early)?;
	let early_slice = oa::matrix::slice(
		conv_early.as_matrix(),
		1,
		peak as i64,
		(peak + frame) as i64,
	)?;
	let target = Audio::new(early_slice, rate, AudioChannelLayout::Mono)?;
	Ok((target, reverberant))
}

fn convolve_rir_aligned(
	runtime: &Runtime,
	rir_path: &Path,
	signal: &Audio,
	rate: u32,
	keep_early_target: bool,
) -> oa::Result<(Audio, Audio)> {
	let rir_clip = full_clip_rate(runtime, rir_path, rate)?;
	let raw = rir_clip.as_matrix().read_f32()?;
	convolve_rir_samples_aligned(runtime, &raw, signal, rate, keep_early_target)
}

/// Deterministic strictly-stable RBJ Audio EQ Cookbook biquad (peaking,
/// low-shelf, or high-shelf, ±6 dB) to model microphone/channel coloration,
/// scaled cleanly across 16 kHz and 48 kHz sample rates.
fn random_eq_biquad(draw: u64, sample_rate: f32) -> BiquadCoefficients {
	let mode = draw % 3;
	let u_freq = ((draw >> 8) & 0xFFFF) as f64 / 65535.0;
	let u_gain = ((draw >> 24) & 0xFFFF) as f64 / 65535.0;
	let u_q = ((draw >> 40) & 0xFFFF) as f64 / 65535.0;
	let fs = f64::from(sample_rate);
	let gain_db = -6.0 + 12.0 * u_gain;
	let a = 10.0_f64.powf(gain_db / 40.0);
	let (b0, b1, b2, a0, a1, a2) = match mode {
		0 => {
			// Peaking EQ: [150, 6000] Hz at 16 kHz, [150, 18000] Hz at 48 kHz; Q in [0.7, 3.0]
			let f_max = (0.375 * fs).clamp(1_000.0, 18_000.0);
			let fc = 150.0 * (f_max / 150.0).powf(u_freq);
			let q = 0.7 + 2.3 * u_q;
			let w0 = std::f64::consts::TAU * fc / fs;
			let cos_w0 = w0.cos();
			let alpha = w0.sin() / (2.0 * q);
			(
				1.0 + alpha * a,
				-2.0 * cos_w0,
				1.0 - alpha * a,
				1.0 + alpha / a,
				-2.0 * cos_w0,
				1.0 - alpha / a,
			)
		}
		1 => {
			// Low-shelf (Butterworth slope S = 1.0): fc log-uniform in [80, 500] Hz
			let fc = 80.0 * (500.0_f64 / 80.0).powf(u_freq);
			let w0 = std::f64::consts::TAU * fc / fs;
			let cos_w0 = w0.cos();
			let alpha = w0.sin() / std::f64::consts::SQRT_2;
			let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
			(
				a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha),
				2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0),
				a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha),
				(a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha,
				-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0),
				(a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha,
			)
		}
		_ => {
			// High-shelf (Butterworth slope S = 1.0): [2000, 6500] Hz at 16 kHz, [2000, 16800] Hz at 48 kHz
			let f_max = (0.406_25 * fs).clamp(3_000.0, 16_800.0);
			let fc = 2000.0 * (f_max / 2000.0).powf(u_freq);
			let w0 = std::f64::consts::TAU * fc / fs;
			let cos_w0 = w0.cos();
			let alpha = w0.sin() / std::f64::consts::SQRT_2;
			let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
			(
				a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha),
				-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0),
				a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha),
				(a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha,
				2.0 * ((a - 1.0) - (a + 1.0) * cos_w0),
				(a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha,
			)
		}
	};
	BiquadCoefficients {
		b0: (b0 / a0) as f32,
		b1: (b1 / a0) as f32,
		b2: (b2 / a0) as f32,
		a1: (a1 / a0) as f32,
		a2: (a2 / a0) as f32,
	}
}

/// Extract the clean corpus tag (`clean/<corpus>/...`) for `clean_weights`.
fn clean_corpus_tag(path: &str) -> &str {
	path.split('/').nth(1).unwrap_or("")
}

/// Crop both waveforms to their shared minimum length for same-shape SI-SDR.
fn same_span<'a>(a: &'a Audio, b: &'a Audio) -> oa::Result<(Matrix, Matrix)> {
	let n = a.samples().min(b.samples()) as i64;
	Ok((
		oa::matrix::slice(a.as_matrix(), 1, 0, n)?,
		oa::matrix::slice(b.as_matrix(), 1, 0, n)?,
	))
}

const PACK_SEED: u64 = 0x0D3E_0115_0000_0001;

/// Mean SI-SDR and STOI over a subset of eval mixtures.
#[derive(Clone, Copy, Debug, Default)]
struct SubsetScores {
	count: usize,
	si_sdr_in: f32,
	si_sdr_out: f32,
	stoi_in: f32,
	stoi_out: f32,
}

fn is_speech_interference(environment: Option<&str>) -> bool {
	matches!(
		environment,
		Some("mini_speech" | "ravdess" | "musan_speech")
	)
}

/// Mean scores over a split pair: power-law compressed spectral loss plus
/// time-domain waveform SNR and waveform SI-SDR/STOI.
#[derive(Clone, Copy, Debug, Default)]
struct SplitScores {
	mse: f64,
	/// Mean waveform SNR penalty in nats (`log(‖ŷ−y‖²/‖y‖²)`).
	spectral: f64,
	/// Mean per-bin complex-spectral SNR penalty in nats.
	bins: f64,
	si_sdr_in: f32,
	si_sdr_out: f32,
	stoi_in: f32,
	stoi_out: f32,
	acoustic: SubsetScores,
	speech: SubsetScores,
}

/// Per-item soft-capped waveform SNR penalty in nats: `mean log(‖ŷ−y‖² / ‖y‖² + WAVE_SNR_FLOOR)`.
fn waveform_snr_term(enhanced_wave: &Matrix, clean_wave: &Matrix) -> oa::Result<Matrix> {
	let error = oa::matrix::sub(enhanced_wave, clean_wave)?;
	let err_power = oa::matrix::sum(&oa::matrix::mul(&error, &error)?, 1)?;
	let clean_power = oa::matrix::sum(&oa::matrix::mul(clean_wave, clean_wave)?, 1)?;
	let ratio = oa::matrix::log(&oa::matrix::add_scalar(
		&oa::matrix::div(&err_power, &oa::matrix::add_scalar(&clean_power, 1.0e-8)?)?,
		erb_df::WAVE_SNR_FLOOR,
	)?)?;
	let batch_mean = oa::matrix::mean(&ratio, -1)?;
	batch_mean.reshape([])
}

/// Per-bin complex-spectral SNR penalty in nats: `mean log((ŝ−s)² / s²)`.
fn spectral_bins_term(enhanced: &Matrix, clean_c: &Matrix) -> oa::Result<Matrix> {
	let error = oa::matrix::sub(enhanced, clean_c)?;
	let error2 = oa::matrix::add_scalar(&oa::matrix::mul(&error, &error)?, 1.0e-12)?;
	let clean2 = oa::matrix::add_scalar(&oa::matrix::mul(clean_c, clean_c)?, 1.0e-12)?;
	let bin_ratio = oa::matrix::log(&oa::matrix::div(&error2, &clean2)?)?;
	let all_mean = oa::matrix::mean(&bin_ratio, -1)?;
	all_mean.reshape([])
}

/// Decode a noise clip to a `frame`-sample host buffer at `rate`, tiling short
/// noise clips across the full window.
fn host_noise_samples(
	runtime: &Runtime,
	path: &Path,
	rate: u32,
	frame: usize,
	offset: u64,
) -> oa::Result<Vec<f32>> {
	let clip = full_clip_rate(runtime, path, rate)?;
	let samples = clip.as_matrix().read_f32()?;
	if samples.is_empty() {
		return Ok(vec![0.0; frame]);
	}
	if samples.len() >= frame {
		let mut start = (offset % (samples.len() - frame + 1) as u64) as usize;
		let win = &samples[start..start + frame];
		let win_rms = (win
			.iter()
			.map(|&v| f64::from(v) * f64::from(v))
			.sum::<f64>()
			/ frame.max(1) as f64)
			.sqrt();
		// Impulsive clips (e.g. FSD50K) can contain multi-second silent gaps.
		// If the keyed crop landed in silence, recenter on the clip peak energy.
		if win_rms < 1.0e-4 {
			let peak_idx = samples
				.iter()
				.enumerate()
				.max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
				.map_or(0, |(i, _)| i);
			start = peak_idx
				.saturating_sub(frame / 2)
				.min(samples.len() - frame);
		}
		return Ok(samples[start..start + frame].to_vec());
	}
	let start = (offset % samples.len() as u64) as usize;
	Ok(
		(0..frame)
			.map(|i| samples[(start + i) % samples.len()])
			.collect(),
	)
}

/// Decode and tile a noise clip to exact length `frame` as a mono `Audio` at `rate`.
fn tiled_noise_clip(
	runtime: &Runtime,
	path: &Path,
	rate: u32,
	frame: usize,
	offset: u64,
) -> oa::Result<Audio> {
	let samples = host_noise_samples(runtime, path, rate, frame, offset)?;
	mono_clip_rate(runtime, &samples, rate)
}

/// Evaluate `model` on `n` clean clips from `clean_split` mixed with keyed
/// tiled noise draws from `noise_split` at `snr` dB.
#[allow(clippy::too_many_arguments)]
fn eval_split(
	runtime: &Runtime,
	model: &Alm,
	dsp: &DenoiseDsp,
	root: &Path,
	clean_split: &str,
	noise_split: &str,
	n: usize,
	snr: f32,
) -> Result<SplitScores, Box<dyn Error>> {
	let rate = dsp.frontend.sample_rate();
	let stft_cfg = stft_for(dsp.frontend);
	let clips = |split: &str, kind: DenoiseClipKind| {
		oa::audio::load_split(root, split).map(|s| {
			s.clips
				.into_iter()
				.filter(|c| c.kind == kind)
				.collect::<Vec<_>>()
		})
	};
	let clean = clips(clean_split, DenoiseClipKind::Clean)?;
	let noise = clips(noise_split, DenoiseClipKind::Noise)?;
	if clean.is_empty() || noise.is_empty() {
		return Err(
			format!("alm-train denoise-eval: {clean_split}/{noise_split} lacks clean or noise clips")
				.into(),
		);
	}
	let n = n.min(clean.len());
	let mut order: Vec<usize> = (0..clean.len()).collect();
	order.sort_by_key(|&i| keyed_draw(PACK_SEED, 0, clean[i].id, 7));
	let mut sums = [0.0f32; 4];
	let mut acoustic_sums = [0.0f32; 4];
	let mut acoustic_count = 0usize;
	let mut speech_sums = [0.0f32; 4];
	let mut speech_count = 0usize;
	let mut mse_total = 0.0f64;
	let mut spectral_total = 0.0f64;
	let mut bins_total = 0.0f64;
	for &i in order.iter().take(n) {
		let clip = &clean[i];
		let noise_clip = &noise[(keyed_draw(PACK_SEED, 0, clip.id, 4) as usize) % noise.len()];
		let (clean_clip, native_rate) = full_clip_with_rate(runtime, &root.join(&clip.path), rate)?;
		let noise_audio = tiled_noise_clip(
			runtime,
			&root.join(&noise_clip.path),
			rate,
			clean_clip.samples(),
			keyed_draw(PACK_SEED, 0, clip.id, 5),
		)?;
		let noisy = oa::audio::mix_snr(&clean_clip, &noise_audio, snr)?;
		let (noisy_span, clean_span) = same_span(&noisy, &clean_clip)?;
		let sdr_in = oa::ml::metric::si_sdr(&noisy_span, &clean_span)?;
		let stoi_in = oa::ml::metric::stoi(&noisy_span, &clean_span, rate)?;
		let (enhanced, enhanced_c) = enhance(model, dsp, &noisy)?;
		let clean_c = oa::audio::stft_complex(&clean_clip, stft_cfg)?;
		let (enhanced_span, clean_span) = same_span(&enhanced, &clean_clip)?;
		let spec_loss = match dsp.frontend {
			DenoiseFrontend::Crm16k => compressed_spectral_loss(&enhanced_c, &clean_c)?,
			DenoiseFrontend::ErbDf5_48k => {
				let bins = dsp.frontend.bins();
				let mask_vec = erb_df::nyquist_bin_mask(native_rate, rate, dsp.frontend.fft_size());
				let mask = Matrix::new_from_slice_on(runtime, [1, 1, bins, 1], &mask_vec)?;
				erb_df::compressed_spectral_loss_masked(&enhanced_c, &clean_c, &mask)?
			}
		};
		mse_total += f64::from(spec_loss.read_f32()?[0]);
		spectral_total += f64::from(waveform_snr_term(&enhanced_span, &clean_span)?.read_f32()?[0]);
		bins_total += f64::from(spectral_bins_term(&enhanced_c, &clean_c)?.read_f32()?[0]);
		let sdr_out = oa::ml::metric::si_sdr(&enhanced_span, &clean_span)?;
		let stoi_out = oa::ml::metric::stoi(&enhanced_span, &clean_span, rate)?;
		sums[0] += sdr_in;
		sums[1] += sdr_out;
		sums[2] += stoi_in;
		sums[3] += stoi_out;
		if is_speech_interference(noise_clip.environment.as_deref()) {
			speech_count += 1;
			speech_sums[0] += sdr_in;
			speech_sums[1] += sdr_out;
			speech_sums[2] += stoi_in;
			speech_sums[3] += stoi_out;
		} else {
			acoustic_count += 1;
			acoustic_sums[0] += sdr_in;
			acoustic_sums[1] += sdr_out;
			acoustic_sums[2] += stoi_in;
			acoustic_sums[3] += stoi_out;
		}
	}
	let finish_subset = |count: usize, s: [f32; 4]| {
		if count == 0 {
			SubsetScores::default()
		} else {
			let c = count as f32;
			SubsetScores {
				count,
				si_sdr_in: s[0] / c,
				si_sdr_out: s[1] / c,
				stoi_in: s[2] / c,
				stoi_out: s[3] / c,
			}
		}
	};
	let n = n.max(1) as f32;
	Ok(SplitScores {
		mse: mse_total / f64::from(n),
		spectral: spectral_total / f64::from(n),
		bins: bins_total / f64::from(n),
		si_sdr_in: sums[0] / n,
		si_sdr_out: sums[1] / n,
		stoi_in: sums[2] / n,
		stoi_out: sums[3] / n,
		acoustic: finish_subset(acoustic_count, acoustic_sums),
		speech: finish_subset(speech_count, speech_sums),
	})
}

/// Evaluate a saved `.oam` model on an enumerated split pair: clean clips
/// from `clean_split` (dev/test/train) mixed with noise from `noise_split`
/// (the same split, or `heldout-noise` for the unseen-noise slice).
pub fn eval(
	device: usize,
	model: &str,
	clean_split: &str,
	noise_split: &str,
	eval_clips: usize,
	snr: f32,
	model_config: &AlmConfig,
) -> Result<(), Box<dyn Error>> {
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let (model_net, dsp) = load_model_for_inference(&runtime, Path::new(model), model_config)?;
	let root = pack_root("")?;
	let noise_split = if noise_split.is_empty() {
		clean_split
	} else {
		noise_split
	};
	let scores = eval_split(
		&runtime,
		&model_net,
		&dsp,
		&root,
		clean_split,
		noise_split,
		eval_clips,
		snr,
	)?;
	println!(
		"alm-train denoise-eval: {clean_split} clean x {noise_split} noise at {snr} dB SNR, \
		 {eval_clips} clips ({} Hz {})",
		dsp.frontend.sample_rate(),
		dsp.frontend.as_str()
	);
	println!(
		"  SI-SDR {:.2} -> {:.2} dB",
		scores.si_sdr_in, scores.si_sdr_out
	);
	println!("  STOI   {:.3} -> {:.3}", scores.stoi_in, scores.stoi_out);
	println!("  LOSS   {:.4} (compressed complex+mag MSE)", scores.mse);
	println!(
		"  WAVEFORM {:.3} (waveform SNR penalty, nats)",
		scores.spectral
	);
	println!("  BINS    {:.3} (per-bin SNR penalty, nats)", scores.bins);
	if scores.acoustic.count > 0 {
		println!(
			"  ACOUSTIC ({:>3} clips): SI-SDR {:.2} -> {:.2} dB ({:+.2}), STOI {:.3} -> {:.3}",
			scores.acoustic.count,
			scores.acoustic.si_sdr_in,
			scores.acoustic.si_sdr_out,
			scores.acoustic.si_sdr_out - scores.acoustic.si_sdr_in,
			scores.acoustic.stoi_in,
			scores.acoustic.stoi_out,
		);
	}
	if scores.speech.count > 0 {
		println!(
			"  SPEECH   ({:>3} clips): SI-SDR {:.2} -> {:.2} dB ({:+.2}), STOI {:.3} -> {:.3}",
			scores.speech.count,
			scores.speech.si_sdr_in,
			scores.speech.si_sdr_out,
			scores.speech.si_sdr_out - scores.speech.si_sdr_in,
			scores.speech.stoi_in,
			scores.speech.stoi_out,
		);
	}
	Ok(())
}

/// Corpus training knobs shared by the synthetic and staged-pack paths.
#[derive(Clone, Debug)]
pub struct TrainKnobs {
	/// Base learning rate; phase entries override it on their spans.
	pub lr: f32,
	pub epochs: u32,
	pub max_clips: usize,
	pub eval_clips: usize,
	pub frame: usize,
	pub snr_min: f32,
	pub snr_max: f32,
	/// Per-source draw weights for clean speech clips (`clean/<corpus>/...`);
	/// empty iterates uniformly over all clean clips.
	pub clean_weights: std::collections::BTreeMap<String, f32>,
	/// Per-source draw weights for noise clips (`environment` tag); empty
	/// draws uniformly over sources.
	pub noise_weights: std::collections::BTreeMap<String, f32>,
	/// Probability of summing a second noise draw into a mixture.
	pub second_noise_probability: f32,
	/// Probability of real/simulated RIR convolution (or synthetic 48 kHz RIR)
	/// on the clean speech track.
	pub reverb_probability: f32,
	/// Frozen mixture SNR for the dev eval, in dB.
	pub snr_eval: f32,
	/// Free-form run name; namespaces `var/metrics/<run>.jsonl`. Empty
	/// disables metrics output.
	pub run_name: String,
	/// Clips per optimizer step. Batches share the fixed `[batch, seq, ch]`
	/// shape required for captured-step replay.
	pub batch: usize,
	/// Resume from the latest incremental checkpoint in `out`'s manager
	/// directory.
	pub resume: bool,
	/// Mid-epoch checkpoint interval in steps; `0` checkpoints at epoch
	/// boundaries only.
	pub checkpoint_every: usize,
	/// Session-epoch length in optimizer steps: validation and best-checkpoint
	/// selection fire every this many steps (Keras-style). `0` makes an epoch
	/// one full corpus pass.
	pub steps_per_epoch: usize,
	/// Consecutive LR phases (`{id, epochs, lr}`); empty enables smooth
	/// linear-warmup + cosine decay from `lr` down to `0.05 * lr`.
	pub phases: Vec<crate::ml::train::TrainPhase>,
	/// Weight of the differentiable `istft` waveform SNR + SI-SDR term added to
	/// the multi-resolution compressed spectral loss; `0` keeps spectral only.
	pub waveform_weight: f32,
	/// Weight of the per-bin (geometric-mean) spectral SNR term; `0`
	/// disables it.
	pub bins_weight: f32,
	/// Staged dataset pack relative to `ALM_DATA_DIR`/`OA_DATA_DIR` (empty
	/// selects the task's default pack).
	pub pack: String,
}

impl Default for TrainKnobs {
	fn default() -> Self {
		Self {
			lr: 1.0e-3,
			epochs: 1,
			max_clips: 0,
			eval_clips: 32,
			frame: DEFAULT_FRAME,
			snr_min: -5.0,
			snr_max: 20.0,
			clean_weights: std::collections::BTreeMap::new(),
			noise_weights: std::collections::BTreeMap::new(),
			second_noise_probability: 0.0,
			reverb_probability: 0.0,
			snr_eval: 5.0,
			run_name: String::new(),
			batch: 4,
			resume: false,
			checkpoint_every: 200,
			steps_per_epoch: 0,
			phases: Vec::new(),
			waveform_weight: 0.05,
			bins_weight: 0.0,
			pack: String::new(),
		}
	}
}

/// Epoch-end dev SI-SDR/STOI evaluation committed to the training history bus.
struct DenoiseValidation {
	latest: std::rc::Rc<std::cell::Cell<SplitScores>>,
}

impl TrainingCallback for DenoiseValidation {
	fn on_epoch_end(
		&mut self,
		context: &mut TrainingCallbackContext<'_>,
	) -> oa::Result<TrainingControl> {
		let scores = self.latest.get();
		context.commit_metric("validation", "si_sdr", f64::from(scores.si_sdr_out));
		context.commit_metric("validation", "si_sdr_in", f64::from(scores.si_sdr_in));
		context.commit_metric("validation", "stoi", f64::from(scores.stoi_out));
		context.commit_metric("validation", "stoi_in", f64::from(scores.stoi_in));
		if scores.acoustic.count > 0 {
			context.commit_metric(
				"validation",
				"si_sdr_acoustic",
				f64::from(scores.acoustic.si_sdr_out),
			);
		}
		Ok(TrainingControl::Continue)
	}
}

/// Train the denoise head on the staged pack through the OA training session.
fn train_corpus(
	runtime: &Runtime,
	out: &str,
	knobs: &TrainKnobs,
	model_config: &AlmConfig,
	root: &Path,
	from: Option<&str>,
) -> Result<(), Box<dyn Error>> {
	let TrainKnobs {
		epochs,
		max_clips,
		eval_clips,
		frame,
		snr_min,
		snr_max,
		batch,
		checkpoint_every,
		waveform_weight,
		bins_weight,
		clean_weights,
		noise_weights,
		second_noise_probability,
		reverb_probability,
		..
	} = knobs.clone();
	let frontend = model_config.denoise_frontend;
	let rate = frontend.sample_rate();
	let hop = frontend.hop_size() as usize;
	let stft_cfg = stft_for(frontend);
	let istft_cfg = istft_for(frontend);
	let dsp = DenoiseDsp::new(runtime, frontend)?;
	let frame = if frame == 0 {
		frontend.default_frame()
	} else {
		frame
	};
	let split = oa::audio::load_split(root, "train")?;
	let mut clean: Vec<_> = split
		.clips
		.iter()
		.filter(|c| c.kind == DenoiseClipKind::Clean)
		.collect();
	let noise: Vec<_> = split
		.clips
		.iter()
		.filter(|c| c.kind == DenoiseClipKind::Noise)
		.collect();
	let rirs: Vec<_> = split
		.clips
		.iter()
		.filter(|c| c.kind == DenoiseClipKind::Rir)
		.collect();
	if clean.is_empty() || noise.is_empty() {
		return Err("alm-train denoise: train split lacks clean or noise clips".into());
	}
	if max_clips > 0 && max_clips < clean.len() {
		clean.sort_by_key(|clip| keyed_draw(PACK_SEED, 0, clip.id, 9));
		clean.truncate(max_clips);
	}
	let model = build_model(runtime, model_config)?;
	if let Some(path) = from {
		let report = oa::ml::load_weights_partial_on(runtime, Path::new(path), &model)?;
		println!(
			"alm-train denoise: warm-started {} parameters from {path} ({} initialized, {} skipped)",
			report.loaded.len(),
			report.missing.len(),
			report.unclaimed.len()
		);
	}
	let params = model.all_parameters()?;
	let mut optimizer = AdamW::new(params.clone(), knobs.lr)?;
	let clips = clean.len();
	let pass_steps = (clips / batch.max(1)) as u64;
	if pass_steps == 0 {
		return Err(format!("alm-train denoise: batch {batch} exceeds the {clips}-clip epoch").into());
	}
	let steps_per_epoch = match knobs.steps_per_epoch {
		0 => pass_steps,
		value => value as u64,
	};
	let session_epochs = (u64::from(epochs) * pass_steps / steps_per_epoch).max(1);
	let total_steps = session_epochs * steps_per_epoch;

	let out_path = Path::new(out);
	let model_name = out_path
		.file_stem()
		.and_then(|stem| stem.to_str())
		.ok_or("alm-train denoise: --out must name a .oam file")?
		.to_owned();
	let directory = out_path
		.parent()
		.filter(|p| !p.as_os_str().is_empty())
		.unwrap_or_else(|| Path::new("."))
		.to_path_buf();
	let mut manager = CheckpointManager::new(
		runtime,
		CheckpointManagerConfig {
			directory,
			model_name: model_name.clone(),
			context: String::new(),
			max_keep: 5,
			save_best: true,
			metric_name: "si_sdr".into(),
			lower_is_better: false,
		},
	)?;
	let master_path = manager.master_path();
	let incremental_directory = manager.incremental_directory();
	let mut initial_step = 0_u64;
	if knobs.resume {
		initial_step = manager.resume_latest_into(&model, &mut optimizer)?;
		println!(
			"alm-train denoise: resumed at step {initial_step} (epoch {})",
			initial_step / steps_per_epoch
		);
	}
	let stft_frames = frame / hop + 1;
	println!(
		"alm-train denoise: {clips} clean x {} noise x {} RIR clips/epoch in batches of {batch}, frame {frame} ({:.2} s -> {stft_frames} frames @ {} Hz {}), lr {:.2e}",
		noise.len(),
		rirs.len(),
		frame as f32 / rate as f32,
		rate,
		frontend.as_str(),
		knobs.lr
	);

	let val_latest = std::rc::Rc::new(std::cell::Cell::new(SplitScores::default()));
	let val_out = std::rc::Rc::clone(&val_latest);
	let eval_model = &model;
	let eval_dsp = &dsp;
	let snr_eval = knobs.snr_eval;
	let mut validation = oa::ml::training::ValidationCallback::new(
		move |_snapshot| {
			eval_model.eval();
			let scores = eval_split(
				runtime, eval_model, eval_dsp, root, "dev", "dev", eval_clips, snr_eval,
			)
			.map_err(|error| oa::Error::internal(error.to_string()));
			eval_model.train(true);
			let scores = scores?;
			val_out.set(scores);
			Ok(oa::ml::ValidationResult {
				loss: scores.mse - f64::from(waveform_weight) * f64::from(scores.si_sdr_out)
					+ f64::from(bins_weight) * scores.bins,
				batches: eval_clips as u64,
				samples: eval_clips as u64,
			})
		},
		"val_loss",
		0,
	)?;
	let mut metric_commit = DenoiseValidation { latest: val_latest };
	let mut checkpoint = CheckpointCallback::new(&mut manager, &model);
	checkpoint.set_save_every(checkpoint_every as u64);
	checkpoint.set_committed_monitor("validation", "si_sdr");

	let phase_lrs: Vec<f32> = knobs.phases.iter().map(|phase| phase.lr).collect();
	let has_phases = !phase_lrs.is_empty();
	let mut phases = PhaseCallback::new();
	if has_phases {
		let mut span = 0_u32;
		for phase in &knobs.phases {
			span += phase.epochs;
		}
		if span != epochs {
			return Err(
				format!("alm-train denoise: phases span {span} epochs but run requests {epochs}").into(),
			);
		}
		let mut cumulative = 0_u64;
		let mut assigned = 0_u64;
		for (index, phase) in knobs.phases.iter().enumerate() {
			cumulative += u64::from(phase.epochs);
			let target = if index + 1 == knobs.phases.len() {
				session_epochs
			} else {
				(cumulative * session_epochs + u64::from(epochs) / 2) / u64::from(epochs)
			};
			let span = target.saturating_sub(assigned).max(1);
			phases.add_phase(&phase.id, span, span * steps_per_epoch)?;
			assigned += span;
		}
		phases.set_on_phase_begin(move |index, _phase, optimizer| {
			optimizer.set_learning_rate(phase_lrs[index])
		});
	}
	let cosine_schedule = if !has_phases && total_steps > 1 {
		let warmup_cap = 200_u64.min(total_steps - 1);
		let warmup_steps = (total_steps / 20).clamp(1, warmup_cap);
		Some(LinearWarmupCosineScheduler::new(
			warmup_steps,
			total_steps,
			knobs.lr,
			knobs.lr * 0.05,
		)?)
	} else {
		None
	};
	let mut lr_callback = cosine_schedule
		.as_ref()
		.map(|s| LearningRateCallback::new(s));

	let mut loss_metric = LossMetric::default();
	let mut progress = ProgressBarCallback::default();
	let mut summary = SummaryCallback::new();
	let mut training = Training::new(
		runtime,
		&mut optimizer,
		oa::ml::training::TrainingConfig {
			initial_step,
			total_steps,
			steps_per_epoch,
			batch_size: batch as u64,
			source_unit: "clip".into(),
			timer_name: "denoise_step".into(),
			enable_gpu_timing: true,
			..oa::ml::training::TrainingConfig::default()
		},
	)?;
	training.add_metric(&mut loss_metric);
	training.add_callback(&mut progress);
	if has_phases {
		training.add_callback(&mut phases);
	}
	if let Some(cb) = lr_callback.as_mut() {
		training.add_callback(cb);
	}
	training.add_callback(&mut validation);
	training.add_callback(&mut metric_commit);
	training.add_callback(&mut checkpoint);
	training.add_callback(&mut summary);

	let mut metrics = (!knobs.run_name.is_empty())
		.then(|| {
			MetricsWriter::open(
				&Path::new("var/metrics").join(format!("{}.jsonl", knobs.run_name)),
				&knobs.run_name,
			)
		})
		.transpose()?;

	let snr_span = snr_max - snr_min;

	// Optional corpus-weighted clean speech sampler (prevents 16 kHz LibriSpeech
	// from drowning out 48 kHz studio speech in mixed-bandwidth packs).
	let mut clean_groups: std::collections::BTreeMap<&str, Vec<usize>> =
		std::collections::BTreeMap::new();
	for (index, clip) in clean.iter().enumerate() {
		clean_groups
			.entry(clean_corpus_tag(&clip.path))
			.or_default()
			.push(index);
	}
	let mut clean_cum: Vec<(u64, &[usize])> = Vec::with_capacity(clean_groups.len());
	let mut clean_weight_total = 0_u64;
	if !clean_weights.is_empty() {
		for (corpus, members) in &clean_groups {
			let weight = match clean_weights.get(*corpus) {
				Some(w) => (*w).max(0.0),
				None => 1.0,
			};
			clean_weight_total += (weight * 1_000.0) as u64;
			clean_cum.push((clean_weight_total, members));
		}
	}
	let use_weighted_clean = !clean_weights.is_empty() && clean_weight_total > 0;
	let draw_clean = |step: u64, slot: u64| -> usize {
		let pick = keyed_draw(PACK_SEED, step as u32, slot, 30) % clean_weight_total;
		let group = clean_cum
			.iter()
			.find(|(cum, _)| pick < *cum)
			.or_else(|| clean_cum.last())
			.map(|(_, members)| *members)
			.unwrap_or(&[]);
		group[(keyed_draw(PACK_SEED, step as u32, slot, 31) as usize) % group.len()]
	};

	let mut noise_groups: std::collections::BTreeMap<&str, Vec<usize>> =
		std::collections::BTreeMap::new();
	for (index, clip) in noise.iter().enumerate() {
		noise_groups
			.entry(clip.environment.as_deref().unwrap_or(""))
			.or_default()
			.push(index);
	}
	let mut noise_cum: Vec<(u64, &[usize])> = Vec::with_capacity(noise_groups.len());
	let mut noise_weight_total = 0_u64;
	for (env, members) in &noise_groups {
		let weight = match noise_weights.get(*env) {
			Some(w) => (*w).max(0.0),
			None if noise_weights.is_empty() => members.len() as f32,
			None => 1.0,
		};
		noise_weight_total += (weight * 1_000.0) as u64;
		noise_cum.push((noise_weight_total, members));
	}
	let draw_noise = |clip_id: u64, epoch_key: u32, slot: u64| -> usize {
		if noise_cum.is_empty() || noise_weight_total == 0 {
			return (keyed_draw(PACK_SEED, epoch_key, clip_id, slot) as usize) % noise.len();
		}
		let pick = keyed_draw(PACK_SEED, epoch_key, clip_id, slot) % noise_weight_total;
		let group = noise_cum
			.iter()
			.find(|(cum, _)| pick < *cum)
			.or_else(|| noise_cum.last())
			.map(|(_, members)| *members)
			.unwrap_or(&[]);
		group[(keyed_draw(PACK_SEED, epoch_key, clip_id, slot + 100) as usize) % group.len()]
	};

	let mut order: Vec<usize> = Vec::new();
	let mut drawn_pass = u64::MAX;
	for step in initial_step..total_steps {
		let usable = pass_steps * batch as u64;
		let consumed = step * batch as u64;
		let pass = consumed / usable;
		let base = (consumed % usable) as usize;
		if !use_weighted_clean && pass != drawn_pass {
			order = (0..clean.len()).collect();
			order.sort_by_key(|&i| keyed_draw(PACK_SEED, pass as u32, clean[i].id, 6));
			drawn_pass = pass;
		}
		let mut target_samples = Vec::with_capacity(batch * frame);
		let mut speech_samples = Vec::with_capacity(batch * frame);
		let mut noise_samples = Vec::with_capacity(batch * frame);
		let mut gains = Vec::with_capacity(batch);
		let mut native_rates = Vec::with_capacity(batch);
		let mut clean_only_flags = Vec::with_capacity(batch);

		for item in 0..batch {
			let clip = if use_weighted_clean {
				clean[draw_clean(step, item as u64)]
			} else {
				clean[order[base + item]]
			};
			let draw_epoch = if use_weighted_clean {
				step as u32
			} else {
				pass as u32
			};
			let clean_only = keyed_draw(PACK_SEED, draw_epoch, clip.id, 20) % 1_000
				< (CLEAN_ONLY_PROBABILITY * 1_000.0) as u64;
			let (dry, native_rate) = frame_clip_with_rate(
				runtime,
				&root.join(&clip.path),
				rate,
				frame,
				keyed_draw(PACK_SEED, draw_epoch, clip.id, 1),
			)?;
			native_rates.push(native_rate);
			clean_only_flags.push(clean_only);
			let mut speech_distinct = false;
			let (mut target_audio, mut speech_audio) = if !clean_only
				&& reverb_probability > 0.0
				&& keyed_draw(PACK_SEED, draw_epoch, clip.id, 11) % 1_000
					< (reverb_probability * 1_000.0) as u64
			{
				speech_distinct = true;
				let keep_early = (keyed_draw(PACK_SEED, draw_epoch, clip.id, 14) & 1) == 1;
				let use_synthetic_48k = frontend == DenoiseFrontend::ErbDf5_48k
					&& (rirs.is_empty() || (keyed_draw(PACK_SEED, draw_epoch, clip.id, 25) & 1) == 0);
				if use_synthetic_48k {
					let h = erb_df::synthetic_rir(keyed_draw(PACK_SEED, draw_epoch, clip.id, 12), rate);
					convolve_rir_samples_aligned(runtime, &h, &dry, rate, keep_early)?
				} else if !rirs.is_empty() {
					let rir_clip =
						rirs[(keyed_draw(PACK_SEED, draw_epoch, clip.id, 12) as usize) % rirs.len()];
					convolve_rir_aligned(runtime, &root.join(&rir_clip.path), &dry, rate, keep_early)?
				} else {
					let decay =
						0.15 + (keyed_draw(PACK_SEED, draw_epoch, clip.id, 12) % 551) as f32 / 1_000.0;
					let wet = 0.15 + (keyed_draw(PACK_SEED, draw_epoch, clip.id, 13) % 301) as f32 / 1_000.0;
					let rev = oa::audio::crop_to(&oa::audio::reverb(&dry, decay, wet)?, frame)?;
					(dry, rev)
				}
			} else {
				(dry.clone(), dry)
			};

			// Random stable RBJ biquad EQ applied identically to target and speech
			// input so the denoiser learns tonal invariance across microphones.
			if keyed_draw(PACK_SEED, draw_epoch, clip.id, 15) % 1_000 < (EQ_PROBABILITY * 1_000.0) as u64
			{
				let coeffs = random_eq_biquad(keyed_draw(PACK_SEED, draw_epoch, clip.id, 16), rate as f32);
				target_audio = biquad(&target_audio, coeffs)?;
				speech_audio = if speech_distinct {
					biquad(&speech_audio, coeffs)?
				} else {
					target_audio.clone()
				};
			}

			// Mild soft clipping on degraded speech only (target stays unclipped).
			if !clean_only
				&& keyed_draw(PACK_SEED, draw_epoch, clip.id, 17) % 1_000
					< (SATURATE_PROBABILITY * 1_000.0) as u64
			{
				let drive_db = 3.0 + (keyed_draw(PACK_SEED, draw_epoch, clip.id, 18) % 901) as f32 / 100.0;
				speech_audio = saturate(&speech_audio, drive_db, 1.0)?;
				speech_distinct = true;
			}

			let tgt = target_audio.as_matrix().read_f32()?;
			if speech_distinct {
				let sp = speech_audio.as_matrix().read_f32()?;
				target_samples.extend(tgt);
				speech_samples.extend(sp);
			} else {
				speech_samples.extend_from_slice(&tgt);
				target_samples.extend(tgt);
			}

			if clean_only {
				noise_samples.resize(noise_samples.len() + frame, 0.0);
				gains.push(0.0);
			} else {
				let noise_clip = noise[draw_noise(clip.id, draw_epoch, 0)];
				let mut item_noise = host_noise_samples(
					runtime,
					&root.join(&noise_clip.path),
					rate,
					frame,
					keyed_draw(PACK_SEED, draw_epoch, clip.id, 2),
				)?;
				if second_noise_probability > 0.0
					&& keyed_draw(PACK_SEED, draw_epoch, clip.id, 8) % 1_000
						< (second_noise_probability * 1_000.0) as u64
				{
					let second = noise[draw_noise(clip.id, draw_epoch, 9)];
					let extra = host_noise_samples(
						runtime,
						&root.join(&second.path),
						rate,
						frame,
						keyed_draw(PACK_SEED, draw_epoch, clip.id, 10),
					)?;
					for (acc, value) in item_noise.iter_mut().zip(extra.iter()) {
						*acc += value;
					}
				}
				if keyed_draw(PACK_SEED, draw_epoch, clip.id, 21) % 1_000
					< (NOISE_RIR_PROBABILITY * 1_000.0) as u64
					&& (!rirs.is_empty() || frontend == DenoiseFrontend::ErbDf5_48k)
				{
					let noise_audio = mono_clip_rate(runtime, &item_noise, rate)?;
					let use_synthetic_48k = frontend == DenoiseFrontend::ErbDf5_48k
						&& (rirs.is_empty() || (keyed_draw(PACK_SEED, draw_epoch, clip.id, 26) & 1) == 0);
					let (_, rev_noise) = if use_synthetic_48k {
						let h = erb_df::synthetic_rir(keyed_draw(PACK_SEED, draw_epoch, clip.id, 22), rate);
						convolve_rir_samples_aligned(runtime, &h, &noise_audio, rate, false)?
					} else {
						let noise_rir =
							rirs[(keyed_draw(PACK_SEED, draw_epoch, clip.id, 22) as usize) % rirs.len()];
						convolve_rir_aligned(
							runtime,
							&root.join(&noise_rir.path),
							&noise_audio,
							rate,
							false,
						)?
					};
					item_noise = rev_noise.as_matrix().read_f32()?;
				}
				noise_samples.extend(item_noise);
				let snr = snr_min
					+ (keyed_draw(PACK_SEED, draw_epoch, clip.id, 3) % 2_001) as f32 / 2_000.0 * snr_span;
				gains.push(10.0_f32.powf(-snr / 20.0));
			}
		}

		training.record_source_units(batch as u64);
		let continue_training = match frontend {
			DenoiseFrontend::Crm16k => {
				let wave_mask_buf: Vec<f32> = clean_only_flags
					.iter()
					.map(|&clean_only| if clean_only { 0.0 } else { 1.0 })
					.collect();
				training.step_scalars(
					|| {
						Ok((
							Matrix::new_from_slice_on(runtime, [batch, frame], &target_samples)?,
							Matrix::new_from_slice_on(runtime, [batch, frame], &speech_samples)?,
							Matrix::new_from_slice_on(runtime, [batch, frame], &noise_samples)?,
							Matrix::new_from_slice_on(runtime, [batch, 1], &gains)?,
							Matrix::new_from_slice_on(runtime, [batch, 1], &wave_mask_buf)?,
						))
					},
					|(clean_target, speech_input, noise, gain, wave_mask)| {
						let tape = oa::ml::GradientTape::new();
						let speech_power =
							oa::matrix::mean(&oa::matrix::mul(&speech_input, &speech_input)?, 1)?;
						let noise_power = oa::matrix::mean(&oa::matrix::mul(&noise, &noise)?, 1)?;
						let scale = oa::matrix::mul(
							&oa::matrix::div(
								&oa::matrix::sqrt(&oa::matrix::add_scalar(&speech_power, 1.0e-16)?)?,
								&oa::matrix::sqrt(&oa::matrix::add_scalar(&noise_power, 1.0e-16)?)?,
							)?,
							&gain,
						)?;
						let mixed = oa::matrix::add(&speech_input, &oa::matrix::mul(&noise, &scale)?)?;
						let noisy_audio = Audio::new(mixed, rate, AudioChannelLayout::Unknown)?;
						let clean_audio = Audio::new(clean_target, rate, AudioChannelLayout::Unknown)?;
						let noisy_c = oa::audio::stft_complex(&noisy_audio, stft_cfg)?;
						let clean_c = oa::audio::stft_complex(&clean_audio, stft_cfg)?;
						let enhanced_c = apply_crm(&model, &noisy_c)?;
						let enhanced_audio = oa::audio::istft(&enhanced_c, istft_cfg)?;
						let out_samples = enhanced_audio.samples();
						let clean_wave = if out_samples == frame {
							clean_audio.as_matrix().clone()
						} else {
							oa::matrix::slice(clean_audio.as_matrix(), 1, 0, out_samples as i64)?
						};
						let clean_wave_audio = if out_samples == frame {
							clean_audio
						} else {
							Audio::new(clean_wave.clone(), rate, AudioChannelLayout::Unknown)?
						};
						let si_sdr = oa::ml::metric::si_sdr_matrix(enhanced_audio.as_matrix(), &clean_wave)?;
						let mut loss =
							multi_res_spectral_loss(&enhanced_c, &clean_c, &enhanced_audio, &clean_wave_audio)?;
						if waveform_weight > 0.0 {
							let (wave_snr, masked_si_sdr) =
								erb_df::masked_waveform_terms(enhanced_audio.as_matrix(), &clean_wave, &wave_mask)?;
							let wave_term = oa::matrix::add(
								&oa::matrix::scale(&wave_snr, 2.0 * waveform_weight)?,
								&oa::matrix::scale(&masked_si_sdr, -0.5 * waveform_weight)?,
							)?;
							loss = oa::matrix::add(&loss, &wave_term)?;
						}
						if bins_weight > 0.0 {
							loss = oa::matrix::add(
								&loss,
								&oa::matrix::scale(&spectral_bins_term(&enhanced_c, &clean_c)?, bins_weight)?,
							)?;
						}
						tape.backward(&loss)?;
						clip_parameter_grad_norm(&params, GRAD_CLIP_NORM)?;
						Ok((
							loss,
							vec![oa::ml::training::StepScalar {
								name: "si_sdr".to_owned(),
								value: si_sdr,
							}],
						))
					},
				)?
			}
			DenoiseFrontend::ErbDf5_48k => {
				let mut mask_1024_buf = Vec::with_capacity(batch * 513);
				let mut mask_512_buf = Vec::with_capacity(batch * 257);
				let mut mask_256_buf = Vec::with_capacity(batch * 129);
				let mut mask_erb_buf = Vec::with_capacity(batch * ERB_BANDS);
				let mut wave_mask_buf = Vec::with_capacity(batch);
				for (&nr, &clean_only) in native_rates.iter().zip(&clean_only_flags) {
					let m1024 = erb_df::nyquist_bin_mask(nr, rate, 1_024);
					let merb = erb_df::nyquist_erb_mask(&m1024, &dsp.w_fwd_host, ERB_BANDS);
					let m512 = erb_df::nyquist_bin_mask(nr, rate, 512);
					let m256 = erb_df::nyquist_bin_mask(nr, rate, 256);
					mask_1024_buf.extend(m1024);
					mask_erb_buf.extend(merb);
					mask_512_buf.extend(m512);
					mask_256_buf.extend(m256);
					wave_mask_buf.push(if !clean_only && (nr == 0 || nr >= 44_100) {
						1.0
					} else {
						0.0
					});
				}
				training.step_scalars(
					|| {
						Ok((
							Matrix::new_from_slice_on(runtime, [batch, frame], &target_samples)?,
							Matrix::new_from_slice_on(runtime, [batch, frame], &speech_samples)?,
							Matrix::new_from_slice_on(runtime, [batch, frame], &noise_samples)?,
							Matrix::new_from_slice_on(runtime, [batch, 1], &gains)?,
							Matrix::new_from_slice_on(runtime, [batch, 1, 513, 1], &mask_1024_buf)?,
							Matrix::new_from_slice_on(runtime, [batch, 1, 257, 1], &mask_512_buf)?,
							Matrix::new_from_slice_on(runtime, [batch, 1, 129, 1], &mask_256_buf)?,
							Matrix::new_from_slice_on(runtime, [batch, 1, ERB_BANDS, 1], &mask_erb_buf)?,
							Matrix::new_from_slice_on(runtime, [batch, 1], &wave_mask_buf)?,
						))
					},
					|(
						clean_target,
						speech_input,
						noise,
						gain,
						mask_1024,
						mask_512,
						mask_256,
						mask_erb,
						wave_mask,
					)| {
						let tape = oa::ml::GradientTape::new();
						let speech_power =
							oa::matrix::mean(&oa::matrix::mul(&speech_input, &speech_input)?, 1)?;
						let noise_power = oa::matrix::mean(&oa::matrix::mul(&noise, &noise)?, 1)?;
						let scale = oa::matrix::mul(
							&oa::matrix::div(
								&oa::matrix::sqrt(&oa::matrix::add_scalar(&speech_power, 1.0e-16)?)?,
								&oa::matrix::sqrt(&oa::matrix::add_scalar(&noise_power, 1.0e-16)?)?,
							)?,
							&gain,
						)?;
						let mixed = oa::matrix::add(&speech_input, &oa::matrix::mul(&noise, &scale)?)?;
						let noisy_audio = Audio::new(mixed, rate, AudioChannelLayout::Unknown)?;
						let clean_audio = Audio::new(clean_target, rate, AudioChannelLayout::Unknown)?;
						let noisy_c = oa::audio::stft_complex(&noisy_audio, stft_cfg)?;
						let clean_c = oa::audio::stft_complex(&clean_audio, stft_cfg)?;
						let enhanced_c = erb_df::apply_erb_df5(&model, &dsp, &noisy_c)?;
						let enhanced_audio = oa::audio::istft(&enhanced_c, istft_cfg)?;
						let out_samples = enhanced_audio.samples();
						let clean_wave = if out_samples == frame {
							clean_audio.as_matrix().clone()
						} else {
							oa::matrix::slice(clean_audio.as_matrix(), 1, 0, out_samples as i64)?
						};
						let clean_wave_audio = if out_samples == frame {
							clean_audio
						} else {
							Audio::new(clean_wave.clone(), rate, AudioChannelLayout::Unknown)?
						};
						let si_sdr = oa::ml::metric::si_sdr_matrix(enhanced_audio.as_matrix(), &clean_wave)?;
						let mut loss = erb_df::multi_res_48k_loss(
							&enhanced_c,
							&clean_c,
							&enhanced_audio,
							&clean_wave_audio,
							&dsp,
							&mask_1024,
							&mask_512,
							&mask_256,
							&mask_erb,
						)?;
						if waveform_weight > 0.0 {
							let (wave_snr, masked_si_sdr) =
								erb_df::masked_waveform_terms(enhanced_audio.as_matrix(), &clean_wave, &wave_mask)?;
							let wave_term = oa::matrix::add(
								&oa::matrix::scale(&wave_snr, 2.0 * waveform_weight)?,
								&oa::matrix::scale(&masked_si_sdr, -0.5 * waveform_weight)?,
							)?;
							loss = oa::matrix::add(&loss, &wave_term)?;
						}
						if bins_weight > 0.0 {
							loss = oa::matrix::add(
								&loss,
								&oa::matrix::scale(&spectral_bins_term(&enhanced_c, &clean_c)?, bins_weight)?,
							)?;
						}
						tape.backward(&loss)?;
						clip_parameter_grad_norm(&params, GRAD_CLIP_NORM)?;
						Ok((
							loss,
							vec![oa::ml::training::StepScalar {
								name: "si_sdr".to_owned(),
								value: si_sdr,
							}],
						))
					},
				)?
			}
		};
		if !continue_training {
			break;
		}
		let snapshot = training.snapshot();
		if snapshot.is_epoch_boundary()
			&& let Some(metrics) = metrics.as_mut()
		{
			let latest = |split: &str, name: &str| {
				training
					.committed_metrics()
					.iter()
					.rev()
					.find(|entry| entry.split == split && entry.name == name)
					.map(|entry| entry.value)
					.unwrap_or(f64::NAN)
			};
			metrics.emit_scalars(
				"epoch",
				&[
					("epoch", snapshot.epoch() as f64),
					("loss", snapshot.epoch_mean_loss()),
					("val_loss", latest("validation", "val_loss")),
					("si_sdr", latest("validation", "si_sdr")),
				],
			);
		}
	}

	let diagnostics = training
		.training_program()
		.map(|program| program.diagnostics());
	let fallbacks = training.program_capture_fallback_count();
	let result = training.finish()?;
	if result.step_count().saturating_sub(initial_step) >= 3 {
		let diagnostics =
			diagnostics.ok_or("alm-train denoise: training capture did not produce a compiled step")?;
		if fallbacks > 0 || diagnostics.command_cache_hit_count() == 0 {
			return Err(
				format!("alm-train denoise: step ran eagerly ({fallbacks} capture fallbacks)").into(),
			);
		}
		println!(
			"alm-train denoise: compiled step: {} nodes · {} cache hits",
			diagnostics.node_count(),
			diagnostics.command_cache_hit_count()
		);
	}
	let scores = metric_commit.latest.get();
	println!(
		"alm-train denoise: dev SI-SDR {:.2} -> {:.2} dB, \
		 STOI {:.3} -> {:.3} over {eval_clips} clips",
		scores.si_sdr_in, scores.si_sdr_out, scores.stoi_in, scores.stoi_out
	);
	if scores.acoustic.count > 0 {
		println!(
			"alm-train denoise: dev acoustic ({} clips) SI-SDR {:.2} -> {:.2} dB ({:+.2}), STOI {:.3} -> {:.3}",
			scores.acoustic.count,
			scores.acoustic.si_sdr_in,
			scores.acoustic.si_sdr_out,
			scores.acoustic.si_sdr_out - scores.acoustic.si_sdr_in,
			scores.acoustic.stoi_in,
			scores.acoustic.stoi_out,
		);
	}
	println!(
		"alm-train denoise: best checkpoint {} · resume incrementals in {}",
		master_path.display(),
		incremental_directory.display()
	);
	Ok(())
}

/// Train the denoise head on the staged pack (or deterministic synthetic
/// pairs when `--synthetic` is set) and write the weights `.oam` to `out`.
pub fn train(
	device: usize,
	out: &str,
	synthetic: bool,
	model_config: &AlmConfig,
	knobs: &TrainKnobs,
	from: Option<&str>,
) -> Result<(), Box<dyn Error>> {
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let frontend = model_config.denoise_frontend;
	if knobs.resume && synthetic {
		return Err("alm-train denoise: --resume applies to corpus runs, not --synthetic".into());
	}
	if !synthetic {
		if let Ok(root) = pack_root(&knobs.pack)
			&& root.join("manifest.json").exists()
		{
			return train_corpus(&runtime, out, knobs, model_config, &root, from);
		}
		println!(
			"alm-train denoise: {} pack not staged; falling back to synthetic pairs",
			if knobs.pack.is_empty() {
				DEFAULT_PACK
			} else {
				&knobs.pack
			}
		);
	}
	let dsp = DenoiseDsp::new(&runtime, frontend)?;
	let model = build_model(&runtime, model_config)?;
	let params = model.all_parameters()?;
	let mut optimizer = AdamW::new(params.clone(), 1.0e-3)?;

	let rate = frontend.sample_rate();
	let n = (rate as usize) / 2;
	let stft_cfg = stft_for(frontend);
	let mut pairs = Vec::new();
	for (index, (hz, snr)) in [(220.0, 0.0_f32), (260.0, 5.0), (180.0, 10.0), (300.0, 15.0)]
		.iter()
		.enumerate()
	{
		let clean = mono_clip_rate(&runtime, &speech_like(n, rate, *hz, index as f32), rate)?;
		let noise = mono_clip_rate(&runtime, &noise_values(n, 100 + index as u64), rate)?;
		let noisy = oa::audio::mix_snr(&clean, &noise, *snr)?;
		pairs.push((
			oa::audio::stft_complex(&noisy, stft_cfg)?,
			oa::audio::stft_complex(&clean, stft_cfg)?,
		));
	}

	let mut first_total = f32::NAN;
	let mut last_total = 0.0f32;
	for _epoch in 0..knobs.epochs.max(1) {
		let mut total = 0.0f32;
		for (noisy_c, clean_c) in &pairs {
			optimizer.zero_grad();
			let tape = oa::ml::GradientTape::new();
			let enhanced = apply_frontend(&model, &dsp, noisy_c)?;
			let loss = compressed_spectral_loss(&enhanced, clean_c)?;
			total += loss.read_f32()?[0];
			tape.backward(&loss)?;
			clip_parameter_grad_norm(&params, GRAD_CLIP_NORM)?;
			optimizer.step()?;
		}
		if first_total.is_nan() {
			first_total = total;
		}
		last_total = total;
	}
	let halved = matches!(
		last_total.partial_cmp(&(first_total * 0.5)),
		Some(std::cmp::Ordering::Less)
	);
	if !halved {
		return Err(
			format!("alm-train denoise: synthetic overfit stalled ({first_total} -> {last_total})")
				.into(),
		);
	}

	if let Some(parent) = Path::new(out)
		.parent()
		.filter(|p| !p.as_os_str().is_empty())
	{
		std::fs::create_dir_all(parent)?;
	}
	oa::ml::save_weights(out, &model)?;
	println!(
		"alm-train denoise: {} epochs, loss {first_total:.4} -> {last_total:.4}; wrote {out}",
		knobs.epochs.max(1),
	);
	Ok(())
}

/// Re-save `input` weights under the denoise slice of `model_config`
/// (shared trunk + `head_denoise`).
pub fn rehead(
	device: usize,
	input: &str,
	output: &str,
	model_config: &AlmConfig,
) -> Result<(), Box<dyn Error>> {
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let model = build_model(&runtime, model_config)?;
	let report = oa::ml::load_weights_partial_on(&runtime, Path::new(input), &model)?;
	println!(
		"alm-train rehead: loaded {} parameters from {input} ({} initialized, {} skipped)",
		report.loaded.len(),
		report.missing.len(),
		report.unclaimed.len()
	);
	if let Some(parent) = Path::new(output)
		.parent()
		.filter(|p| !p.as_os_str().is_empty())
	{
		std::fs::create_dir_all(parent)?;
	}
	oa::ml::save_weights(Path::new(output), &model)?;
	println!("alm-train rehead: wrote {output}");
	Ok(())
}

/// Load `.oam` denoise weights for `model_config`, automatically falling back
/// to the alternate [`DenoiseFrontend`] (`erb_df5_48k` <-> `crm_16k`) when an
/// existing checkpoint carries the other frontend's stem/head tensor shapes.
fn load_model_for_inference(
	runtime: &Runtime,
	model_path: &Path,
	model_config: &AlmConfig,
) -> oa::Result<(Alm, DenoiseDsp)> {
	let primary = model_config.denoise_frontend;
	let model = build_model(runtime, model_config)?;
	match oa::ml::load_weights_on(runtime, model_path, &model) {
		Ok(()) => Ok((model, DenoiseDsp::new(runtime, primary)?)),
		Err(primary_err) => {
			let alt = match primary {
				DenoiseFrontend::ErbDf5_48k => DenoiseFrontend::Crm16k,
				DenoiseFrontend::Crm16k => DenoiseFrontend::ErbDf5_48k,
			};
			let mut alt_cfg = model_config.clone();
			alt_cfg.denoise_frontend = alt;
			let alt_model = build_model(runtime, &alt_cfg)?;
			if oa::ml::load_weights_on(runtime, model_path, &alt_model).is_ok() {
				eprintln!(
					"alm: auto-detected {} checkpoint at {} ({} Hz)",
					alt.as_str(),
					model_path.display(),
					alt.sample_rate()
				);
				Ok((alt_model, DenoiseDsp::new(runtime, alt)?))
			} else {
				Err(primary_err)
			}
		}
	}
}

/// Warm inference session holding a loaded denoise model and its cached DSP
/// filterbank on one OA `Runtime`.
///
/// Reuse one session across requests (e.g. inside `alm serve`) to eliminate
/// per-request Vulkan initialization and `.oam` weight-load cold starts.
pub struct DenoiseSession {
	runtime: Runtime,
	model: Alm,
	dsp: DenoiseDsp,
}

impl DenoiseSession {
	/// Build an OA `Runtime` on `device` and load `.oam` weights for `model_config`.
	pub fn new(device: usize, model_path: &Path, model_config: &AlmConfig) -> oa::Result<Self> {
		let runtime = Runtime::builder()
			.devices(DeviceSelection::Index(device))
			.build()?;
		Self::from_runtime(runtime, model_path, model_config)
	}

	/// Attach a loaded denoise model to an already-constructed OA `Runtime`.
	///
	/// Automatically falls back to the alternate [`DenoiseFrontend`] if the
	/// `.oam` checkpoint on disk uses legacy 16 kHz `crm_16k` shapes while
	/// `model_config` defaults to 48 kHz `erb_df5_48k` (or vice versa).
	pub fn from_runtime(
		runtime: Runtime,
		model_path: &Path,
		model_config: &AlmConfig,
	) -> oa::Result<Self> {
		let (model, dsp) = load_model_for_inference(&runtime, model_path, model_config)?;
		Ok(Self {
			runtime,
			model,
			dsp,
		})
	}

	/// Borrow the warm OA `Runtime` owned by this session.
	pub fn runtime(&self) -> &Runtime {
		&self.runtime
	}

	/// Sample rate of the loaded denoise model (`16_000` for `crm_16k`,
	/// `48_000` for `erb_df5_48k`).
	pub fn sample_rate(&self) -> u32 {
		self.dsp.frontend.sample_rate()
	}

	/// Signal-rate frontend of the loaded denoise model.
	pub fn frontend(&self) -> DenoiseFrontend {
		self.dsp.frontend
	}

	/// Enhance an already-decoded [`Audio`] clip (mono-mix + model-rate resample
	/// + configured denoise frontend).
	pub fn denoise_audio(&self, input: &Audio) -> oa::Result<Audio> {
		let target_rate = self.sample_rate();
		let mono = to_mono(input)?;
		let prepared = if mono.sample_rate() == target_rate {
			mono
		} else {
			resample(
				&mono,
				ResampleConfig {
					out_rate: target_rate,
					..Default::default()
				},
			)?
		};
		denoise_clip(&self.runtime, &self.model, &self.dsp, &prepared)
	}

	/// Decode in-memory audio bytes, enhance on GPU, and return IEEE-float WAV bytes
	/// together with `(sample_count, sample_rate)`.
	pub fn denoise_bytes(&self, encoded: &[u8]) -> oa::Result<(Vec<u8>, usize, u32)> {
		let decoded = decode_memory_on(&self.runtime, encoded)?;
		let enhanced = self.denoise_audio(&decoded)?;
		let samples = enhanced.samples();
		let rate = enhanced.sample_rate();
		let wav = encode_wav_f32(&enhanced)?;
		Ok((wav, samples, rate))
	}
}

/// Enhance `input` wav through a trained `.oam` denoise model and write `output`.
///
/// Input is mixed down to mono and resampled to the model's sample rate
/// (`16 kHz` for `crm_16k`, `48 kHz` for `erb_df5_48k`) before enhancement.
pub fn run(
	device: usize,
	input: &str,
	output: &str,
	model_path: &str,
	model_config: &AlmConfig,
) -> Result<(), Box<dyn Error>> {
	if model_path.is_empty() {
		return Err("alm denoise requires --model <path.oam> (see `alm-train denoise`)".into());
	}
	let session = DenoiseSession::new(device, Path::new(model_path), model_config)?;
	let decoded = decode_file_on(session.runtime(), Path::new(input))?;
	let enhanced = session.denoise_audio(&decoded)?;
	save_wav_f32(output, &enhanced)?;
	println!(
		"alm denoise: {input} -> {output} ({} samples @ {} Hz)",
		enhanced.samples(),
		enhanced.sample_rate()
	);
	Ok(())
}
