//! Spectrogram PNG rendering over OA STFT GPU kernels.
//!
//! Used by both `alm spectrogram` (CLI file output) and `alm serve`
//! (`POST /v1/audio/spectrogram`, in-memory PNG bytes over a warm `Runtime`).
//!
//! Both Linear and Mel views render at a crisp `512`-row vertical resolution
//! across the clip's full native Nyquist (`8–96 kHz`, e.g., `0–24 kHz` at
//! `48 kHz`). Mel rows use continuous HTK Mel-frequency warping over the GPU
//! STFT magnitude with linear sub-bin interpolation in the low vocal formants
//! and peak aggregation across wide upper-band bins, avoiding the blocky
//! `80`-band upscaling artifacts of raw mel filterbank pixels.

use std::path::Path;

use oa::audio::{StftConfig, decode_file_on, decode_memory_on, stft, to_mono};
use oa::image::ImageCodec;
use oa::{Audio, DeviceSelection, Error, Image, ImageFormat, ImageLayout, Matrix, Result, Runtime};

/// Reference full-band spectrogram sample rate (`48 kHz` studio).
pub const RATE: u32 = 48_000;
const MIN_RATE: u32 = 8_000;
const MAX_RATE: u32 = 96_000;
/// Vertical output resolution in pixels for both Linear and Mel plots.
pub const PLOT_HEIGHT: usize = 512;
const MAX_COLUMNS: usize = 1_200;
/// Maximum accepted clip duration (10 minutes).
pub const MAX_DURATION_SECONDS: usize = 10 * 60;
/// Maximum accepted sample count at [`RATE`] (10 minutes at 48 kHz).
pub const MAX_SAMPLES: usize = MAX_DURATION_SECONDS * RATE as usize;

/// Spectrogram frequency axis scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpectrogramScale {
	Linear,
	Mel,
}

impl SpectrogramScale {
	pub fn parse(scale: &str) -> Result<Self> {
		match scale {
			"linear" => Ok(Self::Linear),
			"mel" => Ok(Self::Mel),
			_ => Err(Error::invalid_argument(
				"spectrogram scale must be linear or mel",
			)),
		}
	}

	const fn is_mel(self) -> bool {
		matches!(self, Self::Mel)
	}
}

/// Frequency-bin sampling recipe for one vertical pixel row of a spectrogram.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowBinSpan {
	/// Sub-bin linear interpolation between `lo` and `hi` (`0.0 <= t <= 1.0`).
	Interp { lo: usize, hi: usize, t: f32 },
	/// Peak magnitude across FFT bins `[start, end)` (`start < end`).
	Peak { start: usize, end: usize },
}

fn hz_to_mel(hz: f64) -> f64 {
	2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
	700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// Choose `(fft_size, hop_size)` for a clip of `samples` at `sample_rate`.
///
/// Uses OA's maximum `1024`-pt STFT (`513` positive-frequency bins) with a
/// crisp base hop (`256` at 48 kHz = `5.33 ms`, `128` at 16 kHz = `8 ms`) that
/// adapts smoothly on multi-minute recordings so GPU memory stays bounded.
pub fn render_plan(sample_rate: u32, samples: usize) -> (u32, u32) {
	let fft = 1_024;
	let base_hop = if sample_rate > 24_000 { 256 } else { 128 };
	let max_frames = MAX_COLUMNS * 4;
	let adaptive = (samples / max_frames.max(1)) as u32;
	let hop = if adaptive <= base_hop {
		base_hop
	} else {
		let rounded = adaptive.div_ceil(64) * 64;
		rounded.clamp(base_hop, fft)
	};
	(fft, hop)
}

/// Compute the `[0..height]` bottom-to-top FFT bin sampling spans for `scale`.
pub fn row_bin_spans(
	sample_rate: u32,
	fft_size: u32,
	scale: SpectrogramScale,
	height: usize,
) -> Vec<RowBinSpan> {
	let bins = (fft_size / 2 + 1) as usize;
	let max_bin = bins.saturating_sub(1);
	let nyq = 0.5 * f64::from(sample_rate);
	let bin_hz = f64::from(sample_rate) / f64::from(fft_size);
	let mel_max = hz_to_mel(nyq);

	(0..height)
		.map(|row| {
			let frac_lo = row as f64 / height as f64;
			let frac_hi = (row + 1) as f64 / height as f64;
			let (k_lo, k_hi) = match scale {
				SpectrogramScale::Linear => (frac_lo * max_bin as f64, frac_hi * max_bin as f64),
				SpectrogramScale::Mel => {
					let f_lo = mel_to_hz(frac_lo * mel_max);
					let f_hi = mel_to_hz(frac_hi * mel_max);
					(f_lo / bin_hz, f_hi / bin_hz)
				}
			};
			if k_hi - k_lo < 1.0 {
				let k_mid = (0.5 * (k_lo + k_hi)).clamp(0.0, max_bin as f64);
				let lo = (k_mid.floor() as usize).min(max_bin);
				let hi = (lo + 1).min(max_bin);
				let t = (k_mid - lo as f64).clamp(0.0, 1.0) as f32;
				RowBinSpan::Interp { lo, hi, t }
			} else {
				let start = (k_lo.floor() as usize).min(max_bin);
				let end = ((k_hi.ceil() as usize).max(start + 1)).min(bins);
				RowBinSpan::Peak { start, end }
			}
		})
		.collect()
}

/// Render OA magnitude features from a file on `device` to a PNG file.
pub fn run(device: usize, input: &Path, output: &Path, scale: &str) -> Result<()> {
	let scale = SpectrogramScale::parse(scale)?;
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let audio = decode_file_on(&runtime, input)?;
	let (pixels, width, height) = render_rgba(&audio, scale)?;
	oa::image::save_rgba_file(&pixels, width, height, output, 100)
}

/// Render in-memory audio bytes on an existing warm `runtime` into PNG bytes.
pub fn render_png_bytes_on(
	runtime: &Runtime,
	encoded: &[u8],
	scale: SpectrogramScale,
) -> Result<Vec<u8>> {
	let audio = decode_memory_on(runtime, encoded)?;
	render_audio_png_bytes_on(runtime, &audio, scale)
}

/// Render an already-decoded `Audio` clip on `runtime` into PNG bytes.
pub fn render_audio_png_bytes_on(
	runtime: &Runtime,
	audio: &Audio,
	scale: SpectrogramScale,
) -> Result<Vec<u8>> {
	let (rgba, width, height) = render_rgba(audio, scale)?;
	let w = width as usize;
	let h = height as usize;
	let pixels = w * h;
	let mut planar = vec![0.0_f32; 3 * pixels];
	for i in 0..pixels {
		planar[i] = f32::from(rgba[i * 4]) / 255.0;
		planar[pixels + i] = f32::from(rgba[i * 4 + 1]) / 255.0;
		planar[2 * pixels + i] = f32::from(rgba[i * 4 + 2]) / 255.0;
	}
	let matrix = Matrix::new_from_slice_on(runtime, [3, h, w], &planar)?;
	let image = Image::new(matrix, ImageLayout::Chw, ImageFormat::Rgb)?;
	oa::image::encode(&image, ImageCodec::Png, 100)
}

fn render_rgba(audio: &Audio, scale: SpectrogramScale) -> Result<(Vec<u8>, u32, u32)> {
	let rate = audio.sample_rate();
	let max_samples = (rate as usize).saturating_mul(MAX_DURATION_SECONDS);
	if !(MIN_RATE..=MAX_RATE).contains(&rate) || audio.samples() == 0 || audio.samples() > max_samples
	{
		return Err(Error::invalid_argument(
			"spectrogram expects audio between 8 kHz and 96 kHz, up to 10 minutes long",
		));
	}
	let mono = if audio.channels() == 1 {
		audio.clone()
	} else {
		to_mono(audio)?
	};
	let (fft, hop) = render_plan(rate, mono.samples());
	let features = stft(
		&mono,
		StftConfig {
			fft_size: fft,
			hop_size: hop,
			..Default::default()
		},
	)?;
	let shape = features.shape();
	let frames = shape[1];
	let bins = shape[2];
	let values = features.read_f32()?;
	let width = frames.clamp(1, MAX_COLUMNS);
	let mel = scale.is_mel();
	let spans = row_bin_spans(rate, fft, scale, PLOT_HEIGHT);

	// Downsample along the time axis first into [width, bins] peak magnitudes so
	// vertical interpolation/aggregation touches each time column only once.
	let mut col_bins = vec![0.0_f32; width * bins];
	for column in 0..width {
		let start = column * frames / width;
		let end = ((column + 1) * frames / width).max(start + 1).min(frames);
		let dst = &mut col_bins[column * bins..(column + 1) * bins];
		for frame in start..end {
			let src = &values[frame * bins..(frame + 1) * bins];
			for (acc, &val) in dst.iter_mut().zip(src.iter()) {
				if val > *acc {
					*acc = val;
				}
			}
		}
	}

	let mut pixels = Vec::with_capacity(width * PLOT_HEIGHT * 4);
	for &span in spans.iter().rev() {
		for column in 0..width {
			let col = &col_bins[column * bins..(column + 1) * bins];
			let mag = match span {
				RowBinSpan::Interp { lo, hi, t } => col[lo] + (col[hi] - col[lo]) * t,
				RowBinSpan::Peak { start, end } => col[start..end].iter().copied().fold(0.0_f32, f32::max),
			};
			pixels.extend_from_slice(&color(mag, mel));
		}
	}
	Ok((pixels, width as u32, PLOT_HEIGHT as u32))
}

// OA Viewer heatmap palette and log-magnitude range. See
// viewer/audio_mode.rs and slang/ui/heatmap.frag.slang in OA.
fn color(magnitude: f32, mel: bool) -> [u8; 4] {
	let t = (((magnitude + 1.0e-6).ln() + 12.0) / 18.5).clamp(0.0, 1.0);
	let rgb = if mel {
		let low = [0.050, 0.030, 0.528];
		let mid = [0.798, 0.280, 0.470];
		let high = [0.940, 0.975, 0.131];
		let (start, end, mix) = if t < 0.55 {
			(low, mid, t / 0.55)
		} else {
			(mid, high, (t - 0.55) / 0.45)
		};
		std::array::from_fn(|i| start[i] + mix * (end[i] - start[i]))
	} else {
		let coefficients = [
			[0.277727, 0.005407, 0.334099],
			[0.105093, 1.404613, 1.384_59],
			[-0.330861, 0.214847, 0.095095],
			[-4.634_23, -5.799_1, -19.332_44],
			[6.228269, 14.179933, 56.690_55],
			[4.776384, -13.745145, -65.353032],
			[-5.435455, 4.645852, 26.312435],
		];
		std::array::from_fn(|i| {
			coefficients
				.iter()
				.rev()
				.fold(0.0, |value, c| c[i] + t * value)
		})
	};
	let [r, g, b] = rgb.map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
	[r, g, b, 255]
}
