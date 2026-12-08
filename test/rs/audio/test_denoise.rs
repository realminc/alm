//! Tiny clean/noisy overfit proof for the spectral-mask denoise baseline.
//! Roadmap section 6, training engineering step 2: verify target alignment and
//! backprop before scaling to staged corpora.

use oa::Audio;

/// Deterministic speech-like clip: harmonic stack under a slow syllabic envelope.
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

fn magnitude_snr_db(pred: &[f32], clean: &[f32]) -> f64 {
	let mut signal = 0.0f64;
	let mut residual = 0.0f64;
	for (&p, &c) in pred.iter().zip(clean.iter()) {
		signal += f64::from(c) * f64::from(c);
		residual += f64::from(p - c) * f64::from(p - c);
	}
	10.0 * (signal / residual.max(f64::MIN_POSITIVE)).log10()
}

test_vk!(
	denoise_baseline_overfits_tiny_synthetic_mixtures,
	runtime,
	{
		use oa::audio::{AudioChannelLayout, StftConfig};

		const RATE: u32 = 16_000;
		const N: usize = 2_048;
		const FFT: u32 = 128;
		const HIDDEN: usize = 32;
		const EPOCHS: usize = 40;

		let stft = StftConfig {
			fft_size: FFT,
			hop_size: 32,
			win_size: 0,
			center: true,
			..Default::default()
		};
		let bins = (FFT / 2 + 1) as usize;

		// Magnitude features keep stft's [batch=1, sequence=frames, bins]
		// layout, which is the GRU's [B, S, I] contract.
		let pair = |hz: f32,
		            phase: f32,
		            noise_seed: u64,
		            snr_db: f32|
		 -> oa::Result<(Audio, Audio, oa::Matrix, oa::Matrix)> {
			let clean = Audio::new_from_planar_f32(
				&runtime,
				&speech_like(N, RATE, hz, phase),
				1,
				RATE,
				AudioChannelLayout::Mono,
			)?;
			let noise = Audio::new_from_planar_f32(
				&runtime,
				&noise_values(N, noise_seed),
				1,
				RATE,
				AudioChannelLayout::Mono,
			)?;
			let noisy = oa::audio::mix_snr(&clean, &noise, snr_db)?;
			let clean_mag = oa::audio::stft(&clean, stft)?;
			let noisy_mag = oa::audio::stft(&noisy, stft)?;
			Ok((noisy, clean, noisy_mag, clean_mag))
		};

		let mut train = Vec::new();
		for (index, (hz, snr)) in [(220.0, 0.0_f32), (260.0, 5.0), (180.0, 10.0), (300.0, 15.0)]
			.iter()
			.enumerate()
		{
			let (_, _, noisy_mag, clean_mag) = pair(*hz, index as f32, 100 + index as u64, *snr)?;
			train.push((noisy_mag, clean_mag));
		}
		let (noisy_held_out, clean_held_out, noisy_mag_held_out, clean_mag_held_out) =
			pair(240.0, 4.0, 900, 3.0)?;

		// Linear encoder -> GRU -> sigmoid mask head over magnitude frames.
		let encoder = oa::ml::nn::Linear::new_with_seed(bins, HIDDEN, 0xAA01)?;
		let gru = oa::ml::nn::Gru::new_with_seed(HIDDEN, HIDDEN, 1, true, 0xAA02)?;
		let mask_head = oa::ml::nn::Linear::new_with_seed(HIDDEN, bins, 0xAA03)?;
		let mut parameters = encoder.parameters();
		parameters.extend(gru.all_parameters()?);
		parameters.extend(mask_head.parameters());
		let mut optimizer = oa::ml::AdamW::new(parameters, 5.0e-3)?;

		let forward = |noisy_mag: &oa::Matrix| -> oa::Result<oa::Matrix> {
			let hidden = oa::ml::matrix::relu(&encoder.forward(noisy_mag)?)?;
			let hidden = gru.forward(&hidden)?;
			let mask = oa::ml::matrix::sigmoid(&mask_head.forward(&hidden)?)?;
			oa::matrix::mul(&mask, noisy_mag)
		};

		// Overfit the four mixtures; the loss must collapse if targets align.
		let mut losses = Vec::with_capacity(EPOCHS);
		for _epoch in 0..EPOCHS {
			let mut total = 0.0f32;
			for (noisy, clean) in &train {
				optimizer.zero_grad();
				let tape = oa::ml::GradientTape::new();
				let loss = oa::ml::loss::mse(&forward(noisy)?, clean)?;
				total += loss.read_f32()?[0];
				tape.backward(&loss)?;
				optimizer.step()?;
			}
			losses.push(total);
		}
		let (first, last) = (losses[0], losses[EPOCHS - 1]);
		assert!(
			last < first * 0.3,
			"tiny-set overfit stalled: total loss {first} -> {last}"
		);

		// Held-out mixture: the learned mask must not degrade spectral SNR.
		let baseline_snr = magnitude_snr_db(
			&noisy_mag_held_out.read_f32()?,
			&clean_mag_held_out.read_f32()?,
		);
		let masked_snr = magnitude_snr_db(
			&forward(&noisy_mag_held_out)?.read_f32()?,
			&clean_mag_held_out.read_f32()?,
		);
		assert!(
			masked_snr > baseline_snr - 0.5,
			"held-out spectral SNR degraded: {baseline_snr:.2} -> {masked_snr:.2} dB"
		);

		// Waveform-domain eval: mask the held-out complex spectrum, rebuild,
		// and compare SI-SDR before and after enhancement.
		let frames = noisy_mag_held_out.shape()[1];
		let mask = {
			let hidden = oa::ml::matrix::relu(&encoder.forward(&noisy_mag_held_out)?)?;
			let hidden = gru.forward(&hidden)?;
			oa::ml::matrix::sigmoid(&mask_head.forward(&hidden)?)?
		};
		let masked_complex = oa::matrix::mul(
			&oa::audio::stft_complex(&noisy_held_out, stft)?,
			&mask.reshape([1, frames, bins, 1])?,
		)?;
		let rebuilt = oa::audio::istft(
			&masked_complex,
			oa::audio::IstftConfig {
				fft_size: FFT,
				hop_size: 32,
				win_size: 0,
				center: true,
				sample_rate: RATE,
				..Default::default()
			},
		)?;
		let rebuilt_samples = rebuilt.as_matrix().read_f32()?;
		let clean_samples = clean_held_out.as_matrix().read_f32()?;
		let rebuilt_trimmed = oa::Matrix::new_from_f32(
			[1, clean_samples.len()],
			&rebuilt_samples[..clean_samples.len()],
		)?;
		let before_si_sdr =
			oa::ml::metric::si_sdr(noisy_held_out.as_matrix(), clean_held_out.as_matrix())?;
		let after_si_sdr = oa::ml::metric::si_sdr(&rebuilt_trimmed, clean_held_out.as_matrix())?;
		assert!(
			after_si_sdr > before_si_sdr,
			"held-out SI-SDR did not improve: {before_si_sdr:.2} -> {after_si_sdr:.2} dB"
		);
		Ok(())
	}
);

test_vk!(
	captured_denoise_inference_plan_replays_on_new_audio,
	runtime,
	{
		use oa::audio::{AudioChannelLayout, IstftConfig, StftConfig};

		const RATE: u32 = 16_000;
		const N: usize = 2_048;
		const FFT: u32 = 128;
		const HIDDEN: usize = 32;

		let stft = StftConfig {
			fft_size: FFT,
			hop_size: 32,
			win_size: 0,
			center: true,
			..Default::default()
		};
		let bins = (FFT / 2 + 1) as usize;

		let encoder = oa::ml::nn::Linear::new_with_seed(bins, HIDDEN, 0xBB01)?;
		let gru = oa::ml::nn::Gru::new_with_seed(HIDDEN, HIDDEN, 1, true, 0xBB02)?;
		let mask_head = oa::ml::nn::Linear::new_with_seed(HIDDEN, bins, 0xBB03)?;

		// Full inference chain: magnitude features -> mask -> complex masking
		// -> istft reconstruction. Params are captured as constant resources.
		let chain = |input: &Audio| -> oa::Result<oa::Matrix> {
			let mag = oa::audio::stft(input, stft)?;
			let frames = mag.shape()[1];
			let hidden = oa::ml::matrix::relu(&encoder.forward(&mag)?)?;
			let hidden = gru.forward(&hidden)?;
			let mask = oa::ml::matrix::sigmoid(&mask_head.forward(&hidden)?)?;
			let masked = oa::matrix::mul(
				&oa::audio::stft_complex(input, stft)?,
				&mask.reshape([1, frames, bins, 1])?,
			)?;
			Ok(
				oa::audio::istft(
					&masked,
					IstftConfig {
						fft_size: FFT,
						hop_size: 32,
						win_size: 0,
						center: true,
						sample_rate: RATE,
						..Default::default()
					},
				)?
				.as_matrix()
				.clone(),
			)
		};

		let clip_a = Audio::new_from_planar_f32(
			&runtime,
			&speech_like(N, RATE, 220.0, 0.0),
			1,
			RATE,
			AudioChannelLayout::Mono,
		)?;
		let clip_b = Audio::new_from_planar_f32(
			&runtime,
			&speech_like(N, RATE, 260.0, 1.0),
			1,
			RATE,
			AudioChannelLayout::Mono,
		)?;
		let samples_b = clip_b.as_matrix().read_f32()?;

		// Eager oracle first: flushes pending work before capture.
		let expected_a = chain(&clip_a)?.read_f32()?;
		let (mut plan, output) = runtime.capture(|| chain(&clip_a))?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output.read_f32()?.iter().zip(&expected_a).enumerate() {
			assert!(
				(actual - expected).abs() <= 1e-4,
				"sample {index}: plan {actual} != eager {expected}"
			);
		}

		// Restage a new clip through the upload ring and replay.
		let expected_b = chain(&clip_b)?.read_f32()?;
		plan.upload_matrix_input(clip_a.as_matrix(), &samples_b)?;
		runtime.submit(&plan)?.wait()?;
		for (index, (actual, expected)) in output.read_f32()?.iter().zip(&expected_b).enumerate() {
			assert!(
				(actual - expected).abs() <= 1e-4,
				"sample {index}: replayed plan {actual} != eager {expected}"
			);
		}
		Ok(())
	}
);

test_vk!(denoise_file_preserves_partial_hop, runtime, {
	use alm::denoise::{
		DENOISE_CHANNELS, DENOISE_HOP, DENOISE_INPUT_CHANNELS, DENOISE_LOOKAHEAD_KERNEL,
	};
	use alm::ml::nn::{Alm, AlmConfig, InputStem, RATE};
	use oa::audio::{AudioChannelLayout, decode_file_on, save_wav_f32};

	let config = AlmConfig {
		width: 32,
		seq: 32,
		layers: 1,
		attention_every: 0,
		stem: InputStem::ConvLookahead {
			bins: DENOISE_INPUT_CHANNELS,
			kernel: DENOISE_LOOKAHEAD_KERNEL,
		},
		heads: vec![("denoise".to_string(), DENOISE_CHANNELS)],
		..AlmConfig::default()
	};
	let dir = std::env::temp_dir().join(format!(
		"alm-denoise-export-{}-{}",
		std::process::id(),
		std::time::SystemTime::now()
			.duration_since(std::time::UNIX_EPOCH)
			.unwrap()
			.as_nanos()
	));
	std::fs::create_dir(&dir).unwrap();
	let result = (|| -> Result<(), Box<dyn std::error::Error>> {
		let checkpoint = dir.join("test.oam");
		let input = dir.join("input.wav");
		let output = dir.join("output.wav");
		oa::ml::save_weights(&checkpoint, &Alm::new_on(&runtime, &config)?)?;
		let device = std::env::var("OA_TEST_DEVICE_INDEX").map_or(0, |index| index.parse().unwrap());
		for samples in [3, DENOISE_HOP as usize * 4, DENOISE_HOP as usize * 4 + 3] {
			let waveform = Audio::new_from_planar_f32(
				&runtime,
				&speech_like(samples, RATE, 440.0, 0.6),
				1,
				RATE,
				AudioChannelLayout::Mono,
			)?;
			save_wav_f32(&input, &waveform)?;
			alm::denoise::run(
				device,
				input.to_str().unwrap(),
				output.to_str().unwrap(),
				checkpoint.to_str().unwrap(),
				&config,
			)?;
			let decoded = decode_file_on(&runtime, &output)?;
			let values = decoded.as_matrix().read_f32()?;
			assert_eq!(decoded.sample_rate(), RATE);
			assert_eq!(decoded.channels(), 1);
			assert_eq!(values.len(), samples);
			assert!(values.iter().all(|sample| sample.is_finite()));
			assert!(values.last().unwrap().abs() > 0.00001);
		}
		Ok(())
	})();
	std::fs::remove_dir_all(&dir).unwrap();
	result.unwrap();
	Ok(())
});

test_vk!(
	denoise_istft_loss_gradients_match_finite_difference,
	runtime,
	{
		use alm::denoise::{DENOISE_BINS, DENOISE_FFT, DENOISE_HOP};
		use alm::ml::nn::RATE;
		use oa::audio::{AudioChannelLayout, IstftConfig, StftConfig};
		use oa::ml::{GradientTape, Parameter};

		let stft_512 = StftConfig {
			fft_size: DENOISE_FFT,
			hop_size: DENOISE_HOP,
			win_size: DENOISE_FFT,
			center: true,
			..Default::default()
		};
		let stft_256 = StftConfig {
			fft_size: 256,
			hop_size: 64,
			win_size: 256,
			center: true,
			..Default::default()
		};
		let stft_1024 = StftConfig {
			fft_size: 1024,
			hop_size: 256,
			win_size: 1024,
			center: true,
			..Default::default()
		};
		let istft_cfg = IstftConfig {
			fft_size: DENOISE_FFT,
			hop_size: DENOISE_HOP,
			win_size: DENOISE_FFT,
			center: true,
			sample_rate: RATE,
			..Default::default()
		};

		let batch = 2usize;
		let frame = 16 * DENOISE_HOP as usize;
		let mut clean_vec = Vec::with_capacity(batch * frame);
		let mut noisy_vec = Vec::with_capacity(batch * frame);
		for b in 0..batch {
			let c = speech_like(frame, RATE, 220.0 + 40.0 * b as f32, b as f32);
			let n = noise_values(frame, 1000 + b as u64);
			let mix: Vec<f32> = c.iter().zip(&n).map(|(&s, &v)| s + 0.3 * v).collect();
			clean_vec.extend(c);
			noisy_vec.extend(mix);
		}
		let clean_m = oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &clean_vec)?;
		let clean_a = Audio::new(clean_m.clone(), RATE, AudioChannelLayout::Unknown)?;
		let clean_256 = oa::audio::stft_complex(&clean_a, stft_256)?;
		let clean_1024 = oa::audio::stft_complex(&clean_a, stft_1024)?;
		let noisy_m = oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &noisy_vec)?;
		let noisy_a = Audio::new(noisy_m, RATE, AudioChannelLayout::Unknown)?;
		let noisy_c = oa::audio::stft_complex(&noisy_a, stft_512)?;
		let frames = noisy_c.shape()[1];
		let logits_init: Vec<f32> = (0..batch * frames * DENOISE_BINS * 2)
			.map(|i| ((i as f32 * 0.37).sin()) * 0.5)
			.collect();

		let eval_crm_loss = |logits: &oa::Matrix| -> oa::Result<oa::Matrix> {
			let raw = logits.reshape([batch, frames, DENOISE_BINS, 2])?;
			let raw_r = oa::matrix::slice(&raw, 3, 0, 1)?;
			let raw_i = oa::matrix::slice(&raw, 3, 1, 2)?;
			let m_r = oa::matrix::scale(
				&oa::ml::matrix::tanh(&oa::matrix::add_scalar(&raw_r, 0.549_306_15)?)?,
				2.0,
			)?;
			let m_i = oa::matrix::scale(&oa::ml::matrix::tanh(&raw_i)?, 2.0)?;
			let x_r = oa::matrix::slice(&noisy_c, 3, 0, 1)?;
			let x_i = oa::matrix::slice(&noisy_c, 3, 1, 2)?;
			let enh_r = oa::matrix::sub(&oa::matrix::mul(&m_r, &x_r)?, &oa::matrix::mul(&m_i, &x_i)?)?;
			let enh_i = oa::matrix::add(&oa::matrix::mul(&m_r, &x_i)?, &oa::matrix::mul(&m_i, &x_r)?)?;
			let enh_c = oa::matrix::concat(&[enh_r, enh_i], 3)?;
			let enh_a = oa::audio::istft(&enh_c, istft_cfg)?;
			let enh_w = enh_a.as_matrix();
			let enh_256 = oa::audio::stft_complex(&enh_a, stft_256)?;
			let enh_1024 = oa::audio::stft_complex(&enh_a, stft_1024)?;
			let mr_loss = oa::matrix::add(
				&oa::matrix::scale(&oa::ml::loss::mse(&enh_256, &clean_256)?, 0.5)?,
				&oa::matrix::scale(&oa::ml::loss::mse(&enh_1024, &clean_1024)?, 0.5)?,
			)?;
			let err = oa::matrix::sub(enh_w, &clean_m)?;
			let err_p = oa::matrix::sum(&oa::matrix::mul(&err, &err)?, 1)?;
			let cln_p = oa::matrix::sum(&oa::matrix::mul(&clean_m, &clean_m)?, 1)?;
			let wsnr = oa::matrix::mean(
				&oa::matrix::log(&oa::matrix::add_scalar(
					&oa::matrix::div(&err_p, &oa::matrix::add_scalar(&cln_p, 1.0e-12)?)?,
					1.0e-12,
				)?)?,
				-1,
			)?
			.reshape([])?;
			let sisdr = oa::ml::metric::si_sdr_matrix(enh_w, &clean_m)?;
			let wave = oa::matrix::add(
				&oa::matrix::scale(&wsnr, 0.2)?,
				&oa::matrix::scale(&sisdr, -0.05)?,
			)?;
			oa::matrix::add(&mr_loss, &wave)
		};

		let param = Parameter::new(
			"logits",
			oa::Matrix::new_from_slice_on(&runtime, [batch, frames, DENOISE_BINS * 2], &logits_init)?,
		)?;
		let tape = GradientTape::new();
		tape.watch(&param)?;
		let loss = eval_crm_loss(&param.data())?;
		tape.backward(&loss)?;
		let grad = param
			.gradient()
			.expect("CRM multi-res + waveform loss gradient")
			.read_f32()?;
		// Full-tensor directional finite difference checks every real & imag
		// CRM logit gradient through complex multiply, istft, and multi-res stft.
		let dir: Vec<f32> = (0..logits_init.len())
			.map(|i| (i as f32 * 0.73 + 0.19).cos())
			.collect();
		let dir_eps = 1.0e-3f32;
		let plus_dir: Vec<f32> = logits_init
			.iter()
			.zip(&dir)
			.map(|(&x, &d)| x + dir_eps * d)
			.collect();
		let minus_dir: Vec<f32> = logits_init
			.iter()
			.zip(&dir)
			.map(|(&x, &d)| x - dir_eps * d)
			.collect();
		let lp_dir = eval_crm_loss(&oa::Matrix::new_from_slice_on(
			&runtime,
			[batch, frames, DENOISE_BINS * 2],
			&plus_dir,
		)?)?
		.read_f32()?[0];
		let lm_dir = eval_crm_loss(&oa::Matrix::new_from_slice_on(
			&runtime,
			[batch, frames, DENOISE_BINS * 2],
			&minus_dir,
		)?)?
		.read_f32()?[0];
		let fd_dir = (lp_dir - lm_dir) / (2.0 * dir_eps);
		let ana_dir: f32 = grad.iter().zip(&dir).map(|(&g, &d)| g * d).sum();
		let denom_dir = ana_dir.abs().max(fd_dir.abs()).max(1.0e-5);
		assert!(
			(ana_dir - fd_dir).abs() / denom_dir < 1.0e-2,
			"CRM multi-res + istft directional gradient mismatch: analytic={ana_dir:.6e} fd={fd_dir:.6e}"
		);

		// Spot-check the 3 largest-magnitude coordinates directly.
		let mut ranked: Vec<usize> = (0..grad.len()).collect();
		ranked.sort_by(|&a, &b| grad[b].abs().total_cmp(&grad[a].abs()));
		let eps = 1.0e-2f32;
		for &idx in ranked.iter().take(3) {
			let mut plus = logits_init.clone();
			let mut minus = logits_init.clone();
			plus[idx] += eps;
			minus[idx] -= eps;
			let lp = eval_crm_loss(&oa::Matrix::new_from_slice_on(
				&runtime,
				[batch, frames, DENOISE_BINS * 2],
				&plus,
			)?)?
			.read_f32()?[0];
			let lm = eval_crm_loss(&oa::Matrix::new_from_slice_on(
				&runtime,
				[batch, frames, DENOISE_BINS * 2],
				&minus,
			)?)?
			.read_f32()?[0];
			let fd = (lp - lm) / (2.0 * eps);
			let ana = grad[idx];
			let denom = ana.abs().max(fd.abs()).max(1.0e-5);
			assert!(
				(ana - fd).abs() / denom < 2.0e-2,
				"CRM multi-res + istft gradient mismatch at {idx}: analytic={ana:.6e} fd={fd:.6e}"
			);
		}
		Ok(())
	}
);

test_vk!(
	erb_df5_48k_stft_istft_roundtrip_and_session_preserves_partial_hop,
	runtime,
	{
		use alm::denoise::DenoiseSession;
		use alm::ml::nn::{AlmConfig, DenoiseFrontend};
		use oa::audio::{AudioChannelLayout, IstftConfig, StftConfig, decode_file_on, save_wav_f32};

		let frontend = DenoiseFrontend::ErbDf5_48k;
		let rate = frontend.sample_rate();
		let hop = frontend.hop_size() as usize;
		let n = hop * 16;
		let samples = speech_like(n, rate, 440.0, 0.3);
		let audio = Audio::new_from_planar_f32(&runtime, &samples, 1, rate, AudioChannelLayout::Mono)?;
		let spec = oa::audio::stft_complex(
			&audio,
			StftConfig {
				fft_size: frontend.fft_size(),
				hop_size: frontend.hop_size(),
				win_size: frontend.win_size(),
				center: true,
				..Default::default()
			},
		)?;
		let rebuilt = oa::audio::istft(
			&spec,
			IstftConfig {
				fft_size: frontend.fft_size(),
				hop_size: frontend.hop_size(),
				win_size: frontend.win_size(),
				center: true,
				sample_rate: rate,
				..Default::default()
			},
		)?;
		let out = rebuilt.as_matrix().read_f32()?;
		let max_err = samples
			.iter()
			.zip(&out)
			.map(|(a, b)| (a - b).abs())
			.fold(0.0_f32, f32::max);
		assert!(
			max_err < 1.0e-4,
			"48 kHz 1024/960/480 STFT->iSTFT COLA round-trip error too large: {max_err:.6e}"
		);

		let config = AlmConfig {
			width: 32,
			seq: 32,
			layers: 1,
			attention_every: 0,
			denoise_frontend: frontend,
			..AlmConfig::default()
		};
		let dir = std::env::temp_dir().join(format!(
			"alm-denoise-48k-session-{}-{}",
			std::process::id(),
			std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.unwrap()
				.as_nanos()
		));
		std::fs::create_dir(&dir).unwrap();
		let result = (|| -> Result<(), Box<dyn std::error::Error>> {
			let checkpoint = dir.join("test_48k.oam");
			let input = dir.join("input_48k.wav");
			let output = dir.join("output_48k.wav");
			let model = alm::denoise::build_model(&runtime, &config)?;
			oa::ml::save_weights(&checkpoint, &model)?;
			let device = std::env::var("OA_TEST_DEVICE_INDEX").map_or(0, |index| index.parse().unwrap());
			let session = DenoiseSession::new(device, &checkpoint, &config)?;
			assert_eq!(session.sample_rate(), 48_000);
			assert_eq!(session.frontend(), frontend);
			for len in [3, hop * 4, hop * 4 + 7] {
				let wave = Audio::new_from_planar_f32(
					&runtime,
					&speech_like(len, rate, 440.0, 0.6),
					1,
					rate,
					AudioChannelLayout::Mono,
				)?;
				save_wav_f32(&input, &wave)?;
				let wav_bytes = std::fs::read(&input)?;
				let (enhanced_bytes, out_samples, out_rate) = session.denoise_bytes(&wav_bytes)?;
				assert_eq!(out_samples, len);
				assert_eq!(out_rate, 48_000);
				std::fs::write(&output, &enhanced_bytes)?;
				let decoded = decode_file_on(&runtime, &output)?;
				let values = decoded.as_matrix().read_f32()?;
				assert_eq!(decoded.sample_rate(), 48_000);
				assert_eq!(decoded.channels(), 1);
				assert_eq!(values.len(), len);
				assert!(values.iter().all(|v| v.is_finite()));
				assert!(values.last().unwrap().abs() > 1.0e-5);
			}
			// Verify 48 kHz default config seamlessly auto-detects a legacy 16 kHz .oam.
			let legacy_checkpoint = dir.join("legacy_16k.oam");
			let mut legacy_cfg = config.clone();
			legacy_cfg.denoise_frontend = DenoiseFrontend::Crm16k;
			let legacy_model = alm::denoise::build_model(&runtime, &legacy_cfg)?;
			oa::ml::save_weights(&legacy_checkpoint, &legacy_model)?;
			let legacy_session = DenoiseSession::new(device, &legacy_checkpoint, &config)?;
			assert_eq!(legacy_session.sample_rate(), 16_000);
			assert_eq!(legacy_session.frontend(), DenoiseFrontend::Crm16k);
			Ok(())
		})();
		std::fs::remove_dir_all(&dir).unwrap();
		result.unwrap();
		Ok(())
	}
);

test_vk!(
	erb_df5_48k_overfits_mixed_bandwidth_and_captures_replay,
	runtime,
	{
		use alm::denoise::erb_df::{
			DenoiseDsp, ERB_BANDS, apply_erb_df5, masked_waveform_terms, multi_res_48k_loss,
			nyquist_bin_mask, nyquist_erb_mask,
		};
		use alm::ml::nn::{AlmConfig, DenoiseFrontend};
		use oa::audio::{AudioChannelLayout, IstftConfig, StftConfig};
		use oa::ml::training::{StepScalar, TrainingConfig};
		use oa::ml::{AdamW, GradientTape, Module, Training};

		let frontend = DenoiseFrontend::ErbDf5_48k;
		let rate = frontend.sample_rate();
		let hop = frontend.hop_size() as usize;
		let stft_cfg = StftConfig {
			fft_size: frontend.fft_size(),
			hop_size: frontend.hop_size(),
			win_size: frontend.win_size(),
			center: true,
			..Default::default()
		};
		let istft_cfg = IstftConfig {
			fft_size: frontend.fft_size(),
			hop_size: frontend.hop_size(),
			win_size: frontend.win_size(),
			center: true,
			sample_rate: rate,
			..Default::default()
		};

		let config = AlmConfig {
			width: 32,
			seq: 32,
			layers: 1,
			attention_every: 0,
			denoise_frontend: frontend,
			..AlmConfig::default()
		};
		let model = alm::denoise::build_model(&runtime, &config)?;
		let dsp = DenoiseDsp::new(&runtime, frontend)?;

		// Batch of 2 clips: slot 0 is native 48 kHz (full-band), slot 1 is narrowband 16 kHz.
		let batch = 2usize;
		let frame = 16 * hop;
		let clean_0 = speech_like(frame, rate, 240.0, 0.2);
		let clean_1 = speech_like(frame, rate, 310.0, 1.1);
		let noise_0 = noise_values(frame, 48_001);
		let noise_1 = noise_values(frame, 48_002);
		let noisy_0: Vec<f32> = clean_0
			.iter()
			.zip(&noise_0)
			.map(|(&s, &n)| s + 0.35 * n)
			.collect();
		let noisy_1: Vec<f32> = clean_1
			.iter()
			.zip(&noise_1)
			.map(|(&s, &n)| s + 0.35 * n)
			.collect();

		let mut clean_batch = Vec::with_capacity(batch * frame);
		clean_batch.extend_from_slice(&clean_0);
		clean_batch.extend_from_slice(&clean_1);
		let mut noisy_batch = Vec::with_capacity(batch * frame);
		noisy_batch.extend_from_slice(&noisy_0);
		noisy_batch.extend_from_slice(&noisy_1);

		let clean_m = oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &clean_batch)?;
		let noisy_m = oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &noisy_batch)?;
		let clean_a = Audio::new(clean_m.clone(), rate, AudioChannelLayout::Unknown)?;
		let noisy_a = Audio::new(noisy_m, rate, AudioChannelLayout::Unknown)?;
		let clean_c = oa::audio::stft_complex(&clean_a, stft_cfg)?;
		let noisy_c = oa::audio::stft_complex(&noisy_a, stft_cfg)?;

		let mut m1024 = Vec::with_capacity(batch * 513);
		let mut m512 = Vec::with_capacity(batch * 257);
		let mut m256 = Vec::with_capacity(batch * 129);
		let mut merb = Vec::with_capacity(batch * ERB_BANDS);
		for native_rate in [48_000_u32, 16_000_u32] {
			let b1024 = nyquist_bin_mask(native_rate, rate, 1024);
			merb.extend(nyquist_erb_mask(&b1024, &dsp.w_fwd_host, ERB_BANDS));
			m1024.extend(b1024);
			m512.extend(nyquist_bin_mask(native_rate, rate, 512));
			m256.extend(nyquist_bin_mask(native_rate, rate, 256));
		}
		let mask_1024 = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 513, 1], &m1024)?;
		let mask_512 = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 257, 1], &m512)?;
		let mask_256 = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 129, 1], &m256)?;
		let mask_erb = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, ERB_BANDS, 1], &merb)?;
		let wave_mask = oa::Matrix::new_from_slice_on(&runtime, [batch, 1], &[1.0_f32, 0.0_f32])?;

		let mut optimizer = AdamW::new(model.all_parameters()?, 3.0e-3)?;
		let mut losses = Vec::new();
		let mut sdrs = Vec::new();
		for _ in 0..30 {
			optimizer.zero_grad();
			let tape = GradientTape::new();
			let enhanced_c = apply_erb_df5(&model, &dsp, &noisy_c)?;
			let enhanced_a = oa::audio::istft(&enhanced_c, istft_cfg)?;
			let spec = multi_res_48k_loss(
				&enhanced_c,
				&clean_c,
				&enhanced_a,
				&clean_a,
				&dsp,
				&mask_1024,
				&mask_512,
				&mask_256,
				&mask_erb,
			)?;
			let (wsnr, sisdr) = masked_waveform_terms(enhanced_a.as_matrix(), &clean_m, &wave_mask)?;
			let loss = oa::matrix::add(&spec, &oa::matrix::scale(&wsnr, 0.1)?)?;
			let l = loss.read_f32()?[0];
			let s = sisdr.read_f32()?[0];
			assert!(
				l.is_finite() && s.is_finite(),
				"non-finite training step: loss={l}, sisdr={s}"
			);
			losses.push(l);
			sdrs.push(s);
			tape.backward(&loss)?;
			optimizer.step()?;
		}
		assert!(
			losses[29] < losses[0] * 0.7,
			"48 kHz erb_df5 overfit stalled: loss {:.4} -> {:.4}",
			losses[0],
			losses[29]
		);
		assert!(
			sdrs[29] > sdrs[0] + 1.0,
			"48 kHz erb_df5 SI-SDR did not improve: {:.2} -> {:.2} dB",
			sdrs[0],
			sdrs[29]
		);

		eprintln!(
			"erb_df5_48k overfit proof (30 steps): loss {:.4} -> {:.4}, fullband SI-SDR {:.2} -> {:.2} dB",
			losses[0], losses[29], sdrs[0], sdrs[29]
		);

		// Flush eager optimizer work before entering captured Training replay.
		runtime.checkpoint()?.wait()?;

		// Verify captured replay via OA Training::step_scalars (zero fallback to eager).
		let mut training = Training::new(
			&runtime,
			&mut optimizer,
			TrainingConfig {
				total_steps: 4,
				steps_per_epoch: 4,
				batch_size: batch as u64,
				..TrainingConfig::default()
			},
		)?;
		for _ in 0..4 {
			let cont = training.step_scalars(
				|| {
					Ok((
						oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &clean_batch)?,
						oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &noisy_batch)?,
						oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 513, 1], &m1024)?,
						oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 257, 1], &m512)?,
						oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 129, 1], &m256)?,
						oa::Matrix::new_from_slice_on(&runtime, [batch, 1, ERB_BANDS, 1], &merb)?,
						oa::Matrix::new_from_slice_on(&runtime, [batch, 1], &[1.0_f32, 0.0_f32])?,
					))
				},
				|(cln_m, nsy_m, mk1024, mk512, mk256, mkerb, wmk)| {
					let tape = GradientTape::new();
					let cln_a = Audio::new(cln_m.clone(), rate, AudioChannelLayout::Unknown)?;
					let nsy_a = Audio::new(nsy_m, rate, AudioChannelLayout::Unknown)?;
					let cln_c = oa::audio::stft_complex(&cln_a, stft_cfg)?;
					let nsy_c = oa::audio::stft_complex(&nsy_a, stft_cfg)?;
					let enh_c = apply_erb_df5(&model, &dsp, &nsy_c)?;
					let enh_a = oa::audio::istft(&enh_c, istft_cfg)?;
					let spec = multi_res_48k_loss(
						&enh_c, &cln_c, &enh_a, &cln_a, &dsp, &mk1024, &mk512, &mk256, &mkerb,
					)?;
					let (wsnr, sisdr) = masked_waveform_terms(enh_a.as_matrix(), &cln_m, &wmk)?;
					let loss = oa::matrix::add(&spec, &oa::matrix::scale(&wsnr, 0.1)?)?;
					tape.backward(&loss)?;
					Ok((
						loss,
						vec![StepScalar {
							name: "si_sdr".to_owned(),
							value: sisdr,
						}],
					))
				},
			)?;
			assert!(cont);
		}
		assert_eq!(
			training.last_program_capture_fallback(),
			None,
			"captured 48 kHz erb_df5 training step fell back to eager: {:?}",
			training.last_program_capture_fallback()
		);
		assert!(
			training.capture_eligibility().is_active(),
			"captured 48 kHz erb_df5 training program was not active"
		);
		let snap = training.finish()?;
		assert_eq!(snap.step_count(), 4);
		Ok(())
	}
);

test_vk!(
	erb_df5_48k_does_not_collapse_with_clean_only_and_high_snr_clips,
	runtime,
	{
		use alm::denoise::erb_df::{
			DenoiseDsp, ERB_BANDS, apply_erb_df5, masked_waveform_terms, multi_res_48k_loss,
			nyquist_bin_mask, nyquist_erb_mask,
		};
		use alm::ml::nn::{AlmConfig, DenoiseFrontend};
		use oa::audio::{AudioChannelLayout, IstftConfig, StftConfig};
		use oa::ml::optim::clip_parameter_grad_norm;
		use oa::ml::{AdamW, GradientTape, Module};

		let frontend = DenoiseFrontend::ErbDf5_48k;
		let rate = frontend.sample_rate();
		let hop = frontend.hop_size() as usize;
		let stft_cfg = StftConfig {
			fft_size: frontend.fft_size(),
			hop_size: frontend.hop_size(),
			win_size: frontend.win_size(),
			center: true,
			..Default::default()
		};
		let istft_cfg = IstftConfig {
			fft_size: frontend.fft_size(),
			hop_size: frontend.hop_size(),
			win_size: frontend.win_size(),
			center: true,
			sample_rate: rate,
			..Default::default()
		};

		let config = AlmConfig {
			width: 32,
			seq: 32,
			layers: 1,
			attention_every: 0,
			denoise_frontend: frontend,
			..AlmConfig::default()
		};
		let model = alm::denoise::build_model(&runtime, &config)?;
		let dsp = DenoiseDsp::new(&runtime, frontend)?;

		// Batch of 4 mirroring corpus training hazards:
		//   slot 0: 48 kHz +5 dB noisy (wave_mask = 1.0)
		//   slot 1: 48 kHz clean_only  (wave_mask = 0.0, spectral/ERB anchored)
		//   slot 2: 48 kHz +20 dB high-SNR (wave_mask = 1.0, soft-capped at +25 dB)
		//   slot 3: 16 kHz +5 dB narrowband (wave_mask = 0.0, Nyquist masked)
		let batch = 4usize;
		let frame = 16 * hop;
		let mix_at_snr = |clean: &[f32], noise: &[f32], snr_db: f32| -> Vec<f32> {
			let sp: f64 = clean.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
			let np: f64 = noise.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
			let gain = ((sp / np.max(1.0e-12)).sqrt() * 10.0_f64.powf(-f64::from(snr_db) / 20.0)) as f32;
			clean
				.iter()
				.zip(noise)
				.map(|(&s, &n)| s + gain * n)
				.collect()
		};

		let clean_0 = speech_like(frame, rate, 220.0, 0.1);
		let clean_1 = speech_like(frame, rate, 260.0, 0.7);
		let clean_2 = speech_like(frame, rate, 300.0, 1.4);
		let clean_3 = speech_like(frame, rate, 190.0, 2.2);

		let noisy_0 = mix_at_snr(&clean_0, &noise_values(frame, 90_001), 5.0);
		let noisy_1 = clean_1.clone(); // clean_only
		let noisy_2 = mix_at_snr(&clean_2, &noise_values(frame, 90_003), 20.0);
		let noisy_3 = mix_at_snr(&clean_3, &noise_values(frame, 90_004), 5.0);

		let mut clean_batch = Vec::with_capacity(batch * frame);
		for c in [&clean_0, &clean_1, &clean_2, &clean_3] {
			clean_batch.extend_from_slice(c);
		}
		let mut noisy_batch = Vec::with_capacity(batch * frame);
		for n in [&noisy_0, &noisy_1, &noisy_2, &noisy_3] {
			noisy_batch.extend_from_slice(n);
		}

		let clean_m = oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &clean_batch)?;
		let noisy_m = oa::Matrix::new_from_slice_on(&runtime, [batch, frame], &noisy_batch)?;
		let clean_a = Audio::new(clean_m.clone(), rate, AudioChannelLayout::Unknown)?;
		let noisy_a = Audio::new(noisy_m, rate, AudioChannelLayout::Unknown)?;
		let clean_c = oa::audio::stft_complex(&clean_a, stft_cfg)?;
		let noisy_c = oa::audio::stft_complex(&noisy_a, stft_cfg)?;

		let mut m1024 = Vec::with_capacity(batch * 513);
		let mut m512 = Vec::with_capacity(batch * 257);
		let mut m256 = Vec::with_capacity(batch * 129);
		let mut merb = Vec::with_capacity(batch * ERB_BANDS);
		for native_rate in [48_000_u32, 48_000_u32, 48_000_u32, 16_000_u32] {
			let b1024 = nyquist_bin_mask(native_rate, rate, 1024);
			merb.extend(nyquist_erb_mask(&b1024, &dsp.w_fwd_host, ERB_BANDS));
			m1024.extend(b1024);
			m512.extend(nyquist_bin_mask(native_rate, rate, 512));
			m256.extend(nyquist_bin_mask(native_rate, rate, 256));
		}
		let mask_1024 = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 513, 1], &m1024)?;
		let mask_512 = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 257, 1], &m512)?;
		let mask_256 = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, 129, 1], &m256)?;
		let mask_erb = oa::Matrix::new_from_slice_on(&runtime, [batch, 1, ERB_BANDS, 1], &merb)?;
		let wave_mask = oa::Matrix::new_from_slice_on(&runtime, [batch, 1], &[1.0_f32, 0.0, 1.0, 0.0])?;

		// Verify all-zero wave_mask cleanly yields exact 0.0 without NaN or amplification.
		let zero_mask = oa::Matrix::new_from_slice_on(&runtime, [batch, 1], &[0.0_f32; 4])?;
		let (z_snr, z_sdr) = masked_waveform_terms(&clean_m, &clean_m, &zero_mask)?;
		assert_eq!(z_snr.read_f32()?[0], 0.0);
		assert_eq!(z_sdr.read_f32()?[0], 0.0);

		let params = model.all_parameters()?;
		let mut optimizer = AdamW::new(params.clone(), 2.0e-3)?;
		for _ in 0..30 {
			optimizer.zero_grad();
			let tape = GradientTape::new();
			let enhanced_c = apply_erb_df5(&model, &dsp, &noisy_c)?;
			let enhanced_a = oa::audio::istft(&enhanced_c, istft_cfg)?;
			let spec = multi_res_48k_loss(
				&enhanced_c,
				&clean_c,
				&enhanced_a,
				&clean_a,
				&dsp,
				&mask_1024,
				&mask_512,
				&mask_256,
				&mask_erb,
			)?;
			let (wsnr, msdr) = masked_waveform_terms(enhanced_a.as_matrix(), &clean_m, &wave_mask)?;
			let wave_term = oa::matrix::add(
				&oa::matrix::scale(&wsnr, 0.2)?,
				&oa::matrix::scale(&msdr, -0.05)?,
			)?;
			let loss = oa::matrix::add(&spec, &wave_term)?;
			let l = loss.read_f32()?[0];
			assert!(
				l.is_finite(),
				"non-finite loss on mixed clean_only/high-SNR batch: {l}"
			);
			tape.backward(&loss)?;
			clip_parameter_grad_norm(&params, 5.0)?;
			optimizer.step()?;
		}

		// Measure final per-slot SI-SDR: +5 dB noisy clip must strictly improve (not collapse to 5 dB)
		// while clean_only stays high-fidelity.
		let final_c = apply_erb_df5(&model, &dsp, &noisy_c)?;
		let final_a = oa::audio::istft(&final_c, istft_cfg)?;
		let final_m = final_a.as_matrix();
		let slot0_enh = oa::matrix::slice(final_m, 0, 0, 1)?;
		let slot0_cln = oa::matrix::slice(&clean_m, 0, 0, 1)?;
		let slot1_enh = oa::matrix::slice(final_m, 0, 1, 2)?;
		let slot1_cln = oa::matrix::slice(&clean_m, 0, 1, 2)?;
		let sdr_noisy_5db = oa::ml::metric::si_sdr(&slot0_enh, &slot0_cln)?;
		let sdr_clean_only = oa::ml::metric::si_sdr(&slot1_enh, &slot1_cln)?;
		eprintln!(
			"erb_df5_48k mixed clean_only/high-SNR proof: +5 dB slot -> {sdr_noisy_5db:.2} dB, clean_only slot -> {sdr_clean_only:.2} dB"
		);
		assert!(
			sdr_noisy_5db > 7.0,
			"erb_df5_48k collapsed toward identity on mixed batch: +5 dB slot only reached {sdr_noisy_5db:.2} dB"
		);
		assert!(
			sdr_clean_only > 12.0,
			"erb_df5_48k degraded clean_only passthrough: {sdr_clean_only:.2} dB"
		);
		Ok(())
	}
);
