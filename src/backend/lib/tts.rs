//! `alm-train tts` / `alm tts` — text-to-spectral pilot on the shared
//! [`Alm`](crate::ml::nn::Alm) trunk.
//!
//! v0 recipe (the `alm.md` no-codec fallback): characters one-hot into the
//! trunk's `[B, T, BINS]` input contract — the trunk's input projection acts
//! as the learned char embedding — expanded host-side to frame length at
//! uniform duration, and `head.tts` (65 bins) regresses log1p STFT magnitude.
//! Padded frames carry all-zero rows, so the model learns to emit silence
//! past the text. Vocoding is a Griffin–Lim loop over
//! `stft_complex`/`istft`. Uniform expansion is the pilot duration model;
//! CTC-derived durations from the stt head are the documented upgrade.

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};

use oa::audio::{DenoiseClipKind, IstftConfig, StftConfig};
use oa::ml::training::{
	CheckpointCallback, LossMetric, PhaseCallback, ProgressBarCallback, SummaryCallback, Training,
	TrainingCallback, TrainingCallbackContext, TrainingControl,
};
use oa::ml::{AdamW, CheckpointManager, CheckpointManagerConfig, Module};
use oa::{Audio, DeviceSelection, Matrix, Runtime};

use crate::denoise::{TrainKnobs, full_clip, keyed_draw};
use crate::ml::nn::{Alm, AlmConfig, BINS, FFT, HOP, RATE};
use crate::ml::train::MetricsWriter;

/// Input alphabet: a–z plus space and apostrophe (no CTC blank).
pub const VOCAB: usize = 28;
/// Default utterance window: 15 s at 16 kHz; longer clips are skipped.
pub const DEFAULT_FRAME: usize = 240_000;
/// Griffin–Lim refinement passes for [`synthesize`].
pub const GL_ITERS: usize = 32;
/// Default speaking rate for uniform-duration synthesis (chars/second).
pub const DEFAULT_CHARS_PER_SEC: f32 = 14.0;

const PACK_SEED: u64 = 0x0D3E_0115_0000_0003;

fn stft() -> StftConfig {
	StftConfig {
		fft_size: FFT,
		hop_size: HOP,
		win_size: 0,
		center: true,
		..StftConfig::default()
	}
}

fn istft() -> IstftConfig {
	IstftConfig {
		fft_size: FFT,
		hop_size: HOP,
		win_size: 0,
		center: true,
		sample_rate: RATE,
		..IstftConfig::default()
	}
}

/// Resolve the staged `tts/v1` pack root under `ALM_DATA_DIR`/`OA_DATA_DIR`.
fn pack_root() -> Result<PathBuf, Box<dyn Error>> {
	for variable in ["ALM_DATA_DIR", "OA_DATA_DIR"] {
		if let Some(root) = std::env::var_os(variable).filter(|v| !v.is_empty()) {
			let path = PathBuf::from(root).join("tts").join("v1");
			if path.join("manifest.json").exists() {
				return Ok(path);
			}
		}
	}
	Err("alm-train tts: tts/v1 pack not staged under ALM_DATA_DIR/OA_DATA_DIR".into())
}

/// `transcripts.json`: utterance-id → normalized text.
fn load_transcripts(root: &Path) -> Result<HashMap<String, String>, Box<dyn Error>> {
	let text = std::fs::read_to_string(root.join("transcripts.json"))?;
	Ok(serde_json::from_str(&text)?)
}

/// Utterance id from a clip's pack-relative path (`clips/<utt>.wav`).
fn utterance_id(path: &str) -> String {
	Path::new(path)
		.file_stem()
		.map(|stem| stem.to_string_lossy().into_owned())
		.unwrap_or_default()
}

/// Encode normalized text as char ids: `'a'..'z'` → 0..=25, `' '` → 26,
/// `'\''` → 27; every other byte is dropped.
fn char_ids(text: &str) -> Vec<u32> {
	text
		.bytes()
		.filter_map(|byte| match byte {
			b'a'..=b'z' => Some(u32::from(byte - b'a')),
			b' ' => Some(26),
			b'\'' => Some(27),
			_ => None,
		})
		.collect()
}

/// STFT frame count for a padded waveform of `frame` samples.
fn frame_bins(frame: usize) -> usize {
	frame / (HOP as usize) + 1
}

/// One-hot char rows zero-padded to `BINS`, each repeated to cover `frames`
/// output slots uniformly; the remainder of the row block stays zero.
fn expand_chars(ids: &[u32], frames: usize) -> Vec<f32> {
	let mut rows = vec![0.0_f32; frames * BINS];
	if ids.is_empty() {
		return rows;
	}
	for t in 0..frames {
		let index = (t * ids.len() / frames).min(ids.len() - 1);
		rows[t * BINS + ids[index] as usize] = 1.0;
	}
	rows
}

/// Decode + resample + host-readback one utterance, zero-padded to `frame`.
/// Returns the padded samples plus the real utterance length. Ingress work
/// must finish before `Training::step`.
fn host_utterance(runtime: &Runtime, path: &Path, frame: usize) -> oa::Result<(Vec<f32>, usize)> {
	let audio = full_clip(runtime, path)?;
	let mut samples = audio.as_matrix().read_f32()?;
	let real = samples.len().min(frame);
	samples.resize(frame, 0.0);
	Ok((samples, real))
}

/// Construct the shared trunk on `runtime` with at least the tts head.
fn build_model(runtime: &Runtime, config: &AlmConfig) -> oa::Result<Alm> {
	let mut config = config.clone();
	// One task head per built model — see denoise::build_model.
	config.heads.retain(|(name, _)| name == "tts");
	if config.heads.is_empty() {
		config.heads.push(("tts".to_string(), BINS));
	}
	let model = Alm::new_on(runtime, &config)?;
	let params: usize = model
		.all_parameters()?
		.iter()
		.map(|p| p.data().num_elements())
		.sum();
	println!("alm: model {params} parameters");
	Ok(model)
}

/// Mean |pred − target| log-spectral distance over `count` dev clips.
#[derive(Clone, Copy, Default)]
struct SplitScores {
	lsd: f32,
	mse: f32,
}

/// Score `model` over up to `n` clips of `split` (mean log-magnitude L1/MSE).
fn eval_split(
	runtime: &Runtime,
	model: &Alm,
	root: &Path,
	split: &str,
	transcripts: &HashMap<String, String>,
	n: usize,
	frame: usize,
) -> Result<SplitScores, Box<dyn Error>> {
	let split_clips = oa::audio::load_split(root, split)?;
	let clean: Vec<_> = split_clips
		.clips
		.iter()
		.filter(|c| c.kind == DenoiseClipKind::Clean)
		.collect();
	if clean.is_empty() {
		return Err(format!("tts eval: split {split} has no clean clips").into());
	}
	let n = n.min(clean.len());
	let mut order: Vec<usize> = (0..clean.len()).collect();
	order.sort_by_key(|&i| keyed_draw(PACK_SEED, 0, clean[i].id, 7));

	let mut lsd_total = 0.0f64;
	let mut mse_total = 0.0f64;
	let mut scored = 0usize;
	for &i in order.iter().take(n) {
		let clip = clean[i];
		let reference = transcripts
			.get(&utterance_id(&clip.path))
			.cloned()
			.unwrap_or_default();
		let ids = char_ids(&reference);
		if ids.is_empty() {
			continue;
		}
		let (samples, real) = host_utterance(runtime, &root.join(&clip.path), frame)?;
		let real_frames = frame_bins(real);
		let mut rows = vec![0.0_f32; frame_bins(frame) * BINS];
		rows[..real_frames * BINS].copy_from_slice(&expand_chars(&ids, real_frames));

		let waves = Matrix::new_from_slice_on(runtime, [1, frame], &samples)?;
		let input = Matrix::new_from_slice_on(runtime, [1, frame_bins(frame), BINS], &rows)?;
		let mag = oa::audio::stft(
			&Audio::new(waves, RATE, oa::audio::AudioChannelLayout::Unknown)?,
			stft(),
		)?;
		let target = oa::matrix::log(&oa::matrix::add_scalar(&mag, 1.0)?)?;
		let pred = model.forward_head("tts", &input)?;

		// Score the real region only — padded frames are learned silence.
		let diff = oa::matrix::sub(
			&pred.slice(1, 0, real_frames as i64)?,
			&target.slice(1, 0, real_frames as i64)?,
		)?;
		let lsd = oa::matrix::mean(&oa::matrix::abs(&diff)?, -1)?;
		lsd_total += f64::from(lsd.read_f32()?[0]);
		let sq = oa::matrix::mul(&diff, &diff)?;
		mse_total += f64::from(oa::matrix::mean(&sq, -1)?.read_f32()?[0]);
		scored += 1;
	}
	let scored = scored.max(1) as f64;
	Ok(SplitScores {
		lsd: (lsd_total / scored) as f32,
		mse: (mse_total / scored) as f32,
	})
}

/// Epoch-end dev LSD committed to the training history bus. The checkpoint
/// monitor selects the best master on the committed `lsd`.
struct TtsValidation {
	latest: std::rc::Rc<std::cell::Cell<SplitScores>>,
}

impl TrainingCallback for TtsValidation {
	fn on_epoch_end(
		&mut self,
		context: &mut TrainingCallbackContext<'_>,
	) -> oa::Result<TrainingControl> {
		let scores = self.latest.get();
		context.commit_metric("validation", "lsd", f64::from(scores.lsd));
		context.commit_metric("validation", "mse", f64::from(scores.mse));
		Ok(TrainingControl::Continue)
	}
}

/// Train the tts head on the staged `tts/v1` pack through the OA training
/// session: batched fixed-shape steps (waveforms and char-expanded inputs
/// padded to `frame`), epoch-end dev LSD validation, and manager-owned
/// incremental checkpoints plus a best-on-LSD master at
/// `<out_dir>/<name>/<name>.oam`. `from` warms the trunk via
/// `load_weights_partial_on` (seed layers of a grown trunk report as
/// initialized).
fn train_corpus(
	runtime: &Runtime,
	out: &str,
	knobs: &TrainKnobs,
	model_config: &AlmConfig,
	from: Option<&str>,
	root: &Path,
) -> Result<(), Box<dyn Error>> {
	let TrainKnobs {
		epochs,
		max_clips,
		eval_clips,
		frame,
		batch,
		checkpoint_every,
		..
	} = *knobs;
	let frame = if frame == 0 { DEFAULT_FRAME } else { frame };
	let split = oa::audio::load_split(root, "train")?;
	let transcripts = load_transcripts(root)?;
	let clean: Vec<_> = split
		.clips
		.iter()
		.filter(|c| c.kind == DenoiseClipKind::Clean)
		.collect();
	let mut eligible: Vec<(&oa::audio::DenoiseClip, Vec<u32>)> = Vec::new();
	let mut skipped_labels = 0usize;
	for clip in &clean {
		let ids = transcripts
			.get(&utterance_id(&clip.path))
			.map(|text| char_ids(text))
			.unwrap_or_default();
		if ids.is_empty() {
			skipped_labels += 1;
			continue;
		}
		eligible.push((*clip, ids));
	}
	if eligible.is_empty() {
		return Err("alm-train tts: train split has no transcript-bearing clips".into());
	}

	let model = build_model(runtime, model_config)?;
	if let Some(path) = from {
		let report = oa::ml::load_weights_partial_on(runtime, Path::new(path), &model)?;
		println!(
			"alm-train tts: warm-started {} parameters from {path} ({} initialized, {} skipped)",
			report.loaded.len(),
			report.missing.len(),
			report.unclaimed.len()
		);
	}
	let mut optimizer = AdamW::new(model.all_parameters()?, knobs.lr)?;
	let clips = if max_clips == 0 {
		eligible.len()
	} else {
		max_clips.min(eligible.len())
	};
	let pass_steps = (clips / batch.max(1)) as u64;
	if pass_steps == 0 {
		return Err(format!("alm-train tts: batch {batch} exceeds the {clips}-clip epoch").into());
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
		.ok_or("alm-train tts: --out must name a .oam file")?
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
			metric_name: "lsd".into(),
			lower_is_better: true,
		},
	)?;
	let master_path = manager.master_path();
	let incremental_directory = manager.incremental_directory();
	let mut initial_step = 0_u64;
	if knobs.resume {
		initial_step = manager.resume_latest_into(&model, &mut optimizer)?;
		println!(
			"alm-train tts: resumed at step {initial_step} (epoch {})",
			initial_step / steps_per_epoch
		);
	}
	println!(
		"alm-train tts: {clips} utterances/epoch in batches of {batch}, frame {frame} \
		 ({skipped_labels} clips dropped for missing labels)"
	);

	let val_latest = std::rc::Rc::new(std::cell::Cell::new(SplitScores::default()));
	let val_out = std::rc::Rc::clone(&val_latest);
	let eval_model = &model;
	let mut validation = oa::ml::training::ValidationCallback::new(
		move |_snapshot| {
			eval_model.eval();
			let scores = eval_split(
				runtime,
				eval_model,
				root,
				"dev",
				&transcripts,
				eval_clips,
				frame,
			)
			.map_err(|error| oa::Error::internal(error.to_string()));
			eval_model.train(true);
			let scores = scores?;
			val_out.set(scores);
			Ok(oa::ml::ValidationResult {
				loss: scores.mse as f64,
				batches: eval_clips as u64,
				samples: eval_clips as u64,
			})
		},
		"val_loss",
		0,
	)?;
	let mut metric_commit = TtsValidation { latest: val_latest };
	let mut checkpoint = CheckpointCallback::new(&mut manager, &model);
	checkpoint.set_save_every(checkpoint_every as u64);
	checkpoint.set_committed_monitor("validation", "lsd");
	let phase_lrs: Vec<f32> = knobs.phases.iter().map(|phase| phase.lr).collect();
	let mut phases = PhaseCallback::new();
	{
		let mut span = 0_u32;
		for phase in &knobs.phases {
			span += phase.epochs;
		}
		if !phase_lrs.is_empty() && span != epochs {
			return Err(
				format!("alm-train tts: phases span {span} epochs but run requests {epochs}").into(),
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
	}
	phases.set_on_phase_begin(move |index, _phase, optimizer| {
		optimizer.set_learning_rate(phase_lrs[index])
	});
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
			timer_name: "tts_step".into(),
			enable_gpu_timing: true,
			..oa::ml::training::TrainingConfig::default()
		},
	)?;
	training.add_metric(&mut loss_metric);
	training.add_callback(&mut progress);
	training.add_callback(&mut phases);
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

	let total_bins = frame_bins(frame);
	let mut order: Vec<usize> = Vec::new();
	let mut drawn_pass = u64::MAX;
	for step in initial_step..total_steps {
		// Consumption-keyed permutation — same contract as denoise/stt.
		let usable = pass_steps * batch as u64;
		let consumed = step * batch as u64;
		let pass = consumed / usable;
		let base = (consumed % usable) as usize;
		if pass != drawn_pass {
			order = (0..eligible.len()).collect();
			order.sort_by_key(|&i| keyed_draw(PACK_SEED, pass as u32, eligible[i].0.id, 6));
			drawn_pass = pass;
		}
		// Eager ingress outside the step frame: decode, resample, expand, pad —
		// uploads only may run inside `Training::step`.
		let mut waveforms = Vec::with_capacity(batch * frame);
		let mut inputs = vec![0.0_f32; batch * total_bins * BINS];
		for item in 0..batch {
			let (clip, ids) = &eligible[order[base + item]];
			let (samples, real) = host_utterance(runtime, &root.join(&clip.path), frame)?;
			let real_frames = frame_bins(real);
			let expanded = expand_chars(ids, real_frames);
			inputs[item * total_bins * BINS..item * total_bins * BINS + real_frames * BINS]
				.copy_from_slice(&expanded);
			waveforms.extend(samples);
		}
		training.record_source_units(batch as u64);
		let continue_training = training.step(
			|| {
				Ok((
					Matrix::new_from_slice_on(runtime, [batch, frame], &waveforms)?,
					Matrix::new_from_slice_on(runtime, [batch, total_bins, BINS], &inputs)?,
				))
			},
			|(waves, input)| {
				let tape = oa::ml::GradientTape::new();
				let mag = oa::audio::stft(
					&Audio::new(waves, RATE, oa::audio::AudioChannelLayout::Unknown)?,
					stft(),
				)?;
				let target = oa::matrix::log(&oa::matrix::add_scalar(&mag, 1.0)?)?;
				let pred = model.forward_head("tts", &input)?;
				let loss = oa::ml::loss::mse(&pred, &target)?;
				tape.backward(&loss)?;
				Ok(loss)
			},
		)?;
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
					("lsd", latest("validation", "lsd")),
					("mse", latest("validation", "mse")),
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
			diagnostics.ok_or("alm-train tts: training capture did not produce a compiled step")?;
		if fallbacks > 0 || diagnostics.command_cache_hit_count() == 0 {
			return Err(
				format!("alm-train tts: step ran eagerly ({fallbacks} capture fallbacks)").into(),
			);
		}
		println!(
			"alm-train tts: compiled step: {} nodes · {} cache hits",
			diagnostics.node_count(),
			diagnostics.command_cache_hit_count()
		);
	}
	let scores = metric_commit.latest.get();
	println!(
		"alm-train tts: dev LSD {:.3} · MSE {:.4} over {eval_clips} clips",
		scores.lsd, scores.mse
	);
	println!(
		"alm-train tts: best checkpoint {} · resume incrementals in {}",
		master_path.display(),
		incremental_directory.display()
	);
	Ok(())
}

/// Train the tts head. `from` warms matching parameters from an earlier
/// stage's checkpoint (curriculum transfer); the head stays seed-initialized.
pub fn train(
	device: usize,
	out: &str,
	model_config: &AlmConfig,
	knobs: &TrainKnobs,
	from: Option<&str>,
) -> Result<(), Box<dyn Error>> {
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let root = pack_root()?;
	train_corpus(&runtime, out, knobs, model_config, from, &root)
}

/// Score a trained `.oam` on `split`, printing mean log-spectral distance.
pub fn eval(
	device: usize,
	model_path: &str,
	split: &str,
	eval_clips: usize,
	model_config: &AlmConfig,
	frame: usize,
) -> Result<(), Box<dyn Error>> {
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let root = pack_root()?;
	let transcripts = load_transcripts(&root)?;
	let model = build_model(&runtime, model_config)?;
	oa::ml::load_weights_on(&runtime, Path::new(model_path), &model)?;
	let frame = if frame == 0 { DEFAULT_FRAME } else { frame };
	let scores = eval_split(
		&runtime,
		&model,
		&root,
		split,
		&transcripts,
		eval_clips,
		frame,
	)?;
	println!(
		"alm-train tts-eval: {split} LSD {:.3} · MSE {:.4} over {eval_clips} clips",
		scores.lsd, scores.mse
	);
	Ok(())
}

/// Griffin–Lim: reconstruct a waveform from predicted log1p magnitude.
/// Phase starts at zero; each pass converts complex → audio → complex,
/// keeps the re-estimated phase, and re-imposes the target magnitude.
fn vocode(log_mag: &Matrix) -> oa::Result<Audio> {
	let mag = oa::matrix::sub_scalar(&oa::matrix::exp(log_mag)?, 1.0)?;
	let mut complex = oa::matrix::concat(
		&[
			mag.unsqueeze(3)?,
			oa::matrix::sub(&mag, &mag)?.unsqueeze(3)?,
		],
		3,
	)?;
	let mut audio = oa::audio::istft(&complex, istft())?;
	for _ in 0..GL_ITERS {
		let est = oa::audio::stft_complex(&audio, stft())?;
		let re = est.slice(3, 0, 1)?;
		let im = est.slice(3, 1, 2)?;
		let energy = oa::matrix::sqrt(&oa::matrix::add_scalar(
			&oa::matrix::add(&oa::matrix::mul(&re, &re)?, &oa::matrix::mul(&im, &im)?)?,
			1.0e-8,
		)?)?;
		let unit_re = oa::matrix::div(&re, &energy)?;
		let unit_im = oa::matrix::div(&im, &energy)?;
		complex = oa::matrix::concat(
			&[
				oa::matrix::mul(&unit_re, &mag.unsqueeze(3)?)?,
				oa::matrix::mul(&unit_im, &mag.unsqueeze(3)?)?,
			],
			3,
		)?;
		audio = oa::audio::istft(&complex, istft())?;
	}
	Ok(audio)
}

/// Synthesize `text` through a trained `.oam` tts model at `chars_per_sec`,
/// writing the waveform to `out` (16 kHz mono WAV).
pub fn synthesize(
	device: usize,
	text: &str,
	out: &str,
	model_path: &str,
	model_config: &AlmConfig,
	chars_per_sec: f32,
) -> Result<(), Box<dyn Error>> {
	if model_path.is_empty() {
		return Err("alm tts requires --model <path.oam> (see `alm-train tts`)".into());
	}
	let ids = char_ids(&text.to_lowercase());
	if ids.is_empty() {
		return Err("alm tts: text produced no encodable characters".into());
	}
	let cps = if chars_per_sec > 0.0 {
		chars_per_sec
	} else {
		DEFAULT_CHARS_PER_SEC
	};
	let frames_per_char = RATE as f32 / HOP as f32 / cps;
	let lead = 8_usize;
	let tail = 24_usize;
	let frames = (ids.len() as f32 * frames_per_char).ceil() as usize + lead + tail;

	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let model = build_model(&runtime, model_config)?;
	oa::ml::load_weights_on(&runtime, Path::new(model_path), &model)?;

	let mut rows = vec![0.0_f32; frames * BINS];
	let speech_frames = frames - lead - tail;
	rows[lead * BINS..(lead + speech_frames) * BINS]
		.copy_from_slice(&expand_chars(&ids, speech_frames));
	let input = Matrix::new_from_slice_on(&runtime, [1, frames, BINS], &rows)?;
	let log_mag = model.forward_head("tts", &input)?;
	let audio = vocode(&log_mag)?;
	let samples = audio.as_matrix().num_elements();
	oa::audio::save_wav_f32(Path::new(out), &audio)?;
	println!(
		"alm tts: {} chars · {:.2}s · {} GL iters → {out}",
		ids.len(),
		samples as f32 / RATE as f32,
		GL_ITERS
	);
	Ok(())
}
