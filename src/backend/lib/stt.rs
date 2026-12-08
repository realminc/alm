//! `alm-train stt` / `alm transcribe` — rate-decoupled 25 Hz log-Mel
//! character-CTC speech recognition on the shared [`Alm`](crate::ml::nn::Alm)
//! trunk.
//!
//! Pipeline:
//! 1. 16 kHz mono audio → centered 512-pt STFT at 160-sample hop (10 ms / 100 Hz).
//! 2. Precomputed HTK 80-band Mel filterbank (`[80, 257]`) → normalized log-Mel
//!    (`(log(mel + 1e-5) + 4.0) * 0.25`) on device with zero host uploads inside
//!    captured replay.
//! 3. `InputStem::ConvMel` (2× stride-2 `Conv1d` + GELU) downsamples 4× to
//!    **25 Hz (40 ms/frame)** so a full 15 s utterance (`240,000` samples) fits
//!    in `376 <= 384` frames — **one single `Empyrealm` window** with zero chunk
//!    boundaries.
//! 4. `head_stt` (28 classes: `BLANK = 0`, `a..z = 1..=26`, `' ' = 27`) emits
//!    per-frame logits trained with `oa::ml::loss::ctc`, SpecAugment, device
//!    gradient-norm clipping (`1.0`), and warmup+cosine LR scheduling.

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};

use oa::audio::{DenoiseClipKind, StftConfig};
use oa::ml::optim::clip_parameter_grad_norm;
use oa::ml::training::{
	CheckpointCallback, LearningRateCallback, LinearWarmupCosineScheduler, LossMetric, PhaseCallback,
	ProgressBarCallback, SummaryCallback, Training, TrainingCallback, TrainingCallbackContext,
	TrainingControl,
};
use oa::ml::{AdamW, CheckpointManager, CheckpointManagerConfig, Module};
use oa::{Audio, DeviceSelection, Matrix, Runtime};

use crate::denoise::{TrainKnobs, full_clip, keyed_draw};
use crate::ml::nn::{Alm, AlmConfig, InputStem, RATE};
use crate::ml::train::MetricsWriter;

/// CTC alphabet: blank (`0`) plus 26 lowercase letters (`1..=26`) and space (`27`).
pub const CLASSES: usize = 28;
/// Blank class index inside [`CLASSES`].
pub const BLANK: usize = 0;
/// Fixed target width — the CTC shared-lattice limit.
pub const TARGET_WIDTH: usize = 256;
/// Default utterance window: 15 s at 16 kHz.
pub const DEFAULT_FRAME: usize = 240_000;
/// 512-point (32 ms) FFT for 16 kHz speech analysis.
pub const STT_FFT: u32 = 512;
/// 160-sample (10 ms / 100 Hz) STFT hop.
pub const STT_HOP: u32 = 160;
/// 80-band HTK Mel filterbank width.
pub const STT_MELS: usize = 80;
/// Packed trunk sequence length: 384 frames at 25 Hz = 15.36 s in one chunk.
pub const STT_SEQ: usize = 384;

const PACK_SEED: u64 = 0x0D3E_0115_0000_0002;
const GRAD_CLIP_NORM: f32 = 1.0;

/// Resolve a staged ASR pack root under `ALM_DATA_DIR`/`OA_DATA_DIR`.
/// Defaults to `asr/v1` (LibriSpeech `train-clean-360` + official eval splits).
fn pack_root(pack: &str) -> Result<PathBuf, Box<dyn Error>> {
	let candidate = if pack.is_empty() { "asr/v1" } else { pack };
	{
		for variable in ["ALM_DATA_DIR", "OA_DATA_DIR"] {
			if let Some(root) = std::env::var_os(variable).filter(|v| !v.is_empty()) {
				let path = PathBuf::from(root).join(candidate);
				if path.join("manifest.json").exists() {
					return Ok(path);
				}
			}
		}
		// Workspace default fallback matching editor tasks (`../oa-dev/var/data`).
		let sibling = PathBuf::from("../oa-dev/var/data").join(candidate);
		if sibling.join("manifest.json").exists() {
			return Ok(sibling);
		}
	}
	Err(format!(
		"alm-train stt: ASR pack ({candidate}) not staged under ALM_DATA_DIR/OA_DATA_DIR (run `python3 tool/asr_stage.py`)"
	)
	.into())
}

/// `transcripts.json`: utterance-id → normalized lowercase text.
fn load_transcripts(root: &Path) -> Result<HashMap<String, String>, Box<dyn Error>> {
	let text = std::fs::read_to_string(root.join("transcripts.json"))?;
	Ok(serde_json::from_str(&text)?)
}

/// Utterance id from a clip's pack-relative path (`clips/<utt>.flac`).
fn utterance_id(path: &str) -> String {
	Path::new(path)
		.file_stem()
		.map(|stem| stem.to_string_lossy().into_owned())
		.unwrap_or_default()
}

/// Encode normalized text as class ids: `'a'..'z'` → 1..=26, `' '` → 27.
fn char_ids(text: &str) -> Vec<u32> {
	text
		.chars()
		.filter_map(|ch| match ch {
			'a'..='z' => Some(ch as u32 - 'a' as u32 + 1),
			' ' => Some(27),
			_ => None,
		})
		.collect()
}

/// Decode class ids back to text.
fn ids_text(ids: &[u32]) -> String {
	ids
		.iter()
		.map(|&id| match id {
			1..=26 => (b'a' + (id - 1) as u8) as char,
			_ => ' ',
		})
		.collect()
}

/// Levenshtein edit distance over items.
fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
	let mut row: Vec<usize> = (0..=b.len()).collect();
	for (i, ca) in a.iter().enumerate() {
		let mut previous = row[0];
		row[0] = i + 1;
		for (j, cb) in b.iter().enumerate() {
			let next = row[j + 1];
			row[j + 1] = (row[j] + 1)
				.min(row[j + 1] + 1)
				.min(previous + usize::from(ca != cb));
			previous = next;
		}
	}
	row[b.len()]
}

fn stft() -> StftConfig {
	StftConfig {
		fft_size: STT_FFT,
		hop_size: STT_HOP,
		win_size: STT_FFT,
		center: true,
		..Default::default()
	}
}

/// Number of 100 Hz STFT/Mel frames produced for `samples` at 16 kHz.
pub const fn mel_frames(samples: usize) -> usize {
	samples / (STT_HOP as usize) + 1
}

/// Number of 25 Hz post-stem frames produced for `samples` at 16 kHz.
pub const fn subsampled_frames(samples: usize) -> usize {
	InputStem::ConvMel { mels: STT_MELS }.output_frames(mel_frames(samples))
}

/// Precompute the HTK triangular Mel filterbank `[STT_MELS, freq_bins]`
/// once on `runtime` so captured training steps compute log-Mel features on
/// device without per-step host filterbank uploads.
fn mel_filterbank_on(runtime: &Runtime) -> oa::Result<Matrix> {
	let freq_bins = (STT_FFT / 2 + 1) as usize;
	let nyquist = RATE as f32 * 0.5;
	let hz_to_mel = |hz: f32| 2_595.0 * (1.0 + hz / 700.0).log10();
	let mel_to_hz = |mel: f32| 700.0 * (10.0_f32.powf(mel / 2_595.0) - 1.0);
	let mel_max = hz_to_mel(nyquist);
	let points: Vec<f32> = (0..=STT_MELS + 1)
		.map(|i| mel_to_hz(mel_max * (i as f32) / ((STT_MELS + 1) as f32)))
		.collect();

	// Layout `[STT_MELS, freq_bins]` matching OA's native `matmul` (NT) weight convention:
	// `mag [B*T, 257].matmul(fb [80, 257]) = mel [B*T, 80]`.
	let mut weights = vec![0.0_f32; STT_MELS * freq_bins];
	for m in 0..STT_MELS {
		let left = points[m];
		let center = points[m + 1];
		let right = points[m + 2];
		let mut sum = 0.0_f32;
		for k in 0..freq_bins {
			let hz = (k as f32) * (RATE as f32) / (STT_FFT as f32);
			let w = if hz >= left && hz <= center && center > left {
				(hz - left) / (center - left)
			} else if hz > center && hz <= right && right > center {
				(right - hz) / (right - center)
			} else {
				0.0
			};
			weights[m * freq_bins + k] = w;
			sum += w;
		}
		if sum == 0.0 {
			let nearest =
				((center * (STT_FFT as f32) / (RATE as f32)).round() as usize).min(freq_bins - 1);
			weights[m * freq_bins + nearest] = 1.0;
		}
	}
	Matrix::new_from_slice_on(runtime, [STT_MELS, freq_bins], &weights)
}

/// Compute normalized 80-band log-Mel features `[B, T, 80]` from `[B, samples]`
/// audio on device. Centered near `0` (`(log(mel + 1e-5) + 4.0) * 0.25`) so
/// SpecAugment zero-masking substitutes the neutral mean.
fn log_mel_features(audio: &Audio, mel_fb: &Matrix) -> oa::Result<Matrix> {
	let mag = oa::audio::stft(audio, stft())?;
	let &[batch, frames, freq_bins] = mag.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"stt stft expects [B, T, F]; found {:?}",
			mag.shape()
		)));
	};
	let mel = mag
		.reshape([batch * frames, freq_bins])?
		.matmul(mel_fb)?
		.reshape([batch, frames, STT_MELS])?;
	let log_mel = oa::matrix::log(&oa::matrix::add_scalar(&mel, 1.0e-5)?)?;
	oa::matrix::scale(&oa::matrix::add_scalar(&log_mel, 4.0)?, 0.25)
}

/// Deterministic host-generated SpecAugment mask `[B, T, STT_MELS]`: two time
/// masks (up to 35 frames = 350 ms each) and two frequency masks (up to 10 Mel
/// bands each) within each utterance's valid frame span.
fn spec_augment_mask(
	batch: usize,
	total_frames: usize,
	valid_mel_frames: &[usize],
	step: u64,
) -> Vec<f32> {
	let mut mask = vec![1.0_f32; batch * total_frames * STT_MELS];
	for (item, &valid) in valid_mel_frames.iter().enumerate().take(batch) {
		let base = item * total_frames * STT_MELS;
		// Two frequency masks (width 0..=10 bands).
		for mask_idx in 0..2_u64 {
			let draw_w = keyed_draw(PACK_SEED, step as u32, item as u64, 100 + mask_idx * 2);
			let width = (draw_w as usize) % 11;
			if width > 0 {
				let draw_s = keyed_draw(PACK_SEED, step as u32, item as u64, 101 + mask_idx * 2);
				let start = (draw_s as usize) % (STT_MELS - width + 1);
				for t in 0..valid.min(total_frames) {
					let row = base + t * STT_MELS;
					for f in start..start + width {
						mask[row + f] = 0.0;
					}
				}
			}
		}
		// Two time masks (width up to min(35, valid / 10) frames).
		let max_t = (valid / 10).min(35);
		if max_t > 0 {
			for mask_idx in 0..2_u64 {
				let draw_w = keyed_draw(PACK_SEED, step as u32, item as u64, 200 + mask_idx * 2);
				let width = (draw_w as usize) % (max_t + 1);
				if width > 0 && valid > width {
					let draw_s = keyed_draw(PACK_SEED, step as u32, item as u64, 201 + mask_idx * 2);
					let start = (draw_s as usize) % (valid - width + 1);
					for t in start..start + width {
						let row = base + t * STT_MELS;
						mask[row..row + STT_MELS].fill(0.0);
					}
				}
			}
		}
	}
	mask
}

/// Construct the shared trunk on `runtime` with the 25 Hz `ConvMel` stem,
/// single-window `STT_SEQ` (384) attention span, and `stt` CTC head.
fn build_model(runtime: &Runtime, config: &AlmConfig) -> oa::Result<Alm> {
	let mut config = config.clone();
	config.stem = InputStem::ConvMel { mels: STT_MELS };
	config.seq = config.seq.max(STT_SEQ);
	// One task head per built model — see denoise::build_model.
	config.heads.retain(|(name, _)| name == "stt");
	if config.heads.is_empty() {
		config.heads.push(("stt".to_string(), CLASSES));
	}
	let model = Alm::new_on(runtime, &config)?;
	let params: usize = model
		.all_parameters()?
		.iter()
		.map(|p| p.data().num_elements())
		.sum();
	println!(
		"alm: stt model {params} parameters (80-mel 4x Conv1d -> 25 Hz, seq={})",
		config.seq
	);
	Ok(model)
}

/// Model logits `[1, T_sub, C]` for one utterance's 80-band log-Mel features.
fn logits(model: &Alm, audio: &Audio, mel_fb: &Matrix) -> oa::Result<Matrix> {
	let mel = log_mel_features(audio, mel_fb)?;
	model.forward_head("stt", &mel)
}

/// `[T, 1, C]` log-probabilities for the CTC kernel from `[1, T, C]` logits.
fn log_probs_from_logits(logits: &Matrix) -> oa::Result<Matrix> {
	let &[_, frames, classes] = logits.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"stt logits expect [1, T, C]; found {:?}",
			logits.shape()
		)));
	};
	oa::matrix::log_softmax(logits, -1)?.reshape([frames, 1, classes])
}

/// Greedy CTC decode of `[1, T, C]` logits: argmax, collapse repeats, drop blanks.
fn greedy_decode(logits: &Matrix) -> oa::Result<String> {
	let values = logits.read_f32()?;
	let &[_, frames, classes] = logits.shape() else {
		return Err(oa::Error::invalid_argument(format!(
			"greedy decode expects [1, T, C] logits; found {:?}",
			logits.shape()
		)));
	};
	let mut ids = Vec::new();
	let mut previous = usize::MAX;
	for frame in 0..frames {
		let row = &values[frame * classes..(frame + 1) * classes];
		let best = row
			.iter()
			.enumerate()
			.max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
			.map(|(index, _)| index)
			.unwrap_or(BLANK);
		if best != BLANK && best != previous {
			ids.push(best as u32);
		}
		previous = best;
	}
	Ok(ids_text(&ids))
}

/// Per-split STT scores published on the training metric bus.
#[derive(Clone, Copy, Default)]
pub struct SplitScores {
	/// Mean CTC loss over the evaluated clips.
	pub ctc: f32,
	/// Corpus character error rate: total char edits / total reference chars.
	pub cer: f32,
	/// Corpus word error rate: total word edits / total reference words.
	pub wer: f32,
}

type EvalReport = (SplitScores, Option<(String, String)>);

/// CER/WER of `model` over up to `n` clips of `split`, plus the first
/// `(reference, hypothesis)` pair for live inspection.
fn eval_split(
	runtime: &Runtime,
	model: &Alm,
	mel_fb: &Matrix,
	root: &Path,
	split: &str,
	transcripts: &HashMap<String, String>,
	n: usize,
) -> Result<EvalReport, Box<dyn Error>> {
	let split_clips = oa::audio::load_split(root, split)?;
	let clean: Vec<_> = split_clips
		.clips
		.iter()
		.filter(|c| c.kind == DenoiseClipKind::Clean)
		.collect();
	if clean.is_empty() {
		return Err(format!("stt eval: split {split} has no clean clips").into());
	}
	let n = n.min(clean.len());
	let mut order: Vec<usize> = (0..clean.len()).collect();
	order.sort_by_key(|&i| keyed_draw(PACK_SEED, 0, clean[i].id, 7));

	let mut char_edits = 0usize;
	let mut chars = 0usize;
	let mut word_edits = 0usize;
	let mut words = 0usize;
	let mut ctc_total = 0.0f64;
	let mut scored = 0usize;
	let mut sample: Option<(String, String)> = None;
	for &i in order.iter().take(n) {
		let clip = clean[i];
		let reference = transcripts
			.get(&utterance_id(&clip.path))
			.cloned()
			.unwrap_or_default();
		let ids = char_ids(&reference);
		if ids.is_empty() || ids.len() > TARGET_WIDTH {
			continue;
		}
		let audio = full_clip(runtime, &root.join(&clip.path))?;
		let frame_logits = logits(model, &audio, mel_fb)?;
		let log_probs = log_probs_from_logits(&frame_logits)?;
		let frames = log_probs.shape()[0];
		let repeats = ids.windows(2).filter(|w| w[0] == w[1]).count();
		if frames >= ids.len() + repeats {
			let targets = Matrix::new_from_slice_on(runtime, [1, ids.len()], &ids)?;
			let input_lengths = Matrix::new_from_slice_on(runtime, [1], &[frames as u32])?;
			let target_lengths = Matrix::new_from_slice_on(runtime, [1], &[ids.len() as u32])?;
			let loss = oa::ml::loss::ctc(&log_probs, &targets, &input_lengths, &target_lengths, BLANK)?;
			ctc_total += f64::from(loss.read_f32()?[0]);
		}

		let hypothesis = greedy_decode(&frame_logits)?;
		if sample.is_none() {
			sample = Some((reference.clone(), hypothesis.clone()));
		}
		let ref_chars: Vec<char> = reference.chars().collect();
		let hyp_chars: Vec<char> = hypothesis.chars().collect();
		char_edits += edit_distance(&hyp_chars, &ref_chars);
		chars += ref_chars.len();
		let ref_words: Vec<&str> = reference.split_whitespace().collect();
		let hyp_words: Vec<&str> = hypothesis.split_whitespace().collect();
		word_edits += edit_distance(&hyp_words, &ref_words);
		words += ref_words.len();
		scored += 1;
	}
	if scored == 0 {
		return Err(format!("stt eval: split {split} produced no scored utterances").into());
	}
	Ok((
		SplitScores {
			ctc: (ctc_total / scored as f64) as f32,
			cer: char_edits as f32 / chars.max(1) as f32,
			wer: word_edits as f32 / words.max(1) as f32,
		},
		sample,
	))
}

/// Epoch-end dev CER/WER committed to the training history bus; the checkpoint
/// monitor selects the best master on the committed `cer`.
struct SttValidation {
	latest: std::rc::Rc<std::cell::Cell<SplitScores>>,
}

impl TrainingCallback for SttValidation {
	fn on_epoch_end(
		&mut self,
		context: &mut TrainingCallbackContext<'_>,
	) -> oa::Result<TrainingControl> {
		let scores = self.latest.get();
		context.commit_metric("validation", "cer", f64::from(scores.cer));
		context.commit_metric("validation", "wer", f64::from(scores.wer));
		Ok(TrainingControl::Continue)
	}
}

/// Decode + resample + host-readback one utterance, zero-padded to `frame`.
/// Returns the padded samples plus the real utterance length (for CTC
/// `input_lengths`). Ingress work must finish before `Training::step`.
fn host_utterance(runtime: &Runtime, path: &Path, frame: usize) -> oa::Result<(Vec<f32>, usize)> {
	let audio = full_clip(runtime, path)?;
	let mut samples = audio.as_matrix().read_f32()?;
	let real = samples.len().min(frame);
	samples.resize(frame, 0.0);
	Ok((samples, real))
}

/// Train the stt head on the staged ASR pack through the OA training session:
/// batched fixed-shape steps (utterances padded to `frame`, targets padded to
/// `TARGET_WIDTH`) with 25 Hz log-Mel + 2× stride-2 `Conv1d` + SpecAugment +
/// grad clipping + warmup-cosine LR captured once and replayed, epoch-end dev
/// CER/WER validation, and manager-owned checkpoints.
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
	let total_mel_frames = mel_frames(frame);
	let split = oa::audio::load_split(root, "train")?;
	let transcripts = load_transcripts(root)?;
	let clean: Vec<_> = split
		.clips
		.iter()
		.filter(|c| c.kind == DenoiseClipKind::Clean)
		.collect();
	// Pre-encode targets; clips with empty or over-wide labels can't train.
	let mut eligible: Vec<(&oa::audio::DenoiseClip, Vec<u32>)> = Vec::new();
	let mut skipped_labels = 0usize;
	for clip in &clean {
		let ids = transcripts
			.get(&utterance_id(&clip.path))
			.map(|text| char_ids(text))
			.unwrap_or_default();
		if ids.is_empty() || ids.len() > TARGET_WIDTH {
			skipped_labels += 1;
			continue;
		}
		eligible.push((*clip, ids));
	}
	if eligible.is_empty() {
		return Err("alm-train stt: train split has no transcript-bearing clips".into());
	}
	if max_clips > 0 && max_clips < eligible.len() {
		// Deterministic diverse subset so `--max-clips N --epochs E` repeats
		// the same N clips across epochs (enabling true overfit probes).
		eligible.sort_by_key(|(clip, _)| keyed_draw(PACK_SEED, 0, clip.id, 9));
		eligible.truncate(max_clips);
	}

	let mel_fb = mel_filterbank_on(runtime)?;
	let model = build_model(runtime, model_config)?;
	if let Some(path) = from {
		let report = oa::ml::load_weights_partial_on(runtime, Path::new(path), &model)?;
		println!(
			"alm-train stt: warm-started {} parameters from {path} ({} initialized, {} skipped)",
			report.loaded.len(),
			report.missing.len(),
			report.unclaimed.len()
		);
	}
	let params = model.all_parameters()?;
	let mut optimizer = AdamW::new(params.clone(), knobs.lr)?;
	let clips = if max_clips == 0 {
		eligible.len()
	} else {
		max_clips.min(eligible.len())
	};
	let pass_steps = (clips / batch.max(1)) as u64;
	if pass_steps == 0 {
		return Err(format!("alm-train stt: batch {batch} exceeds the {clips}-clip epoch").into());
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
		.ok_or("alm-train stt: --out must name a .oam file")?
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
			metric_name: "cer".into(),
			lower_is_better: true,
		},
	)?;
	let master_path = manager.master_path();
	let incremental_directory = manager.incremental_directory();
	let mut initial_step = 0_u64;
	if knobs.resume {
		initial_step = manager.resume_latest_into(&model, &mut optimizer)?;
		println!(
			"alm-train stt: resumed at step {initial_step} (epoch {})",
			initial_step / steps_per_epoch
		);
	}
	println!(
		"alm-train stt: {} ({clips} utterances/epoch, batch {batch}, frame {frame} -> {} mel -> {} trunk frames, lr {:.2e}, {skipped_labels} skipped)",
		root.display(),
		total_mel_frames,
		subsampled_frames(frame),
		knobs.lr
	);

	let val_latest = std::rc::Rc::new(std::cell::Cell::new(SplitScores::default()));
	let val_out = std::rc::Rc::clone(&val_latest);
	let eval_model = &model;
	let eval_mel_fb = &mel_fb;
	let mut validation = oa::ml::training::ValidationCallback::new(
		move |_snapshot| {
			eval_model.eval();
			let res = eval_split(
				runtime,
				eval_model,
				eval_mel_fb,
				root,
				"dev",
				&transcripts,
				eval_clips,
			)
			.map_err(|error| oa::Error::internal(error.to_string()));
			eval_model.train(true);
			let (scores, sample) = res?;
			val_out.set(scores);
			if let Some((reference, hypothesis)) = sample {
				println!(
					"\nalm-train stt sample: ref={:?} | hyp={:?}",
					reference.chars().take(72).collect::<String>(),
					hypothesis.chars().take(72).collect::<String>()
				);
			}
			Ok(oa::ml::ValidationResult {
				loss: scores.ctc as f64,
				batches: eval_clips as u64,
				samples: eval_clips as u64,
			})
		},
		"val_loss",
		0,
	)?;
	let mut metric_commit = SttValidation { latest: val_latest };
	let mut checkpoint = CheckpointCallback::new(&mut manager, &model);
	checkpoint.set_save_every(checkpoint_every as u64);
	checkpoint.set_committed_monitor("validation", "cer");

	// Use explicit phases if configured; otherwise smooth warmup + cosine decay.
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
				format!("alm-train stt: phases span {span} epochs but run requests {epochs}").into(),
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
		let warmup_steps = (total_steps / 20).clamp(1, total_steps - 1);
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
			timer_name: "stt_step".into(),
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

	// Apply SpecAugment on full-corpus runs; keep clean on tiny overfit probes (<=64 clips).
	let use_spec_augment = clips > 64;
	let mut order: Vec<usize> = Vec::new();
	let mut drawn_pass = u64::MAX;
	for step in initial_step..total_steps {
		// Consumption-keyed permutation — same contract as denoise.
		let usable = pass_steps * batch as u64;
		let consumed = step * batch as u64;
		let pass = consumed / usable;
		let base = (consumed % usable) as usize;
		if pass != drawn_pass {
			order = (0..eligible.len()).collect();
			order.sort_by_key(|&i| keyed_draw(PACK_SEED, pass as u32, eligible[i].0.id, 6));
			drawn_pass = pass;
		}
		// Eager ingress outside the step frame: decode, resample, pad, and
		// SpecAugment mask — uploads only may run inside `Training::step`.
		let mut waveforms = Vec::with_capacity(batch * frame);
		let mut targets = vec![0_u32; batch * TARGET_WIDTH];
		let mut input_lengths = Vec::with_capacity(batch);
		let mut target_lengths = Vec::with_capacity(batch);
		let mut valid_mel = Vec::with_capacity(batch);
		for item in 0..batch {
			let (clip, ids) = &eligible[order[base + item]];
			let (samples, real) = host_utterance(runtime, &root.join(&clip.path), frame)?;
			valid_mel.push(mel_frames(real));
			input_lengths.push(subsampled_frames(real) as u32);
			target_lengths.push(ids.len() as u32);
			targets[item * TARGET_WIDTH..item * TARGET_WIDTH + ids.len()].copy_from_slice(ids);
			waveforms.extend(samples);
		}
		let aug_mask = if use_spec_augment {
			spec_augment_mask(batch, total_mel_frames, &valid_mel, step)
		} else {
			vec![1.0_f32; batch * total_mel_frames * STT_MELS]
		};
		training.record_source_units(batch as u64);
		let continue_training = training.step(
			|| {
				Ok((
					Matrix::new_from_slice_on(runtime, [batch, frame], &waveforms)?,
					Matrix::new_from_slice_on(runtime, [batch, total_mel_frames, STT_MELS], &aug_mask)?,
					Matrix::new_from_slice_on(runtime, [batch, TARGET_WIDTH], &targets)?,
					Matrix::new_from_slice_on(runtime, [batch], &input_lengths)?,
					Matrix::new_from_slice_on(runtime, [batch], &target_lengths)?,
				))
			},
			|(waves, aug_mask, targets, input_lengths, target_lengths)| {
				let tape = oa::ml::GradientTape::new();
				let mel = log_mel_features(
					&Audio::new(waves, RATE, oa::audio::AudioChannelLayout::Unknown)?,
					&mel_fb,
				)?;
				let augmented = oa::matrix::mul(&mel, &aug_mask)?;
				let logits = model.forward_head("stt", &augmented)?;
				let &[batches, times, classes] = logits.shape() else {
					return Err(oa::Error::internal(format!(
						"stt logits expect [B, T, C]; found {:?}",
						logits.shape()
					)));
				};
				let probs = oa::matrix::log_softmax(&logits, -1)?;
				// CTC consumes time-major [T, B, C] log-probs. OA transpose swaps
				// only the last two axes: at batch 1 a reshape suffices; wider
				// batches split rows and concat along the new batch axis.
				let log_probs = if batches == 1 {
					probs.reshape([times, 1, classes])?
				} else {
					let pieces = oa::matrix::split(&probs, &vec![1_i64; batches], 0)?;
					let columns: Vec<Matrix> = pieces
						.iter()
						.map(|piece| piece.reshape([times, 1, classes]))
						.collect::<oa::Result<_>>()?;
					oa::matrix::concat(&columns, 1)?
				};
				let loss = oa::ml::loss::ctc(&log_probs, &targets, &input_lengths, &target_lengths, BLANK)?;
				tape.backward(&loss)?;
				clip_parameter_grad_norm(&params, GRAD_CLIP_NORM)?;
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
					("cer", latest("validation", "cer")),
					("wer", latest("validation", "wer")),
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
			diagnostics.ok_or("alm-train stt: training capture did not produce a compiled step")?;
		if fallbacks > 0 || diagnostics.command_cache_hit_count() == 0 {
			return Err(
				format!("alm-train stt: step ran eagerly ({fallbacks} capture fallbacks)").into(),
			);
		}
		println!(
			"alm-train stt: compiled step: {} nodes · {} cache hits",
			diagnostics.node_count(),
			diagnostics.command_cache_hit_count()
		);
	}
	let scores = metric_commit.latest.get();
	println!(
		"alm-train stt: dev CER {:.3} · WER {:.3} over {eval_clips} clips",
		scores.cer, scores.wer
	);
	println!(
		"alm-train stt: best checkpoint {} · resume incrementals in {}",
		master_path.display(),
		incremental_directory.display()
	);
	Ok(())
}

/// Train the stt head. `from` warms matching parameters from an earlier
/// stage's checkpoint (curriculum transfer); the stem and head initialize from
/// their seeds when absent.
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
	let root = pack_root(&knobs.pack)?;
	train_corpus(&runtime, out, knobs, model_config, from, &root)
}

/// Score a trained `.oam` on `split`, printing corpus CER/WER.
pub fn eval(
	device: usize,
	model_path: &str,
	split: &str,
	eval_clips: usize,
	model_config: &AlmConfig,
) -> Result<(), Box<dyn Error>> {
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let root = pack_root("")?;
	let transcripts = load_transcripts(&root)?;
	let mel_fb = mel_filterbank_on(&runtime)?;
	let model = build_model(&runtime, model_config)?;
	oa::ml::load_weights_on(&runtime, Path::new(model_path), &model)?;
	let (scores, sample) = eval_split(
		&runtime,
		&model,
		&mel_fb,
		&root,
		split,
		&transcripts,
		eval_clips,
	)?;
	println!(
		"alm-train stt-eval: {split} CER {:.3} · WER {:.3} · CTC {:.4} over {eval_clips} clips",
		scores.cer, scores.wer, scores.ctc
	);
	if let Some((reference, hypothesis)) = sample {
		println!("  sample ref: {reference}");
		println!("  sample hyp: {hypothesis}");
	}
	Ok(())
}

/// Transcribe `input` through a trained `.oam` stt model; returns the decoded
/// text. Input is mixed to mono and resampled to the 16 kHz model contract.
pub fn transcribe(
	device: usize,
	input: &str,
	model_path: &str,
	model_config: &AlmConfig,
) -> Result<String, Box<dyn Error>> {
	if model_path.is_empty() {
		return Err("alm transcribe requires --model <path.oam> (see `alm-train stt`)".into());
	}
	let runtime = Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()?;
	let mel_fb = mel_filterbank_on(&runtime)?;
	let model = build_model(&runtime, model_config)?;
	oa::ml::load_weights_on(&runtime, Path::new(model_path), &model)?;
	let audio = full_clip(&runtime, Path::new(input))?;
	greedy_decode(&logits(&model, &audio, &mel_fb)?).map_err(|error| error.into())
}
