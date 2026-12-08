//! `var/config` role configs and run composition.
//!
//! A run file (`alm.run.v1`) names role configs — one model, one or more
//! mergeable dataset specs, one training plan — which are spliced into the
//! resolved recipe at load, mirroring the trade repo's `trade.run.v3`
//! discipline. Paths inside configs are repository-relative.

use std::path::{Path, PathBuf};

use crate::ml::nn::{AlmConfig, BINS, DenoiseFrontend};

/// Resolved dataset role (`alm.dataset.v1`).
#[derive(Clone, Debug)]
pub struct DatasetConfig {
	/// Task this spec feeds (`denoise`, `stt`, `tts`, ...).
	pub task: String,
	/// Staged pack under `ALM_DATA_DIR`/`OA_DATA_DIR` (`denoise/v1`, ...).
	pub pack: String,
	/// Training window in samples at 16 kHz.
	pub frame: usize,
	/// Mixture SNR draws for training, in dB.
	pub snr_min: f32,
	pub snr_max: f32,
	/// Frozen mixture SNR for evaluation, in dB.
	pub snr_eval: f32,
	/// Per-source draw weights for clean speech clips, keyed by the corpus
	/// directory prefix (`clean/<corpus>/...`); empty draws uniformly.
	pub clean_weights: std::collections::BTreeMap<String, f32>,
	/// Per-source draw weights for noise clips, keyed by the clip's
	/// `environment` tag; empty draws uniformly over sources.
	pub noise_weights: std::collections::BTreeMap<String, f32>,
	/// Probability of summing a second noise draw into a training mixture
	/// (`0` disables).
	pub second_noise_probability: f32,
	/// Probability of Schroeder reverb augmentation on the clean clip
	/// (`0` disables).
	pub reverb_probability: f32,
}

impl Default for DatasetConfig {
	fn default() -> Self {
		Self {
			task: "denoise".to_string(),
			pack: "denoise/v1".to_string(),
			frame: 8_000,
			snr_min: -5.0,
			snr_max: 15.0,
			snr_eval: 5.0,
			clean_weights: std::collections::BTreeMap::new(),
			noise_weights: std::collections::BTreeMap::new(),
			second_noise_probability: 0.0,
			reverb_probability: 0.0,
		}
	}
}

/// One consecutive LR phase (`alm.training.v1` `phases[]` entry).
#[derive(Clone, Debug)]
pub struct TrainPhase {
	pub id: String,
	pub epochs: u32,
	pub lr: f32,
}

/// Resolved training role (`alm.training.v1`).
#[derive(Clone, Debug)]
pub struct TrainingConfig {
	pub optimizer: String,
	pub lr: f32,
	pub epochs: u32,
	/// Clips per epoch; `0` trains the full split.
	pub clips: usize,
	/// Frozen eval clips per axis; `0` evaluates the whole split.
	pub eval_clips: usize,
	/// Clips per optimizer step; captured replay requires one fixed batch
	/// shape.
	pub batch: usize,
	/// Fraction of each batch drawn from earlier-stage datasets (replay).
	pub replay_fraction: f32,
	/// Mid-epoch checkpoint interval in optimizer steps; `0` checkpoints at
	/// epoch boundaries only.
	pub checkpoint_every: usize,
	/// Session-epoch length in optimizer steps; validation and best-model
	/// selection fire per epoch. `0` makes an epoch one full corpus pass.
	pub steps_per_epoch: usize,
	/// Consecutive LR phases; empty trains `epochs` at `lr` flat.
	pub phases: Vec<TrainPhase>,
	/// Weight of the complex-spectral SNR term relative to the masked-MSE
	/// (`0` trains magnitude MSE alone). The SNR term scores reconstruction
	/// of the clean complex spectrum, which suppression cannot satisfy.
	pub waveform_weight: f32,
	/// Weight of the per-bin (geometric-mean) complex-spectral SNR term
	/// (`0` disables it).
	pub bins_weight: f32,
}

impl Default for TrainingConfig {
	fn default() -> Self {
		Self {
			optimizer: "adamw".to_string(),
			lr: 5.0e-3,
			epochs: 1,
			clips: 0,
			eval_clips: 32,
			batch: 8,
			replay_fraction: 0.0,
			checkpoint_every: 1_024,
			steps_per_epoch: 0,
			phases: Vec::new(),
			waveform_weight: 0.0,
			bins_weight: 0.0,
		}
	}
}

/// Resolved `alm.run.v1` composition: model + datasets + training + outputs.
#[derive(Clone, Debug)]
pub struct RunConfig {
	/// Run task; selects the recipe (`denoise`, `stt`, `tts`).
	pub task: String,
	/// Free-form run name; namespaces metrics and default checkpoints.
	pub name: String,
	/// Model config file stem (e.g. `alm_4m`); namespaces checkpoints.
	pub model_name: String,
	pub model: AlmConfig,
	pub datasets: Vec<DatasetConfig>,
	pub training: TrainingConfig,
	/// `.oam` checkpoint output path.
	pub out: PathBuf,
	/// JSONL metrics path.
	pub metrics: PathBuf,
	/// Optional earlier-stage `.oam` to warm-start matching parameters from
	/// (curriculum transfer); the CLI `--from` flag takes precedence.
	pub from: Option<PathBuf>,
}

/// Strip `//` line comments from JSONC text, preserving `//` inside strings.
fn strip_jsonc(text: &str) -> String {
	let mut out = String::with_capacity(text.len());
	let mut in_string = false;
	let mut escaped = false;
	let bytes = text.as_bytes();
	let mut i = 0;
	while i < bytes.len() {
		let b = bytes[i];
		if in_string {
			out.push(b as char);
			if escaped {
				escaped = false;
			} else if b == b'\\' {
				escaped = true;
			} else if b == b'"' {
				in_string = false;
			}
			i += 1;
			continue;
		}
		if b == b'"' {
			in_string = true;
			out.push('"');
			i += 1;
			continue;
		}
		if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
			while i < bytes.len() && bytes[i] != b'\n' {
				i += 1;
			}
			continue;
		}
		out.push(b as char);
		i += 1;
	}
	out
}

fn load_value(path: &Path) -> oa::Result<serde_json::Value> {
	let text = std::fs::read_to_string(path).map_err(|e| {
		oa::Error::invalid_argument(format!("cannot read config {}: {e}", path.display()))
	})?;
	serde_json::from_str(&strip_jsonc(&text)).map_err(|e| {
		oa::Error::invalid_argument(format!("cannot parse config {}: {e}", path.display()))
	})
}

fn get<'a>(
	value: &'a serde_json::Value,
	file: &Path,
	key: &str,
) -> oa::Result<&'a serde_json::Value> {
	value
		.get(key)
		.ok_or_else(|| oa::Error::invalid_argument(format!("config {} lacks {key:?}", file.display())))
}

fn opt_usize(value: &serde_json::Value, key: &str) -> Option<usize> {
	value
		.get(key)
		.and_then(serde_json::Value::as_u64)
		.map(|v| v as usize)
}

fn opt_f32(value: &serde_json::Value, key: &str) -> Option<f32> {
	value
		.get(key)
		.and_then(serde_json::Value::as_f64)
		.map(|v| v as f32)
}

fn opt_str<'a>(value: &'a serde_json::Value, key: &str) -> Option<&'a str> {
	value.get(key).and_then(serde_json::Value::as_str)
}

fn opt_seed(value: &serde_json::Value, key: &str) -> Option<u64> {
	let raw = value.get(key)?;
	raw.as_u64().or_else(|| {
		raw
			.as_str()
			.and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
	})
}

/// Load an `alm.model.v1` file into [`AlmConfig`].
///
/// ```jsonc
/// {"schema": "alm.model.v1",
///  "trunk": {"width": 128, "seq": 256, "layers": 6, "attention_every": 3,
///            "moe_experts": 0, "moe_experts_per_token": 0, "seed": "0xAA11"},
///  "heads": {"denoise": 65}}
/// ```
pub fn load_model_config(path: &Path) -> oa::Result<AlmConfig> {
	let value = load_value(path)?;
	let mut config = AlmConfig::default();
	if let Some(trunk) = value.get("trunk") {
		config.width = opt_usize(trunk, "width").unwrap_or(config.width);
		config.seq = opt_usize(trunk, "seq").unwrap_or(config.seq);
		config.layers = opt_usize(trunk, "layers").unwrap_or(config.layers);
		config.attention_every = opt_usize(trunk, "attention_every").unwrap_or(config.attention_every);
		config.moe_experts = opt_usize(trunk, "moe_experts").unwrap_or(config.moe_experts);
		config.moe_experts_per_token =
			opt_usize(trunk, "moe_experts_per_token").unwrap_or(config.moe_experts_per_token);
		config.seed = opt_seed(trunk, "seed").unwrap_or(config.seed);
	}
	if let Some(heads) = value.get("heads").and_then(serde_json::Value::as_object) {
		config.heads = heads
			.iter()
			.map(|(name, width)| {
				width
					.as_u64()
					.map(|w| (name.clone(), w as usize))
					.ok_or_else(|| {
						oa::Error::invalid_argument(format!(
							"config {} head {name:?} width must be an integer",
							path.display()
						))
					})
			})
			.collect::<oa::Result<Vec<_>>>()?;
	}
	if let Some(denoise) = value.get("denoise")
		&& let Some(frontend) = opt_str(denoise, "frontend")
	{
		config.denoise_frontend = DenoiseFrontend::parse(frontend)?;
	}
	if config.heads.is_empty() {
		config.heads = vec![("denoise".to_string(), BINS)];
	}
	Ok(config)
}

fn load_dataset_config(path: &Path) -> oa::Result<DatasetConfig> {
	let value = load_value(path)?;
	let mut config = DatasetConfig::default();
	config.task = opt_str(&value, "task").unwrap_or(&config.task).to_string();
	config.pack = get(&value, path, "pack")?
		.as_str()
		.ok_or_else(|| {
			oa::Error::invalid_argument(format!(
				"config {} field \"pack\" must be a string",
				path.display()
			))
		})?
		.to_string();
	config.frame = opt_usize(&value, "frame").unwrap_or(config.frame);
	if let Some(snr) = value.get("snr") {
		config.snr_min = opt_f32(snr, "train_min").unwrap_or(config.snr_min);
		config.snr_max = opt_f32(snr, "train_max").unwrap_or(config.snr_max);
		config.snr_eval = opt_f32(snr, "eval").unwrap_or(config.snr_eval);
	}
	if let Some(weights) = value.get("clean_weights").and_then(|v| v.as_object()) {
		config.clean_weights = weights
			.iter()
			.filter_map(|(key, value)| value.as_f64().map(|w| (key.clone(), w as f32)))
			.collect();
	}
	if let Some(weights) = value.get("noise_weights").and_then(|v| v.as_object()) {
		config.noise_weights = weights
			.iter()
			.filter_map(|(key, value)| value.as_f64().map(|w| (key.clone(), w as f32)))
			.collect();
	}
	config.second_noise_probability =
		opt_f32(&value, "second_noise_probability").unwrap_or(config.second_noise_probability);
	config.reverb_probability =
		opt_f32(&value, "reverb_probability").unwrap_or(config.reverb_probability);
	Ok(config)
}

fn load_training_config(path: &Path) -> oa::Result<TrainingConfig> {
	let value = load_value(path)?;
	let mut config = TrainingConfig::default();
	config.optimizer = opt_str(&value, "optimizer")
		.unwrap_or(&config.optimizer)
		.to_string();
	config.lr = opt_f32(&value, "lr").unwrap_or(config.lr);
	config.epochs = opt_usize(&value, "epochs").unwrap_or(config.epochs as usize) as u32;
	config.clips = opt_usize(&value, "clips").unwrap_or(config.clips);
	config.eval_clips = opt_usize(&value, "eval_clips").unwrap_or(config.eval_clips);
	config.replay_fraction = opt_f32(&value, "replay_fraction").unwrap_or(config.replay_fraction);
	config.batch = opt_usize(&value, "batch").unwrap_or(config.batch);
	config.checkpoint_every =
		opt_usize(&value, "checkpoint_every").unwrap_or(config.checkpoint_every);
	config.steps_per_epoch = opt_usize(&value, "steps_per_epoch").unwrap_or(config.steps_per_epoch);
	config.waveform_weight = opt_f32(&value, "waveform_weight").unwrap_or(config.waveform_weight);
	config.bins_weight = opt_f32(&value, "bins_weight").unwrap_or(config.bins_weight);
	if let Some(phases) = value.get("phases") {
		let entries = phases.as_array().ok_or_else(|| {
			oa::Error::invalid_argument(format!(
				"config {} field \"phases\" must be an array of {{id, epochs, lr}}",
				path.display()
			))
		})?;
		for entry in entries {
			let id = opt_str(entry, "id").ok_or_else(|| {
				oa::Error::invalid_argument(format!(
					"config {} phases entries need an \"id\"",
					path.display()
				))
			})?;
			let epochs = opt_usize(entry, "epochs").ok_or_else(|| {
				oa::Error::invalid_argument(format!(
					"config {} phase {id:?} needs \"epochs\"",
					path.display()
				))
			})?;
			let lr = opt_f32(entry, "lr").ok_or_else(|| {
				oa::Error::invalid_argument(format!(
					"config {} phase {id:?} needs \"lr\"",
					path.display()
				))
			})?;
			if epochs == 0 || !lr.is_finite() || lr <= 0.0 {
				return Err(oa::Error::invalid_argument(format!(
					"config {} phase {id:?} needs epochs >= 1 and a finite positive lr",
					path.display()
				)));
			}
			config.phases.push(TrainPhase {
				id: id.to_string(),
				epochs: epochs as u32,
				lr,
			});
		}
		if !config.phases.is_empty() {
			let total: u32 = config.phases.iter().map(|p| p.epochs).sum();
			if config.epochs != total {
				return Err(oa::Error::invalid_argument(format!(
					"config {} phases span {total} epochs but \"epochs\" is {}",
					path.display(),
					config.epochs
				)));
			}
		}
	}
	if config.optimizer != "adamw" {
		return Err(oa::Error::invalid_argument(format!(
			"config {} optimizer {:?} unsupported; expected \"adamw\"",
			path.display(),
			config.optimizer
		)));
	}
	Ok(config)
}

/// Load an `alm.run.v1` composition: splices `model`, `datasets` (one path or
/// an array — merged in order), and `training` role files into one resolved
/// recipe. `out`/`metrics` default under `var/model/dev/alm/` and
/// `var/metrics/` when omitted.
pub fn load_run_config(path: &Path) -> oa::Result<RunConfig> {
	let value = load_value(path)?;
	let name = opt_str(&value, "name")
		.map(str::to_string)
		.or_else(|| {
			path
				.file_stem()
				.and_then(|s| s.to_str())
				.map(str::to_string)
		})
		.unwrap_or_else(|| "run".to_string());
	let task = opt_str(&value, "task").unwrap_or("denoise").to_string();
	let model_path = PathBuf::from(get(&value, path, "model")?.as_str().ok_or_else(|| {
		oa::Error::invalid_argument(format!(
			"config {} field \"model\" must be a path string",
			path.display()
		))
	})?);
	let model = load_model_config(&model_path)?;
	let model_name = model_path
		.file_stem()
		.and_then(|s| s.to_str())
		.unwrap_or("alm")
		.to_string();
	let datasets = match get(&value, path, "datasets").or_else(|_| get(&value, path, "dataset"))? {
		serde_json::Value::String(one) => vec![load_dataset_config(Path::new(one))?],
		serde_json::Value::Array(many) => many
			.iter()
			.map(|entry| {
				entry
					.as_str()
					.map(PathBuf::from)
					.map(|p| load_dataset_config(&p))
					.ok_or_else(|| {
						oa::Error::invalid_argument(format!(
							"config {} datasets entries must be path strings",
							path.display()
						))
					})?
			})
			.collect::<oa::Result<Vec<_>>>()?,
		_ => {
			return Err(oa::Error::invalid_argument(format!(
				"config {} field \"datasets\" must be a path string or array",
				path.display()
			)));
		}
	};
	let training = match value.get("training") {
		Some(serde_json::Value::String(p)) => load_training_config(Path::new(p))?,
		None => TrainingConfig::default(),
		_ => {
			return Err(oa::Error::invalid_argument(format!(
				"config {} field \"training\" must be a path string",
				path.display()
			)));
		}
	};
	let out = opt_str(&value, "out")
		.map(PathBuf::from)
		.unwrap_or_else(|| PathBuf::from(format!("var/model/dev/alm/{name}.oam")));
	let metrics = opt_str(&value, "metrics")
		.map(PathBuf::from)
		.unwrap_or_else(|| PathBuf::from(format!("var/metrics/{name}.jsonl")));
	let from = opt_str(&value, "from").map(PathBuf::from);
	Ok(RunConfig {
		task,
		name,
		model_name,
		model,
		datasets,
		training,
		out,
		metrics,
		from,
	})
}
