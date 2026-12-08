//! `alm-train` — ALM training binary: dataset-driven training, eval and
//! config-composed runs on the shared `alm::ml::nn::Alm` network.
//!
//! Separate from `alm` (inference/serving): this shell owns argument parsing
//! and run-config resolution only; behavior lives in the `alm` library.

use std::error::Error;
use std::path::Path;

use alm::denoise::{self, TrainKnobs};
use alm::ml::train::{self, RunConfig};
use alm::stt;
use alm::tts;
use oa::Cli;

const CONFIG_HELP: &str = "run composition JSONC path (model + datasets + training roles)";

#[derive(Default)]
struct Args {
	output: String,
	model: String,
	config: String,
	model_config: String,
	device: u32,
	epochs: u32,
	synthetic: bool,
	max_clips: u32,
	eval_clips: u32,
	frame: u32,
	split: String,
	noise_split: String,
	snr: f32,
	run_name: String,
	resume: bool,
	batch: u32,
	checkpoint_every: u32,
	steps_per_epoch: u32,
	from: String,
	waveform_weight: f32,
	bins_weight: f32,
}

/// Resolve training knobs: explicit flags win, then the run composition's
/// dataset/training roles, then recipe defaults.
fn knobs(args: &Args, run: Option<&RunConfig>) -> TrainKnobs {
	let dataset = run.and_then(|r| r.datasets.first());
	let training = run.map(|r| &r.training);
	TrainKnobs {
		lr: training.map(|t| t.lr).unwrap_or(5.0e-3),
		epochs: if args.epochs != 0 {
			args.epochs
		} else {
			training.map(|t| t.epochs).unwrap_or(40)
		},
		max_clips: if args.max_clips != 0 {
			args.max_clips as usize
		} else {
			training.map(|t| t.clips).unwrap_or(0)
		},
		eval_clips: if args.eval_clips != 0 {
			args.eval_clips as usize
		} else {
			training.map(|t| t.eval_clips).unwrap_or(32)
		},
		frame: if args.frame != 0 {
			args.frame as usize
		} else if let Some(ds) = dataset {
			ds.frame
		} else {
			0
		},
		snr_min: dataset.map(|d| d.snr_min).unwrap_or(-5.0),
		snr_max: dataset.map(|d| d.snr_max).unwrap_or(15.0),
		snr_eval: dataset.map(|d| d.snr_eval).unwrap_or(5.0),
		clean_weights: dataset.map(|d| d.clean_weights.clone()).unwrap_or_default(),
		noise_weights: dataset.map(|d| d.noise_weights.clone()).unwrap_or_default(),
		second_noise_probability: dataset.map(|d| d.second_noise_probability).unwrap_or(0.0),
		reverb_probability: dataset.map(|d| d.reverb_probability).unwrap_or(0.0),
		run_name: if !args.run_name.is_empty() {
			args.run_name.clone()
		} else {
			run.map(|r| r.name.clone()).unwrap_or_default()
		},
		resume: args.resume,
		batch: if args.batch != 0 {
			args.batch as usize
		} else {
			training.map(|t| t.batch).unwrap_or(4)
		},
		checkpoint_every: if args.checkpoint_every != 0 {
			args.checkpoint_every as usize
		} else {
			training.map(|t| t.checkpoint_every).unwrap_or(1_024)
		},
		steps_per_epoch: if args.steps_per_epoch != 0 {
			args.steps_per_epoch as usize
		} else {
			training.map(|t| t.steps_per_epoch).unwrap_or(0)
		},
		phases: training.map(|t| t.phases.clone()).unwrap_or_default(),
		waveform_weight: if args.waveform_weight != 0.0 {
			args.waveform_weight
		} else {
			training.map(|t| t.waveform_weight).unwrap_or(0.0)
		},
		bins_weight: if args.bins_weight != 0.0 {
			args.bins_weight
		} else {
			training.map(|t| t.bins_weight).unwrap_or(0.0)
		},
		pack: dataset.map(|d| d.pack.clone()).unwrap_or_default(),
	}
}

fn main() -> Result<(), Box<dyn Error>> {
	let mut cli: Cli<Args> = Cli::new("alm-train", "ALM training and evaluation on OA");
	{
		let denoise = cli.add_subcommand(
			"denoise",
			"train the denoise head on the staged denoise pack",
		);
		denoise.add_positional(
			"output",
			|a: &mut Args| &mut a.output,
			".oam weights output path",
			false,
		);
		denoise.add_option("--config", |a: &mut Args| &mut a.config, CONFIG_HELP);
		denoise.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (trunk + head sizes)",
		);
		denoise.add_option(
			"--run",
			|a: &mut Args| &mut a.run_name,
			"run name for var/metrics",
		);
		denoise.add_option("--epochs", |a: &mut Args| &mut a.epochs, "training epochs");
		denoise.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
		denoise.add_flag(
			"--synthetic",
			|a: &mut Args, value: bool| a.synthetic = value,
			"train on the synthetic smoke pairs instead of the staged pack",
		);
		denoise.add_option(
			"--max-clips",
			|a: &mut Args| &mut a.max_clips,
			"cap training clips per epoch (default: all)",
		);
		denoise.add_option(
			"--eval-clips",
			|a: &mut Args| &mut a.eval_clips,
			"dev clips for SI-SDR eval (default 32)",
		);
		denoise.add_option(
			"--batch",
			|a: &mut Args| &mut a.batch,
			"clips per captured optimizer step (default 4)",
		);
		denoise.add_option(
			"--checkpoint-every",
			|a: &mut Args| &mut a.checkpoint_every,
			"resumable checkpoint interval in steps (default from config)",
		);
		denoise.add_option(
			"--steps-per-epoch",
			|a: &mut Args| &mut a.steps_per_epoch,
			"steps between validation/checkpoint epochs (0 = full corpus pass)",
		);
		denoise.add_option(
			"--frame",
			|a: &mut Args| &mut a.frame,
			"training window in samples at the model sample rate (default: 255 hops)",
		);
		denoise.add_option(
			"--waveform-weight",
			|a: &mut Args| &mut a.waveform_weight,
			"waveform SNR + SI-SDR term weight through iSTFT added to compressed spectral loss (default from config; 0 = off)",
		);
		denoise.add_option(
			"--bins-weight",
			|a: &mut Args| &mut a.bins_weight,
			"per-bin (geometric-mean) spectral SNR term weight (default from config; 0 = off)",
		);
		denoise.add_option(
			"--from",
			|a: &mut Args| &mut a.from,
			".oam to warm-start weights from (same tree; e.g. a prior denoise master for low-LR tuning)",
		);
		denoise.add_flag(
			"--resume",
			|a: &mut Args, value: bool| a.resume = value,
			"resume optimizer + weights from an existing out checkpoint",
		);
	}
	{
		let eval = cli.add_subcommand(
			"denoise-eval",
			"score a trained .oam checkpoint on an enumerated denoise split",
		);
		eval.add_positional(
			"model",
			|a: &mut Args| &mut a.model,
			"trained .oam weights path",
			true,
		);
		eval.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (must match the checkpoint)",
		);
		eval.add_option(
			"--split",
			|a: &mut Args| &mut a.split,
			"split supplying clean clips (default dev)",
		);
		eval.add_option(
			"--noise-split",
			|a: &mut Args| &mut a.noise_split,
			"split supplying noise clips (default: same as --split)",
		);
		eval.add_option(
			"--eval-clips",
			|a: &mut Args| &mut a.eval_clips,
			"number of clips to evaluate (default: all in split)",
		);
		eval.add_option(
			"--snr",
			|a: &mut Args| &mut a.snr,
			"mixture SNR in dB (default 5.0)",
		);
		eval.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	{
		let stt_cmd = cli.add_subcommand(
			"stt",
			"train the character-CTC stt head on the staged asr/v1 pack",
		);
		stt_cmd.add_positional(
			"output",
			|a: &mut Args| &mut a.output,
			".oam weights output path",
			false,
		);
		stt_cmd.add_option("--config", |a: &mut Args| &mut a.config, CONFIG_HELP);
		stt_cmd.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (trunk + head sizes)",
		);
		stt_cmd.add_option(
			"--from",
			|a: &mut Args| &mut a.from,
			"earlier-stage .oam to warm-start matching parameters (curriculum transfer)",
		);
		stt_cmd.add_option(
			"--run",
			|a: &mut Args| &mut a.run_name,
			"run name for var/metrics",
		);
		stt_cmd.add_option("--epochs", |a: &mut Args| &mut a.epochs, "training epochs");
		stt_cmd.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
		stt_cmd.add_option(
			"--max-clips",
			|a: &mut Args| &mut a.max_clips,
			"cap training clips per epoch (default: all)",
		);
		stt_cmd.add_option(
			"--eval-clips",
			|a: &mut Args| &mut a.eval_clips,
			"dev clips for CER/WER eval (default 32)",
		);
		stt_cmd.add_option(
			"--batch",
			|a: &mut Args| &mut a.batch,
			"utterances per captured optimizer step (default 8)",
		);
		stt_cmd.add_option(
			"--checkpoint-every",
			|a: &mut Args| &mut a.checkpoint_every,
			"resumable checkpoint interval in steps (default from config)",
		);
		stt_cmd.add_option(
			"--steps-per-epoch",
			|a: &mut Args| &mut a.steps_per_epoch,
			"steps between validation/checkpoint epochs (0 = full corpus pass)",
		);
		stt_cmd.add_option(
			"--frame",
			|a: &mut Args| &mut a.frame,
			"max utterance window in samples at 16 kHz (default 240000; longer clips skipped)",
		);
		stt_cmd.add_flag(
			"--resume",
			|a: &mut Args, value: bool| a.resume = value,
			"resume optimizer + weights from an existing out checkpoint",
		);
	}
	{
		let eval = cli.add_subcommand(
			"stt-eval",
			"score a trained .oam checkpoint's CER/WER on an enumerated asr/v1 split",
		);
		eval.add_positional(
			"model",
			|a: &mut Args| &mut a.model,
			"trained .oam weights path",
			true,
		);
		eval.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (must match the checkpoint)",
		);
		eval.add_option(
			"--split",
			|a: &mut Args| &mut a.split,
			"split supplying utterances (default dev)",
		);
		eval.add_option(
			"--eval-clips",
			|a: &mut Args| &mut a.eval_clips,
			"number of clips to evaluate (default: all in split)",
		);
		eval.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	{
		let tts_cmd = cli.add_subcommand(
			"tts",
			"train the spectral tts head on the staged tts/v1 pack",
		);
		tts_cmd.add_positional(
			"output",
			|a: &mut Args| &mut a.output,
			".oam weights output path",
			false,
		);
		tts_cmd.add_option("--config", |a: &mut Args| &mut a.config, CONFIG_HELP);
		tts_cmd.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (trunk + head sizes)",
		);
		tts_cmd.add_option(
			"--from",
			|a: &mut Args| &mut a.from,
			"earlier-stage .oam to warm-start matching parameters (curriculum transfer)",
		);
		tts_cmd.add_option(
			"--run",
			|a: &mut Args| &mut a.run_name,
			"run name for var/metrics",
		);
		tts_cmd.add_option("--epochs", |a: &mut Args| &mut a.epochs, "training epochs");
		tts_cmd.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
		tts_cmd.add_option(
			"--max-clips",
			|a: &mut Args| &mut a.max_clips,
			"cap training clips per epoch (default: all)",
		);
		tts_cmd.add_option(
			"--eval-clips",
			|a: &mut Args| &mut a.eval_clips,
			"dev clips for LSD eval (default 32)",
		);
		tts_cmd.add_option(
			"--batch",
			|a: &mut Args| &mut a.batch,
			"utterances per captured optimizer step (default 8)",
		);
		tts_cmd.add_option(
			"--checkpoint-every",
			|a: &mut Args| &mut a.checkpoint_every,
			"resumable checkpoint interval in steps (default from config)",
		);
		tts_cmd.add_option(
			"--steps-per-epoch",
			|a: &mut Args| &mut a.steps_per_epoch,
			"steps between validation/checkpoint epochs (0 = full corpus pass)",
		);
		tts_cmd.add_option(
			"--frame",
			|a: &mut Args| &mut a.frame,
			"max utterance window in samples at 16 kHz (default 240000; longer clips skipped)",
		);
		tts_cmd.add_flag(
			"--resume",
			|a: &mut Args, value: bool| a.resume = value,
			"resume optimizer + weights from an existing out checkpoint",
		);
	}
	{
		let eval = cli.add_subcommand(
			"tts-eval",
			"score a trained .oam checkpoint's log-spectral distance on a tts/v1 split",
		);
		eval.add_positional(
			"model",
			|a: &mut Args| &mut a.model,
			"trained .oam weights path",
			true,
		);
		eval.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (must match the checkpoint)",
		);
		eval.add_option(
			"--split",
			|a: &mut Args| &mut a.split,
			"split supplying utterances (default dev)",
		);
		eval.add_option(
			"--eval-clips",
			|a: &mut Args| &mut a.eval_clips,
			"number of clips to evaluate (default: all in split)",
		);
		eval.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	{
		let run = cli.add_subcommand(
			"run",
			"execute an alm.run.v1 composition (model + datasets + training)",
		);
		run.add_positional(
			"config",
			|a: &mut Args| &mut a.config,
			"run composition JSONC path",
			true,
		);
		run.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
		run.add_flag(
			"--resume",
			|a: &mut Args, value: bool| a.resume = value,
			"resume optimizer + weights from the run's existing out checkpoint",
		);
		run.add_option(
			"--from",
			|a: &mut Args| &mut a.from,
			"warm-start weights from a .oam checkpoint (overrides composition \"from\")",
		);
	}
	{
		let rehead = cli.add_subcommand(
			"rehead",
			"re-save a .oam checkpoint under a model config's full head set",
		);
		rehead.add_positional(
			"model",
			|a: &mut Args| &mut a.model,
			"input .oam weights path",
			true,
		);
		rehead.add_positional(
			"output",
			|a: &mut Args| &mut a.output,
			"output .oam weights path",
			true,
		);
		rehead.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (the merged head set)",
		);
		rehead.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	cli.require_subcommand(1, 1);
	cli.set_epilog(
		"`alm-train denoise` trains the shared checkpoint's denoise head; `alm-train run` executes a var/config/run composition.",
	);

	let argv: Vec<String> = std::env::args().collect();
	if !cli.parse_args(&argv[1..]) {
		if cli.help_requested() {
			return Ok(());
		}
		return Err("invalid command line (see `alm-train --help`)".into());
	}
	let args = cli.config();
	// `--config`/`-c` is a Cli built-in: the path lands in `config_path()`,
	// never the registered option. The `run` positional binds `args.config`.
	let run_path = if args.config.is_empty() {
		cli.config_path().to_owned()
	} else {
		args.config.clone()
	};
	let run_cfg = match run_path.is_empty() {
		true => None,
		false => Some(train::load_run_config(Path::new(&run_path))?),
	};
	let model_cfg = if !args.model_config.is_empty() {
		train::load_model_config(Path::new(&args.model_config))?
	} else {
		run_cfg
			.as_ref()
			.map(|r| r.model.clone())
			.unwrap_or_default()
	};
	match cli.active_subcommand() {
		"denoise" | "stt" | "tts" | "run" => {
			let out = if !args.output.is_empty() {
				args.output.clone()
			} else if let Some(run) = run_cfg.as_ref() {
				run.out.to_string_lossy().into_owned()
			} else {
				let stem = if args.model_config.is_empty() {
					"alm"
				} else {
					Path::new(&args.model_config)
						.file_stem()
						.and_then(|s| s.to_str())
						.unwrap_or("alm")
				};
				format!("var/model/dev/alm/{stem}_latest.oam")
			};
			let task = match cli.active_subcommand() {
				"run" => run_cfg
					.as_ref()
					.map(|r| r.task.as_str())
					.unwrap_or("denoise"),
				name => name,
			};
			match task {
				"tts" => tts::train(
					args.device as usize,
					&out,
					&model_cfg,
					&knobs(args, run_cfg.as_ref()),
					if !args.from.is_empty() {
						Some(args.from.as_str())
					} else {
						run_cfg
							.as_ref()
							.and_then(|r| r.from.as_deref())
							.and_then(|p| p.to_str())
					},
				),
				"stt" => stt::train(
					args.device as usize,
					&out,
					&model_cfg,
					&knobs(args, run_cfg.as_ref()),
					if !args.from.is_empty() {
						Some(args.from.as_str())
					} else {
						run_cfg
							.as_ref()
							.and_then(|r| r.from.as_deref())
							.and_then(|p| p.to_str())
					},
				),
				_ => denoise::train(
					args.device as usize,
					&out,
					args.synthetic,
					&model_cfg,
					&knobs(args, run_cfg.as_ref()),
					if !args.from.is_empty() {
						Some(args.from.as_str())
					} else {
						run_cfg
							.as_ref()
							.and_then(|r| r.from.as_deref())
							.and_then(|p| p.to_str())
					},
				),
			}
		}
		"tts-eval" => tts::eval(
			args.device as usize,
			&args.model,
			if args.split.is_empty() {
				"dev"
			} else {
				&args.split
			},
			if args.eval_clips == 0 {
				usize::MAX
			} else {
				args.eval_clips as usize
			},
			&model_cfg,
			args.frame as usize,
		),
		"rehead" => denoise::rehead(args.device as usize, &args.model, &args.output, &model_cfg),
		"stt-eval" => stt::eval(
			args.device as usize,
			&args.model,
			if args.split.is_empty() {
				"dev"
			} else {
				&args.split
			},
			if args.eval_clips == 0 {
				usize::MAX
			} else {
				args.eval_clips as usize
			},
			&model_cfg,
		),
		"denoise-eval" => denoise::eval(
			args.device as usize,
			&args.model,
			if args.split.is_empty() {
				"dev"
			} else {
				&args.split
			},
			&args.noise_split,
			if args.eval_clips == 0 {
				usize::MAX
			} else {
				args.eval_clips as usize
			},
			if args.snr == 0.0 { 5.0 } else { args.snr },
			&model_cfg,
		),
		name => Err(format!("unknown subcommand `{name}`").into()),
	}
}
