//! `alm` — ALM inference and serving binary over the OA library.
//!
//! Training lives in the separate `alm-train` binary; this shell owns
//! argument parsing only, and all runtime behavior lives in the `alm` and
//! `oa` libraries.

use std::error::Error;
use std::path::{Path, PathBuf};

use alm::ml::{nn::AlmConfig, train};
use alm::runtime_root;
use alm::serve::{self, ServeConfig};
use alm::updater::{self, InstallOptions};
use alm::{denoise, spectrogram, stt, tts};
use oa::{Cli, Runtime};

#[derive(Default)]
struct Args {
	path: String,
	output: String,
	model: String,
	model_config: String,
	device: u32,
	scale: String,
	rate: f32,
	port: u16,
	static_dir: String,
	allow_origin: Vec<String>,
	token: String,
	no_auth: bool,
	open: bool,
	models_action: String,
	json: bool,
	bundle_from: String,
	pubkey: String,
	require_signature: bool,
	skip_healthcheck: bool,
	target_version: String,
}

fn main() -> Result<(), Box<dyn Error>> {
	let mut cli: Cli<Args> = Cli::new("alm", "ALM audio models on OA");
	cli.add_subcommand("version", "print the ALM backend version");
	cli.add_subcommand("devices", "list Vulkan devices the OA runtime can select");
	{
		let serve_cmd = cli.add_subcommand(
			"serve",
			"run the persistent local HTTP inference and Studio server on 127.0.0.1",
		);
		serve_cmd.add_option(
			"--port",
			|a: &mut Args| &mut a.port,
			"loopback TCP port (default 4821; 0 for ephemeral)",
		);
		serve_cmd.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"Vulkan device index (default 0)",
		);
		serve_cmd.add_option(
			"--model",
			|a: &mut Args| &mut a.model,
			"explicit denoise .oam weights path (defaults to active installed model)",
		);
		serve_cmd.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"explicit alm.model.v1 JSONC path matching --model",
		);
		serve_cmd.add_option(
			"--static",
			|a: &mut Args| &mut a.static_dir,
			"directory of built Studio frontend assets to serve at /",
		);
		serve_cmd.add_multi(
			"--allow-origin",
			|a: &mut Args| &mut a.allow_origin,
			"explicitly allowed CORS Origin (repeatable; never '*')",
		);
		serve_cmd.add_option(
			"--token",
			|a: &mut Args| &mut a.token,
			"explicit bearer token (defaults to a fresh 256-bit per-launch token)",
		);
		serve_cmd.add_flag(
			"--no-auth",
			|a: &mut Args, v: bool| a.no_auth = v,
			"disable bearer auth for trusted local development proxies",
		);
		serve_cmd.add_flag(
			"--open",
			|a: &mut Args, v: bool| a.open = v,
			"open the Studio UI in the default browser once listening",
		);
	}
	{
		let models_cmd = cli.add_subcommand(
			"models",
			"inspect installed ALM models and the per-user runtime root",
		);
		models_cmd.add_positional(
			"action",
			|a: &mut Args| &mut a.models_action,
			"list (default) or info",
			false,
		);
		models_cmd.add_flag(
			"--json",
			|a: &mut Args, v: bool| a.json = v,
			"emit machine-readable JSON output",
		);
	}
	{
		let install_cmd = cli.add_subcommand(
			"install",
			"verify and atomically install an offline ALM release bundle into the runtime root",
		);
		install_cmd.add_option(
			"--from",
			|a: &mut Args| &mut a.bundle_from,
			"path to unpacked release bundle directory containing release.json",
		);
		install_cmd.add_option(
			"--pubkey",
			|a: &mut Args| &mut a.pubkey,
			"path to ML-DSA-65 public key file (raw or hex) to verify release.json",
		);
		install_cmd.add_flag(
			"--require-signature",
			|a: &mut Args, v: bool| a.require_signature = v,
			"fail closed unless release.json carries a verified ML-DSA-65 signature",
		);
		install_cmd.add_flag(
			"--skip-healthcheck",
			|a: &mut Args, v: bool| a.skip_healthcheck = v,
			"skip spawning `<staged_bin> version` before activating",
		);
		install_cmd.add_flag(
			"--json",
			|a: &mut Args, v: bool| a.json = v,
			"emit machine-readable JSON output",
		);
	}
	{
		let update_cmd = cli.add_subcommand(
			"update",
			"download, verify, and atomically install the latest ALM release for this OS into the runtime root",
		);
		update_cmd.add_option(
			"--version",
			|a: &mut Args| &mut a.target_version,
			"explicit release version to install (defaults to latest GitHub release)",
		);
		update_cmd.add_flag(
			"--json",
			|a: &mut Args, v: bool| a.json = v,
			"emit machine-readable JSON output",
		);
	}
	{
		let rollback_cmd = cli.add_subcommand(
			"rollback",
			"atomically restore the previous active runtime and model versions",
		);
		rollback_cmd.add_flag(
			"--json",
			|a: &mut Args, v: bool| a.json = v,
			"emit machine-readable JSON output",
		);
	}
	{
		let denoise_cmd = cli.add_subcommand(
			"denoise",
			"enhance a WAV file through a trained .oam spectral-mask model",
		);
		denoise_cmd.add_positional(
			"path",
			|a: &mut Args| &mut a.path,
			"input audio file to enhance",
			true,
		);
		denoise_cmd.add_positional(
			"output",
			|a: &mut Args| &mut a.output,
			"output WAV path",
			true,
		);
		denoise_cmd.add_option(
			"--model",
			|a: &mut Args| &mut a.model,
			"trained .oam weights path (defaults to active installed model)",
		);
		denoise_cmd.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (must match the checkpoint; auto-resolved if omitted)",
		);
		denoise_cmd.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	{
		let transcribe = cli.add_subcommand(
			"transcribe",
			"transcribe an audio file through a trained .oam character-CTC model",
		);
		transcribe.add_positional(
			"path",
			|a: &mut Args| &mut a.path,
			"input audio file to transcribe",
			true,
		);
		transcribe.add_option(
			"--model",
			|a: &mut Args| &mut a.model,
			"trained .oam weights path (see `alm-train stt`)",
		);
		transcribe.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (must match the checkpoint; defaults to the alm config)",
		);
		transcribe.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	{
		let tts_cmd = cli.add_subcommand(
			"tts",
			"synthesize text through a trained .oam spectral tts model",
		);
		tts_cmd.add_positional(
			"text",
			|a: &mut Args| &mut a.path,
			"text to synthesize",
			true,
		);
		tts_cmd.add_positional(
			"output",
			|a: &mut Args| &mut a.output,
			"output WAV path (16 kHz mono)",
			true,
		);
		tts_cmd.add_option(
			"--model",
			|a: &mut Args| &mut a.model,
			"trained .oam weights path (see `alm-train tts`)",
		);
		tts_cmd.add_option(
			"--model-config",
			|a: &mut Args| &mut a.model_config,
			"alm.model.v1 JSONC path (must match the checkpoint; defaults to the alm config)",
		);
		tts_cmd.add_option(
			"--rate",
			|a: &mut Args| &mut a.rate,
			"speaking rate in characters per second (default 14)",
		);
		tts_cmd.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	{
		let view = cli.add_subcommand(
			"spectrogram",
			"render 16 kHz mono audio to a spectrogram PNG",
		);
		view.add_positional("path", |a: &mut Args| &mut a.path, "input audio path", true);
		view.add_positional(
			"output",
			|a: &mut Args| &mut a.output,
			"output PNG path",
			true,
		);
		view.add_positional("scale", |a: &mut Args| &mut a.scale, "linear or mel", true);
		view.add_option(
			"--device",
			|a: &mut Args| &mut a.device,
			"device index (default 0)",
		);
	}
	cli.require_subcommand(1, 1);
	cli.set_epilog(
		"`alm serve` starts the persistent local HTTP server; `alm install` and `alm rollback` manage verified offline bundles; `alm models` inspects installed models; `alm denoise` enhances a WAV file. Training runs through `alm-train`.",
	);

	let argv: Vec<String> = std::env::args().collect();
	if !cli.parse_args(&argv[1..]) {
		if cli.help_requested() {
			return Ok(());
		}
		return Err("invalid command line (see `alm --help`)".into());
	}
	match cli.active_subcommand() {
		"version" => {
			println!("{}", env!("CARGO_PKG_VERSION"));
			Ok(())
		}
		"devices" => {
			for summary in Runtime::available_devices()? {
				println!(
					"[{}] {} ({})",
					summary.index(),
					summary.name(),
					summary.api_version()
				);
			}
			Ok(())
		}
		"serve" => {
			let args = cli.config();
			let root = runtime_root::default_runtime_root()?;
			let repo = runtime_root::detect_repo_root();
			let mut cfg = ServeConfig::new(root, repo);
			if argv
				.iter()
				.any(|arg| arg == "--port" || arg.starts_with("--port="))
			{
				cfg.port = args.port;
			}
			cfg.device = args.device as usize;
			cfg.model_path = args.model.clone();
			cfg.model_config = args.model_config.clone();
			if !args.static_dir.is_empty() {
				cfg.static_dir = Some(PathBuf::from(&args.static_dir));
			}
			cfg.allowed_origins = args.allow_origin.clone();
			if !args.token.is_empty() {
				cfg.auth_token = Some(args.token.clone());
			}
			cfg.require_auth = !args.no_auth;
			cfg.open_browser = args.open;
			serve::run(&cfg)
		}
		"install" => {
			let args = cli.config();
			if args.bundle_from.is_empty() {
				return Err("`alm install` requires `--from <bundle-dir>`".into());
			}
			let root = runtime_root::default_runtime_root()?;
			let public_key = if args.pubkey.is_empty() {
				None
			} else {
				Some(updater::load_public_key(Path::new(&args.pubkey))?)
			};
			let opts = InstallOptions {
				public_key,
				require_signature: args.require_signature,
				skip_binary_check: args.skip_healthcheck,
				expected_os: None,
				expected_arch: None,
			};
			let report = updater::install_bundle(Path::new(&args.bundle_from), &root, &opts, |r| {
				if !r.installed_models.is_empty() {
					updater::verify_active_denoise_model(&root)?;
				}
				Ok(())
			})?;
			if args.json {
				println!(
					"{}",
					serde_json::to_string_pretty(&updater::install_report_to_json(&report))?
				);
			} else {
				println!("Installed ALM {} into {}", report.version, root.display());
				println!("Runtime binary: {}", report.binary_path.display());
				println!(
					"Verified files: {} (signature: {})",
					report.verified_files,
					if report.signature_verified {
						"ML-DSA-65 verified"
					} else {
						"not checked"
					}
				);
				if let Some(prev) = &report.previous_version {
					println!("Previous version: {prev} (run `alm rollback` to restore)");
				}
			}
			Ok(())
		}
		"update" => {
			let args = cli.config();
			let root = runtime_root::default_runtime_root()?;
			let target = (!args.target_version.is_empty()).then_some(args.target_version.as_str());
			let report = updater::update_from_github(&root, env!("CARGO_PKG_VERSION"), target)?;
			if args.json {
				println!(
					"{}",
					serde_json::to_string_pretty(&updater::update_apply_report_to_json(&report))?
				);
			} else {
				println!("{}", report.message);
				if let Some(bin) = &report.binary_path {
					println!("Runtime binary: {}", bin.display());
				}
			}
			Ok(())
		}
		"rollback" => {
			let args = cli.config();
			let root = runtime_root::default_runtime_root()?;
			let report = updater::rollback(&root)?;
			if args.json {
				println!(
					"{}",
					serde_json::to_string_pretty(&updater::rollback_report_to_json(&report))?
				);
			} else {
				println!(
					"Rolled back runtime to {} (from {})",
					report
						.restored_runtime_version
						.as_deref()
						.unwrap_or("(unmanaged)"),
					report.rolled_back_from.as_deref().unwrap_or("(none)")
				);
			}
			Ok(())
		}
		"models" => {
			let args = cli.config();
			let action = if args.models_action.is_empty() {
				"list"
			} else {
				args.models_action.as_str()
			};
			let root = runtime_root::default_runtime_root()?;
			let repo = runtime_root::detect_repo_root();
			match action {
				"list" => {
					let models = runtime_root::list_installed_models(&root, repo.as_deref())?;
					if args.json {
						let payload = serde_json::json!({
							"runtimeRoot": root.to_string_lossy(),
							"models": models.iter().map(runtime_root::model_to_json).collect::<Vec<_>>(),
						});
						println!("{}", serde_json::to_string_pretty(&payload)?);
					} else {
						println!("Runtime root: {}", root.display());
						if models.is_empty() {
							println!("(no models installed)");
						} else {
							for m in models {
								let active_mark = if m.active { "*" } else { " " };
								let mb = m.weights_bytes as f64 / (1024.0 * 1024.0);
								println!(
									"{active_mark} {:12} {:10} {:8} {:12} {:6.2} MiB  {}",
									m.stem,
									m.version,
									m.task,
									m.source.as_str(),
									mb,
									m.weights_path.display()
								);
							}
						}
					}
					Ok(())
				}
				"info" => {
					let active = runtime_root::load_active_state(&root)?;
					let resolved =
						runtime_root::resolve_model("denoise", "", "", &root, repo.as_deref()).ok();
					if args.json {
						let payload = serde_json::json!({
							"runtimeRoot": root.to_string_lossy(),
							"runtimeVersion": active.runtime_version,
							"previousRuntimeVersion": active.previous.as_ref().and_then(|p| p.runtime_version.clone()),
							"activeDenoise": resolved.as_ref().map(|r| serde_json::json!({
								"stem": r.stem,
								"version": r.version,
								"source": r.source.as_str(),
								"weights": r.weights_path.to_string_lossy(),
								"config": r.config_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
								"manifestName": r.manifest.as_ref().map(|m| m.name.clone()),
							})),
						});
						println!("{}", serde_json::to_string_pretty(&payload)?);
					} else {
						println!("Runtime root:    {}", root.display());
						println!(
							"Active runtime:  {}",
							active.runtime_version.as_deref().unwrap_or("(unmanaged)")
						);
						if let Some(prev) = active
							.previous
							.as_ref()
							.and_then(|p| p.runtime_version.as_deref())
						{
							println!("Rollback target: {prev}");
						}
						if let Some(r) = resolved {
							println!(
								"Active denoise:  {} ({}, {})",
								r.stem,
								r.version,
								r.source.as_str()
							);
							println!("Weights:         {}", r.weights_path.display());
							if let Some(cfg) = r.config_path {
								println!("Config:          {}", cfg.display());
							}
							if let Some(manifest) = r.manifest {
								println!("Manifest name:   {}", manifest.name);
								if let Some(sha) = manifest.weights_sha256 {
									println!("Weights SHA-256: {sha}");
								}
							}
						} else {
							println!("Active denoise:  (none)");
						}
					}
					Ok(())
				}
				other => {
					Err(format!("unknown `alm models` action `{other}` (expected list or info)").into())
				}
			}
		}
		"denoise" => {
			let config = cli.config();
			let root = runtime_root::default_runtime_root()?;
			let repo = runtime_root::detect_repo_root();
			let resolved = runtime_root::resolve_model(
				"denoise",
				&config.model,
				&config.model_config,
				&root,
				repo.as_deref(),
			)?;
			let model_config = match &resolved.config_path {
				Some(path) => train::load_model_config(path)?,
				None => AlmConfig::default(),
			};
			denoise::run(
				config.device as usize,
				&config.path,
				&config.output,
				&resolved.weights_path.to_string_lossy(),
				&model_config,
			)
		}
		"spectrogram" => {
			let config = cli.config();
			spectrogram::run(
				config.device as usize,
				Path::new(&config.path),
				Path::new(&config.output),
				&config.scale,
			)?;
			Ok(())
		}
		"tts" => {
			let config = cli.config();
			let model_config = if config.model_config.is_empty() {
				AlmConfig::default()
			} else {
				train::load_model_config(Path::new(&config.model_config))?
			};
			tts::synthesize(
				config.device as usize,
				&config.path,
				&config.output,
				&config.model,
				&model_config,
				config.rate,
			)
		}
		"transcribe" => {
			let config = cli.config();
			let model_config = if config.model_config.is_empty() {
				AlmConfig::default()
			} else {
				train::load_model_config(Path::new(&config.model_config))?
			};
			let text = stt::transcribe(
				config.device as usize,
				&config.path,
				&config.model,
				&model_config,
			)?;
			println!("{text}");
			Ok(())
		}
		name => Err(format!("unknown subcommand `{name}`").into()),
	}
}
