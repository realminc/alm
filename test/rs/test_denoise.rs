//! Denoise model proofs and host contract tests.

#[macro_use]
#[path = "support/test_vk.rs"]
mod test_vk_fixture;

#[path = "audio/test_denoise.rs"]
mod denoise;

use std::path::Path;

use alm::denoise::erb_df::{
	ERB_BANDS, erb_band_widths, erb_filterbank_matrices, nyquist_bin_mask, nyquist_erb_mask,
	synthetic_rir,
};
use alm::ml::nn::{AlmConfig, BINS, DenoiseFrontend};
use alm::ml::train::{load_model_config, load_run_config};

#[test]
fn alm_config_defaults_to_empyrealm_trunk_and_denoise_head() {
	let config = AlmConfig::default();
	assert_eq!(config.width, 128);
	assert_eq!(config.seq, 256);
	assert_eq!(config.moe_experts, 0);
	assert_eq!(config.denoise_frontend, DenoiseFrontend::Crm16k);
	assert_eq!(config.heads, [("denoise".to_string(), BINS)]);
}

#[test]
fn model_config_jsonc_parses_default_48k_trunk_and_heads() {
	let config = load_model_config(Path::new("var/config/model/alm_4m.jsonc")).unwrap();
	assert_eq!(config.width, 128);
	assert_eq!(config.layers, 8);
	assert_eq!(config.moe_experts, 4);
	assert_eq!(config.moe_experts_per_token, 2);
	assert_eq!(config.denoise_frontend, DenoiseFrontend::ErbDf5_48k);
	assert_eq!(config.denoise_frontend.sample_rate(), 48_000);
	assert_eq!(config.denoise_frontend.input_channels(), 256);
	assert_eq!(config.denoise_frontend.head_channels(), 1153);
	assert_eq!(
		config.heads,
		[
			("denoise".to_string(), 1153),
			("stt".to_string(), alm::stt::CLASSES),
			("tts".to_string(), BINS),
		]
	);
}

#[test]
fn run_config_splices_default_48k_model_dataset_and_training_roles() {
	let run = load_run_config(Path::new("var/config/run/denoise_alm_4m.jsonc")).unwrap();
	assert_eq!(run.name, "denoise_alm_4m");
	assert_eq!(run.task, "denoise");
	assert_eq!(run.model.width, 128);
	assert_eq!(run.model.denoise_frontend, DenoiseFrontend::ErbDf5_48k);
	assert_eq!(run.datasets.len(), 1);
	assert_eq!(run.datasets[0].pack, "denoise/v1");
	assert_eq!(run.datasets[0].frame, 122_400);
	assert!(
		run.datasets[0]
			.clean_weights
			.contains_key("voicebank_demand")
	);
	assert!(run.datasets[0].clean_weights.contains_key("vctk"));
	assert_eq!(run.training.epochs, 2);
	assert!(run.training.phases.is_empty());
	assert_eq!(run.training.clips, 0);
	assert_eq!(
		run.out.to_string_lossy(),
		"var/model/dev/alm/denoise_alm_4m.oam"
	);
}

#[test]
fn run_config_rejects_missing_model_role() {
	let tmp = std::env::temp_dir().join("alm-test-bad-run.jsonc");
	std::fs::write(&tmp, "{\"schema\":\"alm.run.v1\",\"datasets\":[]}").unwrap();
	assert!(load_run_config(&tmp).is_err());
}

#[test]
fn erb_filterbank_preserves_unity_gain_and_partition() {
	let widths = erb_band_widths(48_000, 1024, ERB_BANDS);
	assert_eq!(widths.len(), ERB_BANDS);
	assert_eq!(widths.iter().sum::<usize>(), 513);
	assert!(widths.iter().all(|&w| w >= 2));

	let (w_fwd, w_inv) = erb_filterbank_matrices(48_000, 1024, ERB_BANDS);
	assert_eq!(w_fwd.len(), ERB_BANDS * 513);
	assert_eq!(w_inv.len(), 513 * ERB_BANDS);
	assert!(w_fwd.iter().all(|&v| v >= 0.0 && v.is_finite()));
	assert!(w_inv.iter().all(|&v| v >= 0.0 && v.is_finite()));

	for b in 0..ERB_BANDS {
		let sum: f32 = w_fwd[b * 513..(b + 1) * 513].iter().sum();
		assert!((sum - 1.0).abs() < 1.0e-5, "w_fwd row {b} sum = {sum}");
	}
	for k in 0..513 {
		let sum: f32 = w_inv[k * ERB_BANDS..(k + 1) * ERB_BANDS].iter().sum();
		assert!((sum - 1.0).abs() < 1.0e-5, "w_inv row {k} sum = {sum}");
	}
}

#[test]
fn nyquist_masks_preserve_fullband_and_taper_narrowband() {
	let (w_fwd, _) = erb_filterbank_matrices(48_000, 1024, ERB_BANDS);

	let full = nyquist_bin_mask(48_000, 48_000, 1024);
	assert_eq!(full.len(), 513);
	assert!(full.iter().all(|&v| (v - 1.0).abs() < 1.0e-6));

	let m16 = nyquist_bin_mask(16_000, 48_000, 1024);
	assert_eq!(m16.len(), 513);
	// 16 kHz -> Nyquist 8 kHz; <= 7.36 kHz (bin <= 157) is 1.0, >= 7.84 kHz (bin >= 168) is 0.0.
	assert!((m16[0] - 1.0).abs() < 1.0e-6);
	assert!((m16[150] - 1.0).abs() < 1.0e-6);
	assert!(m16[162] > 0.0 && m16[162] < 1.0);
	assert!(m16[170].abs() < 1.0e-6);
	assert!(m16[512].abs() < 1.0e-6);

	let erb16 = nyquist_erb_mask(&m16, &w_fwd, ERB_BANDS);
	assert_eq!(erb16.len(), ERB_BANDS);
	assert!((erb16[0] - 1.0).abs() < 1.0e-5);
	assert!(erb16[ERB_BANDS - 1].abs() < 1.0e-5);
}

#[test]
fn synthetic_rir_is_unit_norm_direct_locked_and_deterministic() {
	let rir_a = synthetic_rir(42, 48_000);
	let rir_b = synthetic_rir(42, 48_000);
	let rir_c = synthetic_rir(43, 48_000);
	assert_eq!(rir_a.len(), 24_000);
	assert_eq!(rir_a, rir_b);
	assert_ne!(rir_a, rir_c);
	assert!(rir_a.iter().all(|v| v.is_finite()));
	let norm = rir_a
		.iter()
		.map(|&v| f64::from(v) * f64::from(v))
		.sum::<f64>()
		.sqrt();
	assert!(
		(norm - 1.0).abs() < 1.0e-4,
		"synthetic_rir L2 norm = {norm}"
	);
	let max_abs = rir_a.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
	assert!(
		(rir_a[0].abs() - max_abs).abs() < 1.0e-6,
		"direct arrival must be peak at index 0"
	);
}
