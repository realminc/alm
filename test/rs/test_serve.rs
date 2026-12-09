//! Host unit tests for overlap-add chunking, per-user runtime root, and `alm serve`.
//!
//! All tests in this file run purely on CPU without acquiring a Vulkan device.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use alm::denoise::{DEFAULT_FRAME, OVERLAP_SAMPLES, overlap_add_chunks};
use alm::runtime_root::{
	ActiveModelRef, ActiveState, ModelSource, RuntimeLayout, list_installed_models,
	load_active_state, resolve_model, save_active_state,
};
use alm::serve::{
	BackendCapabilities, DenoiseOutput, DeviceSummaryJson, HttpRequest, InferenceBackend,
	MAX_DENOISE_BYTES, MAX_DENOISE_SECONDS, MAX_REQUEST_BODY_BYTES, MAX_SPECTROGRAM_BYTES,
	PROTOCOL_VERSION, ServerState, ServiceError, inject_meta_token, is_allowed_origin,
	is_valid_loopback_host, resolve_static_asset, sniff_audio_container,
};
use alm::spectrogram::SpectrogramScale;
use serde_json::Value;

static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
	let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
	let dir = std::env::temp_dir().join(format!("alm-test-{tag}-{}-{id}", std::process::id()));
	let _ = std::fs::remove_dir_all(&dir);
	std::fs::create_dir_all(&dir).unwrap();
	dir
}

fn minimal_wav_bytes() -> Vec<u8> {
	let mut bytes = Vec::with_capacity(44 + 32);
	bytes.extend_from_slice(b"RIFF");
	bytes.extend_from_slice(&(36u32 + 32u32).to_le_bytes());
	bytes.extend_from_slice(b"WAVEfmt ");
	bytes.extend_from_slice(&16u32.to_le_bytes());
	bytes.extend_from_slice(&1u16.to_le_bytes());
	bytes.extend_from_slice(&1u16.to_le_bytes());
	bytes.extend_from_slice(&16_000u32.to_le_bytes());
	bytes.extend_from_slice(&32_000u32.to_le_bytes());
	bytes.extend_from_slice(&2u16.to_le_bytes());
	bytes.extend_from_slice(&16u16.to_le_bytes());
	bytes.extend_from_slice(b"data");
	bytes.extend_from_slice(&32u32.to_le_bytes());
	bytes.extend_from_slice(&[0u8; 32]);
	bytes
}

struct MockBackend {
	ready: bool,
	rate: u32,
}

impl InferenceBackend for MockBackend {
	fn capabilities(&self) -> BackendCapabilities {
		BackendCapabilities {
			backend_available: self.ready,
			backend_error: (!self.ready).then(|| "no GPU".to_string()),
			device_index: 0,
			device_name: self.ready.then(|| "Mock Iris Xe".to_string()),
			devices: if self.ready {
				vec![DeviceSummaryJson {
					index: 0,
					name: "Mock Iris Xe".to_string(),
					api_version: "1.3".to_string(),
				}]
			} else {
				Vec::new()
			},
			denoise_ready: self.ready,
			denoise_model: self.ready.then(|| "alm_4m".to_string()),
			denoise_version: self.ready.then(|| "0.6.0".to_string()),
			denoise_source: self.ready.then(|| "runtime-root".to_string()),
			denoise_rate: self.rate,
			denoise_error: None,
			stt_ready: false,
			stt_model: None,
		}
	}

	fn denoise(&self, audio: &[u8]) -> Result<DenoiseOutput, ServiceError> {
		if !self.ready {
			return Err(ServiceError::new(
				503,
				"backend_unavailable",
				"backend offline",
			));
		}
		Ok(DenoiseOutput {
			wav: audio.to_vec(),
			samples: self.rate as usize,
			sample_rate: self.rate,
			elapsed_ms: 42,
		})
	}

	fn spectrogram(&self, _audio: &[u8], _scale: SpectrogramScale) -> Result<Vec<u8>, ServiceError> {
		Ok(vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])
	}
}

fn make_request(
	method: &str,
	target: &str,
	headers: &[(&str, &str)],
	body: Vec<u8>,
) -> HttpRequest {
	let mut map = HashMap::new();
	map.insert("host".to_string(), "127.0.0.1:4821".to_string());
	for (k, v) in headers {
		map.insert(k.to_ascii_lowercase(), (*v).to_string());
	}
	HttpRequest {
		method: method.to_string(),
		target: target.to_string(),
		headers: map,
		body,
	}
}

#[test]
fn overlap_add_preserves_exact_identity_across_short_and_long_clips() {
	for &len in &[
		0usize,
		1,
		160,
		DEFAULT_FRAME,
		DEFAULT_FRAME + 1,
		100_000,
		135_791,
	] {
		let signal: Vec<f32> = (0..len)
			.map(|i| ((i as f32) * 0.013).sin() * 0.7 + ((i as f32) * 0.0031).cos() * 0.25)
			.collect();
		let out = overlap_add_chunks(&signal, DEFAULT_FRAME, OVERLAP_SAMPLES, |chunk| {
			Ok(chunk.to_vec())
		})
		.unwrap();
		assert_eq!(out.len(), len);
		let max_err = signal
			.iter()
			.zip(&out)
			.map(|(a, b)| (a - b).abs())
			.fold(0.0_f32, f32::max);
		assert!(
			max_err < 1.0e-5,
			"overlap-add identity error too large for len={len}: {max_err}"
		);
	}
}

#[test]
fn overlap_add_smoothly_crossfades_chunk_gain_changes_without_clicks() {
	let len = 512;
	let chunk = 200;
	let overlap = 80;
	let input = vec![1.0_f32; len];
	let mut idx = 0usize;
	let out = overlap_add_chunks(&input, chunk, overlap, |buf| {
		let level = if idx.is_multiple_of(2) {
			0.5_f32
		} else {
			1.0_f32
		};
		idx += 1;
		Ok(vec![level; buf.len()])
	})
	.unwrap();
	let max_step = out
		.windows(2)
		.map(|w| (w[1] - w[0]).abs())
		.fold(0.0_f32, f32::max);
	// A hard step would jump by 0.5; raised-cosine over 80 samples peaks at ~0.01.
	assert!(
		max_step < 0.02,
		"expected smooth transition across chunk seam, got max_step={max_step}"
	);
}

#[test]
fn overlap_add_rejects_invalid_geometry() {
	assert!(overlap_add_chunks(&[0.0; 10], 0, 0, |_| Ok(vec![])).is_err());
	assert!(overlap_add_chunks(&[0.0; 10], 100, 51, |_| Ok(vec![])).is_err());
}

#[test]
fn runtime_root_active_state_and_model_resolution_precedence() {
	let root = temp_dir("runtime-root");
	let layout = RuntimeLayout::new(&root);
	layout.ensure_dirs().unwrap();

	for ver in ["0.5.0", "0.6.0"] {
		let dir = layout.model_version_dir("alm_4m", ver);
		std::fs::create_dir_all(&dir).unwrap();
		std::fs::write(dir.join("alm_4m.oam"), b"weights").unwrap();
		std::fs::write(dir.join("alm_4m.jsonc"), b"{}").unwrap();
		std::fs::write(
			dir.join("manifest.json"),
			format!(
				r#"{{"schema":"oa-denoise-model-v1","name":"alm-denoise-4m-{ver}","arch":"alm","weights":{{"file":"alm_4m.oam","sha256":"abc","bytes":7}}}}"#
			),
		)
		.unwrap();
	}

	// Without active.json, resolves latest version (0.6.0).
	let latest = resolve_model("denoise", "", "", &root, None).unwrap();
	assert_eq!(latest.version, "0.6.0");
	assert_eq!(latest.source, ModelSource::RuntimeRoot);

	// Pinning active.json to 0.5.0 wins over latest installed.
	let mut models = BTreeMap::new();
	models.insert(
		"denoise".to_string(),
		ActiveModelRef {
			stem: "alm_4m".to_string(),
			version: "0.5.0".to_string(),
		},
	);
	let state = ActiveState {
		runtime_version: Some("0.6.0".to_string()),
		models,
		previous: None,
	};
	save_active_state(&root, &state).unwrap();
	assert_eq!(load_active_state(&root).unwrap(), state);

	let active = resolve_model("denoise", "", "", &root, None).unwrap();
	assert_eq!(active.version, "0.5.0");
	assert_eq!(
		active.manifest.as_ref().map(|m| m.name.as_str()),
		Some("alm-denoise-4m-0.5.0")
	);

	let listed = list_installed_models(&root, None).unwrap();
	assert_eq!(listed.len(), 2);
	assert!(listed.iter().any(|m| m.version == "0.5.0" && m.active));
	assert!(listed.iter().any(|m| m.version == "0.6.0" && !m.active));

	let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn serve_enforces_host_origin_auth_and_container_sniffing() {
	let root = temp_dir("serve-sec");
	let static_dir = root.join("frontend");
	std::fs::create_dir_all(&static_dir).unwrap();
	std::fs::write(
		static_dir.join("index.html"),
		"<!doctype html><html><head><title>ALM</title></head><body>ok</body></html>",
	)
	.unwrap();

	let state = ServerState {
		bound_port: 4821,
		auth_token: "secret-token-123".to_string(),
		require_auth: true,
		allowed_origins: vec!["http://127.0.0.1:3030".to_string()],
		static_dir: Some(static_dir.clone()),
		runtime_root: root.clone(),
		repo_root: None,
		backend: Arc::new(MockBackend {
			ready: true,
			rate: 48_000,
		}),
		shutdown: Arc::new(AtomicBool::new(false)),
		wake_on_stop: false,
	};

	// Healthz succeeds without auth.
	let health = state.dispatch(&make_request("GET", "/healthz", &[], Vec::new()));
	assert_eq!(health.status, 200);

	// Capabilities reports alm.v1, desktop-local, and the loaded model's sample rate.
	let caps_resp = state.dispatch(&make_request("GET", "/v1/capabilities", &[], Vec::new()));
	assert_eq!(caps_resp.status, 200);
	let caps: Value = serde_json::from_slice(&caps_resp.body).unwrap();
	assert_eq!(caps["protocol"], PROTOCOL_VERSION);
	assert_eq!(caps["locality"], "desktop-local");
	assert_eq!(caps["ready"], true);
	assert_eq!(caps["denoise"]["rate"], 48_000);
	assert_eq!(caps["limits"]["maxDenoiseBytes"], MAX_DENOISE_BYTES);
	assert_eq!(caps["limits"]["maxDenoiseSeconds"], MAX_DENOISE_SECONDS);
	assert_eq!(caps["limits"]["maxSpectrogramBytes"], MAX_SPECTROGRAM_BYTES);
	assert_eq!(caps["limits"]["maxSpectrogramSeconds"], MAX_DENOISE_SECONDS);
	const {
		assert!(MAX_REQUEST_BODY_BYTES >= MAX_DENOISE_BYTES);
	}
	const {
		assert!(MAX_REQUEST_BODY_BYTES >= MAX_SPECTROGRAM_BYTES);
	}

	// Updates endpoint responds cleanly in offline mode without network.
	let updates_resp = state.dispatch(&make_request("GET", "/v1/updates", &[], Vec::new()));
	assert_eq!(updates_resp.status, 200);
	let updates: Value = serde_json::from_slice(&updates_resp.body).unwrap();
	assert_eq!(updates["status"], "offline");
	assert_eq!(updates["canRollback"], false);

	// DNS rebinding Host rejected.
	let bad_host = state.dispatch(&make_request(
		"GET",
		"/healthz",
		&[("host", "evil.example:4821")],
		Vec::new(),
	));
	assert_eq!(bad_host.status, 403);

	// Unknown Origin rejected; never wildcard '*'.
	let bad_origin = state.dispatch(&make_request(
		"GET",
		"/v1/capabilities",
		&[("origin", "https://attacker.example")],
		Vec::new(),
	));
	assert_eq!(bad_origin.status, 403);

	// Allowlisted Origin echoed cleanly with Vary: Origin.
	let good_origin = state.dispatch(&make_request(
		"GET",
		"/v1/capabilities",
		&[("origin", "http://127.0.0.1:3030")],
		Vec::new(),
	));
	assert_eq!(good_origin.status, 200);
	assert!(
		good_origin
			.extra_headers
			.iter()
			.any(|(k, v)| k == "Access-Control-Allow-Origin" && v == "http://127.0.0.1:3030")
	);

	// Denoise requires bearer token.
	let unauth = state.dispatch(&make_request(
		"POST",
		"/v1/audio/denoise",
		&[],
		minimal_wav_bytes(),
	));
	assert_eq!(unauth.status, 401);

	// Bad magic bytes rejected with 415 even with valid auth.
	let bad_media = state.dispatch(&make_request(
		"POST",
		"/v1/audio/denoise",
		&[("authorization", "Bearer secret-token-123")],
		b"<html>not audio</html>".to_vec(),
	));
	assert_eq!(bad_media.status, 415);

	// Valid WAV + auth succeeds with timing headers and dynamic sample rate.
	let ok_denoise = state.dispatch(&make_request(
		"POST",
		"/v1/audio/denoise",
		&[("authorization", "Bearer secret-token-123")],
		minimal_wav_bytes(),
	));
	assert_eq!(ok_denoise.status, 200);
	assert_eq!(ok_denoise.content_type, "audio/wav");
	assert!(
		ok_denoise
			.extra_headers
			.iter()
			.any(|(k, _)| k == "X-ALM-RTF")
	);
	assert!(
		ok_denoise
			.extra_headers
			.iter()
			.any(|(k, v)| k == "X-ALM-Sample-Rate" && v == "48000")
	);

	// Spectrogram validates scale query parameter and returns PNG.
	let bad_scale = state.dispatch(&make_request(
		"POST",
		"/v1/audio/spectrogram?scale=bark",
		&[("authorization", "Bearer secret-token-123")],
		minimal_wav_bytes(),
	));
	assert_eq!(bad_scale.status, 400);

	let ok_spec = state.dispatch(&make_request(
		"POST",
		"/v1/audio/spectrogram?scale=mel",
		&[("authorization", "Bearer secret-token-123")],
		minimal_wav_bytes(),
	));
	assert_eq!(ok_spec.status, 200);
	assert_eq!(ok_spec.content_type, "image/png");

	// Transcriptions returns 503 stub until qualified STT lands.
	let stt = state.dispatch(&make_request(
		"POST",
		"/v1/audio/transcriptions",
		&[("authorization", "Bearer secret-token-123")],
		minimal_wav_bytes(),
	));
	assert_eq!(stt.status, 503);

	// Control endpoints enforce bearer auth and flip shutdown cleanly.
	assert_eq!(caps["controlEnabled"], true);
	let unauth_stop = state.dispatch(&make_request("POST", "/v1/control/stop", &[], Vec::new()));
	assert_eq!(unauth_stop.status, 401);
	assert!(!state.shutdown.load(Ordering::SeqCst));

	let ok_stop = state.dispatch(&make_request(
		"POST",
		"/v1/control/stop",
		&[("authorization", "Bearer secret-token-123")],
		Vec::new(),
	));
	assert_eq!(ok_stop.status, 200);
	assert!(state.shutdown.load(Ordering::SeqCst));

	let unauth_rb = state.dispatch(&make_request(
		"POST",
		"/v1/control/rollback",
		&[],
		Vec::new(),
	));
	assert_eq!(unauth_rb.status, 401);
	let no_prev_rb = state.dispatch(&make_request(
		"POST",
		"/v1/control/rollback",
		&[("authorization", "Bearer secret-token-123")],
		Vec::new(),
	));
	assert_eq!(no_prev_rb.status, 409);

	let unauth_logs = state.dispatch(&make_request("GET", "/v1/control/logs", &[], Vec::new()));
	assert_eq!(unauth_logs.status, 401);
	let ok_logs = state.dispatch(&make_request(
		"GET",
		"/v1/control/logs",
		&[("authorization", "Bearer secret-token-123")],
		Vec::new(),
	));
	assert_eq!(ok_logs.status, 200);
	let logs_json: Value = serde_json::from_slice(&ok_logs.body).unwrap();
	assert!(
		logs_json["lines"]
			.as_array()
			.is_some_and(|arr| !arr.is_empty())
	);

	// Static index.html injects per-launch bearer meta tag; traversal blocked.
	let index = state.dispatch(&make_request("GET", "/", &[], Vec::new()));
	assert_eq!(index.status, 200);
	let html = String::from_utf8(index.body).unwrap();
	assert!(html.contains(r#"<meta name="alm-token" content="secret-token-123" />"#));

	let traversal = state.dispatch(&make_request("GET", "/../active.json", &[], Vec::new()));
	assert_eq!(traversal.status, 404);

	assert!(is_valid_loopback_host("localhost:4821", 4821));
	assert!(!is_valid_loopback_host("127.0.0.1:9999", 4821));
	assert!(!is_allowed_origin("*", 4821, &[]));
	assert!(sniff_audio_container(&minimal_wav_bytes()));
	assert!(!sniff_audio_container(b"{\"json\":true}"));
	assert!(resolve_static_asset(&static_dir, "/../etc/passwd").is_none());
	assert!(inject_meta_token("<head></head>", "tok").contains("content=\"tok\""));

	let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn spectrogram_plan_and_mel_rows_match_512px_resolution_across_16k_and_48k() {
	use alm::spectrogram::{PLOT_HEIGHT, RowBinSpan, render_plan, row_bin_spans};

	assert_eq!(render_plan(16_000, 16_000 * 5), (1_024, 128));
	assert_eq!(render_plan(48_000, 48_000 * 5), (1_024, 256));
	let (fft_long, hop_long) = render_plan(48_000, 48_000 * 600);
	assert_eq!(fft_long, 1_024);
	assert!(hop_long >= 512 && hop_long <= fft_long);

	for (rate, fft) in [(16_000_u32, 1_024_u32), (48_000_u32, 1_024_u32)] {
		let bins = (fft / 2 + 1) as usize;
		for scale in [SpectrogramScale::Linear, SpectrogramScale::Mel] {
			let spans = row_bin_spans(rate, fft, scale, PLOT_HEIGHT);
			assert_eq!(spans.len(), PLOT_HEIGHT);
			let mut prev_center = -1.0_f32;
			let mut interp_rows = 0usize;
			for &span in &spans {
				let center = match span {
					RowBinSpan::Interp { lo, hi, t } => {
						assert!(lo < bins && hi < bins && lo <= hi);
						assert!((0.0..=1.0).contains(&t));
						interp_rows += 1;
						lo as f32 + t
					}
					RowBinSpan::Peak { start, end } => {
						assert!(start < end && end <= bins);
						0.5 * (start as f32 + (end - 1) as f32)
					}
				};
				assert!(
					center + 1.0e-4 >= prev_center,
					"non-monotonic spectrogram row center for {rate} Hz {scale:?}: {center} < {prev_center}"
				);
				prev_center = center;
			}
			if scale == SpectrogramScale::Mel {
				assert!(
					interp_rows > 100,
					"expected smooth sub-bin interpolation in low Mel rows at {rate} Hz, got {interp_rows}"
				);
			}
		}
	}
}
