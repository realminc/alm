//! `alm serve` — persistent loopback HTTP/1.1 inference and Studio server.
//!
//! Security and runtime contracts:
//! - Binds `127.0.0.1` only (never `0.0.0.0`).
//! - Validates `Host` (DNS-rebinding guard) and `Origin` (default-deny, never `*` CORS).
//! - Requires a per-launch bearer token (`Authorization: Bearer <token>`) on
//!   `/v1/audio/*` inference routes (never accepted in query strings).
//! - Owns one warm thread-affine OA `Runtime` + loaded `DenoiseSession` on a
//!   dedicated GPU worker thread, eliminating per-request Vulkan init and `.oam`
//!   cold starts while keeping `/healthz`, `/v1/capabilities`, `/v1/models`, and
//!   static Studio assets responsive.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use oa::audio::{decode_memory_on, encode_wav_f32};
use oa::crypto::shake256;
use oa::{DeviceSelection, Error, Result, Runtime};
use serde_json::{Map, Value, json};

use crate::denoise::DenoiseSession;
use crate::ml::nn::{AlmConfig, RATE};
use crate::ml::train;
use crate::runtime_root::{self, ResolvedModel};
use crate::spectrogram::{self, SpectrogramScale};
use crate::updater;

/// Wire protocol identifier advertised by `GET /v1/capabilities`.
pub const PROTOCOL_VERSION: &str = "alm.v1";

/// Default loopback port for `alm serve`.
pub const DEFAULT_PORT: u16 = 4821;

/// Maximum upload size for `POST /v1/audio/denoise` (100 MiB).
pub const MAX_DENOISE_BYTES: usize = 100 * 1024 * 1024;

/// Maximum accepted recording duration for `POST /v1/audio/denoise` (10 minutes,
/// matching [`spectrogram::MAX_DURATION_SECONDS`]).
pub const MAX_DENOISE_SECONDS: usize = spectrogram::MAX_DURATION_SECONDS;

/// Maximum upload size for `POST /v1/audio/spectrogram` (10 min 48 kHz FP32 WAV + margin).
pub const MAX_SPECTROGRAM_BYTES: usize = spectrogram::MAX_SAMPLES * 4 + 4096;

/// Upper bound enforced by the HTTP body reader before per-route size checks.
pub const MAX_REQUEST_BODY_BYTES: usize = if MAX_DENOISE_BYTES > MAX_SPECTROGRAM_BYTES {
	MAX_DENOISE_BYTES
} else {
	MAX_SPECTROGRAM_BYTES
};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 32;
const IO_TIMEOUT: Duration = Duration::from_secs(120);

/// Configuration for [`run`].
#[derive(Clone, Debug)]
pub struct ServeConfig {
	pub port: u16,
	pub device: usize,
	pub model_path: String,
	pub model_config: String,
	pub static_dir: Option<PathBuf>,
	pub allowed_origins: Vec<String>,
	pub auth_token: Option<String>,
	pub require_auth: bool,
	pub open_browser: bool,
	pub runtime_root: PathBuf,
	pub repo_root: Option<PathBuf>,
}

impl ServeConfig {
	pub fn new(runtime_root: PathBuf, repo_root: Option<PathBuf>) -> Self {
		Self {
			port: DEFAULT_PORT,
			device: 0,
			model_path: String::new(),
			model_config: String::new(),
			static_dir: None,
			allowed_origins: Vec::new(),
			auth_token: None,
			require_auth: true,
			open_browser: false,
			runtime_root,
			repo_root,
		}
	}
}

/// Summary of one Vulkan device reported by `GET /v1/capabilities`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSummaryJson {
	pub index: usize,
	pub name: String,
	pub api_version: String,
}

/// Snapshot of runtime + model readiness reported by `GET /v1/capabilities`.
#[derive(Clone, Debug)]
pub struct BackendCapabilities {
	pub backend_available: bool,
	pub backend_error: Option<String>,
	pub device_index: usize,
	pub device_name: Option<String>,
	pub devices: Vec<DeviceSummaryJson>,
	pub denoise_ready: bool,
	pub denoise_model: Option<String>,
	pub denoise_version: Option<String>,
	pub denoise_source: Option<String>,
	pub denoise_rate: u32,
	pub denoise_error: Option<String>,
	pub stt_ready: bool,
	pub stt_model: Option<String>,
}

/// Output of one warm GPU denoise call.
#[derive(Clone, Debug)]
pub struct DenoiseOutput {
	pub wav: Vec<u8>,
	pub samples: usize,
	pub sample_rate: u32,
	pub elapsed_ms: u64,
}

/// Structured HTTP error produced by inference backends or request validation.
#[derive(Clone, Debug)]
pub struct ServiceError {
	pub status: u16,
	pub code: &'static str,
	pub message: String,
}

impl ServiceError {
	pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
		Self {
			status,
			code,
			message: message.into(),
		}
	}
}

/// Abstract inference engine backing the HTTP dispatcher (GPU worker in prod,
/// deterministic stub in host unit tests).
pub trait InferenceBackend: Send + Sync {
	fn capabilities(&self) -> BackendCapabilities;
	fn denoise(&self, audio: &[u8]) -> std::result::Result<DenoiseOutput, ServiceError>;
	fn spectrogram(
		&self,
		audio: &[u8],
		scale: SpectrogramScale,
	) -> std::result::Result<Vec<u8>, ServiceError>;
}

enum WorkerCommand {
	Denoise {
		audio: Vec<u8>,
		reply: mpsc::Sender<std::result::Result<DenoiseOutput, ServiceError>>,
	},
	Spectrogram {
		audio: Vec<u8>,
		scale: SpectrogramScale,
		reply: mpsc::Sender<std::result::Result<Vec<u8>, ServiceError>>,
	},
}

/// Persistent GPU worker holding one warm OA `Runtime` and optional loaded
/// `DenoiseSession` on its dedicated thread-affine worker thread.
pub struct WarmGpuBackend {
	capabilities: BackendCapabilities,
	tx: Option<mpsc::Sender<WorkerCommand>>,
}

impl WarmGpuBackend {
	pub fn start(config: &ServeConfig) -> Self {
		let devices: Vec<DeviceSummaryJson> = match Runtime::available_devices() {
			Ok(list) => list
				.into_iter()
				.map(|d| DeviceSummaryJson {
					index: d.index(),
					name: d.name().to_string(),
					api_version: d.api_version().to_string(),
				})
				.collect(),
			Err(err) => {
				return Self {
					capabilities: BackendCapabilities {
						backend_available: false,
						backend_error: Some(format!("Vulkan unavailable: {err}")),
						device_index: config.device,
						device_name: None,
						devices: Vec::new(),
						denoise_ready: false,
						denoise_model: None,
						denoise_version: None,
						denoise_source: None,
						denoise_rate: RATE,
						denoise_error: Some(format!("Vulkan unavailable: {err}")),
						stt_ready: false,
						stt_model: None,
					},
					tx: None,
				};
			}
		};

		let device_name = devices
			.iter()
			.find(|d| d.index == config.device)
			.map(|d| d.name.clone());

		let resolved = runtime_root::resolve_model(
			"denoise",
			&config.model_path,
			&config.model_config,
			&config.runtime_root,
			config.repo_root.as_deref(),
		);

		let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
		let (init_tx, init_rx) = mpsc::channel::<BackendCapabilities>();
		let device = config.device;
		let devices_clone = devices.clone();
		let device_name_clone = device_name.clone();

		std::thread::Builder::new()
			.name("alm-gpu-worker".to_string())
			.spawn(move || {
				run_gpu_worker(
					device,
					device_name_clone,
					devices_clone,
					resolved,
					init_tx,
					cmd_rx,
				);
			})
			.expect("spawn alm-gpu-worker thread");

		match init_rx.recv() {
			Ok(capabilities) => {
				let tx = capabilities.backend_available.then_some(cmd_tx);
				Self { capabilities, tx }
			}
			Err(_) => Self {
				capabilities: BackendCapabilities {
					backend_available: false,
					backend_error: Some("GPU worker exited during initialization".to_string()),
					device_index: config.device,
					device_name,
					devices,
					denoise_ready: false,
					denoise_model: None,
					denoise_version: None,
					denoise_source: None,
					denoise_rate: RATE,
					denoise_error: Some("GPU worker exited during initialization".to_string()),
					stt_ready: false,
					stt_model: None,
				},
				tx: None,
			},
		}
	}
}

fn run_gpu_worker(
	device: usize,
	device_name: Option<String>,
	devices: Vec<DeviceSummaryJson>,
	resolved: Result<ResolvedModel>,
	init_tx: mpsc::Sender<BackendCapabilities>,
	cmd_rx: mpsc::Receiver<WorkerCommand>,
) {
	let runtime = match Runtime::builder()
		.devices(DeviceSelection::Index(device))
		.build()
	{
		Ok(rt) => rt,
		Err(err) => {
			let _ = init_tx.send(BackendCapabilities {
				backend_available: false,
				backend_error: Some(format!("OA runtime init failed on device {device}: {err}")),
				device_index: device,
				device_name,
				devices,
				denoise_ready: false,
				denoise_model: None,
				denoise_version: None,
				denoise_source: None,
				denoise_rate: RATE,
				denoise_error: Some(format!("OA runtime unavailable: {err}")),
				stt_ready: false,
				stt_model: None,
			});
			return;
		}
	};

	let mut session: Option<DenoiseSession> = None;
	let mut standalone_runtime: Option<Runtime> = None;
	let mut denoise_model = None;
	let mut denoise_version = None;
	let mut denoise_source = None;
	let mut denoise_error = None;

	match resolved {
		Ok(model_info) => {
			let cfg_res = match &model_info.config_path {
				Some(path) => train::load_model_config(path).map_err(|e| e.to_string()),
				None => Ok(AlmConfig::default()),
			};
			match cfg_res {
				Ok(model_cfg) => {
					match DenoiseSession::from_runtime(runtime, &model_info.weights_path, &model_cfg) {
						Ok(loaded) => {
							denoise_model = Some(
								model_info
									.manifest
									.as_ref()
									.filter(|m| !m.name.is_empty())
									.map(|m| m.name.clone())
									.unwrap_or(model_info.stem),
							);
							denoise_version = Some(model_info.version);
							denoise_source = Some(model_info.source.as_str().to_string());
							session = Some(loaded);
						}
						Err(err) => {
							denoise_error = Some(format!(
								"failed to load denoise model {}: {err}",
								model_info.weights_path.display()
							));
							standalone_runtime = Runtime::builder()
								.devices(DeviceSelection::Index(device))
								.build()
								.ok();
						}
					}
				}
				Err(err) => {
					denoise_error = Some(format!("invalid model config: {err}"));
					standalone_runtime = Some(runtime);
				}
			}
		}
		Err(err) => {
			denoise_error = Some(err.to_string());
			standalone_runtime = Some(runtime);
		}
	}

	let denoise_rate = session.as_ref().map_or(RATE, DenoiseSession::sample_rate);
	let capabilities = BackendCapabilities {
		backend_available: session.is_some() || standalone_runtime.is_some(),
		backend_error: None,
		device_index: device,
		device_name,
		devices,
		denoise_ready: session.is_some(),
		denoise_model,
		denoise_version,
		denoise_source,
		denoise_rate,
		denoise_error,
		stt_ready: false,
		stt_model: None,
	};
	let _ = init_tx.send(capabilities);

	while let Ok(command) = cmd_rx.recv() {
		match command {
			WorkerCommand::Denoise { audio, reply } => {
				let res = match &session {
					Some(loaded) => {
						let started = Instant::now();
						denoise_with_duration_limit(loaded, &audio, MAX_DENOISE_SECONDS, started)
					}
					None => Err(ServiceError::new(
						503,
						"model_missing",
						"No denoise model is loaded on this server.",
					)),
				};
				let _ = reply.send(res);
			}
			WorkerCommand::Spectrogram {
				audio,
				scale,
				reply,
			} => {
				let rt = session
					.as_ref()
					.map(DenoiseSession::runtime)
					.or(standalone_runtime.as_ref());
				let res = match rt {
					Some(runtime) => spectrogram::render_png_bytes_on(runtime, &audio, scale)
						.map_err(|err| classify_oa_error(&err)),
					None => Err(ServiceError::new(
						503,
						"backend_unavailable",
						"The local OA Vulkan runtime is unavailable.",
					)),
				};
				let _ = reply.send(res);
			}
		}
	}
}

fn denoise_with_duration_limit(
	loaded: &DenoiseSession,
	audio: &[u8],
	max_seconds: usize,
	started: Instant,
) -> std::result::Result<DenoiseOutput, ServiceError> {
	let decoded = decode_memory_on(loaded.runtime(), audio).map_err(|err| classify_oa_error(&err))?;
	let sample_rate = decoded.sample_rate();
	if decoded.samples() == 0 {
		return Err(ServiceError::new(
			400,
			"invalid_input",
			"Decoded audio is empty.",
		));
	}
	let max_samples = (sample_rate as usize).saturating_mul(max_seconds);
	if decoded.samples() > max_samples {
		return Err(ServiceError::new(
			413,
			"payload_too_large",
			format!(
				"Audio recordings accept up to {} minutes long.",
				max_seconds / 60
			),
		));
	}
	let enhanced = loaded
		.denoise_audio(&decoded)
		.map_err(|err| classify_oa_error(&err))?;
	let samples = enhanced.samples();
	let out_rate = enhanced.sample_rate();
	let wav = encode_wav_f32(&enhanced).map_err(|err| classify_oa_error(&err))?;
	Ok(DenoiseOutput {
		wav,
		samples,
		sample_rate: out_rate,
		elapsed_ms: started.elapsed().as_millis() as u64,
	})
}

fn classify_oa_error(err: &Error) -> ServiceError {
	let msg = err.to_string();
	let lower = msg.to_ascii_lowercase();
	if lower.contains("out of memory") || lower.contains("resource_exhausted") {
		ServiceError::new(507, "oom", msg)
	} else if lower.contains("invalid")
		|| lower.contains("unsupported")
		|| lower.contains("malformed")
	{
		ServiceError::new(400, "invalid_input", msg)
	} else {
		ServiceError::new(500, "internal_failure", msg)
	}
}

impl InferenceBackend for WarmGpuBackend {
	fn capabilities(&self) -> BackendCapabilities {
		self.capabilities.clone()
	}

	fn denoise(&self, audio: &[u8]) -> std::result::Result<DenoiseOutput, ServiceError> {
		let Some(tx) = &self.tx else {
			return Err(ServiceError::new(
				503,
				"backend_unavailable",
				self
					.capabilities
					.backend_error
					.clone()
					.unwrap_or_else(|| "The local OA runtime is unavailable.".to_string()),
			));
		};
		let (reply_tx, reply_rx) = mpsc::channel();
		tx.send(WorkerCommand::Denoise {
			audio: audio.to_vec(),
			reply: reply_tx,
		})
		.map_err(|_| ServiceError::new(503, "backend_unavailable", "GPU worker is offline."))?;
		reply_rx
			.recv()
			.map_err(|_| ServiceError::new(500, "internal_failure", "GPU worker dropped request."))?
	}

	fn spectrogram(
		&self,
		audio: &[u8],
		scale: SpectrogramScale,
	) -> std::result::Result<Vec<u8>, ServiceError> {
		let Some(tx) = &self.tx else {
			return Err(ServiceError::new(
				503,
				"backend_unavailable",
				self
					.capabilities
					.backend_error
					.clone()
					.unwrap_or_else(|| "The local OA runtime is unavailable.".to_string()),
			));
		};
		let (reply_tx, reply_rx) = mpsc::channel();
		tx.send(WorkerCommand::Spectrogram {
			audio: audio.to_vec(),
			scale,
			reply: reply_tx,
		})
		.map_err(|_| ServiceError::new(503, "backend_unavailable", "GPU worker is offline."))?;
		reply_rx
			.recv()
			.map_err(|_| ServiceError::new(500, "internal_failure", "GPU worker dropped request."))?
	}
}

/// Parsed HTTP/1.1 request passed into [`ServerState::dispatch`].
#[derive(Clone, Debug)]
pub struct HttpRequest {
	pub method: String,
	pub target: String,
	pub headers: HashMap<String, String>,
	pub body: Vec<u8>,
}

/// Serialized HTTP/1.1 response emitted by [`ServerState::dispatch`].
#[derive(Clone, Debug)]
pub struct HttpResponse {
	pub status: u16,
	pub reason: &'static str,
	pub content_type: &'static str,
	pub extra_headers: Vec<(String, String)>,
	pub body: Vec<u8>,
}

impl HttpResponse {
	fn json(status: u16, value: &Value) -> Self {
		let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
		Self {
			status,
			reason: status_reason(status),
			content_type: "application/json; charset=utf-8",
			extra_headers: vec![("Cache-Control".to_string(), "no-store".to_string())],
			body,
		}
	}

	fn error(status: u16, code: &str, message: impl Into<String>) -> Self {
		Self::json(
			status,
			&json!({
				"error": message.into(),
				"code": code,
			}),
		)
	}
}

/// Shared read-only server configuration and backend handle used by all
/// connection threads and host unit tests.
pub struct ServerState {
	pub bound_port: u16,
	pub auth_token: String,
	pub require_auth: bool,
	pub allowed_origins: Vec<String>,
	pub static_dir: Option<PathBuf>,
	pub runtime_root: PathBuf,
	pub repo_root: Option<PathBuf>,
	pub backend: Arc<dyn InferenceBackend>,
	pub shutdown: Arc<AtomicBool>,
	pub wake_on_stop: bool,
}

impl ServerState {
	/// Handle one parsed HTTP request enforcing localhost security invariants.
	pub fn dispatch(&self, req: &HttpRequest) -> HttpResponse {
		let Some(host) = req.headers.get("host") else {
			return HttpResponse::error(400, "invalid_host", "Missing Host header.");
		};
		if !is_valid_loopback_host(host, self.bound_port) {
			return HttpResponse::error(403, "invalid_host", "Rejected non-loopback Host header.");
		}

		let origin = req.headers.get("origin").map(String::as_str);
		let allowed_origin = match origin {
			None => None,
			Some(o) if is_allowed_origin(o, self.bound_port, &self.allowed_origins) => Some(o),
			Some(_) => {
				return HttpResponse::error(
					403,
					"origin_denied",
					"Cross-origin request denied by loopback policy.",
				);
			}
		};

		let (path, query) = split_target(&req.target);

		if req.method == "OPTIONS" {
			let mut resp = HttpResponse {
				status: 204,
				reason: "No Content",
				content_type: "text/plain; charset=utf-8",
				extra_headers: vec![
					(
						"Access-Control-Allow-Methods".to_string(),
						"GET, POST, HEAD, OPTIONS".to_string(),
					),
					(
						"Access-Control-Allow-Headers".to_string(),
						"Authorization, Content-Type".to_string(),
					),
					("Access-Control-Max-Age".to_string(), "600".to_string()),
				],
				body: Vec::new(),
			};
			attach_cors(&mut resp, allowed_origin);
			return resp;
		}

		let mut resp = match (req.method.as_str(), path) {
			("GET", "/healthz") => HttpResponse::json(200, &json!({ "status": "ok" })),
			("GET", "/v1/capabilities") => self.handle_capabilities(),
			("GET", "/v1/models") => self.handle_models(),
			("GET", "/v1/updates") => self.handle_updates(),
			("POST", "/v1/audio/denoise") => self.handle_denoise(req),
			("POST", "/v1/audio/spectrogram") => self.handle_spectrogram(req, query),
			("POST", "/v1/audio/transcriptions") => self.handle_transcriptions(req),
			("POST", "/v1/control/stop") => self.handle_control_stop(req),
			("POST", "/v1/control/update") => self.handle_control_update(req),
			("POST", "/v1/control/rollback") => self.handle_control_rollback(req),
			("GET", "/v1/control/logs") => self.handle_control_logs(req),
			("GET" | "HEAD", _) if self.static_dir.is_some() => {
				self.handle_static(path, req.method == "HEAD")
			}
			_ => HttpResponse::error(
				404,
				"not_found",
				format!("No route for {} {path}", req.method),
			),
		};

		attach_cors(&mut resp, allowed_origin);
		resp
	}

	fn check_auth(&self, req: &HttpRequest) -> std::result::Result<(), HttpResponse> {
		if !self.require_auth {
			return Ok(());
		}
		let Some(header) = req.headers.get("authorization") else {
			return Err(HttpResponse::error(
				401,
				"unauthorized",
				"Missing Authorization: Bearer token.",
			));
		};
		let Some(provided) = header.strip_prefix("Bearer ") else {
			return Err(HttpResponse::error(
				401,
				"unauthorized",
				"Expected Authorization: Bearer <token>.",
			));
		};
		if !constant_time_eq(provided.as_bytes(), self.auth_token.as_bytes()) {
			return Err(HttpResponse::error(
				401,
				"unauthorized",
				"Invalid bearer token.",
			));
		}
		Ok(())
	}

	fn handle_capabilities(&self) -> HttpResponse {
		let caps = self.backend.capabilities();
		let devices: Vec<Value> = caps
			.devices
			.iter()
			.map(|d| {
				json!({
					"index": d.index,
					"name": d.name,
					"apiVersion": d.api_version,
				})
			})
			.collect();
		let mut denoise_obj = Map::new();
		denoise_obj.insert("ready".to_string(), Value::Bool(caps.denoise_ready));
		denoise_obj.insert(
			"model".to_string(),
			caps.denoise_model.map(Value::String).unwrap_or(Value::Null),
		);
		denoise_obj.insert(
			"version".to_string(),
			caps
				.denoise_version
				.map(Value::String)
				.unwrap_or(Value::Null),
		);
		denoise_obj.insert(
			"source".to_string(),
			caps
				.denoise_source
				.map(Value::String)
				.unwrap_or(Value::Null),
		);
		denoise_obj.insert("rate".to_string(), Value::Number(caps.denoise_rate.into()));
		if let Some(err) = caps.denoise_error {
			denoise_obj.insert("error".to_string(), Value::String(err));
		}

		let body = json!({
			"protocol": PROTOCOL_VERSION,
			"version": env!("CARGO_PKG_VERSION"),
			"locality": "desktop-local",
			"runtimeRoot": self.runtime_root.to_string_lossy(),
			"authRequired": self.require_auth,
			"controlEnabled": true,
			"ready": caps.backend_available && caps.denoise_ready,
			"backend": {
				"available": caps.backend_available,
				"deviceIndex": caps.device_index,
				"deviceName": caps.device_name,
				"devices": devices,
				"error": caps.backend_error,
			},
			"denoise": Value::Object(denoise_obj),
			"stt": {
				"ready": caps.stt_ready,
				"model": caps.stt_model,
			},
			"limits": {
				"maxDenoiseBytes": MAX_DENOISE_BYTES,
				"maxDenoiseSeconds": MAX_DENOISE_SECONDS,
				"maxSpectrogramBytes": MAX_SPECTROGRAM_BYTES,
				"maxSpectrogramSeconds": spectrogram::MAX_DURATION_SECONDS,
			}
		});
		HttpResponse::json(200, &body)
	}

	fn handle_updates(&self) -> HttpResponse {
		let status = updater::check_update_status(&self.runtime_root, env!("CARGO_PKG_VERSION"), None);
		HttpResponse::json(200, &status.to_json())
	}

	fn handle_models(&self) -> HttpResponse {
		match runtime_root::list_installed_models(&self.runtime_root, self.repo_root.as_deref()) {
			Ok(models) => {
				let items: Vec<Value> = models.iter().map(runtime_root::model_to_json).collect();
				HttpResponse::json(
					200,
					&json!({
						"runtimeRoot": self.runtime_root.to_string_lossy(),
						"models": items,
					}),
				)
			}
			Err(err) => HttpResponse::error(500, "internal_failure", err.to_string()),
		}
	}

	fn handle_denoise(&self, req: &HttpRequest) -> HttpResponse {
		if let Err(resp) = self.check_auth(req) {
			return resp;
		}
		if req.body.is_empty() {
			return HttpResponse::error(400, "invalid_input", "Empty audio payload.");
		}
		if req.body.len() > MAX_DENOISE_BYTES {
			return HttpResponse::error(413, "payload_too_large", "Audio payload exceeds 100 MB.");
		}
		if !sniff_audio_container(&req.body) {
			return HttpResponse::error(
				415,
				"unsupported_format",
				"Payload does not match a supported audio container (WAV, FLAC, OGG, MP3).",
			);
		}
		match self.backend.denoise(&req.body) {
			Ok(out) => {
				let duration_secs = out.samples as f64 / f64::from(out.sample_rate.max(1));
				let rtf = if duration_secs > 0.0 {
					(out.elapsed_ms as f64 / 1000.0) / duration_secs
				} else {
					0.0
				};
				HttpResponse {
					status: 200,
					reason: "OK",
					content_type: "audio/wav",
					extra_headers: vec![
						("Cache-Control".to_string(), "no-store".to_string()),
						("X-ALM-Duration-Ms".to_string(), out.elapsed_ms.to_string()),
						("X-ALM-RTF".to_string(), format!("{rtf:.4}")),
						("X-ALM-Samples".to_string(), out.samples.to_string()),
						("X-ALM-Sample-Rate".to_string(), out.sample_rate.to_string()),
						(
							"Access-Control-Expose-Headers".to_string(),
							"X-ALM-Duration-Ms, X-ALM-RTF, X-ALM-Samples, X-ALM-Sample-Rate".to_string(),
						),
					],
					body: out.wav,
				}
			}
			Err(err) => HttpResponse::error(err.status, err.code, err.message),
		}
	}

	fn handle_spectrogram(&self, req: &HttpRequest, query: &str) -> HttpResponse {
		if let Err(resp) = self.check_auth(req) {
			return resp;
		}
		let scale_str = query_param(query, "scale").unwrap_or("");
		let scale = match SpectrogramScale::parse(scale_str) {
			Ok(s) => s,
			Err(_) => {
				return HttpResponse::error(
					400,
					"invalid_input",
					"Query parameter `scale` must be `linear` or `mel`.",
				);
			}
		};
		if req.body.is_empty() {
			return HttpResponse::error(400, "invalid_input", "Empty audio payload.");
		}
		if req.body.len() > MAX_SPECTROGRAM_BYTES {
			return HttpResponse::error(
				413,
				"payload_too_large",
				"Spectrograms accept audio up to 10 minutes long.",
			);
		}
		if !sniff_audio_container(&req.body) {
			return HttpResponse::error(
				415,
				"unsupported_format",
				"Payload does not match a supported audio container.",
			);
		}
		match self.backend.spectrogram(&req.body, scale) {
			Ok(png) => HttpResponse {
				status: 200,
				reason: "OK",
				content_type: "image/png",
				extra_headers: vec![("Cache-Control".to_string(), "no-store".to_string())],
				body: png,
			},
			Err(err) => HttpResponse::error(err.status, err.code, err.message),
		}
	}

	fn handle_transcriptions(&self, req: &HttpRequest) -> HttpResponse {
		if let Err(resp) = self.check_auth(req) {
			return resp;
		}
		HttpResponse::error(
			503,
			"model_missing",
			"STT transcription is not enabled until a qualified alm_4m_stt model is installed.",
		)
	}

	fn handle_control_stop(&self, req: &HttpRequest) -> HttpResponse {
		if let Err(resp) = self.check_auth(req) {
			return resp;
		}
		self.shutdown.store(true, Ordering::SeqCst);
		if self.wake_on_stop && self.bound_port != 0 {
			let port = self.bound_port;
			let _ = std::thread::Builder::new()
				.name("alm-shutdown-wake".to_string())
				.spawn(move || {
					std::thread::sleep(Duration::from_millis(40));
					let _ = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port)));
				});
		}
		HttpResponse::json(
			200,
			&json!({
				"status": "stopping",
				"message": "Local ALM server is stopping.",
			}),
		)
	}

	fn handle_control_update(&self, req: &HttpRequest) -> HttpResponse {
		if let Err(resp) = self.check_auth(req) {
			return resp;
		}
		match updater::update_from_github(&self.runtime_root, env!("CARGO_PKG_VERSION"), None) {
			Ok(report) => HttpResponse::json(200, &updater::update_apply_report_to_json(&report)),
			Err(err) => HttpResponse::error(502, "update_failed", err.to_string()),
		}
	}

	fn handle_control_rollback(&self, req: &HttpRequest) -> HttpResponse {
		if let Err(resp) = self.check_auth(req) {
			return resp;
		}
		match updater::rollback(&self.runtime_root) {
			Ok(report) => {
				let mut body = updater::rollback_report_to_json(&report);
				if let Some(obj) = body.as_object_mut() {
					obj.insert(
						"status".to_string(),
						Value::String("rolled_back".to_string()),
					);
					obj.insert("restartRequired".to_string(), Value::Bool(true));
					obj.insert(
						"message".to_string(),
						Value::String(format!(
							"Restored ALM {}. Restart ALM to run the restored version.",
							report
								.restored_runtime_version
								.as_deref()
								.unwrap_or("previous")
						)),
					);
				}
				HttpResponse::json(200, &body)
			}
			Err(err) => HttpResponse::error(409, "rollback_failed", err.to_string()),
		}
	}

	fn handle_control_logs(&self, req: &HttpRequest) -> HttpResponse {
		if let Err(resp) = self.check_auth(req) {
			return resp;
		}
		let log_path = self.runtime_root.join("serve.log");
		let mut lines: Vec<String> = Vec::new();
		if let Ok(raw) = std::fs::read(&log_path) {
			let slice = if raw.len() > 24 * 1024 {
				&raw[raw.len() - 24 * 1024..]
			} else {
				&raw[..]
			};
			let text = String::from_utf8_lossy(slice);
			let collected: Vec<String> = text
				.lines()
				.filter(|line| !line.trim().is_empty())
				.map(ToOwned::to_owned)
				.collect();
			let start = collected.len().saturating_sub(150);
			lines.extend(collected.into_iter().skip(start));
		}
		if lines.is_empty() {
			let caps = self.backend.capabilities();
			lines.push(format!(
				"alm serve: listening on http://127.0.0.1:{} (protocol {PROTOCOL_VERSION})",
				self.bound_port
			));
			lines.push(format!(
				"alm serve: runtime root {}",
				self.runtime_root.display()
			));
			lines.push(format!(
				"alm serve: device [{}] {} | denoise {} ({} Hz)",
				caps.device_index,
				caps.device_name.as_deref().unwrap_or("unavailable"),
				caps.denoise_model.as_deref().unwrap_or("unavailable"),
				caps.denoise_rate
			));
		}
		HttpResponse::json(
			200,
			&json!({
				"logPath": log_path.display().to_string(),
				"lines": lines,
			}),
		)
	}

	fn handle_static(&self, raw_path: &str, head_only: bool) -> HttpResponse {
		let Some(root) = &self.static_dir else {
			return HttpResponse::error(404, "not_found", "Static UI is not configured.");
		};
		let Some(asset) = resolve_static_asset(root, raw_path) else {
			return HttpResponse::error(404, "not_found", "Asset not found.");
		};
		let Ok(mut bytes) = std::fs::read(&asset) else {
			return HttpResponse::error(404, "not_found", "Asset could not be read.");
		};
		let content_type = mime_for_path(&asset);
		if content_type.starts_with("text/html")
			&& self.require_auth
			&& let Ok(html) = String::from_utf8(bytes.clone())
		{
			bytes = inject_meta_token(&html, &self.auth_token).into_bytes();
		}
		let len = bytes.len();
		HttpResponse {
			status: 200,
			reason: "OK",
			content_type,
			extra_headers: vec![
				("X-Content-Type-Options".to_string(), "nosniff".to_string()),
				("Content-Length".to_string(), len.to_string()),
			],
			body: if head_only { Vec::new() } else { bytes },
		}
	}
}

/// Start the blocking loopback `alm serve` HTTP server.
pub fn run(config: &ServeConfig) -> std::result::Result<(), Box<dyn std::error::Error>> {
	let addr = SocketAddr::from(([127, 0, 0, 1], config.port));
	let listener =
		TcpListener::bind(addr).map_err(|e| format!("alm serve: failed to bind {addr}: {e}"))?;
	let bound_port = listener.local_addr()?.port();

	let auth_token = config
		.auth_token
		.clone()
		.unwrap_or_else(generate_bearer_token);
	let static_dir = config
		.static_dir
		.clone()
		.or_else(|| auto_detect_static_dir(&config.runtime_root, config.repo_root.as_deref()));

	let backend: Arc<dyn InferenceBackend> = Arc::new(WarmGpuBackend::start(config));
	let caps = backend.capabilities();
	let shutdown = Arc::new(AtomicBool::new(false));

	let state = Arc::new(ServerState {
		bound_port,
		auth_token: auth_token.clone(),
		require_auth: config.require_auth,
		allowed_origins: config.allowed_origins.clone(),
		static_dir: static_dir.clone(),
		runtime_root: config.runtime_root.clone(),
		repo_root: config.repo_root.clone(),
		backend,
		shutdown: Arc::clone(&shutdown),
		wake_on_stop: true,
	});

	let url = format!("http://127.0.0.1:{bound_port}");
	println!("alm serve: listening on {url} (protocol {PROTOCOL_VERSION})");
	println!(
		"alm serve: runtime root {} | device [{}] {} | denoise {} ({} Hz)",
		config.runtime_root.display(),
		caps.device_index,
		caps.device_name.as_deref().unwrap_or("unavailable"),
		caps.denoise_model.as_deref().unwrap_or("unavailable"),
		caps.denoise_rate
	);
	if let Some(dir) = &static_dir {
		println!("alm serve: Studio UI from {}", dir.display());
	}
	if config.require_auth {
		println!("alm serve: bearer auth enabled (Authorization: Bearer {auth_token})");
	}

	if config.open_browser
		&& let Err(err) = open_url_in_browser(&url)
	{
		eprintln!("alm serve: could not open browser automatically: {err}");
	}

	let active_conns = Arc::new(AtomicUsize::new(0));
	for incoming in listener.incoming() {
		if shutdown.load(Ordering::SeqCst) {
			println!("alm serve: shutting down gracefully");
			break;
		}
		let Ok(stream) = incoming else {
			continue;
		};
		if shutdown.load(Ordering::SeqCst) {
			println!("alm serve: shutting down gracefully");
			break;
		}
		if active_conns.load(Ordering::Relaxed) >= MAX_CONCURRENT_CONNECTIONS {
			let _ = write_response(
				&mut BufReader::new(stream).into_inner(),
				&HttpResponse::error(503, "busy", "Too many concurrent connections."),
			);
			continue;
		}
		active_conns.fetch_add(1, Ordering::Relaxed);
		let state = Arc::clone(&state);
		let counter = Arc::clone(&active_conns);
		std::thread::spawn(move || {
			let _ = handle_connection(stream, &state);
			counter.fetch_sub(1, Ordering::Relaxed);
		});
	}
	Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> std::io::Result<()> {
	let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
	let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

	let request = match read_http_request(&mut stream) {
		Ok(Some(req)) => req,
		Ok(None) => return Ok(()),
		Err(resp) => {
			write_response(&mut stream, &resp)?;
			return Ok(());
		}
	};
	let response = state.dispatch(&request);
	write_response(&mut stream, &response)
}

fn read_http_request(
	stream: &mut TcpStream,
) -> std::result::Result<Option<HttpRequest>, HttpResponse> {
	let mut reader = BufReader::new(stream.try_clone().map_err(|e| {
		HttpResponse::error(500, "internal_failure", format!("socket clone failed: {e}"))
	})?);

	let mut request_line = String::new();
	let n = reader
		.read_line(&mut request_line)
		.map_err(|_| HttpResponse::error(408, "timeout", "Timed out reading HTTP request line."))?;
	if n == 0 {
		return Ok(None);
	}
	let mut parts = request_line
		.trim_end_matches(['\r', '\n'])
		.split_whitespace();
	let Some(method) = parts.next() else {
		return Err(HttpResponse::error(
			400,
			"invalid_request",
			"Malformed HTTP request line.",
		));
	};
	let Some(target) = parts.next() else {
		return Err(HttpResponse::error(
			400,
			"invalid_request",
			"Missing request target.",
		));
	};
	let Some(version) = parts.next() else {
		return Err(HttpResponse::error(
			400,
			"invalid_request",
			"Missing HTTP version.",
		));
	};
	if !version.starts_with("HTTP/1.") {
		return Err(HttpResponse::error(
			505,
			"unsupported_version",
			"Expected HTTP/1.x.",
		));
	}

	let mut headers = HashMap::new();
	let mut header_bytes = request_line.len();
	loop {
		let mut line = String::new();
		let read = reader
			.read_line(&mut line)
			.map_err(|_| HttpResponse::error(408, "timeout", "Timed out reading HTTP headers."))?;
		if read == 0 {
			break;
		}
		header_bytes += read;
		if header_bytes > MAX_HEADER_BYTES {
			return Err(HttpResponse::error(
				431,
				"headers_too_large",
				"HTTP headers too large.",
			));
		}
		let trimmed = line.trim_end_matches(['\r', '\n']);
		if trimmed.is_empty() {
			break;
		}
		if let Some((name, value)) = trimmed.split_once(':') {
			headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
		}
	}

	if headers
		.get("expect")
		.is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
	{
		let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
		let _ = stream.flush();
	}

	let content_length = match headers.get("content-length") {
		None => 0usize,
		Some(raw) => raw
			.parse::<usize>()
			.map_err(|_| HttpResponse::error(400, "invalid_request", "Invalid Content-Length header."))?,
	};
	if content_length > MAX_REQUEST_BODY_BYTES {
		return Err(HttpResponse::error(
			413,
			"payload_too_large",
			"Request body exceeds maximum upload limit.",
		));
	}
	let mut body = vec![0u8; content_length];
	if content_length > 0 {
		reader
			.read_exact(&mut body)
			.map_err(|_| HttpResponse::error(400, "invalid_request", "Incomplete HTTP request body."))?;
	}

	Ok(Some(HttpRequest {
		method: method.to_string(),
		target: target.to_string(),
		headers,
		body,
	}))
}

fn write_response(stream: &mut TcpStream, resp: &HttpResponse) -> std::io::Result<()> {
	let has_content_length = resp
		.extra_headers
		.iter()
		.any(|(k, _)| k.eq_ignore_ascii_case("content-length"));
	let mut head = format!(
		"HTTP/1.1 {} {}\r\nContent-Type: {}\r\nConnection: close\r\n",
		resp.status, resp.reason, resp.content_type
	);
	if !has_content_length {
		head.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
	}
	for (k, v) in &resp.extra_headers {
		head.push_str(&format!("{k}: {v}\r\n"));
	}
	head.push_str("\r\n");
	stream.write_all(head.as_bytes())?;
	if !resp.body.is_empty() {
		stream.write_all(&resp.body)?;
	}
	stream.flush()
}

/// Validate that `Host` strictly names loopback on `bound_port` (DNS-rebinding guard).
pub fn is_valid_loopback_host(host: &str, bound_port: u16) -> bool {
	let host = host.trim();
	let port_str = bound_port.to_string();
	if let Some((name, port)) = host.rsplit_once(':') {
		let is_loopback = matches!(name, "127.0.0.1" | "localhost" | "[::1]");
		is_loopback && port == port_str
	} else {
		bound_port == 80 && matches!(host, "127.0.0.1" | "localhost" | "[::1]")
	}
}

/// Default-deny cross-origin validation: allows only exact same-port loopback or
/// explicitly configured origins (never wildcard `*`).
pub fn is_allowed_origin(origin: &str, bound_port: u16, extra_allowed: &[String]) -> bool {
	let origin = origin.trim();
	if origin.is_empty() || origin == "*" || origin == "null" {
		return false;
	}
	let same_ip = format!("http://127.0.0.1:{bound_port}");
	let same_local = format!("http://localhost:{bound_port}");
	origin == same_ip || origin == same_local || extra_allowed.iter().any(|allowed| allowed == origin)
}

/// Sniff container magic bytes instead of trusting file extensions or `Content-Type`.
///
/// Accepts WAV (`RIFF....WAVE`), FLAC (`fLaC`), OGG (`OggS`), MP3 (`ID3` or
/// MPEG frame sync), and MP4/M4A (`....ftyp`).
pub fn sniff_audio_container(bytes: &[u8]) -> bool {
	if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
		return true;
	}
	if bytes.len() >= 4 && (&bytes[0..4] == b"fLaC" || &bytes[0..4] == b"OggS") {
		return true;
	}
	if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
		return true;
	}
	if bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0 {
		return true;
	}
	if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
		return true;
	}
	false
}

/// Safely resolve a URL path under `static_root`, rejecting path traversal and NULs.
pub fn resolve_static_asset(static_root: &Path, raw_path: &str) -> Option<PathBuf> {
	let decoded = percent_decode(raw_path)?;
	if decoded.contains('\0') {
		return None;
	}
	let rel = if decoded == "/" || decoded.is_empty() {
		"index.html"
	} else {
		decoded.trim_start_matches('/')
	};
	let rel_path = Path::new(rel);
	for component in rel_path.components() {
		match component {
			Component::Normal(_) => {}
			_ => return None,
		}
	}
	let canonical_root = std::fs::canonicalize(static_root).ok()?;
	let candidate = canonical_root.join(rel_path);
	let canonical_target = std::fs::canonicalize(candidate).ok()?;
	if canonical_target.starts_with(&canonical_root) && canonical_target.is_file() {
		Some(canonical_target)
	} else {
		None
	}
}

/// Inject `<meta name="alm-token" content="...">` into served Studio HTML.
pub fn inject_meta_token(html: &str, token: &str) -> String {
	let tag = format!("<meta name=\"alm-token\" content=\"{token}\" />");
	if let Some(pos) = html.find("</head>") {
		let mut out = String::with_capacity(html.len() + tag.len() + 2);
		out.push_str(&html[..pos]);
		out.push_str(&tag);
		out.push('\n');
		out.push_str(&html[pos..]);
		out
	} else {
		format!("{tag}\n{html}")
	}
}

/// Generate a 256-bit hex bearer token from OS entropy mixed through `oa::crypto::shake256`.
pub fn generate_bearer_token() -> String {
	let mut seed = Vec::with_capacity(64);
	#[cfg(unix)]
	{
		if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
			let mut buf = [0u8; 32];
			if f.read_exact(&mut buf).is_ok() {
				seed.extend_from_slice(&buf);
			}
		}
	}
	let nanos = SystemTime::now()
		.duration_since(UNIX_EPOCH)
		.map(|d| d.as_nanos())
		.unwrap_or(0);
	seed.extend_from_slice(&nanos.to_le_bytes());
	seed.extend_from_slice(&std::process::id().to_le_bytes());
	let addr = (&seed as *const Vec<u8>) as usize;
	seed.extend_from_slice(&addr.to_le_bytes());

	let mut digest = [0u8; 32];
	shake256(&seed, &mut digest);
	let mut hex = String::with_capacity(64);
	for byte in digest {
		use std::fmt::Write as _;
		let _ = write!(&mut hex, "{byte:02x}");
	}
	hex
}

fn auto_detect_static_dir(runtime_root: &Path, repo_root: Option<&Path>) -> Option<PathBuf> {
	if let Ok(exe) = std::env::current_exe() {
		for candidate in [Some(exe.clone()), std::fs::canonicalize(&exe).ok()]
			.into_iter()
			.flatten()
		{
			if let Some(dir) = candidate.parent() {
				let beside = dir.join("frontend");
				if beside.join("index.html").is_file() {
					return Some(beside);
				}
			}
		}
	}
	if let Ok(active) = runtime_root::load_active_state(runtime_root)
		&& let Some(ver) = active.runtime_version
	{
		let fe = runtime_root::RuntimeLayout::new(runtime_root).runtime_frontend_dir(&ver);
		if fe.join("index.html").is_file() {
			return Some(fe);
		}
	}
	if let Some(repo) = repo_root {
		let release = repo.join("bin/release/frontend");
		if release.join("index.html").is_file() {
			return Some(release);
		}
	}
	None
}

fn open_url_in_browser(url: &str) -> std::io::Result<()> {
	#[cfg(target_os = "macos")]
	let mut cmd = {
		let mut c = std::process::Command::new("open");
		c.arg(url);
		c
	};
	#[cfg(target_os = "windows")]
	let mut cmd = {
		let mut c = std::process::Command::new("cmd");
		c.args(["/C", "start", "", url]);
		c
	};
	#[cfg(all(unix, not(target_os = "macos")))]
	let mut cmd = {
		let mut c = std::process::Command::new("xdg-open");
		c.arg(url);
		c
	};
	cmd
		.stdin(std::process::Stdio::null())
		.stdout(std::process::Stdio::null())
		.stderr(std::process::Stdio::null())
		.spawn()?;
	Ok(())
}

fn attach_cors(resp: &mut HttpResponse, allowed_origin: Option<&str>) {
	if let Some(origin) = allowed_origin {
		resp.extra_headers.push((
			"Access-Control-Allow-Origin".to_string(),
			origin.to_string(),
		));
		resp
			.extra_headers
			.push(("Vary".to_string(), "Origin".to_string()));
	}
}

fn split_target(target: &str) -> (&str, &str) {
	match target.split_once('?') {
		Some((path, query)) => (path, query),
		None => (target, ""),
	}
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
	for pair in query.split('&') {
		if let Some((k, v)) = pair.split_once('=')
			&& k == key
		{
			return Some(v);
		}
	}
	None
}

fn percent_decode(input: &str) -> Option<String> {
	let bytes = input.as_bytes();
	let mut out = Vec::with_capacity(bytes.len());
	let mut i = 0;
	while i < bytes.len() {
		if bytes[i] == b'%' {
			if i + 2 >= bytes.len() {
				return None;
			}
			let hi = hex_nibble(bytes[i + 1])?;
			let lo = hex_nibble(bytes[i + 2])?;
			out.push((hi << 4) | lo);
			i += 3;
		} else {
			out.push(bytes[i]);
			i += 1;
		}
	}
	String::from_utf8(out).ok()
}

fn hex_nibble(b: u8) -> Option<u8> {
	match b {
		b'0'..=b'9' => Some(b - b'0'),
		b'a'..=b'f' => Some(b - b'a' + 10),
		b'A'..=b'F' => Some(b - b'A' + 10),
		_ => None,
	}
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
	if a.len() != b.len() {
		return false;
	}
	let mut diff = 0u8;
	for (&x, &y) in a.iter().zip(b.iter()) {
		diff |= x ^ y;
	}
	diff == 0
}

fn mime_for_path(path: &Path) -> &'static str {
	match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
		"html" => "text/html; charset=utf-8",
		"js" | "mjs" => "application/javascript; charset=utf-8",
		"css" => "text/css; charset=utf-8",
		"svg" => "image/svg+xml",
		"png" => "image/png",
		"jpg" | "jpeg" => "image/jpeg",
		"webp" => "image/webp",
		"mp3" => "audio/mpeg",
		"wav" => "audio/wav",
		"json" => "application/json; charset=utf-8",
		"woff2" => "font/woff2",
		"sh" | "ps1" | "txt" => "text/plain; charset=utf-8",
		_ => "application/octet-stream",
	}
}

const fn status_reason(status: u16) -> &'static str {
	match status {
		200 => "OK",
		204 => "No Content",
		400 => "Bad Request",
		401 => "Unauthorized",
		403 => "Forbidden",
		404 => "Not Found",
		405 => "Method Not Allowed",
		408 => "Request Timeout",
		409 => "Conflict",
		413 => "Payload Too Large",
		415 => "Unsupported Media Type",
		431 => "Request Header Fields Too Large",
		500 => "Internal Server Error",
		502 => "Bad Gateway",
		503 => "Service Unavailable",
		505 => "HTTP Version Not Supported",
		507 => "Insufficient Storage",
		_ => "Error",
	}
}
