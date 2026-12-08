//! Signed offline bundle installer, atomic updater, and rollback manager.
//!
//! Security and durability invariants:
//! - Every bundle carries a `release.json` manifest (`alm.release.v1`) listing
//!   exact byte sizes and SHA-256 digests for the backend binary, frontend
//!   assets, and bundled models.
//! - Optional (or required) post-quantum ML-DSA-65 signatures over the
//!   canonical sorted-key manifest JSON are verified via `oa::crypto::pqc`
//!   (FIPS 204) before any file is copied into the runtime root.
//! - All files are verified against byte size and SHA-256 **before** staging.
//! - Binaries and models are staged into immutable sibling version directories
//!   (`<root>/runtime/<ver>/`, `<root>/models/<stem>/<ver>/`) so running
//!   executables are never overwritten in place (Windows file-lock safe).
//! - Activation is a single atomic write + rename of `<root>/active.json`
//!   retaining the previous runtime and model pointers for instant rollback.
//! - A failed post-activation check automatically rolls back to the previous
//!   active version.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use oa::crypto::pqc::{self, PUBLIC_KEY_SIZE, PublicKey, SecretKey, Signature};
use oa::{Error, Result};
use serde_json::{Map, Value, json};

use crate::runtime_root::{
	self, ActiveModelRef, ActiveSnapshot, ActiveState, RuntimeLayout, load_active_state,
	save_active_state,
};
use crate::serve::PROTOCOL_VERSION;

/// Schema identifier for release bundle manifests (`release.json`).
pub const RELEASE_SCHEMA: &str = "alm.release.v1";

/// Signature algorithm identifier for FIPS 204 ML-DSA-65 manifest signatures.
pub const SIGNATURE_ALGORITHM: &str = "ml-dsa-65";

/// Optional environment variable pointing to a local release manifest JSON file
/// for `GET /v1/updates` checks.
pub const UPDATE_MANIFEST_ENV: &str = "ALM_UPDATE_MANIFEST";

/// Canonical public GitHub repository hosting ALM release archives and checksums.
pub const GITHUB_REPO: &str = "realminc/alm";

/// Canonical OS identifier for the current build target.
pub const fn current_os() -> &'static str {
	std::env::consts::OS
}

/// Canonical CPU architecture identifier for the current build target.
pub const fn current_arch() -> &'static str {
	std::env::consts::ARCH
}

/// Target platform entry in `release.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleasePlatform {
	pub os: String,
	pub arch: String,
}

/// One integrity-checked file entry in `release.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseFile {
	pub path: String,
	pub sha256: String,
	pub bytes: u64,
}

/// Runtime binary entry in `release.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseRuntime {
	pub binary: String,
	pub sha256: String,
	pub bytes: u64,
	pub frontend_dir: Option<String>,
}

/// Model bundle entry in `release.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseModel {
	pub task: String,
	pub stem: String,
	pub version: String,
	pub weights: ReleaseFile,
	pub config: ReleaseFile,
	pub manifest: Option<ReleaseFile>,
}

/// Detached-style signature block inside `release.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseSignature {
	pub algorithm: String,
	pub value_hex: String,
}

/// Parsed `alm.release.v1` bundle manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseManifest {
	pub schema: String,
	pub version: String,
	pub protocol: String,
	pub platform: ReleasePlatform,
	pub runtime: ReleaseRuntime,
	pub models: Vec<ReleaseModel>,
	pub files: Vec<ReleaseFile>,
	pub signature: Option<ReleaseSignature>,
}

/// Controls verification and health-check policy for [`install_bundle`].
#[derive(Clone, Debug, Default)]
pub struct InstallOptions {
	/// Optional ML-DSA-65 public key used to verify `release.json`'s signature.
	pub public_key: Option<PublicKey>,
	/// Require a valid ML-DSA-65 signature (fails closed if missing or key omitted).
	pub require_signature: bool,
	/// Skip spawning `<staged_binary> version` during pre-activation checks.
	/// Intended for host unit tests using synthetic non-executable binaries.
	pub skip_binary_check: bool,
	/// Override expected OS for cross-platform validation tests (defaults to [`current_os`]).
	pub expected_os: Option<String>,
	/// Override expected arch for cross-platform validation tests (defaults to [`current_arch`]).
	pub expected_arch: Option<String>,
}

/// Outcome returned by a successful [`install_bundle`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallReport {
	pub version: String,
	pub runtime_dir: PathBuf,
	pub binary_path: PathBuf,
	pub installed_models: Vec<ActiveModelRef>,
	pub verified_files: usize,
	pub signature_verified: bool,
	pub previous_version: Option<String>,
}

/// Outcome returned by a successful [`rollback`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackReport {
	pub restored_runtime_version: Option<String>,
	pub restored_models: BTreeMap<String, ActiveModelRef>,
	pub rolled_back_from: Option<String>,
}

/// Snapshot returned by [`check_update_status`] and `GET /v1/updates`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateStatus {
	pub status: &'static str,
	pub current_version: String,
	pub active_runtime_version: Option<String>,
	pub latest_version: Option<String>,
	pub can_rollback: bool,
	pub previous_version: Option<String>,
	pub manifest_source: Option<String>,
	pub message: String,
}

impl UpdateStatus {
	pub fn to_json(&self) -> Value {
		json!({
			"status": self.status,
			"currentVersion": self.current_version,
			"activeRuntimeVersion": self.active_runtime_version,
			"latestVersion": self.latest_version,
			"canRollback": self.can_rollback,
			"previousVersion": self.previous_version,
			"manifestSource": self.manifest_source,
			"message": self.message,
		})
	}
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 (zero external crates)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
	0x428a_2f98,
	0x7137_4491,
	0xb5c0_fbcf,
	0xe9b5_dba5,
	0x3956_c25b,
	0x59f1_11f1,
	0x923f_82a4,
	0xab1c_5ed5,
	0xd807_aa98,
	0x1283_5b01,
	0x2431_85be,
	0x550c_7dc3,
	0x72be_5d74,
	0x80de_b1fe,
	0x9bdc_06a7,
	0xc19b_f174,
	0xe49b_69c1,
	0xefbe_4786,
	0x0fc1_9dc6,
	0x240c_a1cc,
	0x2de9_2c6f,
	0x4a74_84aa,
	0x5cb0_a9dc,
	0x76f9_88da,
	0x983e_5152,
	0xa831_c66d,
	0xb003_27c8,
	0xbf59_7fc7,
	0xc6e0_0bf3,
	0xd5a7_9147,
	0x06ca_6351,
	0x1429_2967,
	0x27b7_0a85,
	0x2e1b_2138,
	0x4d2c_6dfc,
	0x5338_0d13,
	0x650a_7354,
	0x766a_0abb,
	0x81c2_c92e,
	0x9272_2c85,
	0xa2bf_e8a1,
	0xa81a_664b,
	0xc24b_8b70,
	0xc76c_51a3,
	0xd192_e819,
	0xd699_0624,
	0xf40e_3585,
	0x106a_a070,
	0x19a4_c116,
	0x1e37_6c08,
	0x2748_774c,
	0x34b0_bcb5,
	0x391c_0cb3,
	0x4ed8_aa4a,
	0x5b9c_ca4f,
	0x682e_6ff3,
	0x748f_82ee,
	0x78a5_636f,
	0x84c8_7814,
	0x8cc7_0208,
	0x90be_fffa,
	0xa450_6ceb,
	0xbef9_a3f7,
	0xc671_78f2,
];

struct Sha256 {
	state: [u32; 8],
	buf: [u8; 64],
	buf_len: usize,
	total_bytes: u64,
}

impl Sha256 {
	fn new() -> Self {
		Self {
			state: [
				0x6a09_e667,
				0xbb67_ae85,
				0x3c6e_f372,
				0xa54f_f53a,
				0x510e_527f,
				0x9b05_688c,
				0x1f83_d9ab,
				0x5be0_cd19,
			],
			buf: [0u8; 64],
			buf_len: 0,
			total_bytes: 0,
		}
	}

	fn update(&mut self, mut input: &[u8]) {
		self.total_bytes = self.total_bytes.wrapping_add(input.len() as u64);
		if self.buf_len > 0 {
			let need = 64 - self.buf_len;
			let take = input.len().min(need);
			self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
			self.buf_len += take;
			input = &input[take..];
			if self.buf_len == 64 {
				let block = self.buf;
				self.compress(&block);
				self.buf_len = 0;
			}
		}
		while input.len() >= 64 {
			let mut block = [0u8; 64];
			block.copy_from_slice(&input[..64]);
			self.compress(&block);
			input = &input[64..];
		}
		if !input.is_empty() {
			self.buf[..input.len()].copy_from_slice(input);
			self.buf_len = input.len();
		}
	}

	fn finalize(mut self) -> [u8; 32] {
		let bit_len = self.total_bytes.wrapping_mul(8);
		self.buf[self.buf_len] = 0x80;
		self.buf_len += 1;
		if self.buf_len > 56 {
			self.buf[self.buf_len..64].fill(0);
			let block = self.buf;
			self.compress(&block);
			self.buf_len = 0;
		}
		self.buf[self.buf_len..56].fill(0);
		self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
		let block = self.buf;
		self.compress(&block);

		let mut out = [0u8; 32];
		for (i, word) in self.state.iter().enumerate() {
			out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
		}
		out
	}

	fn compress(&mut self, block: &[u8; 64]) {
		let mut w = [0u32; 64];
		for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
			w[i] = u32::from_be_bytes(chunk);
		}
		for i in 16..64 {
			let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
			let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16]
				.wrapping_add(s0)
				.wrapping_add(w[i - 7])
				.wrapping_add(s1);
		}

		let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
		for i in 0..64 {
			let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
			let ch = (e & f) ^ ((!e) & g);
			let temp1 = h
				.wrapping_add(s1)
				.wrapping_add(ch)
				.wrapping_add(SHA256_K[i])
				.wrapping_add(w[i]);
			let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
			let maj = (a & b) ^ (a & c) ^ (b & c);
			let temp2 = s0.wrapping_add(maj);

			h = g;
			g = f;
			f = e;
			e = d.wrapping_add(temp1);
			d = c;
			c = b;
			b = a;
			a = temp1.wrapping_add(temp2);
		}

		self.state[0] = self.state[0].wrapping_add(a);
		self.state[1] = self.state[1].wrapping_add(b);
		self.state[2] = self.state[2].wrapping_add(c);
		self.state[3] = self.state[3].wrapping_add(d);
		self.state[4] = self.state[4].wrapping_add(e);
		self.state[5] = self.state[5].wrapping_add(f);
		self.state[6] = self.state[6].wrapping_add(g);
		self.state[7] = self.state[7].wrapping_add(h);
	}
}

/// Compute FIPS 180-4 SHA-256 digest bytes for an in-memory buffer.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
	let mut hasher = Sha256::new();
	hasher.update(data);
	hasher.finalize()
}

/// Compute lowercase hex SHA-256 digest for an in-memory buffer.
pub fn sha256_hex(data: &[u8]) -> String {
	hex_encode(&sha256_bytes(data))
}

/// Stream a file through SHA-256 and return `(lowercase_hex, byte_length)`.
pub fn sha256_file(path: &Path) -> Result<(String, u64)> {
	let mut file = File::open(path).map_err(|e| Error::io("open file for SHA-256", e))?;
	let mut hasher = Sha256::new();
	let mut buf = [0u8; 64 * 1024];
	let mut total = 0u64;
	loop {
		let read = file
			.read(&mut buf)
			.map_err(|e| Error::io("read file for SHA-256", e))?;
		if read == 0 {
			break;
		}
		hasher.update(&buf[..read]);
		total += read as u64;
	}
	Ok((hex_encode(&hasher.finalize()), total))
}

/// Encode bytes as lowercase hexadecimal text.
pub fn hex_encode(bytes: &[u8]) -> String {
	const HEX: &[u8; 16] = b"0123456789abcdef";
	let mut out = String::with_capacity(bytes.len() * 2);
	for &b in bytes {
		out.push(char::from(HEX[usize::from(b >> 4)]));
		out.push(char::from(HEX[usize::from(b & 0x0f)]));
	}
	out
}

/// Decode hexadecimal text into bytes.
pub fn hex_decode(text: &str) -> Result<Vec<u8>> {
	let trimmed = text.trim();
	if !trimmed.len().is_multiple_of(2) {
		return Err(Error::invalid_argument(
			"hex string must have an even number of digits",
		));
	}
	let mut out = Vec::with_capacity(trimmed.len() / 2);
	let bytes = trimmed.as_bytes();
	let mut i = 0;
	while i < bytes.len() {
		let hi = hex_nibble(bytes[i])?;
		let lo = hex_nibble(bytes[i + 1])?;
		out.push((hi << 4) | lo);
		i += 2;
	}
	Ok(out)
}

fn hex_nibble(byte: u8) -> Result<u8> {
	match byte {
		b'0'..=b'9' => Ok(byte - b'0'),
		b'a'..=b'f' => Ok(byte - b'a' + 10),
		b'A'..=b'F' => Ok(byte - b'A' + 10),
		_ => Err(Error::invalid_argument(format!(
			"invalid hex digit: {:?}",
			char::from(byte)
		))),
	}
}

// ---------------------------------------------------------------------------
// Canonical JSON + ML-DSA-65 manifest signing / verification
// ---------------------------------------------------------------------------

fn canonicalize_value(value: &Value) -> Value {
	match value {
		Value::Object(map) => {
			let mut sorted = BTreeMap::new();
			for (k, v) in map {
				sorted.insert(k.clone(), canonicalize_value(v));
			}
			let mut out = Map::new();
			for (k, v) in sorted {
				out.insert(k, v);
			}
			Value::Object(out)
		}
		Value::Array(items) => Value::Array(items.iter().map(canonicalize_value).collect()),
		other => other.clone(),
	}
}

/// Serialize a release manifest JSON object into deterministic compact UTF-8
/// bytes with top-level `"signature"` stripped and all object keys sorted.
pub fn canonical_release_bytes(doc: &Value) -> Result<Vec<u8>> {
	let obj = doc
		.as_object()
		.ok_or_else(|| Error::invalid_argument("release manifest must be a JSON object"))?;
	let mut stripped = Map::new();
	for (k, v) in obj {
		if k != "signature" {
			stripped.insert(k.clone(), v.clone());
		}
	}
	let canonical = canonicalize_value(&Value::Object(stripped));
	serde_json::to_vec(&canonical)
		.map_err(|e| Error::internal(format!("serialize canonical release manifest: {e}")))
}

/// Sign a release manifest JSON value in place with ML-DSA-65 (`oa::crypto::pqc`).
pub fn sign_release_value(doc: &mut Value, secret_key: &SecretKey) -> Result<Signature> {
	let payload = canonical_release_bytes(doc)?;
	let digest = oa::crypto::hash(&payload);
	let sig = pqc::sign_hash(&digest, secret_key)?;
	let obj = doc
		.as_object_mut()
		.ok_or_else(|| Error::invalid_argument("release manifest must be a JSON object"))?;
	obj.insert(
		"signature".to_string(),
		json!({
			"algorithm": SIGNATURE_ALGORITHM,
			"valueHex": hex_encode(sig.as_bytes()),
		}),
	);
	Ok(sig)
}

/// Verify an ML-DSA-65 signature attached to a release manifest JSON value.
/// Fails closed if the signature block is missing, malformed, or invalid.
pub fn verify_release_signature(doc: &Value, public_key: &PublicKey) -> Result<()> {
	let obj = doc
		.as_object()
		.ok_or_else(|| Error::invalid_argument("release manifest must be a JSON object"))?;
	let sig_obj = obj
		.get("signature")
		.and_then(Value::as_object)
		.ok_or_else(|| {
			Error::invalid_argument("release manifest is missing required ML-DSA-65 signature")
		})?;
	let algo = sig_obj
		.get("algorithm")
		.and_then(Value::as_str)
		.unwrap_or("");
	if algo != SIGNATURE_ALGORITHM {
		return Err(Error::invalid_argument(format!(
			"unsupported release signature algorithm {algo:?} (expected {SIGNATURE_ALGORITHM:?})"
		)));
	}
	let hex_val = sig_obj
		.get("valueHex")
		.and_then(Value::as_str)
		.ok_or_else(|| Error::invalid_argument("release signature missing valueHex"))?;
	let sig_bytes = hex_decode(hex_val)?;
	let signature = Signature::new_from_bytes(&sig_bytes)?;
	let payload = canonical_release_bytes(doc)?;
	let digest = oa::crypto::hash(&payload);
	if !pqc::verify_hash(&digest, &signature, public_key) {
		return Err(Error::invalid_argument(
			"release manifest ML-DSA-65 signature verification failed",
		));
	}
	Ok(())
}

/// Load an ML-DSA-65 public key from raw binary (`PUBLIC_KEY_SIZE` bytes) or
/// lowercase/uppercase hex text.
pub fn load_public_key(path: &Path) -> Result<PublicKey> {
	let raw = std::fs::read(path).map_err(|e| Error::io("read ML-DSA-65 public key", e))?;
	if raw.len() == PUBLIC_KEY_SIZE {
		return PublicKey::new_from_bytes(&raw);
	}
	let text = std::str::from_utf8(&raw).map_err(|_| {
		Error::invalid_argument(format!(
			"public key {} must be {PUBLIC_KEY_SIZE} raw bytes or hex text",
			path.display()
		))
	})?;
	let decoded = hex_decode(text)?;
	PublicKey::new_from_bytes(&decoded)
}

// ---------------------------------------------------------------------------
// Manifest parsing and path validation
// ---------------------------------------------------------------------------

fn validate_safe_rel_path(rel: &str, label: &str) -> Result<PathBuf> {
	if rel.is_empty() || rel.contains('\\') || rel.starts_with('/') {
		return Err(Error::invalid_argument(format!(
			"invalid relative path for {label}: {rel:?}"
		)));
	}
	let path = Path::new(rel);
	let mut clean = PathBuf::new();
	for comp in path.components() {
		match comp {
			Component::Normal(seg) => clean.push(seg),
			_ => {
				return Err(Error::invalid_argument(format!(
					"unsafe path component in {label}: {rel:?}"
				)));
			}
		}
	}
	if clean.as_os_str().is_empty() {
		return Err(Error::invalid_argument(format!(
			"empty path for {label}: {rel:?}"
		)));
	}
	Ok(clean)
}

fn validate_version_segment(seg: &str, label: &str) -> Result<()> {
	if seg.is_empty()
		|| seg == "."
		|| seg == ".."
		|| seg.contains('/')
		|| seg.contains('\\')
		|| seg.chars().any(|c| c.is_control() || c.is_whitespace())
	{
		return Err(Error::invalid_argument(format!(
			"invalid {label} segment: {seg:?}"
		)));
	}
	Ok(())
}

fn validate_sha256_hex(hex: &str, label: &str) -> Result<String> {
	let lower = hex.trim().to_ascii_lowercase();
	if lower.len() != 64 || !lower.bytes().all(|b| b.is_ascii_hexdigit()) {
		return Err(Error::invalid_argument(format!(
			"invalid SHA-256 digest for {label}: {hex:?}"
		)));
	}
	Ok(lower)
}

fn parse_release_file(val: &Value, label: &str) -> Result<ReleaseFile> {
	let obj = val
		.as_object()
		.ok_or_else(|| Error::invalid_argument(format!("{label} must be a JSON object")))?;
	let path = obj
		.get("path")
		.and_then(Value::as_str)
		.ok_or_else(|| Error::invalid_argument(format!("{label}.path missing")))?;
	validate_safe_rel_path(path, label)?;
	let sha_raw = obj
		.get("sha256")
		.and_then(Value::as_str)
		.ok_or_else(|| Error::invalid_argument(format!("{label}.sha256 missing")))?;
	let sha256 = validate_sha256_hex(sha_raw, label)?;
	let bytes = obj
		.get("bytes")
		.and_then(Value::as_u64)
		.ok_or_else(|| Error::invalid_argument(format!("{label}.bytes missing")))?;
	Ok(ReleaseFile {
		path: path.to_string(),
		sha256,
		bytes,
	})
}

/// Parse and validate an `alm.release.v1` manifest JSON value.
pub fn parse_release_manifest(doc: &Value) -> Result<ReleaseManifest> {
	let obj = doc
		.as_object()
		.ok_or_else(|| Error::invalid_argument("release manifest must be a JSON object"))?;
	let schema = obj.get("schema").and_then(Value::as_str).unwrap_or("");
	if schema != RELEASE_SCHEMA {
		return Err(Error::invalid_argument(format!(
			"expected release schema {RELEASE_SCHEMA:?}, found {schema:?}"
		)));
	}
	let version = obj
		.get("version")
		.and_then(Value::as_str)
		.ok_or_else(|| Error::invalid_argument("release manifest missing version"))?;
	validate_version_segment(version, "version")?;

	let protocol = obj
		.get("protocol")
		.and_then(Value::as_str)
		.ok_or_else(|| Error::invalid_argument("release manifest missing protocol"))?;
	if protocol != PROTOCOL_VERSION {
		return Err(Error::invalid_argument(format!(
			"incompatible release protocol {protocol:?} (expected {PROTOCOL_VERSION:?})"
		)));
	}

	let platform_obj = obj
		.get("platform")
		.and_then(Value::as_object)
		.ok_or_else(|| Error::invalid_argument("release manifest missing platform"))?;
	let os = platform_obj
		.get("os")
		.and_then(Value::as_str)
		.filter(|s| !s.is_empty())
		.ok_or_else(|| Error::invalid_argument("release manifest missing platform.os"))?
		.to_string();
	let arch = platform_obj
		.get("arch")
		.and_then(Value::as_str)
		.filter(|s| !s.is_empty())
		.ok_or_else(|| Error::invalid_argument("release manifest missing platform.arch"))?
		.to_string();

	let runtime_obj = obj
		.get("runtime")
		.and_then(Value::as_object)
		.ok_or_else(|| Error::invalid_argument("release manifest missing runtime"))?;
	let binary = runtime_obj
		.get("binary")
		.and_then(Value::as_str)
		.ok_or_else(|| Error::invalid_argument("release manifest missing runtime.binary"))?;
	validate_safe_rel_path(binary, "runtime.binary")?;
	let runtime_sha = validate_sha256_hex(
		runtime_obj
			.get("sha256")
			.and_then(Value::as_str)
			.ok_or_else(|| Error::invalid_argument("release manifest missing runtime.sha256"))?,
		"runtime.sha256",
	)?;
	let runtime_bytes = runtime_obj
		.get("bytes")
		.and_then(Value::as_u64)
		.ok_or_else(|| Error::invalid_argument("release manifest missing runtime.bytes"))?;
	let frontend_dir = runtime_obj
		.get("frontendDir")
		.and_then(Value::as_str)
		.filter(|s| !s.is_empty())
		.map(|s| {
			validate_safe_rel_path(s, "runtime.frontendDir")?;
			Ok::<_, Error>(s.to_string())
		})
		.transpose()?;

	let mut models = Vec::new();
	if let Some(arr) = obj.get("models").and_then(Value::as_array) {
		for (idx, item) in arr.iter().enumerate() {
			let m = item
				.as_object()
				.ok_or_else(|| Error::invalid_argument(format!("models[{idx}] must be an object")))?;
			let task = m
				.get("task")
				.and_then(Value::as_str)
				.filter(|s| !s.is_empty())
				.ok_or_else(|| Error::invalid_argument(format!("models[{idx}].task missing")))?;
			validate_version_segment(task, "model task")?;
			let stem = m
				.get("stem")
				.and_then(Value::as_str)
				.filter(|s| !s.is_empty())
				.ok_or_else(|| Error::invalid_argument(format!("models[{idx}].stem missing")))?;
			validate_version_segment(stem, "model stem")?;
			let m_ver = m
				.get("version")
				.and_then(Value::as_str)
				.filter(|s| !s.is_empty())
				.ok_or_else(|| Error::invalid_argument(format!("models[{idx}].version missing")))?;
			validate_version_segment(m_ver, "model version")?;
			let weights = parse_release_file(
				m.get("weights")
					.ok_or_else(|| Error::invalid_argument(format!("models[{idx}].weights missing")))?,
				&format!("models[{idx}].weights"),
			)?;
			let config = parse_release_file(
				m.get("config")
					.ok_or_else(|| Error::invalid_argument(format!("models[{idx}].config missing")))?,
				&format!("models[{idx}].config"),
			)?;
			let manifest = m
				.get("manifest")
				.filter(|v| !v.is_null())
				.map(|v| parse_release_file(v, &format!("models[{idx}].manifest")))
				.transpose()?;
			models.push(ReleaseModel {
				task: task.to_string(),
				stem: stem.to_string(),
				version: m_ver.to_string(),
				weights,
				config,
				manifest,
			});
		}
	}

	let mut files = Vec::new();
	if let Some(arr) = obj.get("files").and_then(Value::as_array) {
		for (idx, item) in arr.iter().enumerate() {
			files.push(parse_release_file(item, &format!("files[{idx}]"))?);
		}
	}

	let signature = obj
		.get("signature")
		.and_then(Value::as_object)
		.map(|s| ReleaseSignature {
			algorithm: s
				.get("algorithm")
				.and_then(Value::as_str)
				.unwrap_or("")
				.to_string(),
			value_hex: s
				.get("valueHex")
				.and_then(Value::as_str)
				.unwrap_or("")
				.to_string(),
		});

	Ok(ReleaseManifest {
		schema: schema.to_string(),
		version: version.to_string(),
		protocol: protocol.to_string(),
		platform: ReleasePlatform { os, arch },
		runtime: ReleaseRuntime {
			binary: binary.to_string(),
			sha256: runtime_sha,
			bytes: runtime_bytes,
			frontend_dir,
		},
		models,
		files,
		signature,
	})
}

/// Load and parse a `release.json` file from disk, returning both raw JSON
/// (needed for signature verification) and the structured [`ReleaseManifest`].
pub fn load_release_manifest(path: &Path) -> Result<(Value, ReleaseManifest)> {
	let raw = std::fs::read_to_string(path).map_err(|e| Error::io("read release manifest", e))?;
	let doc: Value = serde_json::from_str(&raw)
		.map_err(|e| Error::invalid_argument(format!("invalid {}: {e}", path.display())))?;
	let manifest = parse_release_manifest(&doc)?;
	Ok((doc, manifest))
}

// ---------------------------------------------------------------------------
// Offline bundle installation, health check, and atomic rollback
// ---------------------------------------------------------------------------

fn verify_bundle_file(
	bundle_dir: &Path,
	rel: &str,
	expected_sha: &str,
	expected_bytes: u64,
) -> Result<PathBuf> {
	let clean = validate_safe_rel_path(rel, rel)?;
	let full = bundle_dir.join(&clean);
	if !full.is_file() {
		return Err(Error::invalid_argument(format!(
			"bundle file missing: {}",
			full.display()
		)));
	}
	let (actual_sha, actual_bytes) = sha256_file(&full)?;
	if actual_bytes != expected_bytes {
		return Err(Error::invalid_argument(format!(
			"bundle file size mismatch for {rel}: expected {expected_bytes} bytes, found {actual_bytes}"
		)));
	}
	if actual_sha != expected_sha {
		return Err(Error::invalid_argument(format!(
			"bundle file SHA-256 mismatch for {rel}: expected {expected_sha}, found {actual_sha}"
		)));
	}
	Ok(full)
}

fn copy_file_with_parents(src: &Path, dst: &Path) -> Result<()> {
	if let Some(parent) = dst.parent() {
		std::fs::create_dir_all(parent).map_err(|e| Error::io("create staged parent directory", e))?;
	}
	std::fs::copy(src, dst).map_err(|e| Error::io("copy bundle file into runtime root", e))?;
	Ok(())
}

#[cfg(unix)]
fn mark_executable(path: &Path) -> Result<()> {
	use std::os::unix::fs::PermissionsExt;
	let mut perms = std::fs::metadata(path)
		.map_err(|e| Error::io("stat staged runtime binary", e))?
		.permissions();
	perms.set_mode(0o755);
	std::fs::set_permissions(path, perms).map_err(|e| Error::io("chmod staged runtime binary", e))
}

#[cfg(not(unix))]
fn mark_executable(_path: &Path) -> Result<()> {
	Ok(())
}

fn cleanup_dirs(dirs: &[PathBuf]) {
	for dir in dirs.iter().rev() {
		let _ = std::fs::remove_dir_all(dir);
	}
}

/// Install a verified offline release bundle directory (`release.json` + payload
/// files) into `root`, run pre-activation health checks, atomically flip
/// `active.json`, and run `post_activate_check` (automatically rolling back if
/// `post_activate_check` fails).
pub fn install_bundle<F>(
	bundle_dir: &Path,
	root: &Path,
	options: &InstallOptions,
	post_activate_check: F,
) -> Result<InstallReport>
where
	F: FnOnce(&InstallReport) -> Result<()>,
{
	let manifest_path = bundle_dir.join("release.json");
	let (doc, manifest) = load_release_manifest(&manifest_path)?;

	let target_os = options.expected_os.as_deref().unwrap_or(current_os());
	let target_arch = options.expected_arch.as_deref().unwrap_or(current_arch());
	if manifest.platform.os != target_os || manifest.platform.arch != target_arch {
		return Err(Error::invalid_argument(format!(
			"bundle platform {}/{} does not match host {target_os}/{target_arch}",
			manifest.platform.os, manifest.platform.arch
		)));
	}

	let signature_verified = match (&options.public_key, options.require_signature) {
		(Some(pk), _) => {
			verify_release_signature(&doc, pk)?;
			true
		}
		(None, true) => {
			return Err(Error::invalid_argument(
				"signature verification is required but no ML-DSA-65 public key was provided",
			));
		}
		(None, false) => false,
	};

	// Phase 1: Verify every referenced file before touching `root`.
	let mut verified_files = 0usize;
	let src_binary = verify_bundle_file(
		bundle_dir,
		&manifest.runtime.binary,
		&manifest.runtime.sha256,
		manifest.runtime.bytes,
	)?;
	verified_files += 1;

	let mut verified_extra = Vec::with_capacity(manifest.files.len());
	for entry in &manifest.files {
		let src = verify_bundle_file(bundle_dir, &entry.path, &entry.sha256, entry.bytes)?;
		verified_extra.push((entry, src));
		verified_files += 1;
	}

	struct VerifiedModel<'a> {
		spec: &'a ReleaseModel,
		weights_src: PathBuf,
		config_src: PathBuf,
		manifest_src: Option<PathBuf>,
	}
	let mut verified_models = Vec::with_capacity(manifest.models.len());
	for model in &manifest.models {
		let weights_src = verify_bundle_file(
			bundle_dir,
			&model.weights.path,
			&model.weights.sha256,
			model.weights.bytes,
		)?;
		verified_files += 1;
		let config_src = verify_bundle_file(
			bundle_dir,
			&model.config.path,
			&model.config.sha256,
			model.config.bytes,
		)?;
		verified_files += 1;
		let manifest_src = match &model.manifest {
			Some(mfile) => {
				let p = verify_bundle_file(bundle_dir, &mfile.path, &mfile.sha256, mfile.bytes)?;
				verified_files += 1;
				Some(p)
			}
			None => None,
		};
		verified_models.push(VerifiedModel {
			spec: model,
			weights_src,
			config_src,
			manifest_src,
		});
	}

	// Phase 2: Stage into immutable sibling version directories.
	let layout = RuntimeLayout::new(root);
	layout.ensure_dirs()?;

	let mut created_dirs: Vec<PathBuf> = Vec::new();
	let runtime_dir = layout.runtime_version_dir(&manifest.version);
	if !runtime_dir.exists() {
		std::fs::create_dir_all(&runtime_dir)
			.map_err(|e| Error::io("create versioned runtime directory", e))?;
		created_dirs.push(runtime_dir.clone());
	}

	let binary_name = Path::new(&manifest.runtime.binary)
		.file_name()
		.ok_or_else(|| Error::invalid_argument("runtime.binary has no filename"))?;
	let staged_binary = runtime_dir.join(binary_name);
	if let Err(err) = copy_file_with_parents(&src_binary, &staged_binary)
		.and_then(|()| mark_executable(&staged_binary))
	{
		cleanup_dirs(&created_dirs);
		return Err(err);
	}

	for (entry, src) in &verified_extra {
		let dst = runtime_dir.join(&entry.path);
		if let Err(err) = copy_file_with_parents(src, &dst) {
			cleanup_dirs(&created_dirs);
			return Err(err);
		}
	}

	let mut installed_models = Vec::with_capacity(verified_models.len());
	for vm in &verified_models {
		let model_dir = layout.model_version_dir(&vm.spec.stem, &vm.spec.version);
		if !model_dir.exists() {
			if let Err(err) = std::fs::create_dir_all(&model_dir)
				.map_err(|e| Error::io("create versioned model directory", e))
			{
				cleanup_dirs(&created_dirs);
				return Err(err);
			}
			created_dirs.push(model_dir.clone());
		}
		let dst_weights = model_dir.join(format!("{}.oam", vm.spec.stem));
		let dst_config = model_dir.join(format!("{}.jsonc", vm.spec.stem));
		if let Err(err) = copy_file_with_parents(&vm.weights_src, &dst_weights)
			.and_then(|()| copy_file_with_parents(&vm.config_src, &dst_config))
		{
			cleanup_dirs(&created_dirs);
			return Err(err);
		}
		if let Some(m_src) = &vm.manifest_src {
			let dst_manifest = model_dir.join("manifest.json");
			if let Err(err) = copy_file_with_parents(m_src, &dst_manifest) {
				cleanup_dirs(&created_dirs);
				return Err(err);
			}
		}
		installed_models.push(ActiveModelRef {
			stem: vm.spec.stem.clone(),
			version: vm.spec.version.clone(),
		});
	}

	// Phase 3: Pre-activation binary health check.
	if !options.skip_binary_check {
		let output = Command::new(&staged_binary).arg("version").output();
		match output {
			Ok(out)
				if out.status.success() && !String::from_utf8_lossy(&out.stdout).trim().is_empty() => {}
			Ok(out) => {
				cleanup_dirs(&created_dirs);
				return Err(Error::invalid_argument(format!(
					"staged runtime health check failed (exit {:?}): {}",
					out.status.code(),
					String::from_utf8_lossy(&out.stderr).trim()
				)));
			}
			Err(err) => {
				cleanup_dirs(&created_dirs);
				return Err(Error::io("execute staged runtime health check", err));
			}
		}
	}

	// Phase 4: Atomic pointer flip in `active.json`, preserving `previous`.
	let prior = load_active_state(root)?;
	let had_prior = prior.runtime_version.is_some() || !prior.models.is_empty();
	let previous = had_prior.then(|| ActiveSnapshot {
		runtime_version: prior.runtime_version.clone(),
		models: prior.models.clone(),
	});
	let mut merged_models = prior.models;
	for vm in &verified_models {
		merged_models.insert(
			vm.spec.task.clone(),
			ActiveModelRef {
				stem: vm.spec.stem.clone(),
				version: vm.spec.version.clone(),
			},
		);
	}
	let new_state = ActiveState {
		runtime_version: Some(manifest.version.clone()),
		models: merged_models,
		previous: previous.clone(),
	};
	save_active_state(root, &new_state)?;

	let report = InstallReport {
		version: manifest.version,
		runtime_dir,
		binary_path: staged_binary,
		installed_models,
		verified_files,
		signature_verified,
		previous_version: prior.runtime_version,
	};

	// Phase 5: Post-activation check with automatic rollback on failure.
	if let Err(check_err) = post_activate_check(&report) {
		if had_prior {
			let _ = rollback(root);
		} else {
			let _ = std::fs::remove_file(&layout.active_file);
			cleanup_dirs(&created_dirs);
		}
		return Err(Error::invalid_argument(format!(
			"post-activation check failed (rolled back): {check_err}"
		)));
	}

	Ok(report)
}

fn find_staged_binary(layout: &RuntimeLayout, version: &str) -> Option<PathBuf> {
	let dir = layout.runtime_version_dir(version);
	let preferred = layout.runtime_binary_path(version);
	if preferred.is_file() {
		return Some(preferred);
	}
	for name in ["alm", "alm.exe"] {
		let candidate = dir.join(name);
		if candidate.is_file() {
			return Some(candidate);
		}
	}
	None
}

/// Atomically switch `<root>/active.json` back to its recorded `previous`
/// snapshot after verifying that the previous runtime and model files still
/// exist on disk.
pub fn rollback(root: &Path) -> Result<RollbackReport> {
	let current = load_active_state(root)?;
	let Some(prev) = current.previous.clone() else {
		return Err(Error::invalid_argument(
			"cannot roll back: active.json has no previous version recorded",
		));
	};

	let layout = RuntimeLayout::new(root);
	if let Some(prev_ver) = &prev.runtime_version
		&& find_staged_binary(&layout, prev_ver).is_none()
	{
		return Err(Error::invalid_argument(format!(
			"cannot roll back: previous runtime binary for version {prev_ver} is missing"
		)));
	}
	for (task, mref) in &prev.models {
		let dir = layout.model_version_dir(&mref.stem, &mref.version);
		let weights = dir.join(format!("{}.oam", mref.stem));
		let config = dir.join(format!("{}.jsonc", mref.stem));
		if !weights.is_file() || !config.is_file() {
			return Err(Error::invalid_argument(format!(
				"cannot roll back: previous {task} model {}/{} is missing from {}",
				mref.stem,
				mref.version,
				dir.display()
			)));
		}
	}

	let rolled_back_from = current.runtime_version.clone();
	let next_previous =
		(current.runtime_version.is_some() || !current.models.is_empty()).then_some(ActiveSnapshot {
			runtime_version: current.runtime_version,
			models: current.models,
		});
	let restored_state = ActiveState {
		runtime_version: prev.runtime_version.clone(),
		models: prev.models.clone(),
		previous: next_previous,
	};
	save_active_state(root, &restored_state)?;

	Ok(RollbackReport {
		restored_runtime_version: prev.runtime_version,
		restored_models: prev.models,
		rolled_back_from,
	})
}

// ---------------------------------------------------------------------------
// Offline-safe update status check (`GET /v1/updates`)
// ---------------------------------------------------------------------------

/// Compare two `major.minor.patch[-pre]` semver strings.
pub fn compare_semver(a: &str, b: &str) -> Ordering {
	fn parse(v: &str) -> ([u64; 3], Option<&str>) {
		let core_and_build = v.strip_prefix('v').unwrap_or(v);
		let without_build = core_and_build.split('+').next().unwrap_or(core_and_build);
		let (core, pre) = match without_build.split_once('-') {
			Some((c, p)) => (c, Some(p)),
			None => (without_build, None),
		};
		let mut nums = [0u64; 3];
		for (slot, part) in nums.iter_mut().zip(core.split('.')) {
			*slot = part.parse::<u64>().unwrap_or(0);
		}
		(nums, pre)
	}
	let (an, apre) = parse(a);
	let (bn, bpre) = parse(b);
	match an.cmp(&bn) {
		Ordering::Equal => match (apre, bpre) {
			(None, None) => Ordering::Equal,
			(None, Some(_)) => Ordering::Greater,
			(Some(_), None) => Ordering::Less,
			(Some(x), Some(y)) => x.cmp(y),
		},
		ord => ord,
	}
}

/// Inspect local runtime state and an optional local update manifest file
/// without requiring network access.
pub fn check_update_status(
	root: &Path,
	current_version: &str,
	manifest_override: Option<&Path>,
) -> UpdateStatus {
	let active = load_active_state(root).unwrap_or_default();
	let active_runtime_version = active.runtime_version.clone();
	let previous_version = active
		.previous
		.as_ref()
		.and_then(|p| p.runtime_version.clone());
	let can_rollback = active.previous.is_some();

	let candidate: Option<PathBuf> = manifest_override
		.map(Path::to_path_buf)
		.or_else(|| {
			std::env::var_os(UPDATE_MANIFEST_ENV)
				.filter(|v| !v.is_empty())
				.map(PathBuf::from)
		})
		.or_else(|| {
			let local = root.join("updates").join("latest.json");
			local.is_file().then_some(local)
		});

	let Some(feed_path) = candidate else {
		return UpdateStatus {
			status: "offline",
			current_version: current_version.to_string(),
			active_runtime_version,
			latest_version: None,
			can_rollback,
			previous_version,
			manifest_source: None,
			message: "Offline mode — no local update manifest configured. Install bundles via `alm install --from <dir>`.".to_string(),
		};
	};

	let source = feed_path.to_string_lossy().into_owned();
	let manifest = match load_release_manifest(&feed_path) {
		Ok((_, m)) => m,
		Err(err) => {
			return UpdateStatus {
				status: "error",
				current_version: current_version.to_string(),
				active_runtime_version,
				latest_version: None,
				can_rollback,
				previous_version,
				manifest_source: Some(source),
				message: format!("Failed to read update manifest: {err}"),
			};
		}
	};

	let effective_current = active_runtime_version
		.clone()
		.unwrap_or_else(|| current_version.to_string());
	let latest = manifest.version.clone();
	match compare_semver(&latest, &effective_current) {
		Ordering::Greater => UpdateStatus {
			status: "update_available",
			current_version: current_version.to_string(),
			active_runtime_version,
			latest_version: Some(latest.clone()),
			can_rollback,
			previous_version,
			manifest_source: Some(source),
			message: format!(
				"ALM {latest} is available (currently {effective_current}). Run `alm install --from <bundle-dir>` to upgrade."
			),
		},
		Ordering::Equal | Ordering::Less => UpdateStatus {
			status: "up_to_date",
			current_version: current_version.to_string(),
			active_runtime_version,
			latest_version: Some(latest),
			can_rollback,
			previous_version,
			manifest_source: Some(source),
			message: format!("ALM {effective_current} is up to date."),
		},
	}
}

/// Format an [`InstallReport`] as a JSON object for CLI `--json` output.
pub fn install_report_to_json(report: &InstallReport) -> Value {
	let models: Vec<Value> = report
		.installed_models
		.iter()
		.map(|m| json!({ "stem": m.stem, "version": m.version }))
		.collect();
	json!({
		"version": report.version,
		"runtimeDir": report.runtime_dir.to_string_lossy(),
		"binaryPath": report.binary_path.to_string_lossy(),
		"installedModels": models,
		"verifiedFiles": report.verified_files,
		"signatureVerified": report.signature_verified,
		"previousVersion": report.previous_version,
	})
}

/// Format a [`RollbackReport`] as a JSON object for CLI `--json` output.
pub fn rollback_report_to_json(report: &RollbackReport) -> Value {
	let mut models = Map::new();
	for (task, m) in &report.restored_models {
		models.insert(
			task.clone(),
			json!({ "stem": m.stem, "version": m.version }),
		);
	}
	json!({
		"restoredRuntimeVersion": report.restored_runtime_version,
		"restoredModels": Value::Object(models),
		"rolledBackFrom": report.rolled_back_from,
	})
}

/// Convenience helper for verifying that `runtime_root::resolve_model` sees an
/// installed denoise model right after activation.
pub fn verify_active_denoise_model(root: &Path) -> Result<()> {
	let _ = runtime_root::resolve_model("denoise", "", "", root, None)?;
	Ok(())
}

/// Outcome returned by [`update_from_github`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateApplyReport {
	pub status: &'static str,
	pub version: String,
	pub previous_version: Option<String>,
	pub already_up_to_date: bool,
	pub binary_path: Option<PathBuf>,
	pub restart_required: bool,
	pub message: String,
}

/// Format an [`UpdateApplyReport`] as a JSON object for CLI and HTTP responses.
pub fn update_apply_report_to_json(report: &UpdateApplyReport) -> Value {
	json!({
		"status": report.status,
		"version": report.version,
		"previousVersion": report.previous_version,
		"alreadyUpToDate": report.already_up_to_date,
		"binaryPath": report.binary_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
		"restartRequired": report.restart_required,
		"message": report.message,
	})
}

/// Build the canonical GitHub Release archive filename for a version/platform pair.
pub fn release_asset_name(version: &str, os: &str, arch: &str) -> Result<String> {
	validate_version_segment(version, "version")?;
	let ext = match os {
		"windows" => "zip",
		"linux" | "macos" => "tar.gz",
		other => {
			return Err(Error::invalid_argument(format!(
				"unsupported target OS for release bundle: {other:?}"
			)));
		}
	};
	Ok(format!("alm-{version}-{os}-{arch}.{ext}"))
}

/// Look up the lowercase 64-hex SHA-256 digest for `filename` inside a
/// `SHA256SUMS.txt` file (`<hex>  <filename>` or `<hex> *<filename>`).
pub fn parse_sha256sums_entry(contents: &str, filename: &str) -> Option<String> {
	for line in contents.lines() {
		let trimmed = line.trim();
		if trimmed.is_empty() || trimmed.starts_with('#') {
			continue;
		}
		let mut parts = trimmed.split_whitespace();
		let Some(hash) = parts.next() else {
			continue;
		};
		let Some(raw_name) = parts.next() else {
			continue;
		};
		let name = raw_name.trim_start_matches('*');
		if name == filename
			&& let Ok(valid) = validate_sha256_hex(hash, filename)
		{
			return Some(valid);
		}
	}
	None
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
	fn drop(&mut self) {
		let _ = std::fs::remove_dir_all(&self.0);
	}
}

fn curl_binary() -> &'static str {
	if cfg!(windows) { "curl.exe" } else { "curl" }
}

fn fetch_url_to_bytes(url: &str, accept_json: bool) -> Result<Vec<u8>> {
	let mut cmd = Command::new(curl_binary());
	cmd.args(["-fsSL", "--connect-timeout", "15", "--max-time", "60"]);
	cmd.args([
		"-H",
		concat!("User-Agent: alm-updater/", env!("CARGO_PKG_VERSION")),
	]);
	if accept_json {
		cmd.args(["-H", "Accept: application/vnd.github+json"]);
	}
	cmd.arg(url);
	let out = cmd
		.output()
		.map_err(|e| Error::io("execute curl to check releases", e))?;
	if !out.status.success() {
		let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
		return Err(Error::invalid_argument(format!(
			"failed to fetch {url}: {stderr}"
		)));
	}
	Ok(out.stdout)
}

fn download_url_to_file(url: &str, dest: &Path) -> Result<()> {
	let out = Command::new(curl_binary())
		.args([
			"-fsSL",
			"--connect-timeout",
			"15",
			"--max-time",
			"600",
			"-H",
			concat!("User-Agent: alm-updater/", env!("CARGO_PKG_VERSION")),
			"-o",
		])
		.arg(dest)
		.arg(url)
		.output()
		.map_err(|e| Error::io("execute curl to download release", e))?;
	if !out.status.success() {
		let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
		return Err(Error::invalid_argument(format!(
			"failed to download {url}: {stderr}"
		)));
	}
	Ok(())
}

fn extract_release_archive(archive: &Path, dest: &Path) -> Result<()> {
	std::fs::create_dir_all(dest).map_err(|e| Error::io("create extract directory", e))?;
	#[cfg(windows)]
	{
		let tar_res = Command::new("tar.exe")
			.arg("-xf")
			.arg(archive)
			.arg("-C")
			.arg(dest)
			.output();
		if let Ok(out) = tar_res
			&& out.status.success()
		{
			return Ok(());
		}
		let ps = Command::new("powershell")
			.args([
				"-NoProfile",
				"-NonInteractive",
				"-Command",
				"Expand-Archive -LiteralPath $env:ALM_ZIP -DestinationPath $env:ALM_OUT -Force",
			])
			.env("ALM_ZIP", archive)
			.env("ALM_OUT", dest)
			.output()
			.map_err(|e| Error::io("extract release zip archive", e))?;
		if !ps.status.success() {
			let stderr = String::from_utf8_lossy(&ps.stderr).trim().to_string();
			return Err(Error::invalid_argument(format!(
				"failed to extract release archive: {stderr}"
			)));
		}
		Ok(())
	}
	#[cfg(not(windows))]
	{
		let out = Command::new("tar")
			.arg("-xzf")
			.arg(archive)
			.arg("-C")
			.arg(dest)
			.output()
			.map_err(|e| Error::io("extract release tar.gz archive", e))?;
		if !out.status.success() {
			let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
			return Err(Error::invalid_argument(format!(
				"failed to extract release archive: {stderr}"
			)));
		}
		Ok(())
	}
}

/// Download, SHA-256 verify, and atomically install the latest (or requested)
/// GitHub Release bundle for the current OS/architecture into `root`.
pub fn update_from_github(
	root: &Path,
	current_version: &str,
	target_version: Option<&str>,
) -> Result<UpdateApplyReport> {
	let resolved_version = match target_version.map(str::trim).filter(|s| !s.is_empty()) {
		Some(explicit) => {
			let cleaned = explicit.strip_prefix('v').unwrap_or(explicit);
			validate_version_segment(cleaned, "version")?;
			cleaned.to_string()
		}
		None => {
			let api_url = format!("https://api.github.com/repos/{GITHUB_REPO}/releases/latest");
			let body = fetch_url_to_bytes(&api_url, true)?;
			let doc: Value = serde_json::from_slice(&body)
				.map_err(|e| Error::invalid_argument(format!("invalid GitHub release JSON: {e}")))?;
			let tag = doc
				.get("tag_name")
				.and_then(Value::as_str)
				.ok_or_else(|| Error::invalid_argument("GitHub release response missing tag_name"))?;
			let cleaned = tag.strip_prefix('v').unwrap_or(tag);
			validate_version_segment(cleaned, "version")?;
			cleaned.to_string()
		}
	};

	let active = load_active_state(root).unwrap_or_default();
	let effective_current = active
		.runtime_version
		.clone()
		.unwrap_or_else(|| current_version.to_string());
	if target_version.is_none()
		&& compare_semver(&resolved_version, &effective_current) != Ordering::Greater
	{
		return Ok(UpdateApplyReport {
			status: "up_to_date",
			version: effective_current.clone(),
			previous_version: None,
			already_up_to_date: true,
			binary_path: None,
			restart_required: false,
			message: format!("ALM {effective_current} is already up to date."),
		});
	}

	let os = current_os();
	let arch = current_arch();
	let asset = release_asset_name(&resolved_version, os, arch)?;
	let base_url = format!("https://github.com/{GITHUB_REPO}/releases/download/v{resolved_version}");

	let stamp = std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map(|d| d.as_nanos())
		.unwrap_or(0);
	let tmp_root = std::env::temp_dir().join(format!("alm-update-{}-{stamp}", std::process::id()));
	std::fs::create_dir_all(&tmp_root)
		.map_err(|e| Error::io("create temporary update directory", e))?;
	let _guard = TempDirGuard(tmp_root.clone());

	let sums_bytes = fetch_url_to_bytes(&format!("{base_url}/SHA256SUMS.txt"), false)?;
	let sums_text = String::from_utf8(sums_bytes)
		.map_err(|_| Error::invalid_argument("SHA256SUMS.txt is not valid UTF-8"))?;
	let expected_sha = parse_sha256sums_entry(&sums_text, &asset).ok_or_else(|| {
		Error::invalid_argument(format!(
			"SHA256SUMS.txt for v{resolved_version} has no entry for {asset}"
		))
	})?;

	let archive_path = tmp_root.join(&asset);
	download_url_to_file(&format!("{base_url}/{asset}"), &archive_path)?;
	let (actual_sha, _) = sha256_file(&archive_path)?;
	if actual_sha != expected_sha {
		return Err(Error::invalid_argument(format!(
			"SHA-256 mismatch for {asset}: expected {expected_sha}, found {actual_sha}"
		)));
	}

	let extract_dir = tmp_root.join("extract");
	extract_release_archive(&archive_path, &extract_dir)?;

	let bundle_dir = extract_dir.join(format!("alm-{resolved_version}-{os}-{arch}"));
	if !bundle_dir.join("release.json").is_file() {
		return Err(Error::invalid_argument(format!(
			"extracted release archive missing {}/release.json",
			bundle_dir.display()
		)));
	}

	let report = install_bundle(&bundle_dir, root, &InstallOptions::default(), |r| {
		if !r.installed_models.is_empty() {
			verify_active_denoise_model(root)?;
		}
		Ok(())
	})?;

	Ok(UpdateApplyReport {
		status: "updated",
		version: report.version.clone(),
		previous_version: report.previous_version,
		already_up_to_date: false,
		binary_path: Some(report.binary_path),
		restart_required: true,
		message: format!(
			"Installed ALM {} into {}. Restart ALM to run the updated version.",
			report.version,
			root.display()
		),
	})
}
