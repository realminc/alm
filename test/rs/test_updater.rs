//! Host unit tests for SHA-256, ML-DSA-65 signed release bundles, atomic
//! offline installation, pre/post-activation health checks, and rollback.
//!
//! All tests run purely on CPU without acquiring a Vulkan device.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use alm::runtime_root::{ModelSource, RuntimeLayout, load_active_state, resolve_model};
use alm::serve::PROTOCOL_VERSION;
use alm::updater::{
	InstallOptions, RELEASE_SCHEMA, check_update_status, compare_semver, current_arch, current_os,
	hex_encode, install_bundle, load_public_key, parse_sha256sums_entry, release_asset_name,
	rollback, sha256_hex, sign_release_value, verify_active_denoise_model, verify_release_signature,
};
use oa::Error;
use oa::crypto::pqc::{Keypair, generate_keypair};
use serde_json::{Value, json};

static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
	let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
	let dir = std::env::temp_dir().join(format!("alm-updater-{tag}-{}-{id}", std::process::id()));
	let _ = std::fs::remove_dir_all(&dir);
	std::fs::create_dir_all(&dir).unwrap();
	dir
}

struct BundleSpec<'a> {
	version: &'a str,
	os: &'a str,
	arch: &'a str,
	binary_bytes: &'a [u8],
	model_version: &'a str,
	weights_bytes: &'a [u8],
	sign_with: Option<&'a Keypair>,
}

fn build_bundle(dir: &Path, spec: &BundleSpec<'_>) -> Value {
	let bin_name = if spec.os == "windows" {
		"alm.exe"
	} else {
		"alm"
	};
	let bin_rel = format!("bin/{bin_name}");
	let fe_rel = "frontend/index.html";
	let w_rel = format!("models/alm_4m/{}/alm_4m.oam", spec.model_version);
	let c_rel = format!("models/alm_4m/{}/alm_4m.jsonc", spec.model_version);
	let m_rel = format!("models/alm_4m/{}/manifest.json", spec.model_version);

	let fe_bytes = format!(
		"<!doctype html><head></head><body>ALM {}</body>",
		spec.version
	)
	.into_bytes();
	let cfg_bytes = b"{\"schema\":\"alm.model.v1\"}\n";
	let man_bytes = format!(
		r#"{{"schema":"oa-denoise-model-v1","name":"alm-denoise-4m-{}","arch":"alm","weights":{{"file":"alm_4m.oam","sha256":"{}","bytes":{}}}}}"#,
		spec.model_version,
		sha256_hex(spec.weights_bytes),
		spec.weights_bytes.len()
	)
	.into_bytes();

	for (rel, data) in [
		(bin_rel.as_str(), spec.binary_bytes),
		(fe_rel, fe_bytes.as_slice()),
		(w_rel.as_str(), spec.weights_bytes),
		(c_rel.as_str(), cfg_bytes.as_slice()),
		(m_rel.as_str(), man_bytes.as_slice()),
	] {
		let full = dir.join(rel);
		std::fs::create_dir_all(full.parent().unwrap()).unwrap();
		std::fs::write(&full, data).unwrap();
	}

	let mut manifest = json!({
		"schema": RELEASE_SCHEMA,
		"version": spec.version,
		"protocol": PROTOCOL_VERSION,
		"platform": {
			"os": spec.os,
			"arch": spec.arch,
		},
		"runtime": {
			"binary": bin_rel,
			"sha256": sha256_hex(spec.binary_bytes),
			"bytes": spec.binary_bytes.len(),
			"frontendDir": "frontend",
		},
		"models": [
			{
				"task": "denoise",
				"stem": "alm_4m",
				"version": spec.model_version,
				"weights": {
					"path": w_rel,
					"sha256": sha256_hex(spec.weights_bytes),
					"bytes": spec.weights_bytes.len(),
				},
				"config": {
					"path": c_rel,
					"sha256": sha256_hex(cfg_bytes),
					"bytes": cfg_bytes.len(),
				},
				"manifest": {
					"path": m_rel,
					"sha256": sha256_hex(&man_bytes),
					"bytes": man_bytes.len(),
				},
			}
		],
		"files": [
			{
				"path": fe_rel,
				"sha256": sha256_hex(&fe_bytes),
				"bytes": fe_bytes.len(),
			}
		],
	});

	if let Some(kp) = spec.sign_with {
		sign_release_value(&mut manifest, &kp.secret_key).unwrap();
	}
	std::fs::write(
		dir.join("release.json"),
		serde_json::to_string_pretty(&manifest).unwrap(),
	)
	.unwrap();
	manifest
}

#[test]
fn sha256_matches_nist_fips_180_4_vectors() {
	assert_eq!(
		sha256_hex(b""),
		"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
	);
	assert_eq!(
		sha256_hex(b"abc"),
		"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
	);
	assert_eq!(
		sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
		"248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
	);
	let many = vec![b'a'; 1000];
	assert_eq!(
		sha256_hex(&many),
		"41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
	);
}

#[test]
fn ml_dsa_65_manifest_signature_roundtrips_and_rejects_tampering() {
	let kp = generate_keypair().unwrap();
	let tmp = temp_dir("sig");
	let mut doc = build_bundle(
		&tmp,
		&BundleSpec {
			version: "0.6.0",
			os: current_os(),
			arch: current_arch(),
			binary_bytes: b"binary-v0.6.0",
			model_version: "0.6.0",
			weights_bytes: b"weights-v0.6.0",
			sign_with: Some(&kp),
		},
	);

	// Valid signature passes.
	verify_release_signature(&doc, &kp.public_key).unwrap();

	// Loading public key from raw bytes and from hex text both succeed.
	let raw_pk = tmp.join("pk.bin");
	let hex_pk = tmp.join("pk.hex");
	std::fs::write(&raw_pk, kp.public_key.as_bytes()).unwrap();
	std::fs::write(
		&hex_pk,
		format!("{}\n", hex_encode(kp.public_key.as_bytes())),
	)
	.unwrap();
	assert_eq!(load_public_key(&raw_pk).unwrap(), kp.public_key);
	assert_eq!(load_public_key(&hex_pk).unwrap(), kp.public_key);

	// Wrong public key fails closed.
	let other = generate_keypair().unwrap();
	assert!(verify_release_signature(&doc, &other.public_key).is_err());

	// 1-field tamper in manifest fails closed.
	doc["version"] = json!("0.6.1");
	assert!(verify_release_signature(&doc, &kp.public_key).is_err());

	let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn install_rejects_corrupt_digest_and_wrong_platform_without_touching_root() {
	let kp = generate_keypair().unwrap();
	let bundle = temp_dir("corrupt-bundle");
	let root = temp_dir("corrupt-root");
	let _ = std::fs::remove_dir_all(&root);

	build_bundle(
		&bundle,
		&BundleSpec {
			version: "0.6.0",
			os: current_os(),
			arch: current_arch(),
			binary_bytes: b"good-binary",
			model_version: "0.6.0",
			weights_bytes: b"good-weights",
			sign_with: Some(&kp),
		},
	);

	// Tamper with weights file on disk after manifest signing.
	std::fs::write(
		bundle.join("models/alm_4m/0.6.0/alm_4m.oam"),
		b"evil-weights",
	)
	.unwrap();

	let opts = InstallOptions {
		public_key: Some(kp.public_key.clone()),
		require_signature: true,
		skip_binary_check: true,
		..Default::default()
	};
	assert!(install_bundle(&bundle, &root, &opts, |_| Ok(())).is_err());
	// Root was never created or mutated.
	assert!(!root.exists());

	// Restore valid weights, test platform mismatch and missing-key fail-closed.
	std::fs::write(
		bundle.join("models/alm_4m/0.6.0/alm_4m.oam"),
		b"good-weights",
	)
	.unwrap();

	let bad_platform = InstallOptions {
		expected_os: Some("plan9".to_string()),
		skip_binary_check: true,
		..Default::default()
	};
	assert!(install_bundle(&bundle, &root, &bad_platform, |_| Ok(())).is_err());
	assert!(!root.exists());

	let missing_key = InstallOptions {
		public_key: None,
		require_signature: true,
		skip_binary_check: true,
		..Default::default()
	};
	assert!(install_bundle(&bundle, &root, &missing_key, |_| Ok(())).is_err());
	assert!(!root.exists());

	let _ = std::fs::remove_dir_all(&bundle);
}

#[test]
fn upgrade_explicit_rollback_and_automatic_rollback_on_post_activate_failure() {
	let kp = generate_keypair().unwrap();
	let b5 = temp_dir("bundle-050");
	let b6 = temp_dir("bundle-060");
	let b7 = temp_dir("bundle-070");
	let root = temp_dir("install-root");

	build_bundle(
		&b5,
		&BundleSpec {
			version: "0.5.0",
			os: current_os(),
			arch: current_arch(),
			binary_bytes: b"bin-0.5.0",
			model_version: "0.5.0",
			weights_bytes: b"weights-0.5.0",
			sign_with: Some(&kp),
		},
	);
	build_bundle(
		&b6,
		&BundleSpec {
			version: "0.6.0",
			os: current_os(),
			arch: current_arch(),
			binary_bytes: b"bin-0.6.0",
			model_version: "0.6.0",
			weights_bytes: b"weights-0.6.0",
			sign_with: Some(&kp),
		},
	);
	build_bundle(
		&b7,
		&BundleSpec {
			version: "0.7.0",
			os: current_os(),
			arch: current_arch(),
			binary_bytes: b"bin-0.7.0",
			model_version: "0.7.0",
			weights_bytes: b"weights-0.7.0",
			sign_with: Some(&kp),
		},
	);

	let opts = InstallOptions {
		public_key: Some(kp.public_key.clone()),
		require_signature: true,
		skip_binary_check: true,
		..Default::default()
	};

	// 1. Install 0.5.0 cleanly.
	let r5 = install_bundle(&b5, &root, &opts, |_| verify_active_denoise_model(&root)).unwrap();
	assert_eq!(r5.version, "0.5.0");
	assert!(r5.signature_verified);
	assert_eq!(r5.previous_version, None);
	assert_eq!(
		resolve_model("denoise", "", "", &root, None)
			.unwrap()
			.version,
		"0.5.0"
	);
	assert!(
		RuntimeLayout::new(&root)
			.runtime_frontend_dir("0.5.0")
			.join("index.html")
			.is_file()
	);

	// Rollback fails when there is no previous version yet.
	assert!(rollback(&root).is_err());

	// 2. Upgrade 0.5.0 -> 0.6.0.
	let r6 = install_bundle(&b6, &root, &opts, |_| verify_active_denoise_model(&root)).unwrap();
	assert_eq!(r6.version, "0.6.0");
	assert_eq!(r6.previous_version.as_deref(), Some("0.5.0"));
	let active = load_active_state(&root).unwrap();
	assert_eq!(active.runtime_version.as_deref(), Some("0.6.0"));
	assert_eq!(
		active
			.previous
			.as_ref()
			.and_then(|p| p.runtime_version.as_deref()),
		Some("0.5.0")
	);
	let resolved6 = resolve_model("denoise", "", "", &root, None).unwrap();
	assert_eq!(resolved6.version, "0.6.0");
	assert_eq!(resolved6.source, ModelSource::RuntimeRoot);

	// 3. Explicit rollback returns to 0.5.0 cleanly.
	let rb = rollback(&root).unwrap();
	assert_eq!(rb.restored_runtime_version.as_deref(), Some("0.5.0"));
	assert_eq!(rb.rolled_back_from.as_deref(), Some("0.6.0"));
	assert_eq!(
		resolve_model("denoise", "", "", &root, None)
			.unwrap()
			.version,
		"0.5.0"
	);

	// 4. Failed post-activation check on 0.7.0 automatically rolls back to 0.5.0.
	let err = install_bundle(&b7, &root, &opts, |_| {
		Err(Error::internal("simulated post-activation crash"))
	})
	.unwrap_err();
	assert!(err.to_string().contains("rolled back"));
	assert_eq!(
		load_active_state(&root).unwrap().runtime_version.as_deref(),
		Some("0.5.0")
	);
	assert_eq!(
		resolve_model("denoise", "", "", &root, None)
			.unwrap()
			.version,
		"0.5.0"
	);

	// 5. Update status check compares semver against local feed manifest cleanly.
	let feed_path = b7.join("release.json");
	let avail = check_update_status(&root, "0.5.0", Some(&feed_path));
	assert_eq!(avail.status, "update_available");
	assert_eq!(avail.latest_version.as_deref(), Some("0.7.0"));
	assert!(avail.can_rollback);

	let same_feed = b5.join("release.json");
	let up_to_date = check_update_status(&root, "0.5.0", Some(&same_feed));
	assert_eq!(up_to_date.status, "up_to_date");

	assert_eq!(
		compare_semver("0.6.1", "0.6.0"),
		std::cmp::Ordering::Greater
	);
	assert_eq!(
		compare_semver("0.6.0-beta.1", "0.6.0"),
		std::cmp::Ordering::Less
	);

	for d in [&b5, &b6, &b7, &root] {
		let _ = std::fs::remove_dir_all(d);
	}
}

#[cfg(unix)]
#[test]
fn pre_activation_binary_health_check_executes_and_cleans_up_on_failure() {
	let good_bundle = temp_dir("exec-good");
	let bad_bundle = temp_dir("exec-bad");
	let root = temp_dir("exec-root");

	build_bundle(
		&good_bundle,
		&BundleSpec {
			version: "0.6.0",
			os: current_os(),
			arch: current_arch(),
			binary_bytes: b"#!/bin/sh\necho 0.6.0\n",
			model_version: "0.6.0",
			weights_bytes: b"w-good",
			sign_with: None,
		},
	);
	build_bundle(
		&bad_bundle,
		&BundleSpec {
			version: "0.6.1",
			os: current_os(),
			arch: current_arch(),
			binary_bytes: b"#!/bin/sh\necho broken >&2\nexit 1\n",
			model_version: "0.6.1",
			weights_bytes: b"w-bad",
			sign_with: None,
		},
	);

	let opts = InstallOptions {
		skip_binary_check: false,
		..Default::default()
	};
	let ok = install_bundle(&good_bundle, &root, &opts, |_| Ok(())).unwrap();
	assert_eq!(ok.version, "0.6.0");

	// Failing binary is rejected before active.json flips and its staged dir is cleaned up.
	assert!(install_bundle(&bad_bundle, &root, &opts, |_| Ok(())).is_err());
	assert_eq!(
		load_active_state(&root).unwrap().runtime_version.as_deref(),
		Some("0.6.0")
	);
	assert!(
		!RuntimeLayout::new(&root)
			.runtime_version_dir("0.6.1")
			.exists()
	);

	for d in [&good_bundle, &bad_bundle, &root] {
		let _ = std::fs::remove_dir_all(d);
	}
}

#[test]
fn sha256sums_parser_and_release_asset_names_match_all_supported_platforms() {
	assert_eq!(
		release_asset_name("0.9.1", "linux", "x86_64").unwrap(),
		"alm-0.9.1-linux-x86_64.tar.gz"
	);
	assert_eq!(
		release_asset_name("0.9.1", "macos", "aarch64").unwrap(),
		"alm-0.9.1-macos-aarch64.tar.gz"
	);
	assert_eq!(
		release_asset_name("0.9.1", "windows", "x86_64").unwrap(),
		"alm-0.9.1-windows-x86_64.zip"
	);
	assert!(release_asset_name("0.9.1", "plan9", "x86_64").is_err());

	let sums = concat!(
		"# release checksums\n",
		"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA  alm-0.9.1-linux-x86_64.tar.gz\n",
		"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb *alm-0.9.1-windows-x86_64.zip\n",
		"not-a-valid-sha  alm-0.9.1-macos-aarch64.tar.gz\n",
	);
	assert_eq!(
		parse_sha256sums_entry(sums, "alm-0.9.1-linux-x86_64.tar.gz").as_deref(),
		Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
	);
	assert_eq!(
		parse_sha256sums_entry(sums, "alm-0.9.1-windows-x86_64.zip").as_deref(),
		Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
	);
	assert_eq!(
		parse_sha256sums_entry(sums, "alm-0.9.1-macos-aarch64.tar.gz"),
		None
	);
}
