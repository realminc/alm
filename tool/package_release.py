#!/usr/bin/env python3
"""Package an offline ALM release bundle (`alm.release.v1`).

Stages the compiled `alm` binary, built Studio frontend assets, and active
denoise model (`.oam`, `.jsonc`, optional `manifest.json`) into a self-contained
bundle directory with exact SHA-256 digests and byte lengths in `release.json`,
then writes a `.tar.gz` (Linux/macOS) or `.zip` (Windows) release archive.

Installed on any machine via:
    alm install --from <unpacked-bundle-dir> [--pubkey <ml-dsa-65.pub>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE_SCHEMA = "alm.release.v1"
PROTOCOL_VERSION = "alm.v1"


def detect_cargo_version() -> str:
    cargo = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', cargo, re.MULTILINE)
    return match.group(1) if match else "0.9.0"


def canonical_os(raw: str | None = None) -> str:
    value = (raw or platform.system()).strip().lower()
    if value in ("linux",):
        return "linux"
    if value in ("darwin", "macos", "osx"):
        return "macos"
    if value in ("windows", "win32", "win"):
        return "windows"
    return value


def canonical_arch(raw: str | None = None) -> str:
    value = (raw or platform.machine()).strip().lower()
    if value in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if value in ("aarch64", "arm64"):
        return "aarch64"
    return value


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(64 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def copy_entry(src: Path, dst: Path) -> tuple[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return sha256_file(dst)


def write_archive(bundle_dir: Path, target_os: str, archive_format: str) -> Path:
    fmt = archive_format
    if fmt == "auto":
        fmt = "zip" if target_os == "windows" else "tar.gz"
    if fmt == "zip":
        archive = bundle_dir.parent / f"{bundle_dir.name}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(bundle_dir.rglob("*")):
                if file_path.is_file():
                    arcname = f"{bundle_dir.name}/{file_path.relative_to(bundle_dir).as_posix()}"
                    zf.write(file_path, arcname)
        return archive
    archive = bundle_dir.parent / f"{bundle_dir.name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(bundle_dir, arcname=bundle_dir.name)
    return archive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package an offline ALM release bundle.")
    parser.add_argument("--version", default=detect_cargo_version(), help="Release semver string")
    parser.add_argument("--os", dest="target_os", default=None, help="Target OS (linux|macos|windows)")
    parser.add_argument("--arch", dest="target_arch", default=None, help="Target arch (x86_64|aarch64)")
    parser.add_argument(
        "--binary",
        default=None,
        help="Path to compiled alm binary (default: bin/release/alm[.exe])",
    )
    parser.add_argument(
        "--frontend",
        default=str(ROOT / "bin/release/frontend"),
        help="Path to built Studio frontend directory",
    )
    parser.add_argument("--stem", default="alm_4m", help="Bundled denoise model stem")
    parser.add_argument("--model-version", default=None, help="Model version (defaults to --version)")
    parser.add_argument("--model", default=None, help="Path to denoise .oam weights")
    parser.add_argument("--model-config", default=None, help="Path to model .jsonc config")
    parser.add_argument("--model-manifest", default=None, help="Optional model manifest.json")
    parser.add_argument("--no-model", action="store_true", help="Build a runtime-only bundle without model weights")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "var/release"),
        help="Parent output directory for bundle folder and archive",
    )
    parser.add_argument(
        "--archive",
        choices=("auto", "tar.gz", "zip", "none"),
        default="auto",
        help="Archive format to emit alongside the unpacked bundle directory",
    )
    args = parser.parse_args(argv)

    target_os = canonical_os(args.target_os)
    target_arch = canonical_arch(args.target_arch)
    bin_name = "alm.exe" if target_os == "windows" else "alm"
    binary_src = Path(args.binary) if args.binary else ROOT / "bin/release" / bin_name
    frontend_src = Path(args.frontend)

    if not binary_src.is_file():
        print(f"error: runtime binary not found: {binary_src}", file=sys.stderr)
        return 1
    if not (frontend_src / "index.html").is_file():
        print(
            f"error: built Studio frontend not found at {frontend_src} (run `bun run --bun build`)",
            file=sys.stderr,
        )
        return 1

    out_parent = Path(args.out_dir)
    bundle_name = f"alm-{args.version}-{target_os}-{target_arch}"
    bundle_dir = out_parent / bundle_name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage runtime binary.
    bin_rel = f"bin/{bin_name}"
    bin_dst = bundle_dir / bin_rel
    bin_sha, bin_bytes = copy_entry(binary_src, bin_dst)
    if target_os != "windows":
        os.chmod(bin_dst, 0o755)

    # 2. Stage Studio frontend files.
    files_manifest: list[dict[str, object]] = []
    for src_file in sorted(frontend_src.rglob("*")):
        if not src_file.is_file():
            continue
        rel_in_fe = src_file.relative_to(frontend_src).as_posix()
        rel_path = f"frontend/{rel_in_fe}"
        sha, size = copy_entry(src_file, bundle_dir / rel_path)
        files_manifest.append({"path": rel_path, "sha256": sha, "bytes": size})

    # 3. Stage optional denoise model.
    models_manifest: list[dict[str, object]] = []
    if not args.no_model:
        stem = args.stem
        model_ver = args.model_version or args.version
        weights_src = Path(args.model) if args.model else ROOT / "var/model/prod/alm" / f"{stem}.oam"
        config_src = (
            Path(args.model_config)
            if args.model_config
            else ROOT / "var/config/model" / f"{stem}.jsonc"
        )
        manifest_src = (
            Path(args.model_manifest)
            if args.model_manifest
            else weights_src.parent / "manifest.json"
        )
        if not weights_src.is_file():
            print(
                f"error: model weights not found: {weights_src} (pass --model or --no-model)",
                file=sys.stderr,
            )
            return 1
        if not config_src.is_file():
            print(f"error: model config not found: {config_src}", file=sys.stderr)
            return 1

        model_prefix = f"models/{stem}/{model_ver}"
        w_rel = f"{model_prefix}/{stem}.oam"
        c_rel = f"{model_prefix}/{stem}.jsonc"
        w_sha, w_bytes = copy_entry(weights_src, bundle_dir / w_rel)
        c_sha, c_bytes = copy_entry(config_src, bundle_dir / c_rel)
        entry: dict[str, object] = {
            "task": "denoise",
            "stem": stem,
            "version": model_ver,
            "weights": {"path": w_rel, "sha256": w_sha, "bytes": w_bytes},
            "config": {"path": c_rel, "sha256": c_sha, "bytes": c_bytes},
        }
        if manifest_src.is_file():
            m_rel = f"{model_prefix}/manifest.json"
            m_sha, m_bytes = copy_entry(manifest_src, bundle_dir / m_rel)
            entry["manifest"] = {"path": m_rel, "sha256": m_sha, "bytes": m_bytes}
        models_manifest.append(entry)

    manifest_doc = {
        "schema": RELEASE_SCHEMA,
        "version": args.version,
        "protocol": PROTOCOL_VERSION,
        "platform": {"os": target_os, "arch": target_arch},
        "runtime": {
            "binary": bin_rel,
            "sha256": bin_sha,
            "bytes": bin_bytes,
            "frontendDir": "frontend",
        },
        "models": models_manifest,
        "files": files_manifest,
    }
    manifest_path = bundle_dir / "release.json"
    manifest_path.write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Packaged bundle: {bundle_dir}")
    print(f"  runtime:  {bin_rel} ({bin_bytes} bytes, sha256={bin_sha[:12]}...)")
    print(f"  frontend: {len(files_manifest)} files")
    print(f"  models:   {len(models_manifest)}")
    if args.archive != "none":
        archive_path = write_archive(bundle_dir, target_os, args.archive)
        arch_sha, arch_bytes = sha256_file(archive_path)
        print(f"  archive:  {archive_path} ({arch_bytes} bytes, sha256={arch_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
