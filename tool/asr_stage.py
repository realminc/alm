#!/usr/bin/env python3
"""Stage the derived `asr/v1` LibriSpeech pack from OADS extracted trees.

Reads the extracted OADS LibriSpeech packs under `--oads` (default `~/.oads`):
  - `librispeech_train/1.0.0/extracted`  -> `splits/train.json` (`train-clean-360`)
  - `librispeech/1.0.0/extracted`        -> `splits/dev.json` (`dev-clean`)
  - `librispeech_eval/1.0.0/extracted`   -> `splits/{dev-other,test-clean,test-other}.json`

Writes a content-addressed pack under `<data-dir>/asr/v1` matching the
`denoise/v1` / `tts/v1` contract so `oa::audio::load_split` loads every split
unchanged. Clips are hardlinked with copy fallback. Training clips are filtered
to <= 15 s (240,000 samples), normalized transcript length 1..=255 chars, and
strict CTC admissibility at the 25 Hz (40 ms / 640-sample) subsampled frame
rate (`T_sub >= len(text) + adjacent_equal_char_pairs`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

DIGEST_ALGORITHM = "shake256"
PACK_VERSION = "asr-v1"
MAX_TRAIN_SAMPLES = 15 * 16_000
MAX_TRANSCRIPT_CHARS = 255
STT_HOP = 160
STT_SUBSAMPLE = 4
VALID_CHARS = re.compile(r"[^a-z ]+")


def normalize(text: str) -> str:
	return " ".join(VALID_CHARS.sub("", text.lower()).split())


def ctc_admissible(samples: int, text: str) -> bool:
	if not text or len(text) > MAX_TRANSCRIPT_CHARS:
		return False
	mel_frames = samples // STT_HOP + 1
	sub_frames = (mel_frames + STT_SUBSAMPLE - 1) // STT_SUBSAMPLE
	repeats = sum(1 for a, b in zip(text, text[1:]) if a == b)
	return sub_frames >= len(text) + repeats


def shake256_file(path: Path) -> tuple[int, str]:
	digest = hashlib.shake_256()
	size = 0
	with open(path, "rb") as handle:
		while chunk := handle.read(1 << 20):
			size += len(chunk)
			digest.update(chunk)
	return size, digest.hexdigest(32)


def link_or_copy(src: Path, dst: Path) -> None:
	if dst.exists():
		return
	try:
		os.link(src, dst)
	except OSError:
		shutil.copy2(src, dst)


def load_flat_index(extracted: Path, filter_train: bool) -> list[tuple[str, str, Path, str]]:
	index_csv = extracted / "index.csv"
	if not index_csv.is_file():
		raise SystemExit(f"missing {index_csv} — stage the OADS LibriSpeech pack first")
	flac_root = extracted / "flac"
	items: list[tuple[str, str, Path, str]] = []
	with open(index_csv, newline="") as handle:
		for row in csv.reader(handle):
			if len(row) < 4:
				continue
			utt_id, speaker, samples_s, raw_text = row[0], row[1], row[2], row[3]
			samples = int(samples_s)
			text = normalize(raw_text)
			if not text:
				continue
			if filter_train:
				if samples > MAX_TRAIN_SAMPLES or not ctc_admissible(samples, text):
					continue
			parts = utt_id.split("-")
			if len(parts) < 3:
				continue
			src = flac_root / parts[0] / parts[1] / f"{utt_id}.flac"
			if src.is_file():
				items.append((utt_id, speaker, src, text))
	items.sort(key=lambda entry: entry[0])
	return items


def load_eval_index(extracted: Path) -> dict[str, list[tuple[str, str, Path, str]]]:
	index_csv = extracted / "index.csv"
	if not index_csv.is_file():
		return {}
	flac_root = extracted / "flac"
	grouped: dict[str, list[tuple[str, str, Path, str]]] = {}
	with open(index_csv, newline="") as handle:
		for row in csv.reader(handle):
			if len(row) < 5:
				continue
			utt_id, split, speaker, _samples_s, raw_text = row[0], row[1], row[2], row[3], row[4]
			text = normalize(raw_text)
			if not text:
				continue
			parts = utt_id.split("-")
			if len(parts) < 3:
				continue
			src = flac_root / split / parts[0] / parts[1] / f"{utt_id}.flac"
			if src.is_file():
				grouped.setdefault(split, []).append((utt_id, speaker, src, text))
	for entries in grouped.values():
		entries.sort(key=lambda entry: entry[0])
	return grouped


def resolve_data_dir() -> Path:
	for variable in ("ALM_DATA_DIR", "OA_DATA_DIR"):
		value = os.environ.get(variable)
		if value:
			return Path(value)
	return Path(__file__).resolve().parents[2] / "oa-dev" / "var" / "data"


def stage(oads_root: Path, data_dir: Path, dry_run: bool) -> None:
	train_items = load_flat_index(oads_root / "librispeech_train" / "1.0.0" / "extracted", True)
	dev_items = load_flat_index(oads_root / "librispeech" / "1.0.0" / "extracted", False)
	eval_splits = load_eval_index(oads_root / "librispeech_eval" / "1.0.0" / "extracted")

	splits: dict[str, list[tuple[str, str, Path, str]]] = {
		"train": train_items,
		"dev": dev_items,
	}
	for name in ("dev-other", "test-clean", "test-other"):
		if name in eval_splits:
			splits[name] = eval_splits[name]

	if dry_run:
		for name, entries in splits.items():
			print(f"asr/v1 {name}: {len(entries)} clips")
		return

	pack_root = data_dir / "asr" / "v1"
	clips_dir = pack_root / "clips"
	splits_dir = pack_root / "splits"
	clips_dir.mkdir(parents=True, exist_ok=True)
	splits_dir.mkdir(parents=True, exist_ok=True)

	transcripts: dict[str, str] = {}
	to_stage: list[tuple[str, Path, Path]] = []
	seen_rel: set[str] = set()
	clip_id = 0
	for split_name, entries in splits.items():
		split_clips = []
		for utt_id, speaker, src, text in entries:
			rel = f"clips/{utt_id}.flac"
			dst = pack_root / rel
			transcripts[utt_id] = text
			split_clips.append({
				"id": clip_id,
				"kind": "clean",
				"path": rel,
				"speaker": speaker,
			})
			clip_id += 1
			if rel not in seen_rel:
				seen_rel.add(rel)
				to_stage.append((rel, src, dst))
		(splits_dir / f"{split_name}.json").write_text(
			json.dumps({"split": split_name, "clips": split_clips}, indent=1) + "\n"
		)

	(pack_root / "transcripts.json").write_text(
		json.dumps(transcripts, sort_keys=True, indent=1) + "\n"
	)

	def stage_one(entry: tuple[str, Path, Path]) -> dict[str, object]:
		rel, src, dst = entry
		link_or_copy(src, dst)
		size, digest = shake256_file(dst)
		return {
			"path": rel,
			"bytes": size,
			"algorithm": DIGEST_ALGORITHM,
			"digest": digest,
		}

	with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as pool:
		manifest_files = list(pool.map(stage_one, to_stage))

	for extra in sorted(
		[pack_root / "transcripts.json", *(splits_dir / f"{name}.json" for name in splits)]
	):
		size, digest = shake256_file(extra)
		manifest_files.append({
			"path": str(extra.relative_to(pack_root)),
			"bytes": size,
			"algorithm": DIGEST_ALGORITHM,
			"digest": digest,
		})
	manifest_files.sort(key=lambda item: str(item["path"]))

	(pack_root / "manifest.json").write_text(
		json.dumps({"version": PACK_VERSION, "files": manifest_files}, indent=1) + "\n"
	)
	counts = ", ".join(f"{name}={len(entries)}" for name, entries in splits.items())
	print(f"staged {pack_root} ({counts}; {len(manifest_files)} files hashed)")


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--oads",
		type=Path,
		default=Path(os.environ.get("OADS_DIR", str(Path.home() / ".oads"))),
		help="OADS cache root (default: $OADS_DIR or ~/.oads)",
	)
	parser.add_argument(
		"--data-dir",
		type=Path,
		default=resolve_data_dir(),
		help="target data root (default: $ALM_DATA_DIR, $OA_DATA_DIR, or ../oa-dev/var/data)",
	)
	parser.add_argument("--dry-run", action="store_true", help="count splits without writing files")
	args = parser.parse_args()
	stage(args.oads, args.data_dir, args.dry_run)


if __name__ == "__main__":
	main()
