#!/usr/bin/env python3
"""Stage the derived `tts/v1` pack from the extracted oads ljspeech corpus.

Same contract as `denoise/v1`: `splits/*.json` enumerate clip membership by
identity, `manifest.json` inventories every staged file with byte count and
SHAKE256-256 digest so `oa::audio::{load_pack_manifest, verify_pack,
load_split}` can verify the staged tree, and `transcripts.json` maps utterance
stems to normalized text (same scheme as `asr/v1`).

LJSpeech is single-speaker, so splits are keyed by sorted clip id: every 40th
to dev, every 40th offset by 20 to test (~2.5% each), remainder to train.
Clips are hardlinked (same filesystem as the oads cache) with a copy fallback;
clip ids are sequential per split in sorted path order, stable across
re-stages. Nothing here fetches data; `ljspeech` must already be extracted
under the oads cache root (`<root>/<pack>/<version>/extracted/`).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

DIGEST_ALGORITHM = "shake256"
PACK_VERSION = "tts-v1"
SOURCE_PACK = "ljspeech"
SPLIT_STRIDE, DEV_OFFSET, TEST_OFFSET = 40, 0, 20

# Transcript vocabulary: a-z, space, apostrophe — everything else dropped
# (matches tts.rs `char_ids`). Lowercase, collapse whitespace.
VALID_CHARS = re.compile(r"[^a-z' ]")
WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
	text = WHITESPACE.sub(" ", VALID_CHARS.sub("", text.lower())).strip()
	return re.sub(r"'(?![a-z])|(?<![a-z])'", "", text)  # stray apostrophes


def stage(root: Path, data_dir: Path, dry_run: bool):
	extracted = root / SOURCE_PACK / "1.1.0" / "extracted"
	metadata = extracted / "metadata.csv"
	wavs = extracted / "wavs"
	if not metadata.exists():
		raise SystemExit(f"missing {metadata} — ensure the oads ljspeech pack first")

	records = {}
	for line in metadata.read_text().splitlines():
		parts = line.split("|")
		if len(parts) < 3:
			continue
		text = normalize(parts[2] or parts[1])
		if text:
			records[parts[0]] = text
	if not records:
		raise SystemExit("metadata.csv yielded no usable transcripts")

	grouped = {"train": [], "dev": [], "test": []}
	transcripts = {}
	for index, stem in enumerate(sorted(records)):
		src = wavs / f"{stem}.wav"
		if not src.exists():
			continue
		split = "dev" if index % SPLIT_STRIDE == DEV_OFFSET else (
			"test" if index % SPLIT_STRIDE == TEST_OFFSET else "train"
		)
		grouped[split].append((Path("clips") / f"{stem}.wav", src))
		transcripts[stem] = records[stem]

	pack_root = Path(data_dir) / "tts" / "v1"
	out_splits = {}
	staged = []
	for name in ("train", "dev", "test"):
		clips = []
		for clip_id, (rel, src) in enumerate(grouped[name]):
			clips.append({
				"id": clip_id,
				"kind": "clean",
				"path": str(rel),
				"speaker": "ljspeech",
			})
			staged.append((rel, src))
		out_splits[name] = {"split": name, "clips": clips}
	summary = {name: len(out_splits[name]["clips"]) for name in out_splits}

	if dry_run:
		return pack_root, summary

	pack_root.mkdir(parents=True, exist_ok=True)
	files = []
	for rel, src in staged:
		dst = pack_root / rel
		dst.parent.mkdir(parents=True, exist_ok=True)
		if dst.exists() and dst.samefile(src):
			pass
		else:
			if dst.exists():
				dst.unlink()
			try:
				os.link(src, dst)
			except OSError:
				shutil.copy2(src, dst)
		data = src.read_bytes()
		files.append({
			"path": str(rel),
			"bytes": len(data),
			"algorithm": DIGEST_ALGORITHM,
			"digest": hashlib.new(DIGEST_ALGORITHM, data).hexdigest(32),
		})

	splits_dir = pack_root / "splits"
	splits_dir.mkdir(exist_ok=True)
	for name, payload in out_splits.items():
		(splits_dir / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n")

	transcript_path = pack_root / "transcripts.json"
	transcript_path.write_text(json.dumps(transcripts, indent=1) + "\n")
	for rel in ("transcripts.json",):
		data = transcript_path.read_bytes()
		files.append({
			"path": rel,
			"bytes": len(data),
			"algorithm": DIGEST_ALGORITHM,
			"digest": hashlib.new(DIGEST_ALGORITHM, data).hexdigest(32),
		})
	for name in out_splits:
		rel = f"splits/{name}.json"
		data = (splits_dir / f"{name}.json").read_bytes()
		files.append({
			"path": rel,
			"bytes": len(data),
			"algorithm": DIGEST_ALGORITHM,
			"digest": hashlib.new(DIGEST_ALGORITHM, data).hexdigest(32),
		})

	files.sort(key=lambda f: f["path"])
	(pack_root / "manifest.json").write_text(
		json.dumps({"version": PACK_VERSION, "files": files}, indent=1) + "\n"
	)
	return pack_root, summary


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--root",
		default=os.environ.get("OADS_ROOT", str(Path.home() / ".oads")),
		help="oads cache root containing extracted packs",
	)
	parser.add_argument(
		"--data-dir",
		default=os.environ.get("ALM_DATA_DIR", "../oa-dev/var/data"),
		help="staged data root (pack lands at <data-dir>/tts/v1)",
	)
	parser.add_argument("--dry-run", action="store_true")
	args = parser.parse_args()
	pack_root, summary = stage(Path(args.root), Path(args.data_dir), args.dry_run)
	print(f"tts/v1 at {pack_root}: {summary}")


if __name__ == "__main__":
	main()
