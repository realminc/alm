#!/usr/bin/env python3
"""Stage the commercial-cleared 48 kHz-capable `denoise/v1` pack from oads.

All included sources are commercially cleared (CC0-1.0, CC-BY-3.0, CC-BY-4.0,
or Apache-2.0) and speech-filtered so the noise pool contains pure acoustic,
environmental, and music textures matching the Microsoft DNS / DeepFilterNet
training contract:

- Clean speech (native bandwidth preserved; bandwidth-aware Nyquist masking
  prevents 16/24 kHz targets from brick-walling upper 48 kHz bands):
  - `voicebank_demand` (48 kHz, CC-BY-4.0): upstream train/test; dev holds out
    4 train speakers.
  - `vctk` (48 kHz FLAC `mic1`, CC-BY-4.0, optional): automatically included
    when `~/.oads/vctk/0.92.0/extracted/index_mic1.csv` exists; speakers
    present in VoiceBank-DEMAND inherit their VBD split (preventing speaker
    leakage into VBD dev/test), remaining speakers split disjointly 10/10/80.
  - `libritts_r` (24 kHz, CC-BY-4.0): upstream speaker-disjoint
    train-clean-100 / dev-clean / test-clean.
  - `ljspeech` (22.05 kHz, CC0-1.0, optional): included in `train` only
    (single speaker) when `~/.oads/ljspeech/1.1.0/extracted/lengths.csv` exists.
  - `librispeech_train` (16 kHz, CC-BY-4.0): speaker-disjoint stride 20
    (dev/test ~5% each).
  - `fleurs` (16 kHz, CC-BY-4.0): upstream train / dev / test multilingual speech.
- Noise (CC0 / CC-BY / Apache-2.0, speech-tagged clips excluded):
  - `fsd50k` (44.1 kHz): CC0-1.0 + CC-BY-3.0 clips only (`license_id in {0, 1}`),
    minus human-voice/speech/singing tags; uploader-disjoint upstream splits
    (`train` -> train, `val` -> dev, `eval` split evenly across test / heldout-noise).
  - `demand`: native 48 kHz tracks across 17 real environments (`<ENV>/48k`),
    environment-disjoint holdout (`PSTATION`/`DKITCHEN` -> dev, `PRESTO`/`TCAR`
    -> test, `PCAFETER`/`STRAFFIC` -> heldout-noise, remaining 11 -> train).
  - `musan`: `noise` and `music` partitions (CC-BY-4.0), spread stride 10.
  - `rirs_noises`: `pointsource_noises` (Apache-2.0), spread stride 10.
- Room Impulse Responses (Apache-2.0; supplemented online by full-band 48 kHz
  synthetic RIRs during training):
  - `rirs_noises` (OpenSLR28 real + simulated RIRs), spread stride 20.
  - `sim_rir` (OpenSLR26 synthetic rooms), room-disjoint stride 20.

Excluded for commercial clearance or task purity: `esc50` (CC-BY-NC),
`ravdess_speech` (CC-BY-NC-SA), `gtzan` (research-only), `tau_urban`
(non-commercial), `musdb18` (CC-BY-NC-SA), `fsd50k` NC/Sampling+ rows,
`musan/speech`, and `mini_speech_commands`.

Staged clips are hardlinked into `<data_dir>/denoise/v1` (same filesystem as
the oads cache) with a copy fallback. Clip ids are sequential per split in
sorted path order, stable across re-stages.
"""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

DIGEST_ALGORITHM = "shake256"

VBD_DEV_POSITIONS = (6, 13, 20, 27)
VCTK_DEV_STRIDE, VCTK_DEV_OFFSET = 20, 2
VCTK_TEST_STRIDE, VCTK_TEST_OFFSET = 20, 12
LS_DEV_STRIDE, LS_DEV_OFFSET = 20, 0
LS_TEST_STRIDE, LS_TEST_OFFSET = 20, 10
NOISE_STRIDE = 10
NOISE_DEV_OFFSET = 3
NOISE_TEST_OFFSET = 7
RIR_STRIDE = 20
RIR_DEV_OFFSET = 1
RIR_TEST_OFFSET = 11

# Commercial-cleared FSD50K license indices (see licenses.txt: 0=CC0-1.0, 1=CC-BY-3.0).
FSD50K_COMMERCIAL_LICENSES = frozenset({"0", "1"})

# Exclude human-voice/speech/singing tags from FSD50K so the denoiser never
# treats clean speech as a noise target.
FSD50K_SPEECH_TAGS = frozenset({
	"Speech",
	"Male_speech_and_man_speaking",
	"Female_speech_and_woman_speaking",
	"Child_speech_and_kid_speaking",
	"Conversation",
	"Narration_and_monologue",
	"Singing",
	"Choir",
	"Chant",
	"Human_voice",
	"Whispering",
	"Screaming",
	"Shout",
	"Yell",
	"Babbling",
	"Speech_synthesizer",
})

# Environment-disjoint holdout for DEMAND real environments.
DEMAND_DEV_ENVS = frozenset({"PSTATION", "DKITCHEN"})
DEMAND_TEST_ENVS = frozenset({"PRESTO", "TCAR"})
DEMAND_HELDOUT_ENVS = frozenset({"PCAFETER", "STRAFFIC"})

# Every collected item is (split_or_None, rel_template, src, kind, speaker,
# environment); rel_template may contain a {split} placeholder resolved once
# the split is decided.


def read_index(extracted):
	path = extracted / "index.csv"
	if not path.exists():
		raise SystemExit(
			f"missing {path}: load the oads pack first so its extracted tree exists"
		)
	with open(path, newline="") as handle:
		return list(csv.reader(handle))


def collect_voicebank(extracted):
	"""VBD clean into train/dev/test by upstream split + dev speaker holdout."""
	rows = read_index(extracted)
	train_speakers = sorted(
		{row[0].split("/")[1].split("_")[0] for row in rows if row[0].startswith("train/")}
	)
	dev_speakers = {train_speakers[i] for i in VBD_DEV_POSITIONS}
	items = []
	for row in rows:
		upstream, stem = row[0].split("/")
		speaker = stem.split("_")[0]
		split = "test" if upstream == "test" else ("dev" if speaker in dev_speakers else "train")
		src = extracted / "clean" / upstream / f"{stem}.wav"
		rel = Path("clean/voicebank_demand") / split / f"{stem}.wav"
		items.append((split, rel, src, "clean", speaker, None))
	return items


def vbd_speaker_split_map(vbd_items):
	"""Map each VoiceBank-DEMAND speaker id (`pNNN`) to its assigned split."""
	splits = {}
	for split, _, _, _, speaker, _ in vbd_items:
		if speaker is not None:
			splits[speaker] = split
	return splits


def collect_vctk(extracted, vbd_speaker_splits):
	"""Optional VCTK 48 kHz FLAC (`mic1`), speaker-disjoint with VBD splits."""
	index_path = extracted / "index_mic1.csv"
	if not index_path.exists():
		return []
	with open(index_path, newline="") as handle:
		rows = list(csv.reader(handle))
	extra_speakers = sorted({row[1] for row in rows if row[1] not in vbd_speaker_splits})
	split_of = dict(vbd_speaker_splits)
	for i, speaker in enumerate(extra_speakers):
		if i % VCTK_DEV_STRIDE == VCTK_DEV_OFFSET:
			split_of[speaker] = "dev"
		elif i % VCTK_TEST_STRIDE == VCTK_TEST_OFFSET:
			split_of[speaker] = "test"
		else:
			split_of[speaker] = "train"
	items = []
	for row in rows:
		file_id, speaker = row[0], row[1]
		split = split_of[speaker]
		src = extracted / "flac" / speaker / f"{file_id}_mic1.flac"
		rel = Path("clean/vctk") / split / f"{file_id}_mic1.flac"
		items.append((split, rel, src, "clean", f"vctk_{speaker}", None))
	return items


def collect_ljspeech(extracted):
	"""Optional LJSpeech 22.05 kHz CC0 clean speech (train-only: single speaker)."""
	lengths_path = extracted / "lengths.csv"
	if not lengths_path.exists():
		return []
	with open(lengths_path, newline="") as handle:
		rows = list(csv.reader(handle))
	items = []
	for row in rows:
		if not row:
			continue
		stem = row[0]
		src = extracted / "wavs" / f"{stem}.wav"
		rel = Path("clean/ljspeech") / "train" / f"{stem}.wav"
		items.append(("train", rel, src, "clean", "ljspeech", None))
	return items


def collect_librispeech(extracted):
	"""LibriSpeech-360 clean into speaker-disjoint train/dev/test."""
	rows = read_index(extracted)
	speakers = sorted({row[1] for row in rows})
	split_of = {}
	for i, speaker in enumerate(speakers):
		if i % LS_DEV_STRIDE == LS_DEV_OFFSET:
			split_of[speaker] = "dev"
		elif i % LS_TEST_STRIDE == LS_TEST_OFFSET:
			split_of[speaker] = "test"
		else:
			split_of[speaker] = "train"
	items = []
	for row in rows:
		stem, speaker = row[0], row[1]
		split = split_of[speaker]
		src = extracted / "flac" / speaker / stem.split("-")[1] / f"{stem}.flac"
		rel = Path("clean/librispeech_train") / split / f"{stem}.flac"
		items.append((split, rel, src, "clean", speaker, None))
	return items


def collect_libritts_r(extracted):
	"""LibriTTS-R restored studio-quality speech into upstream train/dev/test."""
	split_map = {
		"train-clean-100": "train",
		"dev-clean": "dev",
		"test-clean": "test",
	}
	items = []
	for row in read_index(extracted):
		stem, upstream, speaker = row[0], row[1], row[2]
		split = split_map.get(upstream)
		if split is None:
			continue
		chapter = stem.split("_")[1]
		src = extracted / "wav" / upstream / speaker / chapter / f"{stem}.wav"
		rel = Path("clean/libritts_r") / split / f"{stem}.wav"
		items.append((split, rel, src, "clean", f"ltr_{speaker}", None))
	return items


def collect_fleurs(extracted):
	"""FLEURS multilingual speech into upstream train/dev/test."""
	items = []
	for row in read_index(extracted):
		stem, split, speaker = row[0], row[1], row[2]
		if split not in ("train", "dev", "test"):
			continue
		src = extracted / "wav" / split / f"{stem}.wav"
		rel = Path("clean/fleurs") / split / f"{stem}.wav"
		items.append((split, rel, src, "clean", f"fleurs_{speaker}", None))
	return items


def collect_fsd50k(extracted):
	"""FSD50K commercial-clean (CC0 + CC-BY) non-speech acoustic/music noise."""
	lic_path = extracted / "licenses.txt"
	if not lic_path.exists():
		raise SystemExit(f"missing {lic_path}: reload fsd50k pack")
	licenses = lic_path.read_text().splitlines()
	if len(licenses) < 2 or licenses[0] != "CC0-1.0" or licenses[1] != "CC-BY-3.0":
		raise SystemExit(
			f"unexpected fsd50k licenses.txt header: {licenses[:4]} (expected CC0-1.0, CC-BY-3.0)"
		)
	eval_rows = []
	items = []
	for row in read_index(extracted):
		member, split_code, lic_code = row[0], row[1], row[2]
		if lic_code not in FSD50K_COMMERCIAL_LICENSES:
			continue
		tags = set(row[6].split('"')[0].split("|")) if len(row) > 6 and row[6] else set()
		if tags & FSD50K_SPEECH_TAGS:
			continue
		src = extracted / "wav" / f"{member}.wav"
		if split_code == "0":
			split = "train"
		elif split_code == "1":
			split = "dev"
		elif split_code == "2":
			eval_rows.append((member, src))
			continue
		else:
			continue
		rel = Path("noise/fsd50k") / split / f"{member}.wav"
		items.append((split, rel, src, "noise", None, "fsd50k"))
	# Split FSD50K's uploader-disjoint eval partition evenly between test and heldout-noise.
	for index, (member, src) in enumerate(sorted(eval_rows, key=lambda pair: pair[0])):
		split = "test" if index % 2 == 0 else "heldout-noise"
		rel = Path("noise/fsd50k") / split / f"{member}.wav"
		items.append((split, rel, src, "noise", None, "fsd50k"))
	return items


def collect_demand(extracted):
	"""DEMAND native 48 kHz real environmental recordings with env-disjoint holdout."""
	items = []
	for row in read_index(extracted):
		member = row[0]
		parts = member.split("/")
		if len(parts) != 3 or parts[1] != "48k":
			continue
		env_name, _, ch = parts
		if env_name in DEMAND_HELDOUT_ENVS:
			split = "heldout-noise"
		elif env_name in DEMAND_TEST_ENVS:
			split = "test"
		elif env_name in DEMAND_DEV_ENVS:
			split = "dev"
		else:
			split = "train"
		src = extracted / "wav" / f"{member}.wav"
		rel = Path("noise/demand") / split / env_name / f"{ch}.wav"
		items.append((split, rel, src, "noise", None, "demand"))
	if not items:
		raise SystemExit(
			f"no 48k tracks found in {extracted / 'index.csv'}: reload demand pack"
		)
	return items


def collect_musan_noise(extracted):
	"""MUSAN CC-BY-4.0 noise and music partitions (excludes competing speech)."""
	items = []
	for row in read_index(extracted):
		kind, source, stem = row[0].split("/")
		if kind not in ("noise", "music"):
			continue
		src = extracted / "wav" / kind / source / f"{stem}.wav"
		rel = Path("noise/musan/{split}") / kind / source / f"{stem}.wav"
		items.append((None, rel, src, "noise", None, f"musan_{kind}"))
	return items


def collect_rirs_noises(extracted):
	"""SLR28 (Apache-2.0): pointsource noises -> noise, RIR kinds -> rir."""
	kinds = (extracted / "kinds.txt").read_text().split()
	noise, rirs = [], []
	for row in read_index(extracted):
		member = row[0]
		kind_name = kinds[int(row[1])]
		src = extracted / "wav" / f"{member}.wav"
		sub = member.split("/", 1)[1] + ".wav"
		if kind_name == "pointsource_noises":
			noise.append((None, Path("noise/rirs_noises/{split}") / sub, src,
			              "noise", None, "pointsource"))
		else:
			rirs.append((None, Path("rir/rirs_noises/{split}") / kind_name / sub,
			             src, "rir", None, kind_name))
	return noise, rirs


def collect_sim_rir(extracted):
	"""OpenSLR26 (Apache-2.0) synthetic rooms, room-disjoint across splits."""
	rows_16k = []
	rooms = set()
	for row in read_index(extracted):
		member = row[0]
		if not member.startswith("16k/"):
			continue
		# member: 16k/<room_size>/RoomNNN-NNNNN
		parts = member.split("/")
		room_key = f"{parts[1]}/{parts[2].split('-')[0]}"
		rooms.add(room_key)
		rows_16k.append((member, parts[1], parts[2], room_key))
	split_of = {}
	for i, room_key in enumerate(sorted(rooms)):
		if i % RIR_STRIDE == RIR_DEV_OFFSET:
			split_of[room_key] = "dev"
		elif i % RIR_STRIDE == RIR_TEST_OFFSET:
			split_of[room_key] = "test"
		else:
			split_of[room_key] = "train"
	items = []
	for member, room_size, stem, room_key in rows_16k:
		split = split_of[room_key]
		src = extracted / "wav" / f"{member}.wav"
		rel = Path("rir/sim_rir") / split / room_size / f"{stem}.wav"
		items.append((split, rel, src, "rir", None, f"sim_{room_size}"))
	return items


def spread(items, rules):
	"""Assign a split by sorted-src index using (stride, offset, name) rules."""
	for index, item in enumerate(sorted(items, key=lambda i: str(i[2]))):
		split = "train"
		for stride, offset, name in rules:
			if index % stride == offset:
				split = name
				break
		yield (split,) + item[1:]


def stage_one(args):
	pack_root, rel, src = args
	dst = pack_root / rel
	dst.parent.mkdir(parents=True, exist_ok=True)
	if not (dst.exists() and dst.samefile(src)):
		if dst.exists():
			dst.unlink()
		try:
			os.link(src, dst)
		except OSError:
			shutil.copy2(src, dst)
	h = hashlib.shake_256()
	with open(dst, "rb") as handle:
		for chunk in iter(lambda: handle.read(1 << 20), b""):
			h.update(chunk)
	return {
		"path": str(rel),
		"bytes": dst.stat().st_size,
		"algorithm": DIGEST_ALGORITHM,
		"digest": h.hexdigest(32),
	}


def stage(data_dir, root, dry_run):
	packs = {
		"voicebank_demand": root / "voicebank_demand" / "1.0.0" / "extracted",
		"librispeech_train": root / "librispeech_train" / "1.0.0" / "extracted",
		"libritts_r": root / "libritts_r" / "1.0.0" / "extracted",
		"fleurs": root / "fleurs" / "1.0.0" / "extracted",
		"fsd50k": root / "fsd50k" / "1.0.0" / "extracted",
		"demand": root / "demand" / "1.0.0" / "extracted",
		"musan": root / "musan" / "1.0.0" / "extracted",
		"rirs_noises": root / "rirs_noises" / "1.0.0" / "extracted",
		"sim_rir": root / "sim_rir" / "1.0.0" / "extracted",
	}
	for name, extracted in packs.items():
		if not extracted.exists():
			raise SystemExit(f"missing {extracted}: load the oads {name} pack first")

	vbd_items = collect_voicebank(packs["voicebank_demand"])
	vbd_splits = vbd_speaker_split_map(vbd_items)

	optional_items = []
	vctk_extracted = root / "vctk" / "0.92.0" / "extracted"
	vctk_items = collect_vctk(vctk_extracted, vbd_splits)
	if vctk_items:
		optional_items.extend(vctk_items)
	else:
		print(
			f"note: optional 48 kHz corpus vctk not extracted at {vctk_extracted} "
			"(skipping; finish oads vctk download and re-run to add ~44k 48 kHz studio clips)",
			file=sys.stderr,
		)

	lj_extracted = root / "ljspeech" / "1.1.0" / "extracted"
	lj_items = collect_ljspeech(lj_extracted)
	if lj_items:
		optional_items.extend(lj_items)
	else:
		print(
			f"note: optional 22.05 kHz corpus ljspeech not extracted at {lj_extracted} (skipping)",
			file=sys.stderr,
		)

	musan_noise = collect_musan_noise(packs["musan"])
	rirs_noise, rirs = collect_rirs_noises(packs["rirs_noises"])
	items = (
		vbd_items
		+ optional_items
		+ collect_librispeech(packs["librispeech_train"])
		+ collect_libritts_r(packs["libritts_r"])
		+ collect_fleurs(packs["fleurs"])
		+ collect_fsd50k(packs["fsd50k"])
		+ collect_demand(packs["demand"])
		+ list(spread(
			musan_noise + rirs_noise,
			[
				(NOISE_STRIDE, 0, "heldout-noise"),
				(NOISE_STRIDE, NOISE_DEV_OFFSET, "dev"),
				(NOISE_STRIDE, NOISE_TEST_OFFSET, "test"),
			],
		))
		+ list(spread(
			rirs,
			[
				(RIR_STRIDE, RIR_DEV_OFFSET, "dev"),
				(RIR_STRIDE, RIR_TEST_OFFSET, "test"),
			],
		))
		+ collect_sim_rir(packs["sim_rir"])
	)

	grouped = {name: [] for name in ("train", "dev", "test", "heldout-noise")}
	for split, rel, src, kind, speaker, env in items:
		grouped[split].append(
			(Path(str(rel).format(split=split)), src, kind, speaker, env)
		)

	pack_root = Path(data_dir) / "denoise" / "v1"
	summary = {}
	out_splits = {}
	staged = []
	for name in ("train", "dev", "test", "heldout-noise"):
		clips = []
		kinds = {}
		for clip_id, (rel, src, kind, speaker, env) in enumerate(
			sorted(grouped[name], key=lambda item: str(item[0]))
		):
			if not src.exists():
				raise SystemExit(f"missing staged source clip {src}")
			clip = {"id": clip_id, "kind": kind, "path": str(rel)}
			if speaker is not None:
				clip["speaker"] = speaker
			if env is not None:
				clip["environment"] = env
			clips.append(clip)
			staged.append((rel, src))
			kinds[kind] = kinds.get(kind, 0) + 1
		out_splits[name] = {"split": name, "clips": clips}
		summary[name] = (len(clips), kinds)

	seen = set()
	for rel, _ in staged:
		if str(rel) in seen:
			raise SystemExit(f"duplicate staged path {rel}")
		seen.add(str(rel))

	if dry_run:
		return pack_root, summary

	# Remove legacy non-commercial / speech-interferer subdirectories if present.
	for stale in (
		"noise/esc50",
		"noise/gtzan",
		"noise/ravdess",
		"noise/mini_speech",
	):
		stale_dir = pack_root / stale
		if stale_dir.exists():
			shutil.rmtree(stale_dir)
	for split in ("train", "dev", "test", "heldout-noise"):
		stale_musan_speech = pack_root / "noise" / "musan" / split / "speech"
		if stale_musan_speech.exists():
			shutil.rmtree(stale_musan_speech)

	# Pre-create parent directories on the main thread, then hardlink + hash in parallel.
	for d in sorted({(pack_root / rel).parent for rel, _ in staged}):
		d.mkdir(parents=True, exist_ok=True)
	workers = min(16, (os.cpu_count() or 4))
	with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
		files = list(pool.map(stage_one, ((pack_root, rel, src) for rel, src in staged)))

	(pack_root / "splits").mkdir(parents=True, exist_ok=True)
	for name, split in out_splits.items():
		(pack_root / "splits" / f"{name}.json").write_text(
			json.dumps(split, indent=1) + "\n"
		)
	manifest = {"version": "denoise-v1", "files": files}
	(pack_root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
	return pack_root, summary


def main():
	parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	parser.add_argument(
		"--data-dir",
		default=os.environ.get("ALM_DATA_DIR", os.environ.get("OA_DATA_DIR", "")),
		help="data root for the staged pack (default: ALM_DATA_DIR, then OA_DATA_DIR)",
	)
	parser.add_argument(
		"--oads-root",
		default="",
		help="oads cache root (default: $XDG_CACHE_HOME/oa/data or ~/.oads)",
	)
	parser.add_argument(
		"--dry-run",
		action="store_true",
		help="enumerate splits and print counts without staging files",
	)
	args = parser.parse_args()
	if not args.data_dir:
		raise SystemExit("--data-dir or ALM_DATA_DIR or OA_DATA_DIR is required")
	if args.oads_root:
		root = Path(args.oads_root)
	else:
		xdg = os.environ.get("XDG_CACHE_HOME")
		root = Path(xdg) / "oa" / "data" if xdg else Path.home() / ".oads"
	pack_root, summary = stage(args.data_dir, root, args.dry_run)
	for name, (count, kinds) in summary.items():
		print(f"{name}: {count} clips ({kinds})")
	if not args.dry_run:
		print(f"staged into {pack_root}")


if __name__ == "__main__":
	main()
