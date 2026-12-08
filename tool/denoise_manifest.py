#!/usr/bin/env python3
"""Write a versioned manifest beside a trained denoise `.oam` artifact.

The manifest records the `oa-denoise-model-v1` reproducibility contract: model
identity, weights sha256, git commit, dataset pack identity, training
configuration, and the frozen-split evaluation report produced by
`alm-train denoise-eval`. Manifests live next to the checkpoint under
`var/model/`, which is runtime data and stays gitignored; this tool only
makes the convention repeatable.
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path):
	digest = hashlib.sha256()
	with open(path, "rb") as handle:
		for block in iter(lambda: handle.read(1 << 20), b""):
			digest.update(block)
	return digest.hexdigest()


def git_commit(repo):
	return subprocess.run(
		["git", "-C", str(repo), "rev-parse", "HEAD"],
		check=True, capture_output=True, text=True,
	).stdout.strip()


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("model", help="path to the trained .oam artifact")
	parser.add_argument(
		"--arch",
		required=True,
		choices=["alm", "tiny", "hybrid", "transformer"],
		help="model architecture family (alm for the routed Empyrealm trunk)",
	)
	parser.add_argument("--name", required=True,
						help="model identity, e.g. alm-denoise-4m-v1")
	parser.add_argument("--dataset", default="denoise/v1",
						help="staged pack identity under ALM_DATA_DIR/OA_DATA_DIR")
	parser.add_argument("--train-config", default="{}",
						help="JSON object: epochs, clips, frame, seed, optimizer")
	parser.add_argument("--eval", default="{}",
						help="JSON object: split name -> {si_sdr_in, si_sdr_out, stoi_in, stoi_out}")
	parser.add_argument("--device", default="",
						help="device/driver string for the training device")
	args = parser.parse_args()

	model = Path(args.model)
	if not model.is_file():
		raise SystemExit(f"model artifact not found: {model}")
	repo = Path(__file__).resolve().parents[1]

	manifest = {
		"schema": "oa-denoise-model-v1",
		"name": args.name,
		"arch": args.arch,
		"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
		"git_commit": git_commit(repo),
		"weights": {
			"file": model.name,
			"sha256": sha256_file(model),
			"bytes": model.stat().st_size,
		},
		"dataset": args.dataset,
		"train": json.loads(args.train_config),
		"device": args.device,
		"eval": json.loads(args.eval),
	}
	out = model.parent / "manifest.json"
	out.write_text(json.dumps(manifest, indent=1) + "\n")
	print(f"wrote {out} ({args.name}, weights sha256 {manifest['weights']['sha256'][:16]}…)")


if __name__ == "__main__":
	main()
