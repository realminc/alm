#!/usr/bin/env python3
"""Build the ALM executables in Cargo's cache and stage them by profile."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("debug", "release")
BINS = ("alm", "alm-train")
SUFFIX = ".exe" if sys.platform == "win32" else ""


def build(profile: str) -> None:
	command = [
		"cargo", "build", "--package", "almrust", "--bins",
		"--message-format=json-render-diagnostics",
	]
	if profile == "release":
		command.append("--release")

	executables = {}
	with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as cargo:
		assert cargo.stdout is not None
		for line in cargo.stdout:
			try:
				message = json.loads(line)
			except json.JSONDecodeError:
				print(line, end="", flush=True)
				continue
			if (
				message.get("reason") == "compiler-artifact"
				and message["target"]["kind"] == ["bin"]
				and message.get("executable")
			):
				executables[message["target"]["name"]] = ROOT / message["executable"]
		if status := cargo.wait():
			raise SystemExit(status)

	missing = [name for name in BINS if name not in executables]
	if missing:
		raise SystemExit(f"Cargo did not report executables for: {', '.join(missing)}")

	for name in BINS:
		destination = ROOT / "bin" / profile / f"{name}{SUFFIX}"
		destination.parent.mkdir(parents=True, exist_ok=True)
		with tempfile.TemporaryDirectory(dir=destination.parent) as temp_dir:
			staged = Path(temp_dir) / destination.name
			shutil.copy2(executables[name], staged)
			staged.replace(destination)
		print(f"staged {destination.relative_to(ROOT)}")


def clean() -> None:
	subprocess.run(["cargo", "clean", "--package", "almrust"], cwd=ROOT, check=True)
	for profile in PROFILES:
		for name in BINS:
			(ROOT / "bin" / profile / f"{name}{SUFFIX}").unlink(missing_ok=True)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	action = parser.add_mutually_exclusive_group(required=True)
	action.add_argument("--profile", choices=PROFILES, help="build and stage this profile")
	action.add_argument("--clean", action="store_true", help="clean ALM's Cargo and staged artifacts")
	args = parser.parse_args()
	if args.clean:
		clean()
	else:
		build(args.profile)


if __name__ == "__main__":
	main()
