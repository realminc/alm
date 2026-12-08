# ALM

Audio model training, serving, and Studio desktop/web tooling built on the [OA](https://github.com/realminc/oa) Vulkan GPU runtime from [Realm](https://realm.ws/).

- **Web Studio:** [alm.realm.ws](https://alm.realm.ws/)
- **Documentation:** [dev.realm.ws](https://dev.realm.ws/)
- **Runtime:** [OA (`oarust`)](https://github.com/realminc/oa) (`ml`, `audio`, `image`, `crypto` feature subset — zero display, windowing, or video-codec build dependencies)

`alm` is a Rust library, cross-platform CLI/local server, and Bun/React Studio interface. It owns model architecture, audio inference, and local serving; OA owns Vulkan compute graph execution.

## Quick install

Install ALM (runtime, Studio UI, and 48 kHz denoise model) into `~/.alm/` (Linux/macOS) or `%LOCALAPPDATA%\Realm\ALM\` (Windows) and launch local Studio:

```bash
# Linux (x86_64) & macOS (Apple Silicon; also sets up KosmicKrisp via Homebrew)
curl -fsSL https://alm.realm.ws/install.sh | sh
```

```powershell
# Windows (x86_64)
irm https://alm.realm.ws/install.ps1 | iex
```

Start, stop, update, and rollback controls are available from the **About** modal inside local Studio (`http://127.0.0.1:4821`).

## Current commands

```bash
alm version                                      # print the backend version
alm devices                                      # list selectable Vulkan devices
alm serve --open                                 # start local HTTP inference + Studio server (127.0.0.1:4821)
alm models list                                  # inspect installed models and runtime root
alm install --from <bundle-dir>                  # verify & atomically install an offline release bundle
alm update                                       # download, SHA-256 verify, and install the latest release
alm rollback                                     # atomically restore the previous runtime/model version
alm denoise input.wav output.wav --model model.oam
alm transcribe input.wav --model stt.oam --model-config alm_4m.jsonc
alm spectrogram input.wav out.png linear         # or mel

alm-train denoise model.oam --epochs 2 --max-clips 8192
alm-train denoise-eval model.oam --split test --noise-split heldout-noise
alm-train stt model.oam --from denoise.oam
alm-train stt-eval model.oam --split dev
alm-train run var/config/run/denoise_alm_4m.jsonc
```

`alm` is the inference and local serving binary; `alm-train` owns training and evaluation. The model uses one shared `Empyrealm` Mamba-3/attention trunk with named task heads (`alm::ml::nn::Alm`). Model topologies live in `var/config/model/*.jsonc`, dataset specs in `var/config/dataset/*.json`, and compositions in `var/config/run/`.

`alm serve` binds strictly to `127.0.0.1` with DNS-rebinding protection, default-deny CORS, per-launch bearer auth on `/v1/audio/*`, and a single warm Vulkan worker thread. HTTP inference endpoints enforce a 10-minute recording limit (100 MiB denoise upload cap) matching Studio's spectrogram ceiling; CLI `alm denoise` remains unbounded for offline batch processing.

## Platform support

ALM compiles natively on **Linux (`x86_64`)**, **Windows (`x86_64`)**, and **macOS (`aarch64` Apple Silicon)** using OA's headless feature subset (`ml`, `audio`, `image`, `crypto`).

- **Linux:** Any Vulkan 1.3 driver (Mesa Intel/AMD, NVIDIA, or Lavapipe).
- **Windows:** Standard GPU Vulkan drivers (`vulkan-1.dll`).
- **macOS (Apple Silicon M1+):** Requires **KosmicKrisp** (Mesa Vulkan-on-Metal, macOS 26+ / Metal 4) and `vulkan-loader`. The `install.sh` script installs `brew install mesa vulkan-loader` automatically when Homebrew is present and configures `VK_DRIVER_FILES` inside `~/.alm/bin/alm` (LunarG Vulkan SDK `com.lunarg.vulkan.kosmic` is also auto-detected).

Building from source requires Rust (pinned in `rust-toolchain.toml`), Shader Slang (`slangc`), and `spirv-val` (`spirv-tools`) on `PATH` (or via `SLANGC` / `SPIRV_VAL`).

## Layout

```text
src/backend/lib/          alm library — denoise, stt, tts, spectrogram, serve, updater, ml
src/backend/lib/ml/nn/    shared Alm network (Empyrealm trunk + task heads)
src/backend/lib/ml/train/ config composition, progress, metrics
src/backend/app/alm/      alm (inference/serve) + alm-train (training/eval)
src/frontend/             Bun/React ALM Studio web app
test/rs/                  host + Vulkan-gated tests
tool/                     build stager, release bundler, dataset/manifest tools
var/config/               tracked model/dataset/training/run configs (JSONC)
```

## Rust builds

```bash
python3 tool/build.py --profile debug    # bin/debug/alm[.exe]
python3 tool/build.py --profile release  # bin/release/alm[.exe]
python3 tool/build.py --clean
```

To package a self-contained offline release bundle (`alm.release.v1`):

```bash
python3 tool/package_release.py --no-model   # or omit --no-model to bundle weights
```

## Frontend (ALM Studio)

Bun 1.4.x is the frontend runtime and package manager:

```bash
bun ci                  # install from bun.lock
bun run --bun dev       # hot-reloading Studio at 127.0.0.1:3030
bun run --bun typecheck
bun run --bun build     # production bundle in bin/release/frontend
bun run --bun preview   # serve the production bundle at 127.0.0.1:3031
```

ALM Studio previews local audio in the browser (including static deployments such as [alm.realm.ws](https://alm.realm.ws/)) and runs on-device GPU denoising plus full-band linear/Mel spectrograms when served by `alm serve`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
