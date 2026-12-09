#!/bin/sh
# ALM Studio installer for Linux (x86_64) and macOS (Apple Silicon).
#
# Usage:
#   curl -fsSL https://alm.realm.ws/install.sh | sh
#
# Optional environment variables:
#   ALM_HOME          Install root (default: $HOME/.alm)
#   ALM_VERSION       Explicit version to install (default: latest GitHub release)
#   ALM_PORT          Loopback port for `alm serve` (default: 4821)
#   ALM_NO_LAUNCH     Set to 1 to install without starting ALM Studio
#   ALM_SKIP_DRIVER   Set to 1 on macOS to skip Homebrew KosmicKrisp install
#   ALM_SKIP_DESKTOP  Set to 1 to skip OS desktop / alm:// protocol registration

set -eu

REPO="realminc/alm"
ALM_HOME="${ALM_HOME:-$HOME/.alm}"
ALM_PORT="${ALM_PORT:-4821}"
ALM_NO_LAUNCH="${ALM_NO_LAUNCH:-0}"
ALM_SKIP_DRIVER="${ALM_SKIP_DRIVER:-0}"
ALM_SKIP_DESKTOP="${ALM_SKIP_DESKTOP:-0}"

say() {
	printf '[alm] %s\n' "$*"
}

fail() {
	printf '[alm] error: %s\n' "$*" >&2
	exit 1
}

need_cmd() {
	command -v "$1" >/dev/null 2>&1 || fail "required command not found: $1"
}

detect_platform() {
	raw_os="$(uname -s)"
	raw_arch="$(uname -m)"

	case "$raw_os" in
		Linux)  TARGET_OS="linux" ;;
		Darwin) TARGET_OS="macos" ;;
		*)      fail "unsupported OS: $raw_os (see https://alm.realm.ws/install.ps1 for Windows)" ;;
	esac

	case "$raw_arch" in
		x86_64|amd64)  TARGET_ARCH="x86_64" ;;
		arm64|aarch64) TARGET_ARCH="aarch64" ;;
		*)             fail "unsupported CPU architecture: $raw_arch" ;;
	esac

	if [ "$TARGET_OS" = "linux" ] && [ "$TARGET_ARCH" != "x86_64" ]; then
		fail "prebuilt Linux bundles currently target x86_64 (found $raw_arch)"
	fi
	if [ "$TARGET_OS" = "macos" ] && [ "$TARGET_ARCH" != "aarch64" ]; then
		fail "prebuilt macOS bundles require Apple Silicon arm64 (found $raw_arch)"
	fi
}

resolve_version() {
	if [ -n "${ALM_VERSION:-}" ]; then
		VERSION="${ALM_VERSION#v}"
		return
	fi
	say "Checking latest release from github.com/$REPO..."
	api_json="$(curl -fsSL -H 'Accept: application/vnd.github+json' "https://api.github.com/repos/$REPO/releases/latest")" \
		|| fail "could not query GitHub Releases API"
	tag="$(printf '%s\n' "$api_json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
	[ -n "$tag" ] || fail "could not determine latest release tag from GitHub"
	VERSION="${tag#v}"
}

sha256_file() {
	if command -v sha256sum >/dev/null 2>&1; then
		sha256sum "$1" | awk '{print tolower($1)}'
	elif command -v shasum >/dev/null 2>&1; then
		shasum -a 256 "$1" | awk '{print tolower($1)}'
	else
		fail "neither sha256sum nor shasum found to verify release checksum"
	fi
}

find_macos_kosmickrisp_icd() {
	for candidate in \
		"/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json" \
		"/usr/local/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json" \
		"/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json" \
		"$HOME"/VulkanSDK/*/macOS/share/vulkan/icd.d/libkosmickrisp_icd.json; do
		if [ -f "$candidate" ]; then
			printf '%s\n' "$candidate"
			return 0
		fi
	done
	return 1
}

ensure_macos_vulkan_driver() {
	[ "$TARGET_OS" = "macos" ] || return 0
	if icd="$(find_macos_kosmickrisp_icd)"; then
		say "Found KosmicKrisp Vulkan driver: $icd"
		return 0
	fi
	if [ "$ALM_SKIP_DRIVER" = "1" ]; then
		say "Skipping macOS KosmicKrisp setup (ALM_SKIP_DRIVER=1)."
		return 0
	fi

	mac_ver="$(sw_vers -productVersion 2>/dev/null || printf 'unknown')"
	mac_major="$(printf '%s' "$mac_ver" | awk -F. '{print $1}')"
	if [ -n "$mac_major" ] && [ "$mac_major" -lt 26 ] 2>/dev/null; then
		say "Notice: macOS $mac_ver detected. KosmicKrisp requires macOS 26+ (Metal 4)."
	fi

	if command -v brew >/dev/null 2>&1; then
		say "Installing KosmicKrisp (Mesa Vulkan-on-Metal) and Vulkan Loader via Homebrew..."
		if brew install mesa vulkan-loader; then
			if icd="$(find_macos_kosmickrisp_icd)"; then
				say "KosmicKrisp Vulkan driver ready: $icd"
			else
				say "Homebrew mesa + vulkan-loader installed. If KosmicKrisp ICD is absent on this macOS version, install LunarG Vulkan SDK (com.lunarg.vulkan.kosmic) from https://vulkan.lunarg.com."
			fi
		else
			say "Warning: Homebrew installation failed. Install KosmicKrisp manually via 'brew install mesa vulkan-loader' or LunarG Vulkan SDK (https://vulkan.lunarg.com)."
		fi
	else
		say "Warning: Homebrew not found. To enable Vulkan GPU acceleration on Apple Silicon:"
		say "  Option 1: Install Homebrew (https://brew.sh) then run: brew install mesa vulkan-loader"
		say "  Option 2: Install LunarG Vulkan SDK with KosmicKrisp (com.lunarg.vulkan.kosmic) from https://vulkan.lunarg.com"
	fi
}

write_launcher() {
	mkdir -p "$ALM_HOME/bin"
	launcher="$ALM_HOME/bin/alm"
	{
		printf '%s\n' '#!/bin/sh' 'set -eu'
		printf 'DEFAULT_ALM_HOME="%s"\n' "$ALM_HOME"
		cat <<'LAUNCHER'
ALM_HOME="${ALM_HOME:-$DEFAULT_ALM_HOME}"

resolve_active_version() {
	if [ -f "$ALM_HOME/active.json" ]; then
		awk '
			/"runtime"[[:space:]]*:/ { in_rt = 1; next }
			in_rt && /"version"[[:space:]]*:/ {
				if (match($0, /"version"[[:space:]]*:[[:space:]]*"[^"]+"/)) {
					v = substr($0, RSTART, RLENGTH)
					sub(/^.*"version"[[:space:]]*:[[:space:]]*"/, "", v)
					sub(/"$/, "", v)
					print v
					exit
				}
			}
			in_rt && /\}/ { in_rt = 0 }
		' "$ALM_HOME/active.json"
	fi
}

VER="$(resolve_active_version || true)"
if [ -z "$VER" ] && [ -d "$ALM_HOME/runtime" ]; then
	VER="$(ls -1 "$ALM_HOME/runtime" | sort | tail -n 1 || true)"
fi

BIN="$ALM_HOME/runtime/$VER/alm"
if [ -z "$VER" ] || [ ! -x "$BIN" ]; then
	printf '[alm] error: no installed ALM runtime found under %s\n' "$ALM_HOME" >&2
	printf '[alm] reinstall with: curl -fsSL https://alm.realm.ws/install.sh | sh\n' >&2
	exit 1
fi

if [ "$(uname -s)" = "Darwin" ]; then
	if [ -z "${VK_DRIVER_FILES:-}" ]; then
		for icd in \
			"/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json" \
			"/usr/local/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json" \
			"/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json" \
			"$HOME"/VulkanSDK/*/macOS/share/vulkan/icd.d/libkosmickrisp_icd.json \
			"/opt/homebrew/share/vulkan/icd.d/MoltenVK_icd.json" \
			"/usr/local/share/vulkan/icd.d/MoltenVK_icd.json"; do
			if [ -f "$icd" ]; then
				export VK_DRIVER_FILES="$icd"
				break
			fi
		done
	fi
	export DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib:/usr/local/lib:${DYLD_FALLBACK_LIBRARY_PATH:-}"
fi

export ALM_HOME
exec "$BIN" "$@"
LAUNCHER
	} >"$launcher"
	chmod 0755 "$launcher"

	open_launcher="$ALM_HOME/bin/alm-open"
	{
		printf '%s\n' '#!/bin/sh' 'set -eu'
		printf 'DEFAULT_ALM_HOME="%s"\n' "$ALM_HOME"
		printf 'DEFAULT_ALM_PORT="%s"\n' "$ALM_PORT"
		cat <<'OPEN_LAUNCHER'
ALM_HOME="${ALM_HOME:-$DEFAULT_ALM_HOME}"
ALM_PORT="${ALM_PORT:-$DEFAULT_ALM_PORT}"
export ALM_HOME

NO_BROWSER=0
FORCE_RESTART=0
for arg in "$@"; do
	case "$arg" in
		--no-browser|*no-browser=1*) NO_BROWSER=1 ;;
		--restart|*restart=1*) FORCE_RESTART=1 ;;
	esac
done

BASE_URL="http://127.0.0.1:${ALM_PORT}"
URL="${BASE_URL}/#enhance"
HEALTH="${BASE_URL}/healthz"
CAPS="${BASE_URL}/v1/capabilities"
LOG_FILE="${ALM_HOME}/serve.log"

resolve_active_version() {
	if [ -f "$ALM_HOME/active.json" ]; then
		awk '
			/"runtime"[[:space:]]*:/ { in_rt = 1; next }
			in_rt && /"version"[[:space:]]*:/ {
				if (match($0, /"version"[[:space:]]*:[[:space:]]*"[^"]+"/)) {
					v = substr($0, RSTART, RLENGTH)
					sub(/^.*"version"[[:space:]]*:[[:space:]]*"/, "", v)
					sub(/"$/, "", v)
					print v
					exit
				}
			}
			in_rt && /\}/ { in_rt = 0 }
		' "$ALM_HOME/active.json"
	fi
}

is_running() {
	curl -fsS --max-time 1 "$HEALTH" >/dev/null 2>&1
}

root_ok() {
	curl -fsS --max-time 1 "${BASE_URL}/" >/dev/null 2>&1
}

running_version() {
	caps_json="$(curl -fsS --max-time 1 "$CAPS" 2>/dev/null || true)"
	[ -n "$caps_json" ] || return 0
	# Top-level "version" is the final "version" key in sorted JSON output.
	printf '%s\n' "$caps_json" | sed -n 's/.*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1
}

stop_stale_server() {
	pids="$(ps -eo pid=,args= 2>/dev/null | awk -v port="$ALM_PORT" -v self="$$" '
		$1 == self { next }
		/(^|[\/[:space:]])alm[[:space:]]+serve([[:space:]]|$)/ {
			has_port = ($0 ~ ("--port[[:space:]=]+" port "([[:space:]]|$)"))
			default_port = (port == "4821" && $0 !~ /--port([[:space:]=]|$)/)
			if (has_port || default_port) {
				print $1
			}
		}
	' || true)"
	if [ -n "$pids" ]; then
		for pid in $pids; do
			kill "$pid" 2>/dev/null || true
		done
		i=0
		while [ "$i" -lt 30 ]; do
			if ! is_running; then
				return 0
			fi
			sleep 0.1 2>/dev/null || sleep 1
			i=$((i + 1))
		done
		for pid in $pids; do
			kill -9 "$pid" 2>/dev/null || true
		done
		sleep 0.2 2>/dev/null || sleep 1
	fi
}

open_browser() {
	if [ "$(uname -s)" = "Darwin" ]; then
		open "$1" >/dev/null 2>&1 || true
	elif command -v xdg-open >/dev/null 2>&1; then
		nohup xdg-open "$1" >/dev/null 2>&1 </dev/null &
	fi
}

ACTIVE_VER="$(resolve_active_version || true)"
if is_running; then
	CUR_VER="$(running_version || true)"
	NEED_RESTART="$FORCE_RESTART"
	if [ "$NEED_RESTART" = "0" ]; then
		if ! root_ok; then
			NEED_RESTART=1
		elif [ -n "$ACTIVE_VER" ] && [ -n "$CUR_VER" ] && [ "$CUR_VER" != "$ACTIVE_VER" ]; then
			NEED_RESTART=1
		fi
	fi
	if [ "$NEED_RESTART" = "1" ]; then
		stop_stale_server
	fi
fi

if ! is_running; then
	mkdir -p "$ALM_HOME"
	if command -v setsid >/dev/null 2>&1; then
		setsid "$ALM_HOME/bin/alm" serve --port "$ALM_PORT" >>"$LOG_FILE" 2>&1 </dev/null &
	else
		nohup "$ALM_HOME/bin/alm" serve --port "$ALM_PORT" >>"$LOG_FILE" 2>&1 </dev/null &
	fi
	i=0
	while [ "$i" -lt 60 ]; do
		if is_running; then
			break
		fi
		sleep 0.2 2>/dev/null || sleep 1
		i=$((i + 1))
	done
fi

if ! is_running; then
	printf '[alm] error: local ALM server did not respond on %s (see %s)\n' "$HEALTH" "$LOG_FILE" >&2
	exit 1
fi

if [ "$NO_BROWSER" = "0" ]; then
	open_browser "$URL"
fi
OPEN_LAUNCHER
	} >"$open_launcher"
	chmod 0755 "$open_launcher"

	# Link into ~/.local/bin when installing into the default ~/.alm root.
	if [ "$ALM_HOME" = "$HOME/.alm" ]; then
		if mkdir -p "$HOME/.local/bin" 2>/dev/null; then
			ln -sf "$launcher" "$HOME/.local/bin/alm"
			ln -sf "$open_launcher" "$HOME/.local/bin/alm-open"
		fi
	fi
}

register_desktop_handler() {
	[ "$ALM_SKIP_DESKTOP" = "0" ] || return 0
	[ "$ALM_HOME" = "$HOME/.alm" ] || return 0

	if [ "$TARGET_OS" = "linux" ]; then
		apps_dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
		if mkdir -p "$apps_dir" 2>/dev/null; then
			desktop_file="$apps_dir/alm-studio.desktop"
			cat >"$desktop_file" <<DESKTOP
[Desktop Entry]
Type=Application
Name=ALM Studio
Comment=Local on-device Vulkan audio studio
Exec=${ALM_HOME}/bin/alm-open %u
Terminal=false
Categories=AudioVideo;Audio;
MimeType=x-scheme-handler/alm;
StartupNotify=false
DESKTOP
			chmod 0644 "$desktop_file"
			if command -v xdg-mime >/dev/null 2>&1; then
				xdg-mime default alm-studio.desktop x-scheme-handler/alm >/dev/null 2>&1 || true
			fi
			if command -v update-desktop-database >/dev/null 2>&1; then
				update-desktop-database "$apps_dir" >/dev/null 2>&1 || true
			fi
			say "Registered desktop launcher and alm:// handler: $desktop_file"
		fi
	elif [ "$TARGET_OS" = "macos" ]; then
		app_dir="$ALM_HOME/ALM Studio.app"
		mkdir -p "$app_dir/Contents/MacOS"
		cat >"$app_dir/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleExecutable</key>
	<string>alm-open</string>
	<key>CFBundleIdentifier</key>
	<string>ws.realm.alm.studio</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>ALM Studio</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>1.0</string>
	<key>LSUIElement</key>
	<true/>
	<key>CFBundleURLTypes</key>
	<array>
		<dict>
			<key>CFBundleURLName</key>
			<string>ALM Studio Protocol</string>
			<key>CFBundleURLSchemes</key>
			<array>
				<string>alm</string>
			</array>
		</dict>
	</array>
</dict>
</plist>
PLIST
		{
			printf '%s\n' '#!/bin/sh'
			printf 'exec "%s/bin/alm-open" "$@"\n' "$ALM_HOME"
		} >"$app_dir/Contents/MacOS/alm-open"
		chmod 0755 "$app_dir/Contents/MacOS/alm-open"
		if mkdir -p "$HOME/Applications" 2>/dev/null; then
			ln -sfn "$app_dir" "$HOME/Applications/ALM Studio.app"
		fi
		lsreg="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
		if [ -x "$lsreg" ]; then
			"$lsreg" -f "$app_dir" >/dev/null 2>&1 || true
		fi
		say "Registered macOS app bundle and alm:// handler: $app_dir"
	fi
}

main() {
	need_cmd curl
	need_cmd tar
	detect_platform
	resolve_version

	ASSET="alm-${VERSION}-${TARGET_OS}-${TARGET_ARCH}.tar.gz"
	BASE_URL="https://github.com/${REPO}/releases/download/v${VERSION}"

	TMPDIR_ALM="$(mktemp -d "${TMPDIR:-/tmp}/alm-install.XXXXXX")"
	trap 'rm -rf "$TMPDIR_ALM"' EXIT INT TERM

	say "Downloading ALM v${VERSION} (${TARGET_OS}-${TARGET_ARCH})..."
	curl -fsSL -o "$TMPDIR_ALM/SHA256SUMS.txt" "${BASE_URL}/SHA256SUMS.txt" \
		|| fail "failed to download SHA256SUMS.txt for v${VERSION}"
	curl -fL --progress-bar -o "$TMPDIR_ALM/$ASSET" "${BASE_URL}/${ASSET}" \
		|| fail "failed to download ${ASSET}"

	expected_sha="$(awk -v name="$ASSET" '$2 == name || $2 == ("*" name) { print tolower($1); exit }' "$TMPDIR_ALM/SHA256SUMS.txt")"
	[ -n "$expected_sha" ] || fail "SHA256SUMS.txt does not list ${ASSET}"
	actual_sha="$(sha256_file "$TMPDIR_ALM/$ASSET")"
	if [ "$actual_sha" != "$expected_sha" ]; then
		fail "SHA-256 verification failed for ${ASSET} (expected ${expected_sha}, got ${actual_sha})"
	fi
	say "Verified SHA-256: ${actual_sha}"

	tar -xzf "$TMPDIR_ALM/$ASSET" -C "$TMPDIR_ALM"
	BUNDLE_DIR="$TMPDIR_ALM/alm-${VERSION}-${TARGET_OS}-${TARGET_ARCH}"
	[ -f "$BUNDLE_DIR/release.json" ] || fail "archive missing release.json"

	say "Installing into ${ALM_HOME}..."
	ALM_HOME="$ALM_HOME" "$BUNDLE_DIR/bin/alm" install --from "$BUNDLE_DIR"

	ensure_macos_vulkan_driver
	write_launcher
	register_desktop_handler

	say "Installed ALM v${VERSION} into ${ALM_HOME}"
	say "Launcher: ${ALM_HOME}/bin/alm (background start: ${ALM_HOME}/bin/alm-open)"
	case ":${PATH:-}:" in
		*":${ALM_HOME}/bin:"*|*":${HOME}/.local/bin:"*) ;;
		*)
			say "Tip: add ALM to your PATH:"
			say "  export PATH=\"${ALM_HOME}/bin:\$PATH\""
			;;
	esac

	if [ "$ALM_NO_LAUNCH" = "1" ]; then
		say "Run '${ALM_HOME}/bin/alm-open' whenever you are ready."
		return 0
	fi

	url="http://127.0.0.1:${ALM_PORT}/#enhance"
	say "Starting ALM Studio v${VERSION} in the background at ${url}..."
	"$ALM_HOME/bin/alm-open" --restart
	say "ALM Studio v${VERSION} is running in the background (log: ${ALM_HOME}/serve.log)."
	say "You can safely close this terminal. Stop or update anytime from the About modal."
}

main "$@"
