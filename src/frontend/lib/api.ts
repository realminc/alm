import { encodeWav, MODEL_RATE, resampleMono } from "./audio";
import type { EnhancementResult } from "./audio";

export type SpectrogramScale = "linear" | "mel";
export type ClientPlatform = "linux" | "macos" | "windows";

export const GITHUB_REPO = "realminc/alm";
export const LOCAL_STUDIO_URL = "http://127.0.0.1:4821";
export const LOCAL_STUDIO_ENHANCE_URL = `${LOCAL_STUDIO_URL}/#enhance`;
export const HOSTED_ORIGIN = "https://alm.realm.ws";

export interface DeviceInfo {
	index: number;
	name: string;
	apiVersion: string;
}

export interface ServiceLimits {
	maxDenoiseBytes: number;
	maxDenoiseSeconds: number;
	maxSpectrogramBytes: number;
	maxSpectrogramSeconds: number;
}

export interface Capabilities {
	protocol: string;
	version: string;
	locality: string;
	runtimeRoot?: string;
	authRequired?: boolean;
	controlEnabled?: boolean;
	ready: boolean;
	backend: {
		available: boolean;
		deviceIndex: number;
		deviceName: string | null;
		devices: DeviceInfo[];
		error?: string | null;
	};
	denoise: {
		ready: boolean;
		model: string | null;
		version?: string | null;
		source?: string | null;
		rate: number;
		error?: string | null;
	};
	stt: {
		ready: boolean;
		model: string | null;
	};
	limits?: ServiceLimits;
}

export interface UpdateStatus {
	status: "up_to_date" | "update_available" | "offline" | "error";
	currentVersion: string;
	activeRuntimeVersion: string | null;
	latestVersion: string | null;
	canRollback: boolean;
	previousVersion: string | null;
	manifestSource: string | null;
	message: string;
}

export interface ControlActionResult {
	status: string;
	version?: string;
	previousVersion?: string | null;
	alreadyUpToDate?: boolean;
	restartRequired?: boolean;
	message: string;
}

export interface LocalLogsResponse {
	logPath: string;
	lines: string[];
}

export interface GitHubReleaseInfo {
	version: string;
	tag: string;
	htmlUrl: string;
}

export interface PlatformBundleMeta {
	id: ClientPlatform;
	label: string;
	archLabel: string;
	assetName: string;
	downloadUrl: string;
	installCommand: string;
	startCommand: string;
	installDir: string;
	runtimeTitle: string;
	runtimeNote: string;
}

export function detectClientPlatform(): ClientPlatform {
	const nav = navigator as Navigator & { userAgentData?: { platform?: string } };
	const raw = `${nav.userAgentData?.platform ?? ""} ${navigator.platform ?? ""} ${navigator.userAgent ?? ""}`.toLowerCase();
	if (raw.includes("win")) return "windows";
	if (raw.includes("mac") || raw.includes("darwin")) return "macos";
	return "linux";
}

export function isLoopbackOrigin(): boolean {
	const host = window.location.hostname;
	return host === "127.0.0.1" || host === "localhost" || host === "[::1]";
}

export async function probeLocalStudio(timeoutMs = 700): Promise<boolean> {
	const controller = new AbortController();
	const timer = window.setTimeout(() => controller.abort(), timeoutMs);
	try {
		await fetch(`${LOCAL_STUDIO_URL}/healthz`, {
			mode: "no-cors",
			cache: "no-store",
			signal: controller.signal,
		});
		return true;
	} catch {
		return false;
	} finally {
		window.clearTimeout(timer);
	}
}

export function triggerProtocolLaunch(noBrowser = true): void {
	const href = noBrowser ? "alm://open?no-browser=1" : "alm://open";
	const link = document.createElement("a");
	link.href = href;
	link.style.display = "none";
	document.body.appendChild(link);
	link.click();
	link.remove();
}

export async function waitForLocalStudio(maxWaitMs = 12000, intervalMs = 350): Promise<boolean> {
	const deadline = Date.now() + maxWaitMs;
	while (Date.now() < deadline) {
		if (await probeLocalStudio(500)) {
			return true;
		}
		await new Promise((resolve) => window.setTimeout(resolve, intervalMs));
	}
	return await probeLocalStudio(500);
}

export function platformBundleMeta(platform: ClientPlatform, version: string): PlatformBundleMeta {
	const clean = version.replace(/^v/, "");
	const releaseBase = `https://github.com/${GITHUB_REPO}/releases/download/v${clean}`;
	if (platform === "macos") {
		const assetName = `alm-${clean}-macos-aarch64.tar.gz`;
		return {
			id: "macos",
			label: "macOS",
			archLabel: "Apple Silicon (arm64)",
			assetName,
			downloadUrl: `${releaseBase}/${assetName}`,
			installCommand: `curl -fsSL ${HOSTED_ORIGIN}/install.sh | sh`,
			startCommand: "~/.alm/bin/alm-open",
			installDir: "~/.alm/",
			runtimeTitle: "KosmicKrisp Vulkan-on-Metal (macOS 26+)",
			runtimeNote:
				"Installs KosmicKrisp via Homebrew when present, configures VK_DRIVER_FILES, and registers ALM Studio.app and alm:// background launch.",
		};
	}
	if (platform === "windows") {
		const assetName = `alm-${clean}-windows-x86_64.zip`;
		return {
			id: "windows",
			label: "Windows",
			archLabel: "x86_64",
			assetName,
			downloadUrl: `${releaseBase}/${assetName}`,
			installCommand: `irm ${HOSTED_ORIGIN}/install.ps1 | iex`,
			startCommand: "alm-open",
			installDir: "%LOCALAPPDATA%\\Realm\\ALM\\",
			runtimeTitle: "Vulkan 1.2+ native GPU driver",
			runtimeNote:
				"Verifies SHA-256, installs the runtime and 48 kHz denoise weights, adds alm-open to PATH, and registers alm:// background launch.",
		};
	}
	const assetName = `alm-${clean}-linux-x86_64.tar.gz`;
	return {
		id: "linux",
		label: "Linux",
		archLabel: "x86_64",
		assetName,
		downloadUrl: `${releaseBase}/${assetName}`,
		installCommand: `curl -fsSL ${HOSTED_ORIGIN}/install.sh | sh`,
		startCommand: "~/.alm/bin/alm-open",
		installDir: "~/.alm/",
		runtimeTitle: "Vulkan 1.2+ (Mesa ANV/RADV or NVIDIA)",
		runtimeNote:
			"Verifies SHA-256, installs into ~/.alm/, registers the desktop launcher and alm:// handler, and starts ALM detached in the background.",
	};
}

export function compareSemver(a: string, b: string): number {
	const parse = (raw: string): [number, number, number, string | null] => {
		const stripped = raw.trim().replace(/^v/, "").split("+")[0] ?? "";
		const [core, pre] = stripped.split("-", 2);
		const parts = (core ?? "").split(".").map((n) => Number.parseInt(n, 10) || 0);
		return [parts[0] ?? 0, parts[1] ?? 0, parts[2] ?? 0, pre ?? null];
	};
	const [a0, a1, a2, apre] = parse(a);
	const [b0, b1, b2, bpre] = parse(b);
	if (a0 !== b0) return a0 > b0 ? 1 : -1;
	if (a1 !== b1) return a1 > b1 ? 1 : -1;
	if (a2 !== b2) return a2 > b2 ? 1 : -1;
	if (apre === bpre) return 0;
	if (apre === null) return 1;
	if (bpre === null) return -1;
	return apre > bpre ? 1 : -1;
}

function readAuthToken(): string | null {
	const meta = document.querySelector<HTMLMetaElement>('meta[name="alm-token"]');
	const value = meta?.content.trim();
	return value ? value : null;
}

function authHeaders(): HeadersInit {
	const token = readAuthToken();
	return token ? { Authorization: `Bearer ${token}` } : {};
}

function isJsonResponse(response: Response): boolean {
	const contentType = response.headers.get("content-type") ?? "";
	return contentType.toLowerCase().includes("application/json");
}

export async function fetchCapabilities(signal?: AbortSignal): Promise<Capabilities | null> {
	try {
		const response = await fetch("/v1/capabilities", { signal });
		if (!response.ok || !isJsonResponse(response)) return null;
		return await response.json() as Capabilities;
	} catch {
		return null;
	}
}

export async function fetchLatestGitHubRelease(signal?: AbortSignal): Promise<GitHubReleaseInfo | null> {
	try {
		const response = await fetch(`https://api.github.com/repos/${GITHUB_REPO}/releases/latest`, {
			headers: { Accept: "application/vnd.github+json" },
			signal,
		});
		if (!response.ok || !isJsonResponse(response)) return null;
		const data = await response.json() as { tag_name?: string; html_url?: string };
		if (!data.tag_name) return null;
		const version = data.tag_name.replace(/^v/, "");
		return {
			version,
			tag: data.tag_name,
			htmlUrl: data.html_url ?? `https://github.com/${GITHUB_REPO}/releases/tag/${data.tag_name}`,
		};
	} catch {
		return null;
	}
}

export async function fetchUpdates(signal?: AbortSignal): Promise<UpdateStatus> {
	const response = await fetch("/v1/updates", { signal });
	if (!response.ok || !isJsonResponse(response)) {
		throw new Error(`Update check failed (${response.status}).`);
	}
	return await response.json() as UpdateStatus;
}

export async function fetchLocalLogs(signal?: AbortSignal): Promise<LocalLogsResponse | null> {
	try {
		const response = await fetch("/v1/control/logs", {
			headers: authHeaders(),
			cache: "no-store",
			signal,
		});
		if (!response.ok || !isJsonResponse(response)) return null;
		return await response.json() as LocalLogsResponse;
	} catch {
		return null;
	}
}

export async function stopLocalServer(): Promise<ControlActionResult> {
	const response = await fetch("/v1/control/stop", {
		method: "POST",
		headers: authHeaders(),
	});
	if (!response.ok || !isJsonResponse(response)) {
		const detail = await response.json().catch(() => null) as { error?: string } | null;
		throw new Error(detail?.error ?? `Stop request failed (${response.status}).`);
	}
	return await response.json() as ControlActionResult;
}

export async function applyLocalUpdate(): Promise<ControlActionResult> {
	const response = await fetch("/v1/control/update", {
		method: "POST",
		headers: authHeaders(),
	});
	if (!response.ok || !isJsonResponse(response)) {
		const detail = await response.json().catch(() => null) as { error?: string } | null;
		throw new Error(detail?.error ?? `Update failed (${response.status}).`);
	}
	return await response.json() as ControlActionResult;
}

export async function rollbackLocalServer(): Promise<ControlActionResult> {
	const response = await fetch("/v1/control/rollback", {
		method: "POST",
		headers: authHeaders(),
	});
	if (!response.ok || !isJsonResponse(response)) {
		const detail = await response.json().catch(() => null) as { error?: string } | null;
		throw new Error(detail?.error ?? `Rollback failed (${response.status}).`);
	}
	return await response.json() as ControlActionResult;
}

export async function enhanceAudio(
	buffer: AudioBuffer,
	signal?: AbortSignal,
	targetRate: number = MODEL_RATE,
): Promise<EnhancementResult> {
	const rate = Number.isFinite(targetRate) && targetRate > 0 ? targetRate : MODEL_RATE;
	const dry = await resampleMono(buffer, rate);
	signal?.throwIfAborted();
	const started = performance.now();
	const response = await fetch("/v1/audio/denoise", {
		method: "POST",
		headers: {
			"Content-Type": "audio/wav",
			...authHeaders(),
		},
		body: encodeWav(dry),
		signal,
	});
	if (!response.ok) {
		const detail = await response.json().catch(() => null) as { error?: string } | null;
		throw new Error(detail?.error ?? `Enhancement request failed (${response.status}).`);
	}
	const serverMs = Number(response.headers.get("X-ALM-Duration-Ms"));
	const serverRtf = Number(response.headers.get("X-ALM-RTF"));
	const payload = await response.arrayBuffer();
	signal?.throwIfAborted();

	// Decode at the model rate so dry and wet share an identical sample timeline
	// regardless of the host audio device's playback rate.
	const decoder = new OfflineAudioContext(1, 1, dry.sampleRate);
	const wet = await decoder.decodeAudioData(payload);
	if (wet.length !== dry.length || wet.numberOfChannels !== dry.numberOfChannels) {
		throw new Error("The enhanced recording does not match the input timeline.");
	}
	const elapsedMs = Number.isFinite(serverMs) && serverMs > 0
		? serverMs
		: Math.round(performance.now() - started);
	const rtf = Number.isFinite(serverRtf) && serverRtf > 0
		? serverRtf
		: dry.duration > 0 ? (elapsedMs / 1000) / dry.duration : undefined;
	return { dry, wet, elapsedMs, rtf };
}

export async function fetchSpectrogram(
	wav: ArrayBuffer,
	scale: SpectrogramScale,
	signal: AbortSignal,
): Promise<Blob> {
	const response = await fetch(`/v1/audio/spectrogram?scale=${scale}`, {
		method: "POST",
		headers: {
			"Content-Type": "audio/wav",
			...authHeaders(),
		},
		body: wav,
		signal,
	});
	if (!response.ok) {
		const detail = await response.json().catch(() => null) as { error?: string } | null;
		throw new Error(detail?.error ?? "The local spectrogram could not be rendered.");
	}
	return response.blob();
}
