import { encodeWav, MODEL_RATE, resampleMono } from "./audio";
import type { EnhancementResult } from "./audio";

export type SpectrogramScale = "linear" | "mel";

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

function readAuthToken(): string | null {
	const meta = document.querySelector<HTMLMetaElement>('meta[name="alm-token"]');
	const value = meta?.content.trim();
	return value ? value : null;
}

function authHeaders(): HeadersInit {
	const token = readAuthToken();
	return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function fetchCapabilities(signal?: AbortSignal): Promise<Capabilities | null> {
	try {
		const response = await fetch("/v1/capabilities", { signal });
		if (!response.ok) return null;
		return await response.json() as Capabilities;
	} catch {
		return null;
	}
}

export async function fetchUpdates(signal?: AbortSignal): Promise<UpdateStatus> {
	const response = await fetch("/v1/updates", { signal });
	if (!response.ok) {
		throw new Error(`Update check failed (${response.status}).`);
	}
	return await response.json() as UpdateStatus;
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
