import { useEffect, useEffectEvent, useState } from "react";
import { fetchSpectrogram } from "../lib/api";
import type { SpectrogramScale } from "../lib/api";
import { encodeWav, MODEL_RATE, resampleMono } from "../lib/audio";
import { waveformEnvelope } from "../lib/waveform";

export type PlayerView = "waveform" | SpectrogramScale;
export type Plot = { url: string; error?: never } | { error: string; url?: never };
export type Plots = Partial<Record<SpectrogramScale, Plot>>;

const spectrogramCache = new WeakMap<AudioBuffer, Map<string, Blob>>();

function normalizePlotRate(rate: number | undefined, fallback: number): number {
	const candidate = Number.isFinite(rate) && (rate ?? 0) > 0 ? Math.round(rate!) : Math.round(fallback);
	return Math.min(48_000, Math.max(8_000, candidate || MODEL_RATE));
}

/**
 * Warm both linear and Mel spectrograms for a buffer independently at `targetRate`
 * (capped to `[8 kHz, 48 kHz]` so full-band 48 kHz clips display 0–24 kHz and
 * Before/After A/B views share an identical Nyquist axis).
 * Switching A/B or visualization mode does not cancel an in-flight render.
 */
export function useSpectrograms(
	buffer: AudioBuffer | undefined,
	view: PlayerView,
	targetRate?: number,
	backendAvailable: boolean = true,
	maxDurationSeconds: number = 10 * 60,
): Plots {
	const plotRate = buffer ? normalizePlotRate(targetRate, buffer.sampleRate) : MODEL_RATE;
	const [result, setResult] = useState<{ buffer: AudioBuffer; rate: number; plots: Plots } | null>(null);
	const preferredScale = useEffectEvent((): SpectrogramScale => (view === "mel" ? "mel" : "linear"));

	useEffect(() => {
		if (!buffer) return;
		if (!backendAvailable) {
			const message = "Spectrograms require a local `alm serve` Vulkan backend.";
			setResult({
				buffer,
				rate: plotRate,
				plots: { linear: { error: message }, mel: { error: message } },
			});
			return;
		}
		const request = new AbortController();
		const urls: string[] = [];
		const plots: Plots = {};
		const first = preferredScale();
		const second: SpectrogramScale = first === "linear" ? "mel" : "linear";
		const publish = () => {
			if (!request.signal.aborted) setResult({ buffer, rate: plotRate, plots: { ...plots } });
		};
		const timer = window.setTimeout(async () => {
			waveformEnvelope(buffer);
			const cache = spectrogramCache.get(buffer) ?? new Map<string, Blob>();
			spectrogramCache.set(buffer, cache);
			let wav: ArrayBuffer | undefined;
			for (const scale of [first, second] as const) {
				try {
					if (buffer.duration > maxDurationSeconds) {
						const maxMinutes = Math.round(maxDurationSeconds / 60);
						throw new Error(`Spectrograms accept audio up to ${maxMinutes} minutes long.`);
					}
					const cacheKey = `${plotRate}:${scale}`;
					let blob = cache.get(cacheKey);
					if (!blob) {
						if (!wav) {
							const mono = buffer.sampleRate === plotRate && buffer.numberOfChannels === 1
								? buffer
								: await resampleMono(buffer, plotRate);
							request.signal.throwIfAborted();
							wav = encodeWav(mono);
						}
						blob = await fetchSpectrogram(wav, scale, request.signal);
						cache.set(cacheKey, blob);
					}
					request.signal.throwIfAborted();
					const url = URL.createObjectURL(blob);
					urls.push(url);
					const image = new Image();
					image.src = url;
					await image.decode();
					plots[scale] = { url };
				} catch (error) {
					if (request.signal.aborted) return;
					plots[scale] = {
						error: error instanceof Error ? error.message : "Spectrogram unavailable.",
					};
				}
				publish();
			}
		}, 80);
		return () => {
			window.clearTimeout(timer);
			request.abort();
			for (const url of urls) URL.revokeObjectURL(url);
		};
	}, [buffer, plotRate, backendAvailable, maxDurationSeconds]);

	return result !== null && result.buffer === buffer && result.rate === plotRate ? result.plots : {};
}
