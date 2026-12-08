// Port of OA Viewer audio waveform envelope & Path2D renderer for HTML Canvas.

const envelopes = new WeakMap<AudioBuffer, Float32Array>();
const waveformPaths = new WeakMap<AudioBuffer, { width: number; height: number; path: Path2D }>();

/** Compute min/max envelope across all channels in 2,048 bins (cached per AudioBuffer). */
export function waveformEnvelope(buffer: AudioBuffer): Float32Array {
	const cached = envelopes.get(buffer);
	if (cached) return cached;
	const bins = Math.min(buffer.length, 2048);
	const width = Math.floor(buffer.length / bins);
	const remainder = buffer.length % bins;
	const envelope = new Float32Array(bins * 2);
	const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
	for (let bin = 0; bin < bins; bin++) {
		const start = bin * width + Math.min(bin, remainder);
		const end = start + width + Number(bin < remainder);
		let low = 0;
		let high = 0;
		for (const channel of channels) {
			for (let sample = start; sample < end; sample++) {
				const v = channel[sample];
				if (v < low) low = v;
				if (v > high) high = v;
			}
		}
		envelope[bin * 2] = Math.max(-1, low);
		envelope[bin * 2 + 1] = Math.min(1, high);
	}
	envelopes.set(buffer, envelope);
	return envelope;
}

function buildPathFromEnvelope(envelope: Float32Array, width: number, height: number): Path2D {
	const path = new Path2D();
	const half = (height - 1) / 2;
	const binCount = envelope.length / 2;
	for (let x = 0; x < width; x++) {
		const bin = Math.floor((x * binCount) / width) * 2;
		const top = Math.round(half - envelope[bin + 1] * half);
		const bottom = Math.round(half - envelope[bin] * half);
		path.rect(x, top, 1, bottom - top + 1);
	}
	return path;
}

function cachedWaveformPath(buffer: AudioBuffer, width: number, height: number): Path2D {
	const cached = waveformPaths.get(buffer);
	if (cached?.width === width && cached.height === height) return cached.path;
	const path = buildPathFromEnvelope(waveformEnvelope(buffer), width, height);
	waveformPaths.set(buffer, { width, height, path });
	return path;
}

function blendedWaveformPath(
	dry: AudioBuffer,
	wet: AudioBuffer,
	mix: number,
	width: number,
	height: number,
): Path2D {
	if (mix <= 0) return cachedWaveformPath(dry, width, height);
	if (mix >= 1) return cachedWaveformPath(wet, width, height);
	const dryEnv = waveformEnvelope(dry);
	const wetEnv = waveformEnvelope(wet);
	const len = Math.min(dryEnv.length, wetEnv.length);
	const blended = new Float32Array(len);
	for (let i = 0; i < len; i++) {
		blended[i] = dryEnv[i] + (wetEnv[i] - dryEnv[i]) * mix;
	}
	return buildPathFromEnvelope(blended, width, height);
}

export interface LiveBlend {
	dry: AudioBuffer;
	wet: AudioBuffer;
	mix: number;
}

export function drawWaveform(
	canvas: HTMLCanvasElement,
	buffer: AudioBuffer | undefined,
	fraction: number,
	blend?: LiveBlend,
): void {
	const scale = window.devicePixelRatio || 1;
	const width = Math.round(canvas.clientWidth * scale);
	const height = Math.round(canvas.clientHeight * scale);
	if (canvas.width !== width) canvas.width = width;
	if (canvas.height !== height) canvas.height = height;
	const context = canvas.getContext("2d");
	if (!context || !width || !height) return;
	context.clearRect(0, 0, width, height);
	if (!buffer && !blend) return;

	const path = blend
		? blendedWaveformPath(blend.dry, blend.wet, blend.mix, width, height)
		: cachedWaveformPath(buffer!, width, height);
	const fill = context.createLinearGradient(0, 0, width, 0);
	const played = Math.round(fraction * width) / width;
	fill.addColorStop(played, "#fff");
	fill.addColorStop(played, "rgb(230 230 230 / 60%)");
	context.fillStyle = fill;
	context.fill(path);
}

export function transportClock(seconds: number): string {
	const total = Math.floor(Math.max(0, seconds));
	const hours = Math.floor(total / 3600);
	const minutes = Math.floor(total / 60) % 60;
	const tail = String(total % 60).padStart(2, "0");
	return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${tail}` : `${minutes}:${tail}`;
}
