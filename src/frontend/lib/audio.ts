export interface Track {
	url: string;
	buffer: AudioBuffer;
}

export interface Clip {
	name: string;
	original: Track;
	reference?: Track;
	referenceLabel?: string;
}

export interface EnhancementResult {
	dry: AudioBuffer;
	wet: AudioBuffer;
	elapsedMs?: number;
	rtf?: number;
}

export const MODEL_RATE = 48_000;

export async function decodeAudio(bytes: ArrayBuffer): Promise<AudioBuffer> {
	const context = new AudioContext();
	try {
		return await context.decodeAudioData(bytes);
	} finally {
		await context.close();
	}
}

export async function resampleMono(buffer: AudioBuffer, rate: number): Promise<AudioBuffer> {
	const frames = Math.max(1, Math.round(buffer.duration * rate));
	const context = new OfflineAudioContext(1, frames, rate);
	const source = context.createBufferSource();
	source.buffer = buffer;
	source.connect(context.destination);
	source.start();
	return context.startRendering();
}

export function encodeWav(buffer: AudioBuffer): ArrayBuffer {
	const data = buffer.getChannelData(0);
	const bytes = new ArrayBuffer(44 + data.length * 2);
	const view = new DataView(bytes);
	const writeAscii = (offset: number, value: string) => {
		for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
	};
	writeAscii(0, "RIFF");
	view.setUint32(4, 36 + data.length * 2, true);
	writeAscii(8, "WAVE");
	writeAscii(12, "fmt ");
	view.setUint32(16, 16, true);
	view.setUint16(20, 1, true);
	view.setUint16(22, 1, true);
	view.setUint32(24, buffer.sampleRate, true);
	view.setUint32(28, buffer.sampleRate * 2, true);
	view.setUint16(32, 2, true);
	view.setUint16(34, 16, true);
	writeAscii(36, "data");
	view.setUint32(40, data.length * 2, true);
	for (let i = 0; i < data.length; i++) {
		const sample = Math.max(-1, Math.min(1, data[i]));
		view.setInt16(44 + i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
	}
	return bytes;
}

export function blendAudio(dry: AudioBuffer, wet: AudioBuffer, amount: number): AudioBuffer {
	const length = wet.length;
	const out = new AudioBuffer({ numberOfChannels: 1, length, sampleRate: wet.sampleRate });
	const mixed = out.getChannelData(0);
	const source = dry.getChannelData(0);
	const enhanced = wet.getChannelData(0);
	for (let i = 0; i < length; i++) {
		const base = i < source.length ? source[i] : 0;
		mixed[i] = base + (enhanced[i] - base) * amount;
	}
	return out;
}

export function clock(seconds: number, precision = 0): string {
	const factor = 10 ** precision;
	const rounded = Math.round(Math.max(0, seconds) * factor) / factor;
	const minutes = Math.floor(rounded / 60);
	const whole = Math.floor(rounded % 60);
	const fraction = precision ? `.${String(Math.round((rounded % 1) * factor)).padStart(precision, "0")}` : "";
	return `${minutes}:${String(whole).padStart(2, "0")}${fraction}`;
}

export function downloadBlob(filename: string, blob: Blob): void {
	const url = URL.createObjectURL(blob);
	const link = document.createElement("a");
	link.href = url;
	link.download = filename;
	document.body.append(link);
	link.click();
	link.remove();
	window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
