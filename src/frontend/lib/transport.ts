const FADE_TIME_CONSTANT = 0.005;
const STOP_FADE_SECONDS = 0.045;

function fade(param: AudioParam, to: number, now: number): void {
	param.setTargetAtTime(to, now, FADE_TIME_CONSTANT);
}

type Side = 0 | 1;
type Slot = 0 | 1 | 2;
type Triple<T> = [T | undefined, T | undefined, T | undefined];

interface Voice {
	source: AudioBufferSourceNode;
	gain: GainNode;
}

interface Playback {
	startedAt: number;
	offset: number;
	gate: GainNode;
	voices: Triple<Voice>;
	connected: number;
}

/**
 * Single-clock Web Audio transport with instant A/B switching and zero-allocation
 * live dry/wet Strength blending via dedicated GainNodes.
 *
 * Slots:
 * - `0`: `before` (original recording)
 * - `1`: `afterWet` (enhanced 100% wet or demo reference)
 * - `2`: `afterDry` (optional 16 kHz mono dry aligned with `afterWet` for live mixing)
 */
export class AudioTransport {
	private context?: AudioContext;
	private output?: GainNode;
	private playback?: Playback;
	private buffers: Triple<AudioBuffer> = [undefined, undefined, undefined];
	private position = 0;
	private selected: Side = 0;
	private wetMix = 1;
	private loop = false;
	private level = 1;

	get playing(): boolean {
		return this.playback !== undefined;
	}

	get duration(): number {
		return this.buffers[0]?.duration ?? 0;
	}

	private get loopEnd(): number {
		let end = this.duration;
		for (const buf of [this.buffers[1], this.buffers[2]]) {
			if (buf && buf.duration < end) end = buf.duration;
		}
		return end;
	}

	get time(): number {
		if (!this.playback || !this.context) return this.position;
		const elapsed = Math.max(0, this.context.currentTime - this.playback.startedAt);
		const time = this.playback.offset + elapsed;
		return this.loop && this.loopEnd > 0 ? time % this.loopEnd : Math.min(this.duration, time);
	}

	setBuffers(before?: AudioBuffer, afterWet?: AudioBuffer, afterDry?: AudioBuffer): void {
		const now = this.context?.currentTime ?? 0;
		const offset = this.time;
		const previous = this.buffers;
		this.buffers = [before, afterWet, afterDry];
		const playback = this.playback;
		if (!playback) return;
		for (const slot of [0, 1, 2] as const) {
			if (previous[slot] === this.buffers[slot]) continue;
			const old = playback.voices[slot];
			if (old) this.fadeOut(old, now);
			playback.voices[slot] = this.addVoice(playback, slot, now, offset, true);
		}
		this.updateGains(now);
		this.updateLoops();
	}

	select(side: Side): void {
		if (side === this.selected) return;
		this.selected = side;
		if (this.context) this.updateGains(this.context.currentTime);
	}

	/** Live dry/wet mix for the After side in `[0, 1]`. No buffer allocation. */
	setWetMix(mix: number): void {
		const clamped = Math.max(0, Math.min(1, mix));
		if (clamped === this.wetMix) return;
		this.wetMix = clamped;
		if (this.context) this.updateGains(this.context.currentTime);
	}

	setLoop(loop: boolean): void {
		if (this.loop === loop) return;
		const position = this.time;
		const playing = this.playing;
		this.loop = loop;
		if (playing) this.seek(position);
	}

	setLevel(level: number): void {
		this.level = level;
		if (this.context && this.output) fade(this.output.gain, level, this.context.currentTime);
	}

	async play(): Promise<void> {
		if (!this.duration || this.playing) return;
		const context = this.context ??= new AudioContext();
		if (!this.output) {
			this.output = context.createGain();
			this.output.gain.value = this.level;
			this.output.connect(context.destination);
		}
		if (this.position >= this.duration) this.position = 0;
		const playback = this.start();
		try {
			await context.resume();
		} catch (error) {
			if (this.playback === playback) this.pause();
			throw error;
		}
	}

	pause(): void {
		this.position = this.time;
		this.stop();
	}

	seek(position: number): void {
		const playing = this.playing;
		this.stop();
		this.position = Math.max(0, Math.min(position, this.duration));
		if (playing && this.position < this.duration) this.start();
	}

	/** Finalize at the media end when the UI samples the clock. */
	tick(): void {
		if (this.playing && !this.loop && this.time >= this.duration) this.pause();
	}

	dispose(): void {
		this.stop();
		void this.context?.close();
		this.context = undefined;
		this.output = undefined;
	}

	private start(): Playback {
		const context = this.context!;
		const now = context.currentTime;
		const offset = this.loop && this.loopEnd > 0 ? this.position % this.loopEnd : this.position;
		const gate = context.createGain();
		gate.gain.value = 0;
		gate.connect(this.output!);
		const playback: Playback = {
			startedAt: now,
			offset,
			gate,
			voices: [undefined, undefined, undefined],
			connected: 0,
		};
		this.playback = playback;
		playback.voices[0] = this.addVoice(playback, 0, now, offset, false);
		playback.voices[1] = this.addVoice(playback, 1, now, offset, false);
		playback.voices[2] = this.addVoice(playback, 2, now, offset, false);
		fade(gate.gain, 1, now);
		return playback;
	}

	private stop(): void {
		const playback = this.playback;
		if (!playback) return;
		this.playback = undefined;
		const now = this.context!.currentTime;
		fade(playback.gate.gain, 0, now);
		for (const voice of playback.voices) voice?.source.stop(now + STOP_FADE_SECONDS);
	}

	private addVoice(
		playback: Playback,
		slot: Slot,
		now: number,
		offset: number,
		fadeIn: boolean,
	): Voice | undefined {
		const buffer = this.buffers[slot];
		if (!buffer || offset >= buffer.duration) return;
		const context = this.context!;
		const source = context.createBufferSource();
		source.buffer = buffer;
		source.loop = this.loop;
		source.loopEnd = this.loopEnd;
		const gain = context.createGain();
		const target = this.targetGain(slot);
		gain.gain.value = fadeIn ? 0 : target;
		source.connect(gain).connect(playback.gate);
		playback.connected++;
		source.onended = () => {
			source.disconnect();
			gain.disconnect();
			if (--playback.connected === 0) playback.gate.disconnect();
		};
		source.start(now, offset);
		if (fadeIn) fade(gain.gain, target, now);
		return { source, gain };
	}

	private fadeOut(voice: Voice, now: number): void {
		fade(voice.gain.gain, 0, now);
		voice.source.stop(now + STOP_FADE_SECONDS);
	}

	private targetGain(slot: Slot): number {
		const hasAfter = Boolean(this.buffers[1]);
		if (this.selected === 0 || !hasAfter) {
			return slot === 0 ? 1 : 0;
		}
		if (this.buffers[2]) {
			if (slot === 0) return 0;
			if (slot === 1) return this.wetMix;
			return 1 - this.wetMix;
		}
		return slot === 1 ? 1 : 0;
	}

	private updateGains(now: number): void {
		for (const slot of [0, 1, 2] as const) {
			const voice = this.playback?.voices[slot];
			if (voice) fade(voice.gain.gain, this.targetGain(slot), now);
		}
	}

	private updateLoops(): void {
		for (const voice of this.playback?.voices ?? []) {
			if (voice) voice.source.loopEnd = this.loopEnd;
		}
	}
}
