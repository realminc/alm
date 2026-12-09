import { AudioLines, ChartNoAxesColumn, Download, Grid2X2, Settings, Volume2, VolumeX } from "lucide-react";
import { useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from "react";
import { useSpectrograms } from "../hooks/useSpectrograms";
import type { PlayerView } from "../hooks/useSpectrograms";
import { blendAudio, downloadBlob, encodeWav } from "../lib/audio";
import type { Clip, EnhancementResult } from "../lib/audio";
import { AudioTransport } from "../lib/transport";
import { drawWaveform, transportClock } from "../lib/waveform";

// OA Viewer transport glyphs, centered in a 34 px button.
function TransportGlyph({ action }: { action: "play" | "pause" | "previous" | "next" }): React.JSX.Element {
	const triangles = {
		play: "7.7,2 29.3,17 7.7,32",
		previous: "25.5,7.5 8.5,17 25.5,26.5",
		next: "8.5,7.5 25.5,17 8.5,26.5",
	};
	return (
		<svg width={28} height={28} viewBox="0 0 34 34" fill="currentColor" aria-hidden="true">
			{action === "pause" ? (
				<>
					<rect x={9} y={2} width={6} height={30} />
					<rect x={19} y={2} width={6} height={30} />
				</>
			) : (
				<polygon points={triangles[action]} />
			)}
		</svg>
	);
}

export function AudioViewer({
	clip,
	enhancement,
	strength,
	demo,
	onError,
	showGrid,
	gradientBackground,
	onToggleGrid,
	onToggleBackground,
	backendAvailable = true,
	maxDurationSeconds = 10 * 60,
}: {
	clip: Clip | null;
	enhancement: EnhancementResult | null;
	strength: number;
	demo: boolean;
	onError: (message: string) => void;
	showGrid: boolean;
	gradientBackground: boolean;
	onToggleGrid: () => void;
	onToggleBackground: () => void;
	backendAvailable?: boolean;
	maxDurationSeconds?: number;
}): React.JSX.Element {
	const [view, setView] = useState<PlayerView>("waveform");
	const [transport] = useState(() => new AudioTransport());
	const [variant, setVariant] = useState<"original" | "reference">("original");
	const [playing, setPlaying] = useState(false);
	const [muted, setMuted] = useState(false);
	const [volume, setVolume] = useState(1);
	const [loop, setLoop] = useState(true);
	const [remaining, setRemaining] = useState(false);
	const [time, setTime] = useState(0);
	const canvas = useRef<HTMLCanvasElement>(null);
	const viewerMenu = useRef<HTMLDetailsElement>(null);
	const scrubResume = useRef(false);
	const seekSlider = useRef<HTMLInputElement>(null);
	const fraction = useRef(0);

	const beforeBuffer = clip?.original.buffer;
	const afterWetBuffer = enhancement?.wet ?? clip?.reference?.buffer;
	const afterDryBuffer = enhancement?.dry;
	const hasAfter = Boolean(afterWetBuffer);
	const after = variant === "reference" && hasAfter;
	const activeBuffer = after ? afterWetBuffer : beforeBuffer;
	const duration = beforeBuffer?.duration ?? 0;
	const mix = strength / 100;

	const plotRate = afterWetBuffer?.sampleRate ?? beforeBuffer?.sampleRate;
	const beforePlots = useSpectrograms(beforeBuffer, view, plotRate, backendAvailable, maxDurationSeconds);
	const afterPlots = useSpectrograms(afterWetBuffer, view, plotRate, backendAvailable, maxDurationSeconds);
	const currentPlot = view === "waveform" ? undefined : (after ? afterPlots : beforePlots)[view];
	const otherPlot = view === "waveform" ? undefined : (after ? beforePlots : afterPlots)[view];
	const visiblePlot = currentPlot?.url ?? otherPlot?.url;

	const liveBlend = after && enhancement
		? { dry: enhancement.dry, wet: enhancement.wet, mix }
		: undefined;

	useLayoutEffect(() => {
		transport.setBuffers(beforeBuffer, afterWetBuffer, afterDryBuffer);
		setTime(transport.time);
	}, [transport, beforeBuffer, afterWetBuffer, afterDryBuffer]);

	useEffect(() => {
		transport.setWetMix(mix);
	}, [transport, mix]);

	useEffect(() => {
		if (enhancement) {
			transport.select(1);
			setVariant("reference");
		}
	}, [transport, enhancement]);

	useEffect(() => () => transport.dispose(), [transport]);
	useEffect(() => transport.setLevel(muted ? 0 : volume), [transport, muted, volume]);
	useEffect(() => transport.setLoop(loop), [transport, loop]);

	useEffect(() => {
		if (!playing) return;
		let frame = 0;
		const update = () => {
			transport.tick();
			setTime(transport.time);
			if (transport.playing) frame = requestAnimationFrame(update);
			else setPlaying(false);
		};
		frame = requestAnimationFrame(update);
		return () => cancelAnimationFrame(frame);
	}, [transport, playing]);

	useLayoutEffect(() => {
		fraction.current = duration ? Math.min(1, time / duration) : 0;
		if (canvas.current) drawWaveform(canvas.current, activeBuffer, fraction.current, liveBlend);
	}, [activeBuffer, duration, time, view, liveBlend]);

	useEffect(() => {
		const element = canvas.current;
		if (!element) return;
		const observer = new ResizeObserver(() => {
			drawWaveform(element, activeBuffer, fraction.current, liveBlend);
		});
		observer.observe(element);
		return () => observer.disconnect();
	}, [activeBuffer, view, liveBlend]);

	function step(seconds: number): void {
		transport.pause();
		seek(transport.time + seconds);
	}

	function startScrub(): void {
		scrubResume.current = transport.playing;
		if (scrubResume.current) {
			transport.pause();
			setTime(transport.time);
			setPlaying(false);
		}
	}

	function finishScrub(): void {
		if (!scrubResume.current) return;
		scrubResume.current = false;
		void play();
	}

	function seek(position: number): void {
		transport.seek(position);
		setTime(transport.time);
		setPlaying(transport.playing);
	}

	function seekFromPlot(event: React.PointerEvent<HTMLDivElement>): void {
		const rect = event.currentTarget.getBoundingClientRect();
		seek(((event.clientX - rect.x) * duration) / rect.width);
	}

	function switchTrack(next: "original" | "reference"): void {
		if (!clip || (next === "reference" && !hasAfter)) return;
		transport.select(next === "reference" ? 1 : 0);
		setVariant(next);
	}

	async function play(): Promise<void> {
		try {
			const pending = transport.play();
			setPlaying(transport.playing);
			await pending;
		} catch {
			setPlaying(transport.playing);
			onError("Playback could not start. Try playing the clip again.");
		}
	}

	function togglePlayback(): void {
		if (!activeBuffer) return;
		if (transport.playing) {
			transport.pause();
			setPlaying(false);
			setTime(transport.time);
		} else {
			void play();
		}
	}

	function exportCurrentAudio(): void {
		if (!clip) return;
		if (after && enhancement) {
			const blended = blendAudio(enhancement.dry, enhancement.wet, mix);
			const wav = new Blob([encodeWav(blended)], { type: "audio/wav" });
			const stem = clip.name.replace(/\.[^.]+$/, "");
			downloadBlob(`${stem}-enhanced.wav`, wav);
			return;
		}
		const sourceTrack = after ? clip.reference : clip.original;
		if (!sourceTrack) return;
		const link = document.createElement("a");
		link.href = sourceTrack.url;
		link.download = after && demo ? "field-note-reference.mp3" : clip.name;
		document.body.append(link);
		link.click();
		link.remove();
	}

	const handleShortcut = useEffectEvent((event: KeyboardEvent) => {
		if (
			event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey ||
			event.metaKey || event.shiftKey || document.querySelector("dialog[open]")
		) return;
		const target = event.target;
		if (
			target instanceof HTMLElement &&
			(target.isContentEditable ||
				target.closest('input:not([type="range"]), textarea, select, [role="textbox"]') ||
				(viewerMenu.current?.open && viewerMenu.current.contains(target)))
		) return;
		if (
			target instanceof HTMLInputElement &&
			target.type === "range" &&
			target !== seekSlider.current &&
			event.key.startsWith("Arrow")
		) return;

		const key = event.key.toLowerCase();
		if (key === "g" || key === "b") {
			event.preventDefault();
			if (event.repeat) return;
			if (key === "g") onToggleGrid();
			else onToggleBackground();
			return;
		}
		if (!activeBuffer) return;
		switch (key) {
			case " ":
				if (!event.repeat) togglePlayback();
				break;
			case "arrowleft":
				step(-5);
				break;
			case "arrowright":
				step(5);
				break;
			case "arrowup":
				step(25);
				break;
			case "arrowdown":
				step(-25);
				break;
			case "l":
				if (!event.repeat) setLoop((value) => !value);
				break;
			case "w":
				if (!event.repeat) setView("waveform");
				break;
			case "s":
				if (!event.repeat) setView("linear");
				break;
			case "m":
				if (!event.repeat) setView("mel");
				break;
			case "a":
			case "d":
				if (key === "d" && !hasAfter) return;
				if (!event.repeat) switchTrack(key === "a" ? "original" : "reference");
				break;
			default:
				return;
		}
		event.preventDefault();
	});

	const closeMenu = useEffectEvent((event: PointerEvent) => {
		const menu = viewerMenu.current;
		if (menu?.open && event.target instanceof Node && !menu.contains(event.target)) {
			menu.open = false;
		}
	});

	useEffect(() => {
		window.addEventListener("keydown", handleShortcut);
		window.addEventListener("pointerdown", closeMenu);
		return () => {
			window.removeEventListener("keydown", handleShortcut);
			window.removeEventListener("pointerdown", closeMenu);
		};
	}, []);

	const progress = duration ? Math.min(100, (100 * time) / duration) : 0;
	return (
		<section
			className="waveform"
			data-background={gradientBackground ? "gradient" : "dark"}
			aria-label="Audio player"
			aria-describedby="player-shortcuts"
			tabIndex={0}
		>
			<p className="player-shortcuts" id="player-shortcuts">
				Space plays or pauses. Left and Right step five seconds. Up and Down step 25 seconds.
				A selects Before, D selects After, L loops, W/S/M change views, G toggles the grid, and B changes the player background.
			</p>
			<div className="waveform-body">
				<div className="segments viewer-modes" role="group" aria-label="Audio visualization">
					<button aria-pressed={view === "waveform"} onClick={() => setView("waveform")}>
						<AudioLines size={14} /> Waveform
					</button>
					<button aria-pressed={view === "linear"} onClick={() => setView("linear")} disabled={!activeBuffer}>
						<ChartNoAxesColumn size={14} /> Spectrum
					</button>
					<button aria-pressed={view === "mel"} onClick={() => setView("mel")} disabled={!activeBuffer}>
						<Grid2X2 size={14} /> Mel
					</button>
				</div>
				<div
					className="waveform-grid"
					data-view={view}
					data-show-grid={showGrid}
					style={{ "--played": `${progress}%` } as React.CSSProperties}
				>
					{view === "waveform" && <canvas ref={canvas} aria-hidden="true" />}
					{[beforePlots, afterPlots].map((plots, side) =>
						(["linear", "mel"] as const).map((scale) => {
							const url = plots[scale]?.url;
							return (
								url && (
									<img
										className="spectrogram-image"
										key={`${side}-${scale}`}
										src={url}
										hidden={view !== scale || url !== visiblePlot}
										alt={scale === "mel" ? "Mel spectrogram" : "Linear spectrogram"}
									/>
								)
							);
						}),
					)}
					{view !== "waveform" && !currentPlot?.url && (
						<p className="spectrogram-status" role="status">
							{currentPlot?.error ?? `Rendering ${after ? "After" : "Before"} spectrogram…`}
						</p>
					)}
					{activeBuffer && <span className="playhead" aria-hidden="true" />}
					{activeBuffer && (
						<div
							className="waveform-scrub"
							aria-hidden="true"
							onPointerDown={(event) => {
								if (!event.isPrimary || event.button !== 0) return;
								event.currentTarget.setPointerCapture(event.pointerId);
								startScrub();
								seekFromPlot(event);
							}}
							onPointerMove={(event) => {
								if (event.currentTarget.hasPointerCapture(event.pointerId)) seekFromPlot(event);
							}}
							onPointerUp={(event) => {
								if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
								seekFromPlot(event);
								finishScrub();
							}}
							onLostPointerCapture={finishScrub}
						/>
					)}
				</div>
			</div>
			<div className="transport">
				<div className="clip-title">
					<strong title={clip?.name}>{clip?.name ?? "No audio loaded"}</strong>
				</div>
				<input
					ref={seekSlider}
					type="range"
					className="viewer-slider seek"
					aria-label="Seek audio"
					min="0"
					aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown"
					max={duration || 1}
					step="any"
					value={Math.min(time, duration)}
					disabled={!activeBuffer}
					style={{ "--range": `${progress}%` } as React.CSSProperties}
					onPointerDown={(event) => {
						if (event.button === 0) startScrub();
					}}
					onPointerUp={finishScrub}
					onLostPointerCapture={finishScrub}
					onBlur={finishScrub}
					onChange={(event) => seek(Number(event.target.value))}
				/>
				<div className="transport-row">
					<div className="playback-buttons">
						<button
							className="icon-button"
							aria-label={playing ? "Pause audio" : "Play audio"}
							disabled={!activeBuffer}
							onClick={togglePlayback}
						>
							<TransportGlyph action={playing ? "pause" : "play"} />
						</button>
						<button
							className="icon-button"
							aria-label="Step backward five seconds"
							disabled={!activeBuffer}
							onClick={() => step(-5)}
						>
							<TransportGlyph action="previous" />
						</button>
						<button
							className="icon-button"
							aria-label="Step forward five seconds"
							disabled={!activeBuffer}
							onClick={() => step(5)}
						>
							<TransportGlyph action="next" />
						</button>
						<button
							className="icon-button"
							aria-label={muted ? "Unmute audio" : "Mute audio"}
							disabled={!activeBuffer}
							onClick={() => setMuted(!muted)}
						>
							{muted ? <VolumeX size={17} /> : <Volume2 size={17} />}
						</button>
						<input
							type="range"
							className="viewer-slider viewer-volume"
							aria-label="Volume"
							min="0"
							max="1"
							step="0.01"
							value={volume}
							disabled={!activeBuffer}
							style={{ "--range": `${volume * 100}%` } as React.CSSProperties}
							onChange={(event) => {
								setVolume(Number(event.target.value));
								setMuted(false);
							}}
						/>
						<button
							className="transport-time"
							aria-label="Toggle elapsed or remaining time"
							onClick={() => setRemaining(!remaining)}
						>
							{transportClock(time)} / {activeBuffer ? (remaining ? `-${transportClock(duration - time)}` : transportClock(duration)) : "–"}
						</button>
					</div>
					<div className="playback-buttons transport-end">
						<div className="segments compare-switch" role="group" aria-label="Compare audio">
							<button aria-keyshortcuts="A" aria-pressed={!after} disabled={!clip} onClick={() => switchTrack("original")}>
								Before
							</button>
							<button aria-keyshortcuts="D" aria-pressed={after} disabled={!hasAfter} onClick={() => switchTrack("reference")}>
								After
							</button>
						</div>
						{activeBuffer && (
							<button
								type="button"
								className="icon-button download-audio"
								aria-label="Download current audio"
								onClick={exportCurrentAudio}
							>
								<Download size={17} />
							</button>
						)}
						<details
							className="viewer-settings"
							ref={viewerMenu}
							onKeyDown={(event) => {
								if (event.key !== "Escape" || !viewerMenu.current?.open) return;
								viewerMenu.current.open = false;
								viewerMenu.current.querySelector("summary")?.focus();
							}}
						>
							<summary className="icon-button" aria-label="Playback settings">
								<Settings size={17} />
							</summary>
							<div className="viewer-menu" role="group" aria-label="Playback options">
								<button aria-pressed={loop} disabled={!activeBuffer} onClick={() => setLoop(!loop)}>
									Loop <kbd>L</kbd>
								</button>
								<button aria-pressed={showGrid} onClick={onToggleGrid}>
									Grid <kbd>G</kbd>
								</button>
								<button aria-pressed={gradientBackground} onClick={onToggleBackground}>
									Gradient background <kbd>B</kbd>
								</button>
							</div>
						</details>
					</div>
				</div>
			</div>
		</section>
	);
}
