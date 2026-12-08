import { RotateCcw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { AboutDialog } from "./components/AboutDialog";
import { AudioViewer } from "./components/AudioViewer";
import { DownloadDialog } from "./components/DownloadDialog";
import { Footer } from "./components/Footer";
import { Header } from "./components/Header";
import { ClipDetails, EnhanceInspector } from "./components/Inspector";
import { enhanceAudio, fetchCapabilities } from "./lib/api";
import type { Capabilities } from "./lib/api";
import { decodeAudio, MODEL_RATE } from "./lib/audio";
import type { Clip, EnhancementResult } from "./lib/audio";
import originalUrl from "./assets/field-note-original.mp3";
import referenceUrl from "./assets/field-note-reference.mp3";

const DEFAULT_MAX_FILE_BYTES = 100 * 1024 * 1024;
const DEFAULT_MAX_DURATION_SECONDS = 10 * 60;

async function loadDemo(signal: AbortSignal): Promise<Array<{ blob: Blob; buffer: AudioBuffer }>> {
	return Promise.all([originalUrl, referenceUrl].map(async (url) => {
		const response = await fetch(url, { signal });
		if (!response.ok) throw new Error("Missing example audio");
		const blob = await response.blob();
		return { blob, buffer: await decodeAudio(await blob.arrayBuffer()) };
	}));
}

export function App(): React.JSX.Element {
	const [demoClip, setDemoClip] = useState<Clip | null>(null);
	const [showGrid, setShowGrid] = useState(true);
	const [gradientBackground, setGradientBackground] = useState(true);
	const [imported, setImported] = useState<Clip | null>(null);
	const [error, setError] = useState("");
	const [loading, setLoading] = useState(false);
	const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
	const [capabilitiesChecked, setCapabilitiesChecked] = useState(false);
	const [strength, setStrength] = useState(100);
	const [enhancing, setEnhancing] = useState(false);
	const [enhancement, setEnhancement] = useState<EnhancementResult | null>(null);

	const request = useRef(0);
	const enhanceAbort = useRef<AbortController | null>(null);
	const fileInput = useRef<HTMLInputElement>(null);
	const aboutDialog = useRef<HTMLDialogElement>(null);
	const downloadDialog = useRef<HTMLDialogElement>(null);

	const clip = imported ?? demoClip;
	const demo = Boolean(demoClip && !imported);
	const maxFileBytes = capabilities?.limits?.maxDenoiseBytes ?? DEFAULT_MAX_FILE_BYTES;
	const maxDurationSeconds = capabilities?.limits?.maxDenoiseSeconds ?? DEFAULT_MAX_DURATION_SECONDS;

	useEffect(() => {
		const controller = new AbortController();
		const urls: string[] = [];
		void loadDemo(controller.signal).then((tracks) => {
			if (controller.signal.aborted) return;
			const [original, reference] = tracks.map(({ blob, buffer }) => {
				const url = URL.createObjectURL(blob);
				urls.push(url);
				return { url, buffer };
			});
			setDemoClip({ name: "field-note.mp3", original, reference });
		}).catch(() => {
			if (!controller.signal.aborted) {
				setError("The example audio could not load. You can still import a local recording.");
			}
		});
		return () => {
			controller.abort();
			for (const url of urls) URL.revokeObjectURL(url);
		};
	}, []);

	useEffect(() => {
		return () => {
			if (imported) URL.revokeObjectURL(imported.original.url);
		};
	}, [imported]);

	useEffect(() => {
		const controller = new AbortController();
		void fetchCapabilities(controller.signal).then((next) => {
			if (!controller.signal.aborted) {
				setCapabilities(next);
				setCapabilitiesChecked(true);
			}
		});
		return () => controller.abort();
	}, []);

	async function refreshCapabilities(): Promise<void> {
		const next = await fetchCapabilities();
		setCapabilities(next);
		setCapabilitiesChecked(true);
	}

	function cancelEnhance(): void {
		enhanceAbort.current?.abort();
		enhanceAbort.current = null;
		setEnhancing(false);
	}

	async function enhanceClip(): Promise<void> {
		const source = clip?.original.buffer;
		if (!source || enhancing) return;
		if (source.duration > maxDurationSeconds) {
			const maxMinutes = Math.round(maxDurationSeconds / 60);
			setError(`Choose an audio recording up to ${maxMinutes} minutes long.`);
			return;
		}
		const id = request.current;
		const controller = new AbortController();
		enhanceAbort.current = controller;
		setEnhancing(true);
		setError("");
		try {
			const targetRate = capabilities?.denoise.rate ?? MODEL_RATE;
			const result = await enhanceAudio(source, controller.signal, targetRate);
			if (id === request.current && !controller.signal.aborted) {
				setEnhancement(result);
			}
		} catch (caught) {
			if (controller.signal.aborted) return;
			if (id === request.current) {
				setError(caught instanceof Error ? caught.message : "Enhancement failed.");
			}
			void fetchCapabilities().then(setCapabilities);
		} finally {
			if (enhanceAbort.current === controller) {
				enhanceAbort.current = null;
				setEnhancing(false);
			}
		}
	}

	async function importAudio(file: File): Promise<void> {
		cancelEnhance();
		const id = ++request.current;
		setLoading(true);
		setError("");
		try {
			if (file.size > maxFileBytes) {
				const maxMb = Math.round(maxFileBytes / (1024 * 1024));
				setError(`Choose an audio file under ${maxMb} MB.`);
				return;
			}
			const buffer = await decodeAudio(await file.arrayBuffer());
			if (id !== request.current) return;
			if (buffer.duration > maxDurationSeconds) {
				const maxMinutes = Math.round(maxDurationSeconds / 60);
				setError(`Choose an audio recording up to ${maxMinutes} minutes long.`);
				return;
			}
			setEnhancement(null);
			setImported({ name: file.name, original: { url: URL.createObjectURL(file), buffer } });
		} catch {
			if (id !== request.current) return;
			setError(`Could not decode “${file.name}” in this browser.`);
		} finally {
			if (id === request.current) setLoading(false);
		}
	}

	const unavailableReason = !capabilitiesChecked
		? undefined
		: capabilities === null
			? "Web preview mode — click Download to install ALM locally for on-device Vulkan enhancement."
			: !capabilities.backend.available
				? capabilities.backend.error ?? "Local OA Vulkan runtime is unavailable on this machine."
				: !capabilities.denoise.ready
					? capabilities.denoise.error ?? "No denoise model is installed."
					: undefined;

	return (
		<>
			<Header
				localConnected={capabilities !== null}
				onOpenDownload={() => downloadDialog.current?.showModal()}
				onOpenAbout={() => {
					aboutDialog.current?.showModal();
					void refreshCapabilities();
				}}
			/>
			<DownloadDialog
				dialogRef={downloadDialog}
				localConnected={capabilities !== null}
			/>
			<AboutDialog
				dialogRef={aboutDialog}
				capabilities={capabilities}
				onCapabilitiesChange={setCapabilities}
				onOpenDownload={() => downloadDialog.current?.showModal()}
			/>
			<main
				className="main"
				onDragOver={(event) => event.preventDefault()}
				onDrop={(event) => {
					event.preventDefault();
					const file = event.dataTransfer.files[0];
					if (file) void importAudio(file);
				}}
			>
				<div className="page-heading">
					<div>
						<h1>Enhance audio</h1>
						<p>Clean up a recording and compare it with the original. Drop a recording anywhere in this workspace.</p>
					</div>
					<div className="page-actions">
						{imported && demoClip && (
							<button
								className="button subtle"
								onClick={() => {
									cancelEnhance();
									request.current++;
									setLoading(false);
									setImported(null);
									setEnhancement(null);
									setError("");
								}}
							>
								<RotateCcw size={15} /> Example
							</button>
						)}
					</div>
				</div>
				{error && <p className="notice" role="alert">{error}</p>}
				{!error && unavailableReason && (
					<p className="notice notice-muted" role="status">
						{unavailableReason} Audio playback remains available.
					</p>
				)}
				<div className="workspace-grid">
					<div className="workspace-content">
						<AudioViewer
							key={clip?.original.url}
							clip={clip}
							enhancement={enhancement}
							strength={strength}
							demo={demo}
							onError={setError}
							showGrid={showGrid}
							gradientBackground={gradientBackground}
							onToggleGrid={() => setShowGrid((value) => !value)}
							onToggleBackground={() => setGradientBackground((value) => !value)}
							backendAvailable={Boolean(capabilities?.backend.available)}
							maxDurationSeconds={capabilities?.limits?.maxSpectrogramSeconds ?? maxDurationSeconds}
						/>
					</div>
					<div className="workspace-side">
						<ClipDetails clip={clip} />
						<EnhanceInspector
							strength={strength}
							onStrength={setStrength}
							busy={enhancing}
							loading={loading}
							ready={Boolean(clip && capabilities?.ready && !loading)}
							unavailableReason={unavailableReason}
							enhancement={enhancement}
							onImport={() => fileInput.current?.click()}
							onEnhance={() => void enhanceClip()}
							onCancel={cancelEnhance}
						/>
						<input
							type="file"
							accept="audio/*,.wav,.flac,.mp3,.ogg"
							hidden
							ref={fileInput}
							onChange={(event) => {
								const file = event.target.files?.[0];
								if (file) void importAudio(file);
								event.target.value = "";
							}}
						/>
					</div>
				</div>
			</main>
			<Footer locality={capabilities?.locality} />
		</>
	);
}
