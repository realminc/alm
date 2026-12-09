import { FileAudio, RotateCcw, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { AboutDialog } from "./components/AboutDialog";
import { AudioViewer } from "./components/AudioViewer";
import { DownloadDialog } from "./components/DownloadDialog";
import { Footer } from "./components/Footer";
import { Header } from "./components/Header";
import { ClipDetails, EnhanceInspector } from "./components/Inspector";
import type { NotificationCenterTab, NotificationTone, StudioNotification } from "./components/NotificationCenter";
import {
	enhanceAudio,
	fetchCapabilities,
	fetchLocalLogs,
	isLoopbackOrigin,
	stopLocalServer,
	triggerProtocolLaunch,
	waitForLocalStudio,
} from "./lib/api";
import type { Capabilities } from "./lib/api";
import { decodeAudio, MODEL_RATE } from "./lib/audio";
import type { Clip, EnhancementResult } from "./lib/audio";
import originalUrl from "./assets/field-note-original.mp3";
import referenceUrl from "./assets/field-note-reference.mp3";

const DEFAULT_MAX_FILE_BYTES = 100 * 1024 * 1024;
const DEFAULT_MAX_DURATION_SECONDS = 10 * 60;

function formatNow(): string {
	return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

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
	const [loading, setLoading] = useState(false);
	const [draggingFile, setDraggingFile] = useState(false);
	const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
	const [capabilitiesChecked, setCapabilitiesChecked] = useState(false);
	const [serverBusy, setServerBusy] = useState(false);
	const [strength, setStrength] = useState(100);
	const [enhancing, setEnhancing] = useState(false);
	const [enhancement, setEnhancement] = useState<EnhancementResult | null>(null);

	// GNOME-style Notification Center + Terminal log state.
	const [notificationsOpen, setNotificationsOpen] = useState(false);
	const [notificationsTab, setNotificationsTab] = useState<NotificationCenterTab>("messages");
	const [notifications, setNotifications] = useState<StudioNotification[]>([]);
	const [unreadCount, setUnreadCount] = useState(0);
	const [serverLogLines, setServerLogLines] = useState<string[]>([]);
	const [clientLogLines, setClientLogLines] = useState<string[]>([]);
	const [logPath, setLogPath] = useState<string | null>(null);
	const [refreshingLogs, setRefreshingLogs] = useState(false);

	const loopback = isLoopbackOrigin();
	const request = useRef(0);
	const dragDepth = useRef(0);
	const noticeSeq = useRef(0);
	const postedPreviewNotice = useRef(false);
	const enhanceAbort = useRef<AbortController | null>(null);
	const fileInput = useRef<HTMLInputElement>(null);
	const aboutDialog = useRef<HTMLDialogElement>(null);
	const downloadDialog = useRef<HTMLDialogElement>(null);

	const clip = imported ?? demoClip;
	const demo = Boolean(demoClip && !imported);
	const maxFileBytes = capabilities?.limits?.maxDenoiseBytes ?? DEFAULT_MAX_FILE_BYTES;
	const maxDurationSeconds = capabilities?.limits?.maxDenoiseSeconds ?? DEFAULT_MAX_DURATION_SECONDS;

	const appendTerminalLog = useCallback((line: string) => {
		setClientLogLines((prev) => [...prev.slice(-99), line]);
	}, []);

	const pushNotification = useCallback(
		(
			tone: NotificationTone,
			title: string,
			body: string,
			options?: { id?: string; actionLabel?: string; onAction?: () => void; markUnread?: boolean },
		) => {
			const id = options?.id ?? `notice-${++noticeSeq.current}`;
			const entry: StudioNotification = {
				id,
				tone,
				title,
				body,
				timestamp: formatNow(),
				actionLabel: options?.actionLabel,
				onAction: options?.onAction,
			};
			setNotifications((prev) => [entry, ...prev.filter((item) => item.id !== id)].slice(0, 24));
			if (options?.markUnread !== false) {
				setUnreadCount((count) => count + 1);
			}
		},
		[],
	);

	const refreshLogs = useCallback(async () => {
		if (!loopback) return;
		setRefreshingLogs(true);
		const result = await fetchLocalLogs();
		setRefreshingLogs(false);
		if (result) {
			setServerLogLines(result.lines);
			setLogPath(result.logPath);
		}
	}, [loopback]);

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
				pushNotification(
					"error",
					"Example audio unavailable",
					"The example clip could not load. Drop or import a local recording to continue.",
				);
			}
		});
		return () => {
			controller.abort();
			for (const url of urls) URL.revokeObjectURL(url);
		};
	}, [pushNotification]);

	useEffect(() => {
		return () => {
			if (imported) URL.revokeObjectURL(imported.original.url);
		};
	}, [imported]);

	useEffect(() => {
		const controller = new AbortController();
		void fetchCapabilities(controller.signal).then((next) => {
			if (controller.signal.aborted) return;
			setCapabilities(next);
			setCapabilitiesChecked(true);
			if (next) {
				appendTerminalLog(
					`[studio] Connected to local ALM v${next.version} (${next.backend.deviceName ?? "Vulkan"}).`,
				);
				void fetchLocalLogs(controller.signal).then((logs) => {
					if (!controller.signal.aborted && logs) {
						setServerLogLines(logs.lines);
						setLogPath(logs.logPath);
					}
				});
			} else if (!postedPreviewNotice.current) {
				postedPreviewNotice.current = true;
				if (loopback) {
					pushNotification(
						"info",
						"Local server stopped",
						"Click Start in the top bar to launch the local Vulkan runtime in the background.",
						{ id: "runtime-status", markUnread: false },
					);
				} else {
					pushNotification(
						"info",
						"Web preview mode",
						"Audio playback is active. Install ALM locally for on-device Vulkan speech enhancement.",
						{
							id: "runtime-status",
							actionLabel: "Install ALM",
							onAction: () => downloadDialog.current?.showModal(),
							markUnread: false,
						},
					);
				}
			}
		});
		return () => controller.abort();
	}, [appendTerminalLog, loopback, pushNotification]);

	// Global drag-and-drop overlay (Proton Drive style) with depth tracking to avoid child flicker.
	useEffect(() => {
		const isFileDrag = (event: DragEvent): boolean =>
			Array.from(event.dataTransfer?.types ?? []).includes("Files");

		const onDragEnter = (event: DragEvent) => {
			if (!isFileDrag(event)) return;
			event.preventDefault();
			dragDepth.current += 1;
			setDraggingFile(true);
		};
		const onDragOver = (event: DragEvent) => {
			if (!isFileDrag(event)) return;
			event.preventDefault();
			if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
		};
		const onDragLeave = (event: DragEvent) => {
			if (!isFileDrag(event)) return;
			dragDepth.current = Math.max(0, dragDepth.current - 1);
			if (dragDepth.current === 0) {
				setDraggingFile(false);
			}
		};
		const onDrop = (event: DragEvent) => {
			dragDepth.current = 0;
			setDraggingFile(false);
			if (!isFileDrag(event)) return;
			event.preventDefault();
		};
		const onKeyDown = (event: KeyboardEvent) => {
			if (event.key === "Escape" && draggingFile) {
				dragDepth.current = 0;
				setDraggingFile(false);
			}
		};

		window.addEventListener("dragenter", onDragEnter);
		window.addEventListener("dragover", onDragOver);
		window.addEventListener("dragleave", onDragLeave);
		window.addEventListener("drop", onDrop);
		window.addEventListener("keydown", onKeyDown);
		return () => {
			window.removeEventListener("dragenter", onDragEnter);
			window.removeEventListener("dragover", onDragOver);
			window.removeEventListener("dragleave", onDragLeave);
			window.removeEventListener("drop", onDrop);
			window.removeEventListener("keydown", onKeyDown);
		};
	}, [draggingFile]);

	async function refreshCapabilities(): Promise<void> {
		const next = await fetchCapabilities();
		setCapabilities(next);
		setCapabilitiesChecked(true);
		if (next) {
			setNotifications((prev) => prev.filter((item) => item.id !== "runtime-status"));
			void refreshLogs();
		}
	}

	async function handleToggleLocalServer(): Promise<void> {
		if (!loopback || serverBusy) return;
		setServerBusy(true);
		try {
			if (capabilities !== null) {
				appendTerminalLog("[studio] Sending POST /v1/control/stop…");
				await stopLocalServer();
				setCapabilities(null);
				appendTerminalLog("[studio] Local ALM server stopped.");
				pushNotification(
					"info",
					"Server stopped",
					"Local ALM runtime stopped. Click Start in the top bar whenever you want to resume.",
					{ id: "runtime-status" },
				);
			} else {
				appendTerminalLog("[studio] Launching alm://open?no-browser=1 to start background server…");
				triggerProtocolLaunch(true);
				const ready = await waitForLocalStudio(12000, 350);
				if (ready) {
					appendTerminalLog("[studio] Local server responded on 127.0.0.1:4821 — reloading session.");
					window.location.reload();
				} else {
					appendTerminalLog("[studio] Server did not respond within 12s.");
					pushNotification(
						"error",
						"Could not start server",
						"Run ~/.alm/bin/alm-open in a terminal or reinstall ALM to register background launch.",
					);
				}
			}
		} catch (caught) {
			const msg = caught instanceof Error ? caught.message : "Could not change server state.";
			appendTerminalLog(`[studio] Error: ${msg}`);
			pushNotification("error", "Server control failed", msg);
		} finally {
			setServerBusy(false);
		}
	}

	function cancelEnhance(): void {
		enhanceAbort.current?.abort();
		enhanceAbort.current = null;
		setEnhancing(false);
		appendTerminalLog("[studio] Enhancement canceled.");
	}

	async function enhanceClip(): Promise<void> {
		const source = clip?.original.buffer;
		if (!source || enhancing) return;
		if (source.duration > maxDurationSeconds) {
			const maxMinutes = Math.round(maxDurationSeconds / 60);
			pushNotification(
				"error",
				"Recording too long",
				`Choose an audio recording up to ${maxMinutes} minutes long.`,
			);
			return;
		}
		const id = request.current;
		const controller = new AbortController();
		enhanceAbort.current = controller;
		setEnhancing(true);
		appendTerminalLog(`[studio] Enhancing ${clip?.name ?? "recording"}…`);
		try {
			const targetRate = capabilities?.denoise.rate ?? MODEL_RATE;
			const result = await enhanceAudio(source, controller.signal, targetRate);
			if (id === request.current && !controller.signal.aborted) {
				setEnhancement(result);
				const sec = result.elapsedMs !== undefined ? (result.elapsedMs / 1000).toFixed(2) : "—";
				const rtf = result.rtf !== undefined ? ` (${result.rtf.toFixed(2)}× RTF)` : "";
				appendTerminalLog(`[studio] Enhanced ${clip?.name ?? "recording"} in ${sec}s${rtf}.`);
				pushNotification(
					"success",
					"Enhancement complete",
					`${clip?.name ?? "Recording"} cleaned in ${sec}s${rtf}.`,
				);
				void refreshLogs();
			}
		} catch (caught) {
			if (controller.signal.aborted) return;
			if (id === request.current) {
				const msg = caught instanceof Error ? caught.message : "Enhancement failed.";
				appendTerminalLog(`[studio] Enhancement error: ${msg}`);
				pushNotification("error", "Enhancement failed", msg);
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
		try {
			if (file.size > maxFileBytes) {
				const maxMb = Math.round(maxFileBytes / (1024 * 1024));
				pushNotification("error", "File too large", `Choose an audio file under ${maxMb} MB.`);
				return;
			}
			const buffer = await decodeAudio(await file.arrayBuffer());
			if (id !== request.current) return;
			if (buffer.duration > maxDurationSeconds) {
				const maxMinutes = Math.round(maxDurationSeconds / 60);
				pushNotification(
					"error",
					"Recording too long",
					`Choose an audio recording up to ${maxMinutes} minutes long.`,
				);
				return;
			}
			setEnhancement(null);
			setImported({ name: file.name, original: { url: URL.createObjectURL(file), buffer } });
			appendTerminalLog(
				`[studio] Loaded ${file.name} (${buffer.duration.toFixed(2)}s, ${buffer.sampleRate} Hz).`,
			);
		} catch {
			if (id !== request.current) return;
			pushNotification(
				"error",
				"Unsupported audio file",
				`Could not decode “${file.name}” in this browser.`,
			);
		} finally {
			if (id === request.current) setLoading(false);
		}
	}

	const hasErrorNotice = notifications.some((item) => item.tone === "error");
	const combinedTerminalLines = [...serverLogLines, ...clientLogLines];

	const offlineActionLabel = !capabilitiesChecked
		? undefined
		: capabilities === null
			? loopback
				? "Start local server to enhance"
				: "Install ALM locally to enhance"
			: !capabilities.ready
				? "Runtime unavailable — view details"
				: undefined;

	const handleOfflineAction = (): void => {
		if (capabilities === null) {
			if (loopback) {
				void handleToggleLocalServer();
			} else {
				downloadDialog.current?.showModal();
			}
		} else {
			aboutDialog.current?.showModal();
		}
	};

	return (
		<>
			<Header
				loopback={loopback}
				localConnected={capabilities !== null}
				serverBusy={serverBusy}
				onToggleServer={() => void handleToggleLocalServer()}
				onOpenDownload={() => downloadDialog.current?.showModal()}
				onOpenAbout={() => {
					aboutDialog.current?.showModal();
					void refreshCapabilities();
				}}
				notificationsOpen={notificationsOpen}
				notificationsTab={notificationsTab}
				unreadCount={unreadCount}
				hasErrorNotice={hasErrorNotice}
				notifications={notifications}
				terminalLines={combinedTerminalLines}
				logPath={logPath}
				refreshingLogs={refreshingLogs}
				onToggleNotifications={() => {
					setNotificationsOpen((open) => {
						const next = !open;
						if (next) {
							setUnreadCount(0);
							if (capabilities !== null) void refreshLogs();
						}
						return next;
					});
				}}
				onNotificationsTabChange={setNotificationsTab}
				onCloseNotifications={() => setNotificationsOpen(false)}
				onDismissNotification={(id) =>
					setNotifications((prev) => prev.filter((item) => item.id !== id))
				}
				onClearNotifications={() => {
					setNotifications([]);
					setUnreadCount(0);
				}}
				onRefreshLogs={() => void refreshLogs()}
			/>

			<DownloadDialog
				dialogRef={downloadDialog}
				localConnected={capabilities !== null}
				onNotify={(tone, title, body) => pushNotification(tone, title, body)}
				onTerminalLog={appendTerminalLog}
			/>

			<AboutDialog
				dialogRef={aboutDialog}
				capabilities={capabilities}
				serverBusy={serverBusy}
				onToggleServer={handleToggleLocalServer}
				onOpenDownload={() => downloadDialog.current?.showModal()}
				onOpenTerminal={() => {
					setNotificationsTab("terminal");
					setNotificationsOpen(true);
					setUnreadCount(0);
					void refreshLogs();
				}}
				onNotify={(tone, title, body) => pushNotification(tone, title, body)}
				onTerminalLog={appendTerminalLog}
			/>

			{draggingFile && (
				<div
					className="drop-overlay"
					role="presentation"
					onDragOver={(event) => event.preventDefault()}
					onDrop={(event) => {
						event.preventDefault();
						dragDepth.current = 0;
						setDraggingFile(false);
						const file = event.dataTransfer.files[0];
						if (file) void importAudio(file);
					}}
				>
					<div className="drop-card">
						<div className="drop-icon-ring" aria-hidden="true">
							<FileAudio size={28} strokeWidth={1.6} />
							<span className="drop-icon-badge">
								<Upload size={13} strokeWidth={2.2} />
							</span>
						</div>
						<h2>Drop audio to open</h2>
						<p>WAV, FLAC, MP3, or OGG · Processed locally on this device</p>
					</div>
				</div>
			)}

			<main
				className="main"
				onDragOver={(event) => event.preventDefault()}
				onDrop={(event) => {
					event.preventDefault();
					dragDepth.current = 0;
					setDraggingFile(false);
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
								}}
							>
								<RotateCcw size={15} /> Example
							</button>
						)}
					</div>
				</div>

				<div className="workspace-grid">
					<div className="workspace-content">
						<AudioViewer
							key={clip?.original.url}
							clip={clip}
							enhancement={enhancement}
							strength={strength}
							demo={demo}
							onError={(message) => pushNotification("error", "Playback error", message)}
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
							offlineActionLabel={offlineActionLabel}
							onOfflineAction={handleOfflineAction}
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
