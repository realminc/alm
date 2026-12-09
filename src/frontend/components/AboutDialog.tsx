import {
	Check,
	Copy,
	Download,
	ExternalLink,
	Play,
	RefreshCw,
	RotateCcw,
	Square,
	Terminal,
	X,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { RefObject } from "react";
import realmMarkUrl from "@realminc/ui/public/logo/realm-app-dark.svg";
import { version as appVersion } from "../../../package.json";
import {
	applyLocalUpdate,
	compareSemver,
	detectClientPlatform,
	fetchLatestGitHubRelease,
	fetchUpdates,
	isLoopbackOrigin,
	LOCAL_STUDIO_ENHANCE_URL,
	platformBundleMeta,
	probeLocalStudio,
	rollbackLocalServer,
	triggerProtocolLaunch,
	waitForLocalStudio,
} from "../lib/api";
import type { Capabilities, UpdateStatus } from "../lib/api";

export function AboutDialog({
	dialogRef,
	capabilities,
	serverBusy,
	onToggleServer,
	onOpenDownload,
	onOpenTerminal,
	onNotify,
	onTerminalLog,
}: {
	dialogRef: RefObject<HTMLDialogElement | null>;
	capabilities: Capabilities | null;
	serverBusy: boolean;
	onToggleServer: () => Promise<void>;
	onOpenDownload: () => void;
	onOpenTerminal: () => void;
	onNotify: (tone: "info" | "success" | "error", title: string, body: string) => void;
	onTerminalLog: (line: string) => void;
}): React.JSX.Element {
	const [checking, setChecking] = useState(false);
	const [updating, setUpdating] = useState(false);
	const [openingLocal, setOpeningLocal] = useState(false);
	const [rollingBack, setRollingBack] = useState(false);
	const [copiedStart, setCopiedStart] = useState(false);
	const [localReachable, setLocalReachable] = useState(false);
	const [updateStatus, setUpdateStatus] = useState<UpdateStatus | null>(null);

	const platformMeta = platformBundleMeta(detectClientPlatform(), appVersion);
	const loopback = isLoopbackOrigin();
	const running = capabilities !== null;

	useEffect(() => {
		if (running || loopback) {
			setLocalReachable(running);
			return;
		}
		let cancelled = false;
		void probeLocalStudio().then((ok) => {
			if (!cancelled) {
				setLocalReachable(ok);
			}
		});
		return () => {
			cancelled = true;
		};
	}, [running, loopback]);

	const statusLabel = running
		? capabilities.ready
			? "Running · GPU ready"
			: "Running"
		: loopback
			? "Local server stopped"
			: "Web preview";

	const backendLabel = capabilities?.backend.available
		? `OA ${capabilities.version}${capabilities.backend.deviceName ? ` · ${capabilities.backend.deviceName}` : ""}`
		: "Unavailable";
	const modelLabel = capabilities?.denoise.ready && capabilities.denoise.model
		? capabilities.denoise.version
			? `${capabilities.denoise.model} (${capabilities.denoise.version})`
			: capabilities.denoise.model
		: "Unavailable";

	async function checkForUpdates(): Promise<void> {
		setChecking(true);
		onTerminalLog("[studio] Checking for ALM updates…");
		try {
			let localStatus: UpdateStatus | null = null;
			if (running) {
				try {
					localStatus = await fetchUpdates();
				} catch {
					localStatus = null;
				}
			}

			if (!localStatus || localStatus.status === "offline") {
				const latest = await fetchLatestGitHubRelease();
				const current = localStatus?.activeRuntimeVersion ?? capabilities?.version ?? appVersion;
				if (latest) {
					const cmp = compareSemver(latest.version, current);
					const merged: UpdateStatus = {
						status: cmp > 0 ? "update_available" : "up_to_date",
						currentVersion: current,
						activeRuntimeVersion: localStatus?.activeRuntimeVersion ?? null,
						latestVersion: latest.version,
						canRollback: localStatus?.canRollback ?? false,
						previousVersion: localStatus?.previousVersion ?? null,
						manifestSource: latest.htmlUrl,
						message:
							cmp > 0
								? `ALM v${latest.version} is available (currently v${current}).`
								: `ALM v${current} is up to date.`,
					};
					setUpdateStatus(merged);
					onTerminalLog(`[studio] ${merged.message}`);
					onNotify("info", "Updates", merged.message);
					return;
				}
			}

			if (localStatus) {
				setUpdateStatus(localStatus);
				onTerminalLog(`[studio] ${localStatus.message}`);
				onNotify("info", "Updates", localStatus.message);
			} else {
				const msg = "Could not reach GitHub Releases to check for updates.";
				onTerminalLog(`[studio] ${msg}`);
				onNotify("error", "Update check failed", msg);
			}
		} catch (error) {
			setUpdateStatus(null);
			const msg = error instanceof Error ? error.message : "Could not check for updates.";
			onTerminalLog(`[studio] ${msg}`);
			onNotify("error", "Update check failed", msg);
		} finally {
			setChecking(false);
		}
	}

	async function handleApplyUpdate(): Promise<void> {
		setUpdating(true);
		onTerminalLog("[studio] Downloading and verifying release bundle into ~/.alm/…");
		try {
			const res = await applyLocalUpdate();
			onTerminalLog(`[studio] ${res.message}`);
			onNotify("success", "Update installed", res.message);
			setUpdateStatus(null);
		} catch (error) {
			const msg = error instanceof Error ? error.message : "Update failed.";
			onTerminalLog(`[studio] ${msg}`);
			onNotify("error", "Update failed", msg);
		} finally {
			setUpdating(false);
		}
	}

	async function handleRollback(): Promise<void> {
		setRollingBack(true);
		onTerminalLog("[studio] Restoring previous runtime version…");
		try {
			const res = await rollbackLocalServer();
			onTerminalLog(`[studio] ${res.message}`);
			onNotify("success", "Rollback complete", res.message);
			setUpdateStatus(null);
		} catch (error) {
			const msg = error instanceof Error ? error.message : "Rollback failed.";
			onTerminalLog(`[studio] ${msg}`);
			onNotify("error", "Rollback failed", msg);
		} finally {
			setRollingBack(false);
		}
	}

	async function handleHostedOpenLocal(): Promise<void> {
		if (localReachable) {
			if (await probeLocalStudio(500)) {
				window.location.assign(LOCAL_STUDIO_ENHANCE_URL);
				return;
			}
			setLocalReachable(false);
		}
		setOpeningLocal(true);
		onTerminalLog("[studio] Launching alm://open?no-browser=1…");
		triggerProtocolLaunch(true);
		const ready = await waitForLocalStudio(12000, 350);
		setOpeningLocal(false);
		if (ready) {
			setLocalReachable(true);
			window.location.assign(LOCAL_STUDIO_ENHANCE_URL);
		} else {
			onNotify(
				"info",
				"Local server not running",
				`Install ALM or run ${platformMeta.startCommand} to start the local runtime.`,
			);
		}
	}

	async function copyStartCommand(): Promise<void> {
		try {
			await navigator.clipboard.writeText(platformMeta.startCommand);
		} catch {
			// Ignore clipboard restrictions.
		}
		setCopiedStart(true);
		onTerminalLog(`[studio] Copied start command: ${platformMeta.startCommand}`);
		window.setTimeout(() => setCopiedStart(false), 1800);
	}

	const canControl = running && capabilities.controlEnabled !== false;
	const hasUpdate = updateStatus?.status === "update_available" && Boolean(updateStatus.latestVersion);
	const canRollback = canControl && Boolean(updateStatus?.canRollback && updateStatus.previousVersion);
	const busy = checking || updating || serverBusy || openingLocal || rollingBack;

	return (
		<dialog ref={dialogRef} className="studio-dialog" aria-labelledby="about-title">
			<div className="modal-header">
				<div className="modal-title-group">
					<div className="modal-mark">
						<img src={realmMarkUrl} width={34} height={34} alt="" />
					</div>
					<div>
						<h2 id="about-title">ALM Studio</h2>
						<p className="modal-subtitle">
							<span className={`status-dot ${running ? "is-live" : ""}`} aria-hidden="true" />
							{statusLabel}
						</p>
					</div>
				</div>
				<form method="dialog">
					<button className="modal-close-btn" aria-label="Close about dialog">
						<X size={16} />
					</button>
				</form>
			</div>

			<div className="modal-body">
				<div className="cc-grid">
					{loopback ? (
						<button
							type="button"
							className={`cc-tile ${running ? "cc-tile-active" : ""}`}
							disabled={busy}
							onClick={() => void onToggleServer()}
						>
							<span className="cc-tile-icon" aria-hidden="true">
								{running ? <Square size={15} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
							</span>
							<span className="cc-tile-copy">
								<span className="cc-tile-title">
									{serverBusy
										? running
											? "Stopping…"
											: "Starting…"
										: running
											? "Stop server"
											: "Start server"}
								</span>
								<span className="cc-tile-sub">
									{running ? "Running on 127.0.0.1" : "Launch in background"}
								</span>
							</span>
						</button>
					) : (
						<button
							type="button"
							className="cc-tile cc-tile-active"
							disabled={busy}
							onClick={() => void handleHostedOpenLocal()}
						>
							<span className="cc-tile-icon" aria-hidden="true">
								<ExternalLink size={16} />
							</span>
							<span className="cc-tile-copy">
								<span className="cc-tile-title">
									{openingLocal ? "Starting…" : "Open local Studio"}
								</span>
								<span className="cc-tile-sub">
									{openingLocal
										? "Accept prompt if shown"
										: localReachable
											? "Server running · Connect"
											: "Start & open 127.0.0.1"}
								</span>
							</span>
						</button>
					)}

					<button
						type="button"
						className={`cc-tile ${hasUpdate && canControl ? "cc-tile-active" : ""}`}
						disabled={busy}
						onClick={() => {
							if (hasUpdate && canControl) {
								void handleApplyUpdate();
							} else if (hasUpdate && !loopback) {
								dialogRef.current?.close();
								onOpenDownload();
							} else {
								void checkForUpdates();
							}
						}}
					>
						<span className="cc-tile-icon" aria-hidden="true">
							{hasUpdate ? (
								<Download size={16} />
							) : (
								<RefreshCw size={15} className={checking ? "is-spinning" : ""} />
							)}
						</span>
						<span className="cc-tile-copy">
							<span className="cc-tile-title">
								{updating
									? "Updating…"
									: checking
										? "Checking…"
										: hasUpdate
											? `Update v${updateStatus?.latestVersion}`
											: "Check updates"}
							</span>
							<span className="cc-tile-sub">
								{updateStatus?.status === "up_to_date"
									? `v${updateStatus.currentVersion} · Up to date`
									: hasUpdate
										? canControl
											? "Download & verify"
											: "Open installer"
										: `Current v${appVersion}`}
							</span>
						</span>
					</button>

					{canRollback ? (
						<button
							type="button"
							className="cc-tile"
							disabled={busy}
							onClick={() => void handleRollback()}
						>
							<span className="cc-tile-icon" aria-hidden="true">
								<RotateCcw size={15} />
							</span>
							<span className="cc-tile-copy">
								<span className="cc-tile-title">{rollingBack ? "Restoring…" : "Rollback"}</span>
								<span className="cc-tile-sub">Restore v{updateStatus?.previousVersion}</span>
							</span>
						</button>
					) : loopback ? (
						<button
							type="button"
							className="cc-tile"
							onClick={() => {
								dialogRef.current?.close();
								onOpenTerminal();
							}}
						>
							<span className="cc-tile-icon" aria-hidden="true">
								<Terminal size={15} />
							</span>
							<span className="cc-tile-copy">
								<span className="cc-tile-title">Terminal output</span>
								<span className="cc-tile-sub">Inspect runtime log</span>
							</span>
						</button>
					) : (
						<button
							type="button"
							className="cc-tile"
							onClick={() => {
								dialogRef.current?.close();
								onOpenDownload();
							}}
						>
							<span className="cc-tile-icon" aria-hidden="true">
								<Download size={15} />
							</span>
							<span className="cc-tile-copy">
								<span className="cc-tile-title">Install ALM</span>
								<span className="cc-tile-sub">Runtime &amp; 48 kHz model</span>
							</span>
						</button>
					)}

					<button
						type="button"
						className="cc-tile"
						onClick={() => void copyStartCommand()}
					>
						<span className="cc-tile-icon" aria-hidden="true">
							{copiedStart ? <Check size={15} /> : <Copy size={15} />}
						</span>
						<span className="cc-tile-copy">
							<span className="cc-tile-title">{copiedStart ? "Copied" : "Start command"}</span>
							<span className="cc-tile-sub">{platformMeta.startCommand}</span>
						</span>
					</button>
				</div>

				<dl className="spec-list">
					<div><dt>Studio</dt><dd>v{appVersion}</dd></div>
					<div><dt>Protocol</dt><dd>{capabilities?.protocol ?? "—"}</dd></div>
					<div><dt>Backend</dt><dd title={backendLabel}>{backendLabel}</dd></div>
					<div><dt>Model</dt><dd title={modelLabel}>{modelLabel}</dd></div>
					<div>
						<dt>Runtime root</dt>
						<dd title={capabilities?.runtimeRoot ?? platformMeta.installDir}>
							{capabilities?.runtimeRoot ?? platformMeta.installDir}
						</dd>
					</div>
				</dl>
			</div>

			<div className="modal-footer">
				<span className="modal-footer-meta">Local on-device Vulkan runtime</span>
				<form method="dialog">
					<button className="modal-done-btn">Done</button>
				</form>
			</div>
		</dialog>
	);
}
