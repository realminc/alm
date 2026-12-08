import { Check, Copy, Download, ExternalLink, RefreshCw, RotateCcw, Square, Terminal } from "lucide-react";
import { useState } from "react";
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
	LOCAL_STUDIO_URL,
	platformBundleMeta,
	rollbackLocalServer,
	stopLocalServer,
} from "../lib/api";
import type { Capabilities, UpdateStatus } from "../lib/api";

export function AboutDialog({
	dialogRef,
	capabilities,
	onCapabilitiesChange,
	onOpenDownload,
}: {
	dialogRef: RefObject<HTMLDialogElement | null>;
	capabilities: Capabilities | null;
	onCapabilitiesChange: (next: Capabilities | null) => void;
	onOpenDownload: () => void;
}): React.JSX.Element {
	const [checking, setChecking] = useState(false);
	const [updating, setUpdating] = useState(false);
	const [stopping, setStopping] = useState(false);
	const [rollingBack, setRollingBack] = useState(false);
	const [copiedStart, setCopiedStart] = useState(false);
	const [updateStatus, setUpdateStatus] = useState<UpdateStatus | null>(null);
	const [statusMessage, setStatusMessage] = useState<string | null>(null);

	const platformMeta = platformBundleMeta(detectClientPlatform(), appVersion);
	const loopback = isLoopbackOrigin();
	const running = capabilities !== null;

	const statusLabel = running
		? capabilities.ready
			? "Running (GPU ready)"
			: "Running"
		: loopback
			? "Stopped"
			: "Web preview";

	const backendLabel = capabilities?.backend.available
		? `OA ${capabilities.version}${capabilities.backend.deviceName ? ` (${capabilities.backend.deviceName})` : ""}`
		: "Unavailable";
	const modelLabel = capabilities?.denoise.ready && capabilities.denoise.model
		? capabilities.denoise.version
			? `${capabilities.denoise.model} (${capabilities.denoise.version})`
			: capabilities.denoise.model
		: "Unavailable";

	async function checkForUpdates(): Promise<void> {
		setChecking(true);
		setStatusMessage(null);
		try {
			let localStatus: UpdateStatus | null = null;
			if (running) {
				try {
					localStatus = await fetchUpdates();
				} catch {
					localStatus = null;
				}
			}

			// If local server is in offline mode or we are in web preview, also check GitHub Releases.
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
					return;
				}
			}

			if (localStatus) {
				setUpdateStatus(localStatus);
			} else {
				setStatusMessage("Could not reach GitHub Releases to check for updates.");
			}
		} catch (error) {
			setUpdateStatus(null);
			setStatusMessage(error instanceof Error ? error.message : "Could not check for updates.");
		} finally {
			setChecking(false);
		}
	}

	async function handleStopServer(): Promise<void> {
		setStopping(true);
		setStatusMessage(null);
		try {
			await stopLocalServer();
			onCapabilitiesChange(null);
			setStatusMessage("Local ALM server stopped.");
		} catch (error) {
			setStatusMessage(error instanceof Error ? error.message : "Could not stop local server.");
		} finally {
			setStopping(false);
		}
	}

	async function handleApplyUpdate(): Promise<void> {
		setUpdating(true);
		setStatusMessage("Downloading and verifying release bundle into ~/.alm/…");
		try {
			const res = await applyLocalUpdate();
			setStatusMessage(res.message);
			setUpdateStatus(null);
		} catch (error) {
			setStatusMessage(error instanceof Error ? error.message : "Update failed.");
		} finally {
			setUpdating(false);
		}
	}

	async function handleRollback(): Promise<void> {
		setRollingBack(true);
		setStatusMessage(null);
		try {
			const res = await rollbackLocalServer();
			setStatusMessage(res.message);
			setUpdateStatus(null);
		} catch (error) {
			setStatusMessage(error instanceof Error ? error.message : "Rollback failed.");
		} finally {
			setRollingBack(false);
		}
	}

	async function copyStartCommand(): Promise<void> {
		try {
			await navigator.clipboard.writeText(platformMeta.startCommand);
			setCopiedStart(true);
			window.setTimeout(() => setCopiedStart(false), 1800);
		} catch {
			// Ignore clipboard failures in restricted contexts.
		}
	}

	const canControl = running && capabilities.controlEnabled !== false;
	const busy = checking || updating || stopping || rollingBack;

	return (
		<dialog ref={dialogRef} className="about-dialog" aria-labelledby="about-title">
			<div className="about-heading">
				<div className="about-mark">
					<img src={realmMarkUrl} width={44} height={44} alt="" />
				</div>
				<div>
					<h2 id="about-title">ALM Studio</h2>
					<p className="dialog-subtitle">
						<span className={`status-dot ${running ? "is-live" : ""}`} aria-hidden="true" />{" "}
						{statusLabel}
					</p>
				</div>
			</div>

			<dl>
				<div><dt>Studio</dt><dd>{appVersion}</dd></div>
				<div><dt>Protocol</dt><dd>{capabilities?.protocol ?? "—"}</dd></div>
				<div><dt>Backend</dt><dd>{backendLabel}</dd></div>
				<div><dt>Model</dt><dd>{modelLabel}</dd></div>
				<div>
					<dt>Runtime root</dt>
					<dd title={capabilities?.runtimeRoot ?? platformMeta.installDir}>
						{capabilities?.runtimeRoot ?? platformMeta.installDir}
					</dd>
				</div>
			</dl>

			{!running && (
				<div className="about-start-box">
					<span className="download-label">
						<Terminal size={13} /> Start local server
					</span>
					<div className="command-box">
						<code>{platformMeta.startCommand}</code>
						<button
							type="button"
							className="command-copy"
							onClick={() => void copyStartCommand()}
							aria-label="Copy start command"
						>
							{copiedStart ? <Check size={14} /> : <Copy size={14} />}
							{copiedStart ? "Copied" : "Copy"}
						</button>
					</div>
				</div>
			)}

			{updateStatus && (
				<p className="about-update-note" role="status">
					{updateStatus.message}
					{updateStatus.canRollback && updateStatus.previousVersion
						? ` Rollback ready: ${updateStatus.previousVersion}.`
						: ""}
				</p>
			)}
			{statusMessage && (
				<p className="about-update-note" role="status">{statusMessage}</p>
			)}

			<div className="about-controls">
				{canControl && (
					<button
						className="button subtle pill danger-outline"
						type="button"
						disabled={busy}
						onClick={() => void handleStopServer()}
					>
						<Square size={13} /> {stopping ? "Stopping…" : "Stop server"}
					</button>
				)}
				{!running && loopback && (
					<button
						className="button primary pill"
						type="button"
						disabled={busy}
						onClick={() => {
							window.location.reload();
						}}
					>
						<RefreshCw size={14} /> Reconnect
					</button>
				)}
				{!running && !loopback && (
					<>
						<a className="button primary pill" href={LOCAL_STUDIO_URL}>
							<ExternalLink size={14} /> Open local Studio
						</a>
						<button
							className="button subtle pill"
							type="button"
							onClick={() => {
								dialogRef.current?.close();
								onOpenDownload();
							}}
						>
							<Download size={14} /> Install ALM
						</button>
					</>
				)}
				{canControl && updateStatus?.status === "update_available" && updateStatus.latestVersion && (
					<button
						className="button primary pill"
						type="button"
						disabled={busy}
						onClick={() => void handleApplyUpdate()}
					>
						<Download size={14} /> {updating ? "Updating…" : `Update to v${updateStatus.latestVersion}`}
					</button>
				)}
				{canControl && updateStatus?.canRollback && updateStatus.previousVersion && (
					<button
						className="button subtle pill"
						type="button"
						disabled={busy}
						onClick={() => void handleRollback()}
					>
						<RotateCcw size={13} /> {rollingBack ? "Rolling back…" : `Rollback (${updateStatus.previousVersion})`}
					</button>
				)}
			</div>

			<div className="about-actions">
				<button
					className="button subtle pill"
					type="button"
					disabled={busy}
					onClick={() => void checkForUpdates()}
				>
					{checking ? "Checking…" : "Check for updates"}
				</button>
				<form method="dialog">
					<button className="button pill">Done</button>
				</form>
			</div>
		</dialog>
	);
}
