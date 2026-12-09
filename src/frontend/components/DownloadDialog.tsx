import { Check, Copy, Download, ExternalLink, Terminal, X } from "lucide-react";
import { useEffect, useState } from "react";
import type { RefObject } from "react";
import realmMarkUrl from "@realminc/ui/public/logo/realm-app-dark.svg";
import { version as appVersion } from "../../../package.json";
import {
	detectClientPlatform,
	fetchLatestGitHubRelease,
	GITHUB_REPO,
	isLoopbackOrigin,
	LOCAL_STUDIO_ENHANCE_URL,
	platformBundleMeta,
	probeLocalStudio,
	triggerProtocolLaunch,
	waitForLocalStudio,
} from "../lib/api";
import type { ClientPlatform } from "../lib/api";

const PLATFORMS: Array<{ id: ClientPlatform; label: string }> = [
	{ id: "linux", label: "Linux" },
	{ id: "macos", label: "macOS" },
	{ id: "windows", label: "Windows" },
];

export function DownloadDialog({
	dialogRef,
	localConnected,
	onNotify,
	onTerminalLog,
}: {
	dialogRef: RefObject<HTMLDialogElement | null>;
	localConnected: boolean;
	onNotify: (tone: "info" | "success" | "error", title: string, body: string) => void;
	onTerminalLog: (line: string) => void;
}): React.JSX.Element {
	const [platform, setPlatform] = useState<ClientPlatform>(() => detectClientPlatform());
	const [releaseVersion, setReleaseVersion] = useState(appVersion);
	const [copied, setCopied] = useState(false);
	const [openingLocal, setOpeningLocal] = useState(false);
	const [localReachable, setLocalReachable] = useState(false);

	const loopback = isLoopbackOrigin();

	useEffect(() => {
		const controller = new AbortController();
		void fetchLatestGitHubRelease(controller.signal).then((latest) => {
			if (!controller.signal.aborted && latest?.version) {
				setReleaseVersion(latest.version);
			}
		});
		if (!loopback && !localConnected) {
			void probeLocalStudio().then((ok) => {
				if (!controller.signal.aborted) {
					setLocalReachable(ok);
				}
			});
		}
		return () => controller.abort();
	}, [loopback, localConnected]);

	const meta = platformBundleMeta(platform, releaseVersion);

	async function handleOpenLocalStudio(): Promise<void> {
		if (localConnected) {
			dialogRef.current?.close();
			return;
		}
		if (localReachable) {
			if (await probeLocalStudio(500)) {
				onTerminalLog("[studio] Local ALM server detected on 127.0.0.1:4821 — opening Studio.");
				window.location.assign(LOCAL_STUDIO_ENHANCE_URL);
				return;
			}
			setLocalReachable(false);
		}
		setOpeningLocal(true);
		onTerminalLog("[studio] Launching alm://open?no-browser=1 to start local server in background…");
		triggerProtocolLaunch(true);
		const ready = await waitForLocalStudio(12000, 350);
		setOpeningLocal(false);
		if (ready) {
			setLocalReachable(true);
			onTerminalLog("[studio] Local ALM server is ready on 127.0.0.1:4821.");
			window.location.assign(LOCAL_STUDIO_ENHANCE_URL);
		} else {
			onTerminalLog(`[studio] 127.0.0.1:4821 did not respond. Run ${meta.startCommand} or install ALM.`);
			onNotify(
				"info",
				"Local server not running",
				`Install ALM first or run ${meta.startCommand} to start the background runtime.`,
			);
		}
	}

	async function copyInstallCommand(): Promise<void> {
		try {
			await navigator.clipboard.writeText(meta.installCommand);
		} catch {
			const textarea = document.createElement("textarea");
			textarea.value = meta.installCommand;
			textarea.style.position = "fixed";
			textarea.style.opacity = "0";
			document.body.appendChild(textarea);
			textarea.select();
			document.execCommand("copy");
			textarea.remove();
		}
		setCopied(true);
		onTerminalLog(`[studio] Copied ${meta.label} install command.`);
		window.setTimeout(() => setCopied(false), 1800);
	}

	return (
		<dialog ref={dialogRef} className="studio-dialog" aria-labelledby="download-title">
			<div className="modal-header">
				<div className="modal-title-group">
					<div className="modal-mark">
						<img src={realmMarkUrl} width={34} height={34} alt="" />
					</div>
					<div>
						<h2 id="download-title">Install ALM</h2>
						<p className="modal-subtitle">
							v{releaseVersion} · On-device Vulkan runtime + 48 kHz denoise
						</p>
					</div>
				</div>
				<form method="dialog">
					<button className="modal-close-btn" aria-label="Close install dialog">
						<X size={16} />
					</button>
				</form>
			</div>

			<div className="modal-body">
				<div className="modal-row-between">
					<span className="modal-section-label">Operating system</span>
					<div className="modal-segment" role="tablist" aria-label="Operating system">
						{PLATFORMS.map((item) => (
							<button
								key={item.id}
								type="button"
								role="tab"
								aria-selected={platform === item.id}
								className={platform === item.id ? "is-active" : ""}
								onClick={() => {
									setPlatform(item.id);
									setCopied(false);
								}}
							>
								{item.label}
							</button>
						))}
					</div>
				</div>

				<div className="terminal-widget">
					<div className="terminal-widget-bar">
						<span className="terminal-widget-title">
							<Terminal size={13} /> Automatic install ({meta.installDir})
						</span>
						<button
							type="button"
							className="terminal-copy-btn"
							onClick={() => void copyInstallCommand()}
							aria-label="Copy install command"
						>
							{copied ? <Check size={13} /> : <Copy size={13} />}
							{copied ? "Copied" : "Copy"}
						</button>
					</div>
					<pre className="terminal-widget-code">
						<code>{meta.installCommand}</code>
					</pre>
				</div>

				<div className="platform-note-card">
					<strong>{meta.runtimeTitle}</strong>
					<p>{meta.runtimeNote}</p>
				</div>

				<div className="cc-grid">
					<a
						className="cc-tile cc-tile-active"
						href={meta.downloadUrl}
						download={meta.assetName}
						rel="noopener noreferrer"
					>
						<span className="cc-tile-icon" aria-hidden="true">
							<Download size={16} />
						</span>
						<span className="cc-tile-copy">
							<span className="cc-tile-title">Download archive</span>
							<span className="cc-tile-sub">{meta.label} · {meta.archLabel}</span>
						</span>
					</a>

					<button
						type="button"
						className="cc-tile"
						disabled={openingLocal}
						onClick={() => void handleOpenLocalStudio()}
					>
						<span className="cc-tile-icon" aria-hidden="true">
							<ExternalLink size={16} />
						</span>
						<span className="cc-tile-copy">
							<span className="cc-tile-title">
								{localConnected ? "Local Studio active" : openingLocal ? "Starting…" : "Open local Studio"}
							</span>
							<span className="cc-tile-sub">
								{localConnected
									? "Connected on 127.0.0.1:4821"
									: openingLocal
										? "Accept prompt if shown"
										: localReachable
											? "Server running · Connect"
											: "Start & open 127.0.0.1"}
							</span>
						</span>
					</button>
				</div>
			</div>

			<div className="modal-footer">
				<a
					className="modal-footer-link"
					href={`https://github.com/${GITHUB_REPO}/releases/tag/v${releaseVersion}`}
					target="_blank"
					rel="noopener noreferrer"
				>
					Release notes &amp; SHA256SUMS.txt
				</a>
				<form method="dialog">
					<button className="modal-done-btn">Done</button>
				</form>
			</div>
		</dialog>
	);
}
