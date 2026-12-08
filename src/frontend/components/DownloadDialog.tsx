import { Check, Copy, Download, ExternalLink, Terminal } from "lucide-react";
import { useEffect, useState } from "react";
import type { RefObject } from "react";
import realmMarkUrl from "@realminc/ui/public/logo/realm-app-dark.svg";
import { version as appVersion } from "../../../package.json";
import {
	detectClientPlatform,
	fetchLatestGitHubRelease,
	GITHUB_REPO,
	isLoopbackOrigin,
	LOCAL_STUDIO_URL,
	platformBundleMeta,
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
}: {
	dialogRef: RefObject<HTMLDialogElement | null>;
	localConnected: boolean;
}): React.JSX.Element {
	const [platform, setPlatform] = useState<ClientPlatform>(() => detectClientPlatform());
	const [releaseVersion, setReleaseVersion] = useState(appVersion);
	const [copied, setCopied] = useState(false);

	useEffect(() => {
		const controller = new AbortController();
		void fetchLatestGitHubRelease(controller.signal).then((latest) => {
			if (!controller.signal.aborted && latest?.version) {
				setReleaseVersion(latest.version);
			}
		});
		return () => controller.abort();
	}, []);

	const meta = platformBundleMeta(platform, releaseVersion);
	const loopback = isLoopbackOrigin();

	async function copyInstallCommand(): Promise<void> {
		try {
			await navigator.clipboard.writeText(meta.installCommand);
			setCopied(true);
			window.setTimeout(() => setCopied(false), 1800);
		} catch {
			// Fallback when clipboard API is blocked.
			const textarea = document.createElement("textarea");
			textarea.value = meta.installCommand;
			textarea.style.position = "fixed";
			textarea.style.opacity = "0";
			document.body.appendChild(textarea);
			textarea.select();
			document.execCommand("copy");
			textarea.remove();
			setCopied(true);
			window.setTimeout(() => setCopied(false), 1800);
		}
	}

	return (
		<dialog ref={dialogRef} className="about-dialog download-dialog" aria-labelledby="download-title">
			<div className="about-heading">
				<div className="about-mark">
					<img src={realmMarkUrl} width={44} height={44} alt="" />
				</div>
				<div>
					<h2 id="download-title">Install ALM</h2>
					<p className="dialog-subtitle">
						v{releaseVersion} · On-device Vulkan audio runtime + 48 kHz denoise model
					</p>
				</div>
			</div>

			<div className="download-section">
				<div className="download-platform-row">
					<span className="download-label">Detected OS</span>
					<div className="segments compare-switch" role="tablist" aria-label="Operating system">
						{PLATFORMS.map((item) => (
							<button
								key={item.id}
								type="button"
								role="tab"
								aria-selected={platform === item.id}
								aria-pressed={platform === item.id}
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

				<div className="download-block">
					<div className="download-block-head">
						<span className="download-label">
							<Terminal size={13} /> Automatic install &amp; launch
						</span>
						<span className="download-path">Installs to {meta.installDir}</span>
					</div>
					<div className="command-box">
						<code>{meta.installCommand}</code>
						<button
							type="button"
							className="command-copy"
							onClick={() => void copyInstallCommand()}
							aria-label="Copy install command"
						>
							{copied ? <Check size={14} /> : <Copy size={14} />}
							{copied ? "Copied" : "Copy"}
						</button>
					</div>
					<p className="download-hint">
						Downloads <code>{meta.assetName}</code>, verifies SHA-256, installs the runtime and denoise
						weights into <code>{meta.installDir}</code>, and launches local Studio automatically. Start,
						stop, or update anytime from the <strong>About</strong> modal.
					</p>
				</div>

				{meta.driverNote && (
					<p className="download-callout" role="note">
						<strong>macOS Vulkan driver (KosmicKrisp):</strong> {meta.driverNote}
					</p>
				)}
			</div>

			<div className="download-actions">
				<a
					className="button primary pill"
					href={meta.downloadUrl}
					download={meta.assetName}
					rel="noopener noreferrer"
				>
					<Download size={15} /> Download for {meta.label} ({meta.archLabel})
				</a>
				{!loopback && !localConnected && (
					<a className="button subtle pill" href={LOCAL_STUDIO_URL}>
						<ExternalLink size={14} /> Open local Studio
					</a>
				)}
				<form method="dialog" className="download-done-form">
					<button className="button pill">Done</button>
				</form>
			</div>

			<p className="download-footer-links">
				<a
					href={`https://github.com/${GITHUB_REPO}/releases/tag/v${releaseVersion}`}
					target="_blank"
					rel="noopener noreferrer"
				>
					Release notes &amp; SHA256SUMS.txt
				</a>
			</p>
		</dialog>
	);
}
