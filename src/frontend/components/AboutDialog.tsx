import { useState } from "react";
import type { RefObject } from "react";
import realmMarkUrl from "@realminc/ui/public/logo/realm-app-dark.svg";
import { version as appVersion } from "../../../package.json";
import { fetchUpdates } from "../lib/api";
import type { Capabilities, UpdateStatus } from "../lib/api";

export function AboutDialog({
	dialogRef,
	capabilities,
}: {
	dialogRef: RefObject<HTMLDialogElement | null>;
	capabilities: Capabilities | null;
}): React.JSX.Element {
	const [checking, setChecking] = useState(false);
	const [updateStatus, setUpdateStatus] = useState<UpdateStatus | null>(null);
	const [updateError, setUpdateError] = useState<string | null>(null);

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
		setUpdateError(null);
		try {
			const status = await fetchUpdates();
			setUpdateStatus(status);
		} catch (error) {
			setUpdateStatus(null);
			setUpdateError(error instanceof Error ? error.message : "Could not check for updates.");
		} finally {
			setChecking(false);
		}
	}

	return (
		<dialog ref={dialogRef} className="about-dialog" aria-labelledby="about-title">
			<div className="about-heading">
				<div className="about-mark">
					<img src={realmMarkUrl} width={44} height={44} alt="" />
				</div>
				<div>
					<h2 id="about-title">ALM Studio</h2>
				</div>
			</div>
			<dl>
				<div><dt>Studio</dt><dd>{appVersion}</dd></div>
				<div><dt>Protocol</dt><dd>{capabilities?.protocol ?? "—"}</dd></div>
				<div><dt>Backend</dt><dd>{backendLabel}</dd></div>
				<div><dt>Model</dt><dd>{modelLabel}</dd></div>
				{capabilities?.runtimeRoot && (
					<div><dt>Runtime root</dt><dd title={capabilities.runtimeRoot}>{capabilities.runtimeRoot}</dd></div>
				)}
			</dl>
			{updateStatus && (
				<p className="about-update-note" role="status">
					{updateStatus.message}
					{updateStatus.canRollback && updateStatus.previousVersion
						? ` Rollback ready: ${updateStatus.previousVersion}.`
						: ""}
				</p>
			)}
			{updateError && (
				<p className="about-update-note" role="status">{updateError}</p>
			)}
			<div className="about-actions">
				<button
					className="button subtle pill"
					type="button"
					disabled={checking}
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
