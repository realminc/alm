import { AudioLines, Download, FileText, Info, Mic2 } from "lucide-react";
import realmMarkUrl from "@realminc/ui/public/logo/realm-app-dark.svg";

export function Header({
	localConnected,
	onOpenDownload,
	onOpenAbout,
}: {
	localConnected: boolean;
	onOpenDownload: () => void;
	onOpenAbout: () => void;
}): React.JSX.Element {
	return (
		<header className="topbar">
			<div className="topbar-inner">
				<a href="#enhance" className="brand" aria-label="ALM Studio home">
					<img src={realmMarkUrl} width={34} height={34} alt="" />
					<strong>ALM</strong>
					<span>Studio</span>
				</a>
				<nav className="segments tools-nav" aria-label="Audio tools">
					<a href="#enhance" aria-current="page">
						<AudioLines size={15} strokeWidth={1.75} />
						Enhance
					</a>
					<span>
						<FileText size={15} strokeWidth={1.75} />
						Transcribe
					</span>
					<span>
						<Mic2 size={15} strokeWidth={1.75} />
						Voice Studio
					</span>
				</nav>
				<div className="topbar-actions">
					<button
						type="button"
						className="download-button"
						aria-label="Download and install ALM"
						onClick={onOpenDownload}
					>
						<Download size={15} /> Download
					</button>
					<button
						type="button"
						className="about-button"
						aria-label={localConnected ? "About ALM (local server running)" : "About ALM"}
						onClick={onOpenAbout}
					>
						{localConnected ? <span className="status-dot is-live" aria-hidden="true" /> : <Info size={16} />}
						About
					</button>
				</div>
			</div>
		</header>
	);
}
