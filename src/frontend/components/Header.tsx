import { AudioLines, FileText, Info, Mic2 } from "lucide-react";
import realmMarkUrl from "@realminc/ui/public/logo/realm-app-dark.svg";

export function Header({ onOpenAbout }: { onOpenAbout: () => void }): React.JSX.Element {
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
				<button type="button" className="about-button" aria-label="About ALM" onClick={onOpenAbout}>
					<Info size={17} /> About
				</button>
			</div>
		</header>
	);
}
