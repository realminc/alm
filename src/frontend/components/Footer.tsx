import { Github, LockKeyhole } from "lucide-react";
import realmFaviconUrl from "@realminc/ui/public/logo/favicon.svg";

export function Footer({ locality }: { locality?: string }): React.JSX.Element {
	const badge = locality === "desktop-local" ? "Local OA Vulkan runtime — files stay on this machine." : "Files stay on this machine.";
	return (
		<footer className="app-footer">
			<div className="app-footer-inner">
				<div className="footer-brand">
					<a
						className="footer-mark"
						href="https://realm.ws"
						target="_blank"
						rel="noopener noreferrer"
						aria-label="Realm home"
					>
						<img src={realmFaviconUrl} width={26} height={26} alt="" />
					</a>
					<div className="footer-copy">
						<strong>Realm ALM Studio</strong>
						<span>Copyright © 2026 Realm. All rights reserved.</span>
					</div>
				</div>
				<div className="footer-meta">
					<span className="footer-privacy">
						<LockKeyhole size={13} /> {badge}
					</span>
					<a
						className="footer-icon"
						href="https://github.com/realminc/alm"
						target="_blank"
						rel="noopener noreferrer"
						aria-label="ALM Studio on GitHub"
					>
						<Github size={17} />
					</a>
				</div>
			</div>
		</footer>
	);
}
