import { AudioLines, Bell, Download, FileText, Info, Mic2, Play, Square } from "lucide-react";
import realmMarkUrl from "@realminc/ui/public/logo/realm-app-dark.svg";
import { NotificationCenter } from "./NotificationCenter";
import type { NotificationCenterTab, StudioNotification } from "./NotificationCenter";

export function Header({
	loopback,
	localConnected,
	serverBusy,
	onToggleServer,
	onOpenDownload,
	onOpenAbout,
	notificationsOpen,
	notificationsTab,
	unreadCount,
	hasErrorNotice,
	notifications,
	terminalLines,
	logPath,
	refreshingLogs,
	onToggleNotifications,
	onNotificationsTabChange,
	onCloseNotifications,
	onDismissNotification,
	onClearNotifications,
	onRefreshLogs,
}: {
	loopback: boolean;
	localConnected: boolean;
	serverBusy: boolean;
	onToggleServer: () => void;
	onOpenDownload: () => void;
	onOpenAbout: () => void;
	notificationsOpen: boolean;
	notificationsTab: NotificationCenterTab;
	unreadCount: number;
	hasErrorNotice: boolean;
	notifications: StudioNotification[];
	terminalLines: string[];
	logPath: string | null;
	refreshingLogs: boolean;
	onToggleNotifications: () => void;
	onNotificationsTabChange: (tab: NotificationCenterTab) => void;
	onCloseNotifications: () => void;
	onDismissNotification: (id: string) => void;
	onClearNotifications: () => void;
	onRefreshLogs: () => void;
}): React.JSX.Element {
	return (
		<header className="topbar">
			<div className="topbar-inner">
				<a href="#enhance" className="brand" aria-label="Realm ALM Studio home">
					<img src={realmMarkUrl} width={32} height={32} alt="" />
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
					<div className="nc-anchor">
						<button
							type="button"
							data-nc-trigger=""
							className={`topbar-icon-btn ${notificationsOpen ? "is-open" : ""}`}
							aria-label="Open notifications and terminal output"
							aria-expanded={notificationsOpen}
							onClick={onToggleNotifications}
						>
							<Bell size={15} />
							{(unreadCount > 0 || hasErrorNotice) && (
								<span
									className={`nc-badge-dot ${hasErrorNotice ? "is-error" : ""}`}
									aria-hidden="true"
								/>
							)}
						</button>
						<NotificationCenter
							open={notificationsOpen}
							tab={notificationsTab}
							onTabChange={onNotificationsTabChange}
							onClose={onCloseNotifications}
							notifications={notifications}
							onDismiss={onDismissNotification}
							onClearAll={onClearNotifications}
							terminalLines={terminalLines}
							logPath={logPath}
							localConnected={localConnected}
							refreshingLogs={refreshingLogs}
							onRefreshLogs={onRefreshLogs}
						/>
					</div>

					{loopback ? (
						<button
							type="button"
							className={`topbar-secondary-btn ${localConnected ? "is-running" : ""}`}
							disabled={serverBusy}
							aria-label={localConnected ? "Stop local ALM server" : "Start local ALM server"}
							onClick={onToggleServer}
						>
							{localConnected ? (
								<>
									<Square size={12} fill="currentColor" />
									{serverBusy ? "Stopping…" : "Stop"}
								</>
							) : (
								<>
									<Play size={13} fill="currentColor" />
									{serverBusy ? "Starting…" : "Start"}
								</>
							)}
						</button>
					) : (
						<button
							type="button"
							className="topbar-secondary-btn"
							aria-label="Download and install ALM"
							onClick={onOpenDownload}
						>
							<Download size={14} /> Download
						</button>
					)}

					<button
						type="button"
						className="topbar-primary-btn"
						aria-label={localConnected ? "About ALM Studio (local server running)" : "About ALM Studio"}
						onClick={onOpenAbout}
					>
						{localConnected ? <span className="status-dot is-live" aria-hidden="true" /> : <Info size={15} />}
						About
					</button>
				</div>
			</div>
		</header>
	);
}
