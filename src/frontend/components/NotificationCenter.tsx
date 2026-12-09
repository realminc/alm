import { AlertCircle, BellOff, Check, CheckCircle2, Copy, Info, RefreshCw, Terminal, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

export type NotificationTone = "info" | "success" | "error";

export interface StudioNotification {
	id: string;
	tone: NotificationTone;
	title: string;
	body: string;
	timestamp: string;
	actionLabel?: string;
	onAction?: () => void;
}

export type NotificationCenterTab = "messages" | "terminal";

export function NotificationCenter({
	open,
	tab,
	onTabChange,
	onClose,
	notifications,
	onDismiss,
	onClearAll,
	terminalLines,
	logPath,
	localConnected,
	refreshingLogs,
	onRefreshLogs,
}: {
	open: boolean;
	tab: NotificationCenterTab;
	onTabChange: (tab: NotificationCenterTab) => void;
	onClose: () => void;
	notifications: StudioNotification[];
	onDismiss: (id: string) => void;
	onClearAll: () => void;
	terminalLines: string[];
	logPath: string | null;
	localConnected: boolean;
	refreshingLogs: boolean;
	onRefreshLogs: () => void;
}): React.JSX.Element | null {
	const panelRef = useRef<HTMLDivElement>(null);
	const consoleRef = useRef<HTMLPreElement>(null);
	const [copiedLogs, setCopiedLogs] = useState(false);

	useEffect(() => {
		if (!open) return;
		const onKeyDown = (event: KeyboardEvent) => {
			if (event.key === "Escape") {
				event.stopPropagation();
				onClose();
			}
		};
		const onPointerDown = (event: MouseEvent) => {
			const target = event.target as HTMLElement | null;
			if (!target) return;
			if (panelRef.current?.contains(target)) return;
			if (target.closest("[data-nc-trigger]")) return;
			onClose();
		};
		document.addEventListener("keydown", onKeyDown);
		document.addEventListener("mousedown", onPointerDown);
		return () => {
			document.removeEventListener("keydown", onKeyDown);
			document.removeEventListener("mousedown", onPointerDown);
		};
	}, [open, onClose]);

	useEffect(() => {
		if (open && tab === "terminal" && consoleRef.current) {
			consoleRef.current.scrollTop = consoleRef.current.scrollHeight;
		}
	}, [open, tab, terminalLines]);

	if (!open) return null;

	async function copyLogs(): Promise<void> {
		const text = terminalLines.join("\n");
		if (!text) return;
		try {
			await navigator.clipboard.writeText(text);
			setCopiedLogs(true);
			window.setTimeout(() => setCopiedLogs(false), 1800);
		} catch {
			// Ignore clipboard failures in restricted contexts.
		}
	}

	return (
		<div
			ref={panelRef}
			className="nc-popover"
			role="dialog"
			aria-label="Notification center"
		>
			<div className="nc-header">
				<div className="nc-tabs" role="tablist" aria-label="Notification center views">
					<button
						type="button"
						role="tab"
						aria-selected={tab === "messages"}
						className={tab === "messages" ? "is-active" : ""}
						onClick={() => onTabChange("messages")}
					>
						Notifications
						{notifications.length > 0 && <span className="nc-count">{notifications.length}</span>}
					</button>
					<button
						type="button"
						role="tab"
						aria-selected={tab === "terminal"}
						className={tab === "terminal" ? "is-active" : ""}
						onClick={() => {
							onTabChange("terminal");
							onRefreshLogs();
						}}
					>
						<Terminal size={13} />
						Terminal
					</button>
				</div>
				<div className="nc-header-actions">
					{tab === "messages" ? (
						<button
							type="button"
							className="nc-icon-action"
							disabled={notifications.length === 0}
							onClick={onClearAll}
							title="Clear notifications"
							aria-label="Clear notifications"
						>
							<Trash2 size={14} />
						</button>
					) : (
						<>
							<button
								type="button"
								className="nc-icon-action"
								onClick={onRefreshLogs}
								disabled={refreshingLogs}
								title="Refresh runtime log"
								aria-label="Refresh runtime log"
							>
								<RefreshCw size={14} className={refreshingLogs ? "is-spinning" : ""} />
							</button>
							<button
								type="button"
								className="nc-icon-action"
								onClick={() => void copyLogs()}
								disabled={terminalLines.length === 0}
								title="Copy terminal output"
								aria-label="Copy terminal output"
							>
								{copiedLogs ? <Check size={14} /> : <Copy size={14} />}
							</button>
						</>
					)}
					<button
						type="button"
						className="nc-icon-action"
						onClick={onClose}
						title="Close"
						aria-label="Close notification center"
					>
						<X size={15} />
					</button>
				</div>
			</div>

			{tab === "messages" ? (
				<div className="nc-body">
					{notifications.length === 0 ? (
						<div className="nc-empty">
							<BellOff size={20} strokeWidth={1.6} />
							<span>No notifications</span>
						</div>
					) : (
						<ul className="nc-list">
							{notifications.map((item) => (
								<li key={item.id} className={`nc-item nc-tone-${item.tone}`}>
									<div className="nc-item-icon" aria-hidden="true">
										{item.tone === "error" ? (
											<AlertCircle size={15} />
										) : item.tone === "success" ? (
											<CheckCircle2 size={15} />
										) : (
											<Info size={15} />
										)}
									</div>
									<div className="nc-item-copy">
										<div className="nc-item-head">
											<strong>{item.title}</strong>
											<time>{item.timestamp}</time>
										</div>
										<p>{item.body}</p>
										{item.actionLabel && item.onAction && (
											<button
												type="button"
												className="nc-item-action"
												onClick={() => {
													onClose();
													item.onAction?.();
												}}
											>
												{item.actionLabel}
											</button>
										)}
									</div>
									<button
										type="button"
										className="nc-item-dismiss"
										onClick={() => onDismiss(item.id)}
										aria-label={`Dismiss ${item.title}`}
									>
										<X size={13} />
									</button>
								</li>
							))}
						</ul>
					)}
				</div>
			) : (
				<div className="nc-terminal-wrap">
					<pre ref={consoleRef} className="nc-terminal-console">
						{terminalLines.length > 0
							? terminalLines.join("\n")
							: "[alm] No runtime output yet."}
					</pre>
					<div className="nc-terminal-footer">
						<span className="nc-terminal-status">
							<span className={`status-dot ${localConnected ? "is-live" : ""}`} aria-hidden="true" />
							{localConnected ? (logPath ?? "~/.alm/serve.log") : "Local runtime offline"}
						</span>
					</div>
				</div>
			)}
		</div>
	);
}
