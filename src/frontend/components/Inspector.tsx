import { AudioLines, FileAudio, SlidersHorizontal, Upload, X } from "lucide-react";
import { clock } from "../lib/audio";
import type { Clip, EnhancementResult } from "../lib/audio";

export function InspectorHeading({
	title,
	icon,
}: {
	title: string;
	icon: React.ReactNode;
}): React.JSX.Element {
	return (
		<div className="inspector-heading">
			{icon}
			<h2>{title}</h2>
		</div>
	);
}

export function Parameter({
	name,
	value,
	display,
	min,
	max,
	step,
	onChange,
}: {
	name: string;
	value: number;
	display: string;
	min: number;
	max: number;
	step: number;
	onChange: (value: number) => void;
}): React.JSX.Element {
	return (
		<label className="parameter">
			<span className="parameter-heading">
				<span>{name}</span>
				<output aria-hidden="true">{display}</output>
			</span>
			<input
				type="range"
				aria-label={name}
				aria-valuetext={display}
				min={min}
				max={max}
				step={step}
				value={value}
				style={{ "--range": `${(100 * (value - min)) / (max - min)}%` } as React.CSSProperties}
				onChange={(event) => onChange(Number(event.target.value))}
			/>
		</label>
	);
}

export function ClipDetails({ clip }: { clip: Clip | null }): React.JSX.Element {
	const buffer = clip?.original.buffer;
	const channels = buffer
		? buffer.numberOfChannels === 1
			? "Mono"
			: buffer.numberOfChannels === 2
				? "Stereo"
				: String(buffer.numberOfChannels)
		: "—";
	return (
		<section className="panel details">
			<InspectorHeading title="Details" icon={<FileAudio size={16} />} />
			<dl>
				<div><dt>Duration</dt><dd>{buffer ? clock(buffer.duration, 2) : "—"}</dd></div>
				<div><dt>Decoded rate</dt><dd>{buffer ? `${buffer.sampleRate.toLocaleString()} Hz` : "—"}</dd></div>
				<div><dt>Channels</dt><dd>{channels}</dd></div>
			</dl>
		</section>
	);
}

export function EnhanceInspector({
	strength,
	onStrength,
	busy,
	loading,
	ready,
	offlineActionLabel,
	onOfflineAction,
	enhancement,
	onImport,
	onEnhance,
	onCancel,
}: {
	strength: number;
	onStrength: (value: number) => void;
	busy: boolean;
	loading: boolean;
	ready: boolean;
	offlineActionLabel?: string;
	onOfflineAction?: () => void;
	enhancement: EnhancementResult | null;
	onImport: () => void;
	onEnhance: () => void;
	onCancel: () => void;
}): React.JSX.Element {
	return (
		<aside className="panel inspector" aria-label="Enhancement settings">
			<InspectorHeading title="Enhancement" icon={<SlidersHorizontal size={16} />} />
			<div className="inspector-content">
				<Parameter
					name="Strength"
					value={strength}
					display={`${strength}%`}
					min={0}
					max={100}
					step={1}
					onChange={onStrength}
				/>
				<div className="inspector-actions">
					<button className="button primary pill" onClick={onImport}>
						<Upload size={15} /> {loading ? "Loading…" : "Import audio"}
					</button>
					{busy ? (
						<button className="button pill" onClick={onCancel}>
							<X size={15} /> Cancel enhancement
						</button>
					) : (
						<button className="button primary pill" disabled={!ready} onClick={onEnhance}>
							<AudioLines size={15} /> Enhance recording
						</button>
					)}
				</div>
				{enhancement?.elapsedMs !== undefined && (
					<p className="field-hint enhance-stats" role="status">
						Enhanced in {(enhancement.elapsedMs / 1000).toFixed(2)}s
						{enhancement.rtf !== undefined ? ` · ${enhancement.rtf.toFixed(2)}× RTF` : ""}
					</p>
				)}
				{!ready && offlineActionLabel && onOfflineAction && (
					<button type="button" className="inspector-inline-link" onClick={onOfflineAction}>
						{offlineActionLabel}
					</button>
				)}
			</div>
		</aside>
	);
}
