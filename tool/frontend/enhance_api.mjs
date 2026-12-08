import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve(import.meta.dir, '../..');
const work = resolve(root, 'var/session/enhance');
const binary = process.env.ALM_BIN ?? resolve(root, 'bin/release/alm');
const serveUrl = process.env.ALM_SERVE_URL?.replace(/\/$/, '') ?? '';
const serveToken = process.env.ALM_SERVE_TOKEN ?? '';

// Prod pair contract: `var/model/prod/alm/<stem>.oam` +
// `var/config/model/<stem>.jsonc`.
const prodStem = process.env.ALM_PROD_MODEL ?? 'alm_4m';
const prodSttStem = process.env.ALM_PROD_STT ?? `${prodStem}_stt`;
const model = process.env.ALM_MODEL ?? resolve(root, `var/model/prod/alm/${prodStem}.oam`);
const modelConfig = process.env.ALM_MODEL_CONFIG ?? resolve(root, `var/config/model/${prodStem}.jsonc`);
const sttModel = process.env.ALM_STT_MODEL ?? resolve(root, `var/model/prod/alm/${prodSttStem}.oam`);
const sttModelConfig = process.env.ALM_STT_MODEL_CONFIG ?? resolve(root, `var/config/model/${prodStem}.jsonc`);

async function file_exists(path) {
	return Bun.file(path).exists();
}

async function proxy_to_serve(request) {
	if (!serveUrl) return null;
	const url = new URL(request.url);
	const headers = new Headers();
	const contentType = request.headers.get('content-type');
	if (contentType) headers.set('Content-Type', contentType);
	const incomingAuth = request.headers.get('authorization');
	if (incomingAuth) headers.set('Authorization', incomingAuth);
	else if (serveToken) headers.set('Authorization', `Bearer ${serveToken}`);
	const body = request.method === 'GET' || request.method === 'HEAD' ? undefined : await request.arrayBuffer();
	return fetch(`${serveUrl}${url.pathname}${url.search}`, {
		method: request.method,
		headers,
		body,
		signal: request.signal,
	});
}

async function backend_version() {
	try {
		const proc = Bun.spawn([binary, 'version'], {
			cwd: root, stdout: 'pipe', stderr: 'ignore', signal: AbortSignal.timeout(2000),
		});
		const [code, output] = await Promise.all([proc.exited, new Response(proc.stdout).text()]);
		const version = output.trim();
		return code === 0 && /^\d+\.\d+\.\d+(?:[-+][\w.+-]+)?$/.test(version) ? version : null;
	} catch {
		return null;
	}
}

async function healthz(request) {
	const proxied = await proxy_to_serve(request);
	if (proxied) return proxied;
	return Response.json({ status: 'ok' });
}

async function detect_denoise_rate() {
	try {
		const manifestFile = Bun.file(resolve(root, 'var/model/prod/alm/manifest.json'));
		if (await manifestFile.exists()) {
			const manifest = await manifestFile.json();
			if (typeof manifest?.sample_rate === 'number' && manifest.sample_rate > 0) {
				return manifest.sample_rate;
			}
		}
	} catch {}
	try {
		const cfgFile = Bun.file(modelConfig);
		if (await cfgFile.exists()) {
			const text = await cfgFile.text();
			if (text.includes('erb_df5_48k')) return 48000;
		}
	} catch {}
	return 16000;
}

async function capabilities(request) {
	const proxied = await proxy_to_serve(request);
	if (proxied) return proxied;

	const [hasBinary, hasModel, hasConfig, hasSttModel] = await Promise.all(
		[binary, model, modelConfig, sttModel].map(file_exists),
	);
	const [version, denoiseRate] = await Promise.all([
		hasBinary ? backend_version() : Promise.resolve(null),
		detect_denoise_rate(),
	]);
	const backendAvailable = Boolean(hasBinary && version);
	const denoiseReady = backendAvailable && hasModel && hasConfig;
	return Response.json({
		protocol: 'alm.v1',
		version: version ?? '0.8.0',
		locality: 'desktop-local',
		authRequired: false,
		ready: denoiseReady,
		backend: {
			available: backendAvailable,
			deviceIndex: 0,
			deviceName: backendAvailable ? 'Local OA CLI' : null,
			devices: [],
			error: backendAvailable ? null : 'ALM backend not staged — run tool/build.py or start `alm serve`.',
		},
		denoise: {
			ready: denoiseReady,
			model: hasModel ? prodStem : null,
			version: 'dev',
			source: 'repo-dev',
			rate: denoiseRate,
			error: hasModel ? null : `No prod model at ${model}.`,
		},
		stt: { ready: backendAvailable && hasSttModel, model: hasSttModel ? prodSttStem : null },
	});
}

async function models(request) {
	const proxied = await proxy_to_serve(request);
	if (proxied) return proxied;
	const hasModel = await file_exists(model);
	return Response.json({
		models: hasModel
			? [{ stem: prodStem, version: 'dev', task: 'denoise', source: 'repo-dev', active: true }]
			: [],
	});
}

async function updates(request) {
	const proxied = await proxy_to_serve(request);
	if (proxied) return proxied;
	const version = (await file_exists(binary)) ? await backend_version() : null;
	return Response.json({
		status: 'offline',
		currentVersion: version ?? '0.8.0',
		activeRuntimeVersion: null,
		latestVersion: null,
		canRollback: false,
		previousVersion: null,
		manifestSource: null,
		message: 'Offline mode — install signed bundles via `alm install --from <bundle-dir>`.',
	});
}

async function denoise(request) {
	const proxied = await proxy_to_serve(request);
	if (proxied) return proxied;

	if (!(await file_exists(binary))) {
		return Response.json({ error: 'ALM backend not staged — run bun run build or tool/build.py.' }, { status: 503 });
	}
	if (!(await file_exists(model))) {
		return Response.json({ error: `No prod model at ${model}.` }, { status: 503 });
	}
	const bytes = await request.arrayBuffer();
	if (!bytes.byteLength) return Response.json({ error: 'Empty request body.' }, { status: 400 });
	if (bytes.byteLength > 100 * 1024 * 1024) {
		return Response.json({ error: 'Audio payload over 100 MB.' }, { status: 413 });
	}

	await mkdir(work, { recursive: true });
	const id = crypto.randomUUID();
	const input = resolve(work, `${id}.in.wav`);
	const output = resolve(work, `${id}.out.wav`);
	const started = performance.now();
	try {
		await Bun.write(input, bytes);
		const proc = Bun.spawn(
			[binary, 'denoise', input, output, '--model', model, '--model-config', modelConfig],
			{ cwd: root, stdout: 'pipe', stderr: 'pipe', signal: request.signal },
		);
		const [code, stderr] = await Promise.all([proc.exited, new Response(proc.stderr).text()]);
		if (code !== 0) {
			return Response.json({ error: `alm denoise failed: ${stderr.trim() || `exit ${code}`}` }, { status: 502 });
		}
		const enhanced = Bun.file(output);
		if (!(await enhanced.exists())) {
			return Response.json({ error: 'alm denoise produced no output.' }, { status: 502 });
		}
		const elapsedMs = Math.round(performance.now() - started);
		return new Response(await enhanced.arrayBuffer(), {
			headers: {
				'Content-Type': 'audio/wav',
				'Cache-Control': 'no-store',
				'X-ALM-Duration-Ms': String(elapsedMs),
			},
		});
	} finally {
		await Promise.allSettled([Bun.file(input).delete(), Bun.file(output).delete()]);
	}
}

async function spectrogram(request) {
	const proxied = await proxy_to_serve(request);
	if (proxied) return proxied;

	const scale = new URL(request.url).searchParams.get('scale');
	if (scale !== 'linear' && scale !== 'mel') {
		return Response.json({ error: 'Choose a linear or Mel spectrogram.' }, { status: 400 });
	}
	if (!(await file_exists(binary))) {
		return Response.json({ error: 'The local OA backend is unavailable.' }, { status: 503 });
	}
	const limit = 10 * 60 * 48000 * 4 + 4096;
	const bytes = await request.arrayBuffer();
	if (!bytes.byteLength || bytes.byteLength > limit) {
		return Response.json({ error: 'Spectrograms accept audio up to 10 minutes long.' }, { status: 413 });
	}
	await mkdir(work, { recursive: true });
	const id = crypto.randomUUID();
	const input = resolve(work, `${id}.in.wav`);
	const output = resolve(work, `${id}.png`);
	try {
		await Bun.write(input, bytes);
		const proc = Bun.spawn([binary, 'spectrogram', input, output, scale], {
			cwd: root, stdout: 'ignore', stderr: 'pipe',
			signal: AbortSignal.any([request.signal, AbortSignal.timeout(60000)]),
		});
		const [code, stderr] = await Promise.all([proc.exited, new Response(proc.stderr).text()]);
		if (code !== 0) {
			return Response.json({ error: stderr.trim() || 'The local spectrogram could not be rendered.' }, { status: 502 });
		}
		return new Response(await Bun.file(output).arrayBuffer(), {
			headers: { 'Content-Type': 'image/png', 'Cache-Control': 'no-store' },
		});
	} finally {
		await Promise.allSettled([Bun.file(input).delete(), Bun.file(output).delete()]);
	}
}

async function transcriptions(request) {
	const proxied = await proxy_to_serve(request);
	if (proxied) return proxied;

	if (!(await file_exists(binary))) {
		return Response.json({ error: 'ALM backend not staged — run bun run build or tool/build.py.' }, { status: 503 });
	}
	if (!(await file_exists(sttModel))) {
		return Response.json({ error: `No prod stt model at ${sttModel}.`, code: 'model_missing' }, { status: 503 });
	}
	const bytes = await request.arrayBuffer();
	if (!bytes.byteLength) return Response.json({ error: 'Empty request body.' }, { status: 400 });
	if (bytes.byteLength > 100 * 1024 * 1024) {
		return Response.json({ error: 'Audio payload over 100 MB.' }, { status: 413 });
	}

	await mkdir(work, { recursive: true });
	const id = crypto.randomUUID();
	const input = resolve(work, `${id}.in.wav`);
	try {
		await Bun.write(input, bytes);
		const proc = Bun.spawn(
			[binary, 'transcribe', input, '--model', sttModel, '--model-config', sttModelConfig],
			{ cwd: root, stdout: 'pipe', stderr: 'pipe', signal: request.signal },
		);
		const [code, stdout, stderr] = await Promise.all([
			proc.exited,
			new Response(proc.stdout).text(),
			new Response(proc.stderr).text(),
		]);
		if (code !== 0) {
			return Response.json({ error: `alm transcribe failed: ${stderr.trim() || `exit ${code}`}` }, { status: 502 });
		}
		return Response.json({ text: stdout.trim() });
	} finally {
		await Bun.file(input).delete().catch(() => {});
	}
}

export const enhance_routes = {
	'/healthz': healthz,
	'/v1/capabilities': capabilities,
	'/v1/models': models,
	'/v1/updates': updates,
	'/v1/audio/denoise': { POST: denoise },
	'/v1/audio/spectrogram': { POST: spectrogram },
	'/v1/audio/transcriptions': { POST: transcriptions },
};
