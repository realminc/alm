import { serve } from 'bun';
import { resolve, sep } from 'node:path';
import { enhance_routes } from './enhance_api.mjs';

const root = resolve(import.meta.dir, '../../bin/release/frontend');
if (!(await Bun.file(resolve(root, 'index.html')).exists())) {
  throw new Error('Build the production bundle with bun run build before previewing it.');
}

const server = serve({
  hostname: '127.0.0.1',
  port: 3031,
  routes: enhance_routes,
  async fetch(request) {
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('Method not allowed', { status: 405, headers: { Allow: 'GET, HEAD' } });
    }
    let pathname;
    try {
      pathname = decodeURIComponent(new URL(request.url).pathname);
    } catch {
      return new Response('Invalid path', { status: 400 });
    }
    if (pathname.includes('\0')) return new Response('Invalid path', { status: 400 });
    const asset = resolve(root, pathname === '/' ? 'index.html' : `.${pathname}`);
    if (!asset.startsWith(root + sep)) return new Response('Not found', { status: 404 });

    const file = Bun.file(asset);
    if (!(await file.exists())) return new Response('Not found', { status: 404 });
    return new Response(request.method === 'HEAD' ? null : file, {
      headers: { 'Content-Type': file.type, 'Content-Length': String(file.size) },
    });
  },
});

console.log(`ALM Studio production preview → ${server.url}`);
