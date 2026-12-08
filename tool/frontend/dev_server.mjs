import { serve } from 'bun';
import app from '../../index.html';
import { enhance_routes } from './enhance_api.mjs';

const server = serve({
  hostname: '127.0.0.1',
  port: 3030,
  development: { hmr: true, console: true },
  routes: { '/': app, ...enhance_routes },
});

console.log(`ALM Studio dev server → ${server.url}`);
