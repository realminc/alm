import { cp, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';

if (process.argv.includes('--clean')) {
  for (const profile of ['debug', 'release']) {
    await rm(`bin/${profile}/frontend`, { recursive: true, force: true });
  }
  process.exit(0);
}

const profile_index = process.argv.indexOf('--profile');
const profile = profile_index === -1 ? 'release' : process.argv[profile_index + 1];
if (!['debug', 'release'].includes(profile)) {
  throw new Error(`Unsupported frontend profile: ${profile}`);
}
const is_release = profile === 'release';
const outdir = `bin/${profile}/frontend`;

await rm(outdir, { recursive: true, force: true });

const result = await Bun.build({
  entrypoints: ['index.html'],
  outdir,
  target: 'browser',
  publicPath: '/',
  minify: is_release,
  sourcemap: is_release ? 'none' : 'linked',
  splitting: true,
});
if (!result.success) {
  for (const log of result.logs) console.error(log);
  process.exit(1);
}

if (existsSync('src/frontend/public')) {
  await cp('src/frontend/public', outdir, { recursive: true });
}

console.log(`alm frontend -> ${outdir}`);
