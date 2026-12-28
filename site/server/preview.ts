import { Miniflare } from 'miniflare';
import config from '../wrangler.json';
import { RELEASE } from './site';

interface PreviewOptions {
  directory?: string;
  inspect?: boolean;
}

/** Run the shipped assets through Cloudflare's local router on a private ephemeral port. */
export async function preview({ directory = RELEASE, inspect = false }: PreviewOptions = {}) {
  const { name, assets, compatibility_date } = config;
  if ('main' in config || assets.not_found_handling !== 'none')
    throw new Error('Production preview requires static assets with real 404 responses.');
  if (!(await Bun.file(`${directory}/atlas/index.json`).exists()))
    throw new Error('Missing production build. Run bun run build:production first.');
  // Like Wrangler, Miniflare needs an entry module even for an assets-only site.
  const stub = new URL('templates/no-op-worker.js', import.meta.resolve('wrangler/package.json'));
  const contents = await Bun.file(stub).text();
  return new Miniflare({
    host: '127.0.0.1',
    port: 0,
    inspectorPort: inspect ? 0 : undefined,
    enableDevRegistry: false,
    cf: false,
    workers: [
      {
        config: {
          name,
          compatibilityDate: compatibility_date,
          manifest: { mainModule: 'asset.js', modules: { 'asset.js': { type: 'esm', contents } } },
          assets: {
            directory,
            hasUserWorker: false,
            notFoundHandling: assets.not_found_handling,
          },
        },
      },
    ],
  });
}

if (import.meta.main) {
  const runtime = await preview();
  const stop = () => void runtime.dispose();
  process.once('SIGINT', stop);
  process.once('SIGTERM', stop);
  console.log(`Production preview: ${await runtime.ready}`);
}
