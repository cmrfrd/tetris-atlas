import { expect, test } from 'bun:test';
import { preview } from '../server/preview';
import { MAX_SITE_FILES, RELEASE } from '../server/site';
import {
  BUNDLE_PAGES,
  bundleName,
  GRAPH_READ_BYTES,
  type Manifest,
} from '../src/engine/archive-format';

const MIB = 1024 * 1024;
const ASSET_HEAP_BUDGET = 64 * MIB;
const LOCAL_P95_MS = 100;
const BURSTS = 16;

test('the release contains only the viewer, sharing files, header rules and graph', async () => {
  const root = RELEASE;
  const manifest: Manifest = await Bun.file(root + '/atlas/index.json').json();
  const files = new Set(new Bun.Glob('**/*').scanSync({ cwd: root, dot: true, onlyFiles: true }));
  expect(files.delete('_headers')).toBe(true);
  expect(files.size).toBeLessThanOrEqual(MAX_SITE_FILES);
  expect(files.delete('index.html')).toBe(true);
  expect(files.delete('social-preview.png')).toBe(true);
  expect(files.delete('robots.txt')).toBe(true);
  expect(files.delete('sitemap.xml')).toBe(true);
  expect(files.delete('atlas/index.json')).toBe(true);
  function check(name: string) {
    const path = 'atlas/' + name;
    if (!files.delete(path)) throw new Error('Missing production asset ' + path);
    const size = Bun.file(root + '/' + path).size;
    if (!size || size > GRAPH_READ_BYTES) throw new Error('Invalid asset size for ' + path);
  }
  for (const [i, [, , , count]] of manifest.runs.entries()) {
    const digest = manifest.hashes[i]!;
    const n = Math.ceil(count / (manifest.pageRows * BUNDLE_PAGES));
    check(bundleName(digest));
    for (let bundle = 0; bundle < n; bundle++) check(bundleName(digest, bundle));
  }
  expect([...files]).toEqual([]);
}, 15_000);

/** Inspect only the local workerd isolates that route and serve the static files. */
async function usedBytes(target: string): Promise<number> {
  const socket = new WebSocket(target);
  try {
    return await new Promise<number>((resolve, reject) => {
      socket.onopen = () => socket.send(JSON.stringify({ id: 1, method: 'Runtime.getHeapUsage' }));
      socket.onerror = () => reject(new Error('Inspector unavailable'));
      socket.onclose = () => reject(new Error('Inspector closed before returning heap usage'));
      socket.onmessage = ({ data }) => {
        const message = JSON.parse(data);
        if (message.id === 1) {
          if (!message.result) return reject(new Error('Unable to read asset heap usage'));
          const { usedSize, backingStorageSize } = message.result;
          resolve(usedSize + backingStorageSize);
        }
      };
    });
  } finally {
    socket.close();
  }
}

test('Cloudflare serves the production viewer and bounded, byte-exact static lookups', async () => {
  const runtime = await preview({ inspect: true });
  try {
    const base = await runtime.ready;
    const get = (path: string, init?: RequestInit) => fetch(new URL(path, base), init);
    const index = await get('/atlas/index.json');
    expect(index.status).toBe(200);
    expect(index.headers.get('content-type')).toContain('application/json');
    expect(index.headers.get('cache-control')).toBe('no-cache');
    const manifest: Manifest = await index.json();
    expect(manifest.complete).toBe(true);
    expect(manifest.storage).toBe('gzip-bundles');
    const image = await get('/social-preview.png');
    expect(image.status).toBe(200);
    expect(image.headers.get('content-type')).toBe('image/png');
    expect(await image.bytes()).toEqual(await Bun.file('assets/social-preview.png').bytes());
    for (const path of [
      '/atlas/complete',
      '/atlas/pages',
      '/atlas/layer-0',
      '/atlas/missing.bin',
      '/wrangler.json',
      '/.env',
      '/_headers',
    ]) {
      const response = await get(path);
      expect(response.status).toBe(404);
      await response.body?.cancel();
    }
    // Only the hash-addressed files can be reused without revalidation.
    for (const path of [
      '/',
      '/social-preview.png',
      '/atlas/index.json',
      '/atlas/' + bundleName(manifest.hashes[0]!, 0),
    ]) {
      const head = await get(path, { method: 'HEAD' });
      expect(head.status).toBe(200);
      expect((await head.bytes()).length).toBe(0);
      const etag = head.headers.get('etag');
      expect(etag).toBeTruthy();
      const conditional = await get(path, { headers: { 'If-None-Match': etag! } });
      expect(conditional.status).toBe(304);
      expect((await conditional.bytes()).length).toBe(0);
    }

    const inspector = await runtime.getInspectorURL();
    inspector.protocol = 'http:';
    const targets: { id: string; webSocketDebuggerUrl: string }[] = await (
      await fetch(new URL('/json/list', inspector))
    ).json();
    const services = targets.filter(({ id }) => id.startsWith('assets:'));
    expect(services.length).toBeGreaterThan(0);
    const sample = async () => {
      const sizes = await Promise.all(services.map((s) => usedBytes(s.webSocketDebuggerUrl)));
      return sizes.reduce((a, b) => a + b, 0);
    };
    const timings: number[] = [];
    const lookups: number[] = [];
    const sizes = [await sample()];
    const read = async (name: string) => {
      const started = performance.now();
      const response = await get(name === 'index.html' ? '/' : name);
      expect(response.status).toBe(200);
      const bytes = await response.bytes();
      const elapsed = performance.now() - started;
      timings.push(elapsed);
      if (name.endsWith('.bin')) {
        lookups.push(elapsed);
        expect(response.headers.get('cache-control')).toContain('immutable');
        expect(response.headers.get('content-type')).toBe('application/octet-stream');
        expect(response.headers.get('content-encoding')).toBeNull();
      } else {
        expect(response.headers.get('cache-control')).not.toContain('immutable');
      }
      expect(bytes.length).toBeLessThan(name === 'index.html' ? 2 * MIB : MIB);
      const expected = await Bun.file(`${RELEASE}/${name}`).bytes();
      expect(Bun.SHA256.hash(bytes, 'hex')).toBe(Bun.SHA256.hash(expected, 'hex'));
    };
    for (let i = 0; i < BURSTS; i++) {
      const digest = manifest.hashes[Math.floor((i * manifest.hashes.length) / BURSTS)]!;
      await Promise.all([
        read('index.html'),
        read('atlas/index.json'),
        read('atlas/' + bundleName(digest)),
        read('atlas/' + bundleName(digest, 0)),
      ]);
      if (i % 4 === 3) sizes.push(await sample());
    }
    timings.sort((a, b) => a - b);
    lookups.sort((a, b) => a - b);
    const p95 = timings[Math.ceil(timings.length * 0.95) - 1]!;
    const lookupP95 = lookups[Math.ceil(lookups.length * 0.95) - 1]!;
    const peak = Math.max(...sizes);
    console.log(
      `Local Cloudflare · ${timings.length} reads · p95 ${p95.toFixed(1)} ms · graph p95 ${lookupP95.toFixed(1)} ms · largest sampled asset heap ${(peak / MIB).toFixed(1)} MiB`,
    );
    expect(p95).toBeLessThan(LOCAL_P95_MS);
    expect(lookupP95).toBeLessThan(LOCAL_P95_MS);
    expect(peak).toBeLessThan(ASSET_HEAP_BUDGET);
  } finally {
    await runtime.dispose();
  }
}, 60_000);
