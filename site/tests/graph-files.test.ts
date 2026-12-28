import { afterAll, beforeAll, expect, test } from 'bun:test';
import { graphResponse } from '../server/graph/serve';

const root = import.meta.dir + '/../../artifacts/explorer/server-' + crypto.randomUUID();
const server = Bun.serve({
  hostname: '127.0.0.1',
  port: 0,
  fetch(request) {
    const name = new URL(request.url).pathname.slice(1);
    return graphResponse(root, name, request.method, request.headers.get('range') ?? undefined);
  },
});
const base = server.url;

beforeAll(async () => {
  expect((await fetch(new URL('index.json', base))).status).toBe(204);
  await Bun.write(root + '/index.json', '{}');
  await Bun.write(root + '/layer-0', Uint8Array.of(3, 5, 7, 9, 11));
  await Bun.write(root + '/pages', new Uint8Array(2 ** 20 + 1));
  await Bun.write(root + '/complete', 'private');
  await Bun.$`ln -s complete ${root + '/layer-8'}`;
});

afterAll(async () => {
  await server.stop(true);
  await Bun.$`rm -rf ${root}`;
});

test('the manifest loads normally and page reads are exact inclusive byte ranges', async () => {
  const index = await fetch(new URL('index.json', base));
  expect(index.status).toBe(200);
  expect(await index.json()).toEqual({});
  const layer = new URL('layer-0', base);
  const headers = { Range: 'bytes=1-3' };
  const slice = await fetch(layer, { headers });
  expect(slice.status).toBe(206);
  expect(slice.headers.get('content-range')).toBe('bytes 1-3/5');
  expect([...new Uint8Array(await slice.arrayBuffer())]).toEqual([5, 7, 9]);
  const head = await fetch(layer, { headers, method: 'HEAD' });
  expect(head.status).toBe(206);
  expect(head.headers.get('content-length')).toBe('3');
  expect((await head.arrayBuffer()).byteLength).toBe(0);
});

test('reading a response body preserves both ends of a nonzero range', async () => {
  // Match the Vite middleware, including its body check before serialization.
  const response = await graphResponse(root, 'layer-0', 'GET', 'bytes=2-3');
  expect(response.body).not.toBeNull();
  expect([...(await response.bytes())]).toEqual([7, 9]);
  const last = await graphResponse(root, 'layer-0', 'GET', 'bytes=4-4');
  expect([...(await last.bytes())]).toEqual([11]);
  const largest = await graphResponse(root, 'pages', 'GET', 'bytes=1-1048576');
  expect(largest.status).toBe(206);
  expect((await largest.bytes()).length).toBe(2 ** 20);
});

test('no whole layers, oversized reads, mutations or unindexed files', async () => {
  for (const [name, range] of [
    ['layer-0', ''],
    ['layer-0', 'bytes=1-'],
    ['layer-0', 'bytes=0-5'],
    ['layer-0', 'bytes=0-1,2-3'],
    ['layer-0', 'bytes=2-1'],
    ['pages', 'bytes=0-1048576'],
  ] as const) {
    const response = await fetch(new URL(name, base), { headers: range ? { Range: range } : {} });
    expect(response.status).toBe(416);
    expect((await response.arrayBuffer()).byteLength).toBe(0);
  }
  for (const name of [
    'complete',
    'layer-0.partial',
    'pages.partial',
    'layer-x',
    'layer-8',
    '..%2Fcomplete',
  ]) {
    const response = await fetch(new URL(name, base), { headers: { Range: 'bytes=0-3' } });
    expect(response.status).toBe(404);
  }
  expect((await fetch(new URL('index.json', base), { method: 'POST' })).status).toBe(405);
});
