import { expect, test, vi } from 'bun:test';
import { Archive, openArchive, physicalKey, vertex, type ReadBytes } from '../src/engine/archive';
import { GRAPH_READ_BYTES, KEY_BYTES, PAGE_ENTRY, PAGE_ROWS } from '../src/engine/archive-format';
import { initState } from '../src/engine/board';
import * as familyCodec from '../src/engine/family';
import { classAfter, cycle, partition, projectPartition } from '../src/engine/network';
import { FULL_BAG, PIECES } from '../src/engine/pieces';
import { RETURN_TO_EMPTY } from './fixture';
import { browserGlobals } from './globals';
import { first, singlePosition } from './graph-fixture';

const { sha256Hex } = familyCodec;

test('a graph record has one reply per draw and a full physical identity', () => {
  const start = vertex(first);
  expect(start.state).toEqual(initState());
  expect(start.edges.map((e) => e.piece)).toEqual([...PIECES]);
  expect(physicalKey(start.state)).toBe(127n << 120n);
  expect(physicalKey({ ...start.state, remaining: 0 })).toBe(physicalKey(start.state));
  const wrong = first.slice();
  wrong[16] = 9;
  expect(() => vertex(wrong)).toThrow('Incorrect move');
  expect(() => vertex(first.slice(0, -1))).toThrow();
  expect(() => vertex(new Uint8Array(20))).toThrow();
  const b = initState();
  b.board[0] = 4096;
  expect(physicalKey(b)).toBeUndefined();
  for (const remaining of [-1, 128, 1.1, 2 ** 32]) {
    expect(physicalKey({ ...initState(), remaining })).toBeUndefined();
  }
});

test('the last column stays separate from the bag and its final reply', () => {
  // A native layer-13 row. The O fills the gap, clears two rows and ends the bag.
  const row = Uint8Array.fromHex('7ff0030ff0000ff0000d000003f00f0107');
  const { state, edges } = vertex(row);
  expect([...state.board]).toEqual([127, 63, 15, 15, 15, 15, 13, 0, 3, 255]);
  expect(state.remaining).toBe(1);
  expect(physicalKey(state)).toBe(0x010ff00300000d00f00f00f00f03f07fn);
  expect(edges).toHaveLength(1);
  expect(edges[0]).toMatchObject({ piece: 'O', move: { rotation: 0, column: 7 }, lines: 2 });
  expect(edges[0]!.after.remaining).toBe(0);
  expect([...edges[0]!.after.board]).toEqual([31, 15, 3, 3, 3, 3, 1, 0, 3, 63]);
});

test('a single global position skips empty bags and rejects invalid ranks before any read', async () => {
  const { manifest, pages } = singlePosition();
  const read = vi.fn<ReadBytes>(async (name) => (name === 'pages' ? pages : first));
  const archive = new Archive(manifest, read);
  for (const rank of [-1, NaN, 0.5, 1, 2 ** 32])
    await expect(archive.atRank(rank)).rejects.toThrow('outside graph');
  await expect(archive.atRank(0, AbortSignal.abort())).rejects.toHaveProperty('name', 'AbortError');
  expect(read).not.toHaveBeenCalled();
  const signal = new AbortController().signal;
  const only = await archive.atRank(0, signal);
  expect(only).toMatchObject({ group: 126, index: 0, state: initState() });
  expect(read).toHaveBeenCalledTimes(2);
  expect(read.mock.calls.every((call) => call[3].signal === signal)).toBe(true);
});

test('the index rejects truncation, missing states and mismatched content', async () => {
  const { manifest, pages } = singlePosition();
  const read: ReadBytes = async (name) => (name === 'pages' ? pages : first);
  const archive = new Archive(manifest, read);
  expect(await archive.find(initState())).toEqual(await archive.at(126, 0));
  const absent = initState();
  absent.board[0] = 1023;
  expect(await archive.find(absent)).toBeUndefined();
  expect(() => new Archive({ ...manifest, nodes: 2 }, read)).toThrow('counts');
  expect(() => new Archive({ ...manifest, runs: [[126, 0, 0, 30000000, 0]] }, read)).toThrow(
    'range',
  );
  expect(() => new Archive({ ...manifest, complete: true }, read)).toThrow('counts');
  expect(() => new Archive({ ...manifest, family: '' }, read)).toThrow('directory');
  for (const partition of [-1, 253, 635]) {
    expect(() => new Archive({ ...manifest, runs: [[partition, 0, 0, 1, 0]] }, read)).toThrow(
      'range',
    );
  }
  await expect(archive.at(126, -1)).rejects.toThrow('outside graph');
  for (const damaged of ['pages', 'layer-0']) {
    const bad = new Archive(manifest, async (...args) => {
      const data = (await read(...args)).slice();
      if (args[0] === damaged) data[0] = data[0]! ^ 1;
      return data;
    });
    await expect(bad.find(initState())).rejects.toThrow('Incorrect graph page');
  }
});

test.each([2, PAGE_ROWS + 1])(
  'a reused digest cannot change the expected length of a run with %i rows',
  async (count) => {
    const { manifest, pages } = singlePosition();
    // Reuse the root directory for a later run in the same group. Two rows
    // give a longer data page. More than one page also needs a longer directory.
    for (let depth = 1; depth <= RETURN_TO_EMPTY.length; depth++) {
      const mask = FULL_BAG >> (depth % PIECES.length);
      const group = partition(mask - 1, classAfter(depth));
      const rows = depth === RETURN_TO_EMPTY.length ? count : 1;
      manifest.runs.push([group, depth, 0, rows, depth]);
      manifest.hashes.push(manifest.hashes[0]!);
      manifest.nodes += rows;
      manifest.edges += rows * cycle[group]!.edges.length;
    }
    const group = projectPartition(initState());
    for (const warm of [false, true]) {
      const read = vi.fn<ReadBytes>(async (name) => (name === 'pages' ? pages : first));
      const archive = new Archive(manifest, read);
      if (warm) expect((await archive.at(group, 0)).id).toBe('3Z');
      await expect(archive.at(group, 1)).rejects.toThrow('Incorrect graph page');
      if (warm) {
        expect((await archive.at(group, 0)).id).toBe('3Z');
        expect(read).toHaveBeenCalledTimes(2);
        expect(archive.cachedBytes).toBe(pages.length + first.length);
      }
    }
  },
);

test('a valid page digest cannot excuse a board with the wrong residue for its layer', async () => {
  const { manifest, pages } = singlePosition();
  const wrong = first.slice();
  wrong[0] = 3;
  pages.set(wrong.subarray(0, 16));
  pages.set(Uint8Array.fromHex(sha256Hex(wrong)), 16);
  manifest.hashes[0] = sha256Hex(pages);
  const archive = new Archive(manifest, async (name) => (name === 'pages' ? pages : wrong));
  await expect(archive.at(126, 0)).rejects.toThrow('Mismatched Atlas position');
});

function twoPageRun() {
  const { manifest } = singlePosition();
  // Each page starts with a depth-one J landing. The rest is padding for offset tests.
  const row = Uint8Array.fromHex('0310000100000000000000000000003f00091a2b4d5e');
  expect(vertex(row).state).toEqual(vertex(first).edges.find((edge) => edge.piece === 'J')!.after);
  const table = new Uint8Array(2 * PAGE_ENTRY);
  const full = new Uint8Array(row.length * PAGE_ROWS);
  full.set(Uint8Array.fromHex('0740000000000000000000000000003f00091a2b4d5e'));
  table.set(full.subarray(0, KEY_BYTES));
  table.set(Uint8Array.fromHex(sha256Hex(full)), KEY_BYTES);
  table.set(row.subarray(0, KEY_BYTES), PAGE_ENTRY);
  table.set(Uint8Array.fromHex(sha256Hex(row)), PAGE_ENTRY + KEY_BYTES);
  const group = partition(row[KEY_BYTES - 1]! - 1, classAfter(1));
  const count = PAGE_ROWS + 1;
  manifest.runs.push([group, 1, 0, count, 1]);
  manifest.hashes.push(sha256Hex(table));
  manifest.nodes += count;
  manifest.edges += count * cycle[group]!.edges.length;
  return { manifest, group, table, full, row };
}

test('a short final page is addressed relative to its run and can be reused', async () => {
  const { manifest, group, table, row } = twoPageRun();
  const read = vi.fn<ReadBytes>(async (name) => (name === 'pages' ? table : row));
  const archive = new Archive(manifest, read);
  using hash = vi.spyOn(familyCodec, 'sha256Hex');
  const last = await archive.at(group, PAGE_ROWS);
  expect(last.index).toBe(PAGE_ROWS);
  expect(await archive.find(last.state)).toEqual(last);
  expect(hash).toHaveBeenCalledTimes(2); // One directory, one page, no rehashing on reuse.
  expect(read.mock.calls.map(([file, offset, size]) => [file, offset, size])).toEqual([
    ['pages', PAGE_ENTRY, table.length],
    ['layer-1', row.length * PAGE_ROWS, row.length],
  ]);
});

test('a verified replacement restores normal caching for other pages in the bundle', async () => {
  const { manifest, group, table, full, row } = twoPageRun();
  const read = vi
    .fn<ReadBytes>()
    .mockResolvedValueOnce(table)
    .mockResolvedValueOnce(new Uint8Array(row.length))
    .mockResolvedValueOnce(row)
    .mockResolvedValueOnce(full);
  const archive = new Archive({ ...manifest, storage: 'gzip-bundles' }, read);
  await expect(archive.at(group, PAGE_ROWS)).rejects.toThrow('Incorrect graph page');
  expect((await archive.at(group, PAGE_ROWS)).index).toBe(PAGE_ROWS);
  expect((await archive.at(group, 0)).index).toBe(0);
  const bundle = read.mock.calls[1]![0];
  expect(read.mock.calls.slice(1).map(([name, , , , cache]) => [name, cache])).toEqual([
    [bundle, 'default'],
    [bundle, 'reload'],
    [bundle, 'default'],
  ]);
});

test('ID lookup ignores unencodable and impossible boards without reading any graph pages', async () => {
  const read = vi.fn<ReadBytes>();
  const archive = new Archive(singlePosition().manifest, read);
  const { board } = initState();
  board.fill(1);
  expect(await archive.find({ board, remaining: FULL_BAG })).toBeUndefined();
  board.fill(0);
  board[0] = 3 << 15;
  expect(await archive.find({ board, remaining: FULL_BAG })).toBeUndefined();
  board[0] = 1;
  await expect(archive.find({ board, remaining: 1 })).resolves.toBeUndefined();
  expect(await archive.find({ board, remaining: FULL_BAG })).toBeUndefined();
  expect(read).not.toHaveBeenCalled();
});

test('standalone play requires a local file or an explicit no-index response', async () => {
  const request = vi.fn();
  using _browser = browserGlobals({ location: new URL('file:///index.html'), fetch: request });
  const signal = new AbortController().signal;
  expect(await openArchive(signal)).toBeUndefined();
  expect(request).not.toHaveBeenCalled();

  location.href = 'https://example.test/';
  request.mockResolvedValueOnce(new Response(null, { status: 204 }));
  expect(await openArchive(signal)).toBeUndefined();
  request.mockResolvedValueOnce(new Response(null, { status: 404 }));
  await expect(openArchive(signal)).rejects.toThrow('Atlas directory unavailable');
});

test('a null manifest or run fails before the browser requests a page', async () => {
  const { manifest } = singlePosition();
  const request = vi.fn();
  using _browser = browserGlobals({
    location: new URL('https://example.test/'),
    fetch: request,
  });
  const signal = new AbortController().signal;
  request.mockResolvedValueOnce(Response.json(null));
  await expect(openArchive(signal)).rejects.toThrow('Incorrect Atlas directory');
  request.mockResolvedValueOnce(Response.json({ ...manifest, runs: [null] }));
  await expect(openArchive(signal)).rejects.toThrow('Invalid Atlas range');
  expect(request).toHaveBeenCalledTimes(2);
});

test('packed lookups reject unknown formats, missing files and invalid graph data', async () => {
  const { manifest, pages } = singlePosition();
  const request = vi.fn();
  using _browser = browserGlobals({
    location: new URL('https://example.test/'),
    fetch: request,
  });
  const signal = new AbortController().signal;
  request.mockResolvedValueOnce(Response.json({ ...manifest, storage: 'raw-gzip' }));
  await expect(openArchive(signal)).rejects.toThrow('Incorrect Atlas directory');
  request.mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }));
  const archive = (await openArchive(signal))!;
  request.mockResolvedValueOnce(new Response(pages));
  request.mockResolvedValueOnce(new Response(null, { status: 404 }));
  await expect(archive.find(initState())).rejects.toThrow('Missing static graph file');
  const [url, options] = request.mock.calls[1]!;
  expect(url.href).toBe('https://example.test/atlas/index.json');
  expect(options.cache).toBe('no-cache');
  expect(request.mock.calls.slice(2).map(([, init]) => init.cache)).toEqual(['default', 'default']);
  request.mockResolvedValueOnce(new Response('not gzip'));
  await expect(archive.find(initState())).rejects.toThrow('Invalid graph bundle');
  expect(request.mock.calls.at(-1)![1].cache).toBe('default'); // 404 did not corrupt the file.
  const corrupt = new Uint8Array(first);
  corrupt[0] = 1;
  request.mockResolvedValueOnce(new Response(Bun.gzipSync(corrupt)));
  await expect(archive.find(initState())).rejects.toThrow('Incorrect graph page');
  request.mockResolvedValueOnce(new Response(Bun.gzipSync(first)));
  expect((await archive.find(initState()))?.id).toBe('3Z');
  expect(archive.cachedBytes).toBe(first.length + pages.length);
});

test('oversized directories and bundles are discarded and bypass the HTTP cache on Retry', async () => {
  const { manifest, pages } = singlePosition();
  const request = vi.fn();
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch: request });
  // Use valid gzip streams so a decoder error cannot mask either size check.
  const oversized = new Uint8Array(GRAPH_READ_BYTES + 1);
  oversized.set(first);
  const overWire = Bun.gzipSync(oversized.subarray(0, GRAPH_READ_BYTES), { level: 0 });
  const overDecoded = Bun.gzipSync(oversized);
  expect(overWire.byteLength).toBeGreaterThan(GRAPH_READ_BYTES);
  expect(overDecoded.byteLength).toBeLessThan(GRAPH_READ_BYTES);
  // At the exact transfer limit a truncated stream reaches the gzip decoder.
  // At the exact decoded limit a valid stream still yields the requested page.
  request.mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }));
  const boundary = (await openArchive(new AbortController().signal))!;
  request.mockResolvedValueOnce(new Response(pages));
  request.mockResolvedValueOnce(new Response(overWire.subarray(0, GRAPH_READ_BYTES)));
  await expect(boundary.find(initState())).rejects.toThrow('Invalid graph bundle');
  request.mockResolvedValueOnce(new Response(Bun.gzipSync(oversized.subarray(0, GRAPH_READ_BYTES))));
  expect((await boundary.find(initState()))?.id).toBe('3Z');

  const overDirectory = new Uint8Array(pages.length + 1);
  for (const bytes of [overDirectory, overWire, overDecoded]) {
    const directory = bytes === overDirectory;
    request.mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }));
    const archive = (await openArchive(new AbortController().signal))!;
    if (!directory) request.mockResolvedValueOnce(new Response(pages));
    request.mockResolvedValueOnce(new Response(bytes));
    await expect(archive.find(initState())).rejects.toThrow('Oversized graph response');
    expect(archive.cachedBytes).toBe(directory ? 0 : pages.length);
    const attempts = request.mock.calls.length;
    if (directory) request.mockResolvedValueOnce(new Response(pages));
    request.mockResolvedValueOnce(new Response(Bun.gzipSync(first)));
    expect((await archive.find(initState()))?.id).toBe('3Z');
    expect(request.mock.calls[attempts]![1].cache).toBe('reload');
    expect(request.mock.calls[attempts]![0].href).toBe(request.mock.calls[attempts - 1]![0].href);
  }
});

test('cancellation wins over a late decompression error and discards the bundle', async () => {
  const { manifest, pages } = singlePosition();
  const selection = new AbortController();
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }))
    .mockResolvedValueOnce(new Response(pages))
    .mockImplementationOnce(() => {
      selection.abort();
      return new Response('bad gzip');
    });
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch: request });
  const archive = (await openArchive(new AbortController().signal))!;
  await expect(archive.find(initState(), selection.signal)).rejects.toHaveProperty(
    'name',
    'AbortError',
  );
  expect(archive.cachedBytes).toBe(pages.length);
  expect(request).toHaveBeenCalledTimes(3);
});

test('manual Retry reloads only the damaged file, even if its HTTP response was immutable', async () => {
  const { manifest, pages } = singlePosition();
  const request = vi.fn(async (url: URL, options: RequestInit) => {
    if (url.pathname.endsWith('/index.json'))
      return Response.json({ ...manifest, storage: 'gzip-bundles' });
    if (url.pathname.includes('/pages-')) return new Response(pages);
    // A normal fetch keeps returning the bad HTTP cache entry.
    return new Response(options.cache === 'reload' ? Bun.gzipSync(first) : 'corrupt');
  });
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch: request });
  const archive = (await openArchive(new AbortController().signal))!;
  await expect(archive.find(initState())).rejects.toThrow('Invalid graph bundle');
  expect((await archive.find(initState()))?.id).toBe('3Z');
  expect((await archive.find(initState()))?.id).toBe('3Z');
  expect(request.mock.calls.map(([, options]) => options.cache)).toEqual([
    'no-cache',
    'default',
    'default',
    'reload',
  ]);
});

test('the reader bounds streamed manifests and refuses incorrect byte ranges', async () => {
  const { manifest, pages } = singlePosition();
  const request = vi.fn();
  const stream = (bytes: Uint8Array, status = 200, span?: string) =>
    new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(bytes.subarray(0, 12));
          controller.enqueue(bytes.subarray(12));
          controller.close();
        },
      }),
      {
        status,
        headers: span ? { 'Content-Range': span } : { 'Content-Type': 'application/json' },
      },
    );
  using _browser = browserGlobals({
    location: new URL('https://example.test/demo/'),
    fetch: request,
  });
  const signal = new AbortController().signal;
  request.mockResolvedValueOnce(stream(new Uint8Array(2 ** 20 + 1)));
  await expect(openArchive(signal)).rejects.toThrow('Oversized graph response');
  request.mockResolvedValueOnce(stream(new TextEncoder().encode(JSON.stringify(manifest))));
  const archive = (await openArchive(signal))!;
  const span = 'bytes 0-47/48';
  request.mockResolvedValueOnce(stream(pages, 200, span));
  await expect(archive.find(initState())).rejects.toThrow('byte ranges');
  request.mockResolvedValueOnce(stream(pages, 206, 'bytes 1-48/49'));
  await expect(archive.find(initState())).rejects.toThrow('byte ranges');
  request.mockResolvedValueOnce(stream(new Uint8Array(49), 206, span));
  await expect(archive.find(initState())).rejects.toThrow('Oversized graph response');
  request.mockResolvedValueOnce(stream(pages.subarray(1), 206, span));
  await expect(archive.find(initState())).rejects.toThrow('Short graph response');
  request.mockResolvedValueOnce(stream(pages, 206, span));
  request.mockResolvedValueOnce(stream(first, 206, 'bytes 0-22/23'));
  expect((await archive.find(initState()))?.id).toBe(vertex(first).id);
});
