import { expect, test, vi } from 'bun:test';
import { first, singlePosition } from './graph-fixture';
import { browserGlobals } from './globals';
import { graphRoot } from '../server/graph/source';
import { Archive, openArchive, physicalKey, vertex, type ReadBytes } from '../src/engine/archive';
import { GRAPH_READ_BYTES, KEY_BYTES, PAGE_ENTRY, PAGE_ROWS } from '../src/engine/archive-format';
import { cellCount, initState } from '../src/engine/board';
import { stateFromId, stateId } from '../src/engine/state-id';
import * as familyCodec from '../src/engine/family';
import {
  classAfter,
  classOf,
  cycle,
  partition,
  PARTITIONS,
  projectPartition,
} from '../src/engine/network';
import { FULL_BAG, PIECES, rustDegrees } from '../src/engine/pieces';
import { reply } from '../src/engine/player';
import { RETURN_TO_EMPTY, loadGame, readGaps } from './fixture';

const { Family, sha256Hex } = familyCodec;
const root = graphRoot();
const directory = Bun.file(root + '/index.json');
const manifest = (await directory.exists()) ? await directory.json() : undefined;
const disk = test.skipIf(!manifest);
const firstBag = test.skipIf(!manifest?.runs.some((r: number[]) => r[1] === 7));

async function file(name: string, offset: number, length: number) {
  const bytes = await Bun.file(`${root}/${name}`)
    .slice(offset, offset + length)
    .bytes();
  if (bytes.length !== length) throw new Error('short read');
  return bytes;
}

function index(read: ReadBytes = file) {
  return new Archive(manifest, read);
}

disk(
  'class counts cover every indexed move and first ordinals open the right class',
  async () => {
    const archive = index();
    let positions = 0,
      moves = 0;
    for (const { id, edges } of cycle) {
      const { count, runs } = archive.groups[id]!;
      if (!count) {
        expect(archive.complete).toBe(false);
        continue;
      }
      expect(runs[0]!.offset).toBe(0);
      await expect(archive.at(id, count)).rejects.toThrow('outside graph');
      expect(count).toBe(runs.reduce((sum, run) => sum + run.count, 0));
      expect(projectPartition((await archive.at(id, 0)).state)).toBe(id);
      positions += count;
      moves += count * edges.length;
    }
    expect([positions, moves]).toEqual([manifest.nodes, manifest.edges]);
  },
  30_000,
);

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

disk(
  'every bag and cell class contributes its exact number of global ranks with no gaps',
  async () => {
    const archive = index();
    let offset = 0;
    for (const group of archive.groups) {
      if (!group.count) continue;
      for (const local of [0, Math.floor(group.count / 2), group.count - 1]) {
        const node = await archive.atRank(offset + local);
        expect(node.group).toBe(group.id);
        expect(node.index).toBe(local);
        expect(projectPartition(node.state)).toBe(group.id);
      }
      offset += group.count;
    }
    expect(offset).toBe(archive.nodes);
    await expect(archive.atRank(offset)).rejects.toThrow('outside graph');
  },
  30_000,
);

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

firstBag('State IDs distinguish the same occupied cells in two bag nodes', async () => {
  const archive = index();
  const a = await archive.at(partition(61, 8), 0);
  const b = await archive.at(partition(90, 8), 0);
  expect(a.id).toBe('V9Y');
  expect(b.state.board).toEqual(a.state.board);
  expect(b.id).toBe('VAV');
  expect(stateId(a.state)).not.toBe(stateId(b.state));
  expect(a.state.remaining).toBe(62);
  expect(b.state.remaining).toBe(91);
  expect((await archive.find(stateFromId(a.id)!))?.group).toBe(partition(61, 8));
  expect((await archive.find(stateFromId(b.id)!))?.group).toBe(partition(90, 8));
});

test.skipIf(!manifest?.complete)(
  'each network dot has its own consecutive ordinals across compatible depths',
  () => {
    const archive = index();
    expect(archive.groups).toHaveLength(PARTITIONS);
    for (const group of archive.groups) {
      let next = 0;
      for (const run of group.runs) {
        expect(run.offset).toBe(next);
        expect(classAfter(run.depth)).toBe(classOf(group.id));
        next += run.count;
      }
      expect(next).toBe(group.count);
    }
    const refills = archive.groups[projectPartition(initState())]!;
    expect(refills.runs.slice(0, 2).map((r) => r.depth)).toEqual([0, 35]);
    expect(refills.count).toBe(210005);
    expect(archive.groups.reduce((sum, g) => sum + g.count, 0)).toBe(archive.nodes);
    expect(archive.groups.reduce((sum, g) => sum + g.count * cycle[g.id]!.edges.length, 0)).toBe(
      archive.edges,
    );
  },
);

test.skipIf(!manifest?.complete)(
  'a lookup skips all incompatible residues before reading pages',
  async () => {
    const target = await index().at(partition(126, 8), 0);
    expect(target.depth).toBe(7);
    const files: string[] = [];
    const archive = index(async (name, offset, size) => {
      files.push(name);
      return file(name, offset, size);
    });
    expect(await archive.find(target.state)).toEqual(target);
    expect(files).toEqual(['pages', 'layer-7']);
  },
);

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

firstBag(
  'all first-bag vertices have the same policy choices and exact destinations in the index',
  async () => {
    const family = Family.decode(readGaps());
    const archive = index();
    let frontier = new Map([[physicalKey(initState())!, initState()]]);
    let nodes = 0;
    let moves = 0;
    for (let i = 0; i < 7; i++) {
      const next = new Map<bigint, ReturnType<typeof initState>>();
      for (const state of frontier.values()) {
        const node = await archive.find(state);
        if (!node || node.depth !== i) throw new Error('unindexed board');
        expect(node.edges.length).toBe(7 - i);
        nodes++;
        for (const edge of node.edges) {
          const live = reply(state, edge.piece, family);
          if (
            live.to !== edge.to ||
            live.move.column !== edge.move.column ||
            live.move.rotation !== edge.move.rotation
          )
            throw new Error('incorrect arc');
          moves++;
          const key = physicalKey(edge.after);
          if (key === undefined) throw new Error('unrepresentable successor');
          next.set(key, edge.after);
        }
      }
      frontier = next;
    }
    expect([nodes, moves, frontier.size]).toEqual([4069, 7616, 876]);
    for (const state of frontier.values()) {
      const match = await archive.find(state);
      expect(match?.state.remaining).toBe(FULL_BAG);
      expect(match?.depth).toBe(7);
    }
  },
  120_000,
);

disk(
  'rank and lookup agree at page and depth boundaries',
  async () => {
    const archive = index();
    for (const group of archive.groups) {
      for (const run of group.runs) {
        for (const k of new Set([0, run.count - 1, 1023, 1024])) {
          if (k >= run.count) continue;
          const position = await archive.at(group.id, run.offset + k);
          const found = await archive.find(position.state);
          if (found?.index !== position.index || found?.id !== position.id)
            throw new Error('lookup mismatch');
          expect(projectPartition(position.state)).toBe(group.id);
          expect(cellCount(position.state.board) % 10).toBe(classOf(group.id));
          expect(archive.cachedBytes).toBeLessThanOrEqual(1 << 20);
        }
      }
    }
  },
  180_000,
);

disk(
  'the indexed game agrees with native moves, clears and masks',
  async () => {
    const archive = index();
    const moves = loadGame();
    const limit = archive.complete
      ? moves.length
      : Math.max(...archive.groups.flatMap((g) => g.runs.map((r) => r.depth))) + 1;
    let state = initState();
    for (const row of moves.slice(0, limit)) {
      const node = await archive.find(state);
      const edge = node?.edges.find((e) => e.piece === row.piece);
      if (!edge) throw new Error('missing reply');
      expect([
        rustDegrees(edge.piece, edge.move.rotation),
        edge.move.column,
        edge.lines,
        edge.after.remaining,
      ]).toEqual([row.degrees, row.column, row.lines, row.remaining]);
      expect([...edge.after.board]).toEqual(row.columns);
      state = edge.after;
    }
  },
  180_000,
);

disk(
  'every indexed group and depth has a sample with the same colored exits as the player',
  async () => {
    const family = Family.decode(readGaps());
    const archive = index();
    const last = Math.max(...archive.groups.flatMap((g) => g.runs.map((r) => r.depth)));
    for (const group of archive.groups) {
      for (const run of group.runs) {
        const root = await archive.at(group.id, run.offset + Math.floor(run.count / 2));
        const arcs = cycle[group.id]!.edges;
        // The on-disk catalog has Rust enum order, controls use letter order.
        expect(root.edges.map((e) => e.piece).sort()).toEqual(arcs.map((e) => e.piece));
        for (const edge of root.edges) {
          const live = reply(root.state, edge.piece, family);
          expect(live.move).toEqual(edge.move);
          expect(live.to).toBe(edge.to);
          expect(projectPartition(edge.after)).toBe(arcs.find((a) => a.piece === edge.piece)!.to);
          if (archive.complete || run.depth < last) {
            const next = await archive.find(edge.after);
            expect(next?.id).toBe(edge.to);
            expect(next!.depth).toBeLessThanOrEqual(run.depth + 1);
          }
        }
      }
    }
  },
  180_000,
);

test.skipIf(!manifest?.runs.some((r: number[]) => r[1] === RETURN_TO_EMPTY.length - 1))(
  'the last O rejoins the original indexed node after five bags',
  async () => {
    const archive = index();
    const family = Family.decode(readGaps());
    const root = (await archive.find(initState()))!;
    let current = root;
    for (const [depth, piece] of RETURN_TO_EMPTY.entries()) {
      expect(current.depth).toBe(depth);
      const edge = current.edges.find((e) => e.piece === piece)!;
      const live = reply(current.state, edge.piece, family);
      expect(live.move).toEqual(edge.move);
      expect(live.to).toBe(edge.to);
      if (depth + 1 === RETURN_TO_EMPTY.length) expect(edge.lines).toBe(2);
      current = (await archive.find(edge.after))!;
    }
    expect(current).toEqual(root);
  },
);
