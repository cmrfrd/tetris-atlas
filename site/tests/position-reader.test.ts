import { expect, test, vi } from 'bun:test';
import { Archive, openArchive, type ReadBytes } from '../src/engine/archive';
import { initState } from '../src/engine/board';
import { first as root, singlePosition } from './graph-fixture';
import { browserGlobals } from './globals';
import { PositionReader } from '../src/engine/position-reader';

const { manifest, pages: directory } = singlePosition();
const address = { group: 126, index: 0 };

function fixture() {
  const read = vi.fn<ReadBytes>(async (name) => (name === 'pages' ? directory : root));
  const archive = new Archive(manifest, read);
  return { read, archive, reader: new PositionReader(archive) };
}

test('identical post-clear boards share one read across a worker copy and bag refill', async () => {
  const { read, reader, archive } = fixture();
  const gate = Promise.withResolvers<Uint8Array>();
  read.mockReturnValueOnce(gate.promise);
  reader.prefetch({ ...initState(), remaining: 0 });
  reader.prefetch(initState());
  const result = reader.open(initState(), new AbortController().signal);
  reader.cancel();
  expect(read).toHaveBeenCalledTimes(1);
  expect(read.mock.calls[0]![3].signal?.aborted).toBe(false);
  gate.resolve(directory);
  expect((await result)?.id).toBe('3Z');
  expect(read).toHaveBeenCalledTimes(2);
  expect(archive.cachedBytes).toBe(directory.length + root.length);
});

test('an old board, another bag or another ordinal cannot supply a new selection', async () => {
  const differentBoard = initState();
  differentBoard.board[0] = 1;
  for (const target of [differentBoard, { ...initState(), remaining: 1 }]) {
    const { read, reader } = fixture();
    reader.prefetch(initState());
    expect(await reader.open(target, new AbortController().signal)).toBeUndefined();
    expect(read.mock.calls[0]![3].signal?.aborted).toBe(true);
  }
  const { read, reader } = fixture();
  reader.prefetch(address);
  await expect(reader.open({ ...address, index: 1 }, new AbortController().signal)).rejects.toThrow(
    'outside graph',
  );
  expect(read.mock.calls[0]![3].signal?.aborted).toBe(true);
});

test('a late cancelled response cannot populate the cache or displace a newer preview', async () => {
  const { read, reader, archive } = fixture();
  const old = Promise.withResolvers<Uint8Array>();
  const current = Promise.withResolvers<Uint8Array>();
  read.mockReturnValueOnce(old.promise).mockReturnValueOnce(current.promise);
  const obsolete = reader.prefetch(initState());
  reader.prefetch(address);
  expect(read.mock.calls[0]![3].signal?.aborted).toBe(true);
  old.resolve(directory);
  await obsolete;
  expect(archive.cachedBytes).toBe(0);
  const selection = reader.open({ ...address }, new AbortController().signal);
  current.resolve(directory);
  expect((await selection)?.id).toBe('3Z');
  expect(read).toHaveBeenCalledTimes(3);
});

test('a cancelled selection stops its adopted read without fallback or cache insertion', async () => {
  const { read, reader, archive } = fixture();
  const gate = Promise.withResolvers<Uint8Array>();
  read.mockReturnValueOnce(gate.promise);
  const selection = new AbortController();
  reader.prefetch(address);
  const result = reader.open(address, selection.signal);
  selection.abort();
  expect(read.mock.calls[0]![3].signal?.aborted).toBe(true);
  gate.resolve(directory);
  await expect(result).rejects.toHaveProperty('name', 'AbortError');
  expect(read).toHaveBeenCalledTimes(1);
  expect(archive.cachedBytes).toBe(0);
});

test('a corrupt prefetch falls back to an independently verified foreground read', async () => {
  const { read, reader } = fixture();
  read.mockResolvedValueOnce(new Uint8Array(directory.length));
  reader.prefetch(address);
  const node = await reader.open(address, new AbortController().signal);
  expect(node?.id).toBe('3Z');
  expect(read.mock.calls.map(([name]) => name)).toEqual(['pages', 'pages', 'layer-0']);
});

test('a failed warmup stays silent but a repeated failure reaches the normal retry UI', async () => {
  const { read, reader } = fixture();
  read
    .mockRejectedValueOnce(new Error('prefetch failed'))
    .mockRejectedValueOnce(new Error('unavailable'));
  await reader.prefetch(address);
  await expect(reader.open(address, new AbortController().signal)).rejects.toThrow('unavailable');
  expect((await reader.open(address, new AbortController().signal))?.id).toBe('3Z');
});

test('a click does not restart an adopted read on a non-retryable error', async () => {
  const { read, reader } = fixture();
  read.mockRejectedValueOnce(new Error('Missing static graph file'));
  const hover = reader.prefetch(address);
  await expect(reader.open(address, new AbortController().signal)).rejects.toThrow('Missing');
  expect(await hover).toBeUndefined();
  expect(read).toHaveBeenCalledTimes(1);
});

test.each([false, true])('one gateway retry per selection, adopted preview = %s', async (adopt) => {
  const request = vi.fn();
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch: request });
  request.mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }));
  const signal = new AbortController().signal;
  const archive = (await openArchive(signal))!;
  const reader = new PositionReader(archive);
  request
    .mockResolvedValueOnce(new Response(null, { status: 502 }))
    .mockResolvedValueOnce(new Response(directory))
    .mockResolvedValueOnce(new Response(null, { status: 504 }))
    .mockImplementation(() => new Response(Bun.gzipSync(root)));
  if (adopt) void reader.prefetch(address);
  await expect(reader.open(address, signal)).rejects.toThrow('Missing static graph file');
  expect(request).toHaveBeenCalledTimes(4); // Manifest, directory twice, bundle once.
  expect(archive.cachedBytes).toBe(directory.length);
  expect((await reader.open(address, signal))?.id).toBe('3Z');
  expect(request).toHaveBeenCalledTimes(5);
});

test('a preview, directory, corrupt bundle and its replacement share one deadline', async () => {
  const request = vi.fn();
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch: request });
  request.mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }));
  const signal = new AbortController().signal;
  const archive = (await openArchive(signal))!;
  const reader = new PositionReader(archive);
  request
    .mockResolvedValueOnce(new Response(directory))
    .mockResolvedValueOnce(new Response(Bun.gzipSync(new Uint8Array(root.length))))
    .mockResolvedValueOnce(new Response(Bun.gzipSync(root)));
  void reader.prefetch(initState());
  expect((await reader.open(initState(), signal))?.id).toBe('3Z');
  const signals = request.mock.calls.map(([, options]) => options.signal);
  expect(signals).toHaveLength(4);
  expect(signals[1]).not.toBe(signals[0]);
  expect(signals[2]).toBe(signals[1]);
  expect(signals[3]).toBe(signals[1]);
  expect(request.mock.calls[3]![1].cache).toBe('reload');
});

test('a late bundle cannot extend the directory deadline or populate the cache', async () => {
  const request = vi.fn();
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch: request });
  request.mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }));
  const signal = new AbortController().signal;
  const archive = (await openArchive(signal))!;
  const first = new AbortController();
  const timeout = vi.spyOn(AbortSignal, 'timeout').mockImplementationOnce(() => first.signal);
  try {
    request
      .mockResolvedValueOnce(new Response(directory))
      .mockImplementationOnce(() => {
        // The directory succeeded. Simulate a response arriving after its deadline.
        first.abort(new DOMException('Deadline exceeded', 'TimeoutError'));
        return new Response(Bun.gzipSync(root));
      })
      .mockResolvedValueOnce(new Response(Bun.gzipSync(root)));
    await expect(archive.atRank(0, signal)).rejects.toHaveProperty('name', 'TimeoutError');
    expect(timeout.mock.calls).toEqual([[8_000]]);
    expect(archive.cachedBytes).toBe(directory.length);
    expect((await archive.atRank(0, signal)).id).toBe('3Z');
    expect(timeout).toHaveBeenCalledTimes(2);
    expect(request).toHaveBeenCalledTimes(4);
  } finally {
    timeout.mockRestore();
  }
});

test('gateway recovery leaves no retry for a corrupt adopted bundle', async () => {
  const request = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ ...manifest, storage: 'gzip-bundles' }))
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockResolvedValueOnce(new Response(directory))
    .mockResolvedValueOnce(new Response('bad gzip'))
    .mockImplementation(() => new Response(Bun.gzipSync(root)));
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch: request });
  const signal = new AbortController().signal;
  const archive = (await openArchive(signal))!;
  const reader = new PositionReader(archive);
  void reader.prefetch(address);
  await expect(reader.open(address, signal)).rejects.toThrow('Invalid graph bundle');
  expect(request).toHaveBeenCalledTimes(4);
  expect(archive.cachedBytes).toBe(directory.length);
  expect((await reader.open(address, signal))?.id).toBe('3Z');
});

test('cancelling during corruption recovery also cancels the replacement read', async () => {
  const { read, archive, reader } = fixture();
  const selection = new AbortController();
  read.mockResolvedValueOnce(new Uint8Array(directory.length)).mockImplementationOnce(async () => {
    selection.abort();
    return directory;
  });
  void reader.prefetch(address);
  await expect(reader.open(address, selection.signal)).rejects.toHaveProperty('name', 'AbortError');
  expect(read).toHaveBeenCalledTimes(2);
  expect(archive.cachedBytes).toBe(0);
});

test('an adopted timeout uses one deadline and a later retry can still succeed', async () => {
  const { read, reader } = fixture();
  const gate = Promise.withResolvers<Uint8Array>();
  read.mockReturnValueOnce(gate.promise);
  const hover = reader.prefetch(address);
  const second = reader.prefetch(address);
  const click = reader.open(address, new AbortController().signal);
  gate.reject(new DOMException('Deadline exceeded', 'TimeoutError'));
  await expect(click).rejects.toHaveProperty('name', 'TimeoutError');
  expect(await Promise.all([hover, second])).toEqual([undefined, undefined]);
  expect(read).toHaveBeenCalledTimes(1);
  expect((await reader.open(address, new AbortController().signal))?.id).toBe('3Z');
});
