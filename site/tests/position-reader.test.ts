import { expect, test, vi } from 'bun:test';
import { Archive, type ReadBytes } from '../src/engine/archive';
import { initState } from '../src/engine/board';
import { first as root, singlePosition } from './graph-fixture';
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
  expect(read.mock.calls[0]![3]?.aborted).toBe(false);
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
    expect(read.mock.calls[0]![3]?.aborted).toBe(true);
  }
  const { read, reader } = fixture();
  reader.prefetch(address);
  await expect(reader.open({ ...address, index: 1 }, new AbortController().signal)).rejects.toThrow(
    'outside graph',
  );
  expect(read.mock.calls[0]![3]?.aborted).toBe(true);
});

test('a late cancelled response cannot populate the cache or displace a newer preview', async () => {
  const { read, reader, archive } = fixture();
  const old = Promise.withResolvers<Uint8Array>();
  const current = Promise.withResolvers<Uint8Array>();
  read.mockReturnValueOnce(old.promise).mockReturnValueOnce(current.promise);
  const obsolete = reader.prefetch(initState());
  reader.prefetch(address);
  expect(read.mock.calls[0]![3]?.aborted).toBe(true);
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
  expect(read.mock.calls[0]![3]?.aborted).toBe(true);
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
