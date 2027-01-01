import { expect, test, vi } from 'bun:test';
import { Archive, vertex, type RecordNode } from '../src/engine/archive';
import { projectPartition } from '../src/engine/network';
import { BAG_ORDER } from '../src/engine/pieces';
import { draw } from '../src/engine/board';
import { placement } from '../src/engine/routes';
import { settle } from '../src/engine/stack';
import { Navigation } from '../src/ui/navigation';
import { first, singlePosition } from './graph-fixture';
import { browserGlobals } from './globals';

const address = { group: 126, index: 0 };
const root: RecordNode = { ...vertex(first), ...address, depth: 0 };
const edge = root.edges[0]!;
const child: RecordNode = {
  id: edge.to,
  state: edge.after,
  group: projectPartition(edge.after),
  depth: 1,
  index: 10,
  edges: [],
};
const stack = settle([], edge);

function fixture() {
  const { manifest, pages } = singlePosition();
  const read = vi.fn(async (name: string) => (name === 'pages' ? pages : first));
  const archive = new Archive(manifest, read);
  const nav = Navigation.new({
    index: { status: 'ready', archive },
  });
  nav.install({ source: 'live', current: root, stack: [], canUndo: false }, 0);
  return { nav, read, archive, open: vi.spyOn(nav.reader!, 'open') };
}

test('Back during a pending draw cancels only the request, even if its response wins the race', async () => {
  const { nav, open } = fixture();
  await nav.inspect(address);
  nav.select(nav.displayed!.current.edges.at(-1)!);
  const parent = nav.displayed;
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const pending = nav.follow([edge]);
  expect(nav.pending).toBe('inspect');
  expect(nav.awaitingPosition).toBe(true);
  expect(nav.displayed).toBe(parent);
  expect(nav.ordinal).toBe(0);
  expect(open.mock.calls[1]![0]).toBe(edge.after);

  gate.resolve(child);
  nav.back();
  expect(open.mock.calls[1]![1].aborted).toBe(true);
  await pending;
  expect(nav.pending).toBeUndefined();
  expect(nav.failure).toBeUndefined();
  expect(nav.displayed).toBe(parent);
  expect(nav.canBack).toBe(true);
  nav.back();
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.canBack).toBe(false);
  expect(open).toHaveBeenCalledTimes(2);
});

test('Back in the same turn as a jump releases the controls before the next visit', async () => {
  const { nav } = fixture();
  let locked = false;
  const stop = nav.get((state) => {
    locked = state.awaitingPosition;
  });
  const initial = await nav.inspect(address);
  expect(nav.pending).toBeUndefined();
  const task = nav.inspect(address);
  expect(nav.pending).toBe('inspect');
  expect(nav.awaitingPosition).toBe(true);
  nav.back();
  expect(nav.awaitingPosition).toBe(false);
  await task;
  await nav.set();
  expect(nav.displayed).toBe(initial);
  expect(nav.pending).toBeUndefined();
  expect(locked).toBe(false);
  await nav.inspect(address);
  expect(nav.displayed).not.toBe(initial);
  expect(nav.pending).toBeUndefined();
  nav.back();
  expect(nav.displayed).toBe(initial);
  stop();
});

test('rapid previews and consecutive Back presses always expose the latest piece and ordinal', async () => {
  const { nav, open } = fixture();
  const live = nav.scene;
  nav.select(root.edges[1]!);
  expect(nav.scene?.selected).toBe(root.edges[1]!);
  nav.select(edge);
  expect(nav.scene?.selected).toBe(edge);
  expect(nav.scene?.current).toBe(live?.current);

  for (const index of [1, 2]) {
    open.mockResolvedValueOnce({ ...root, index });
    await nav.inspect({ group: address.group, index });
  }
  expect(nav.ordinal).toBe(2);
  nav.back();
  expect(nav.ordinal).toBe(1);
  nav.back();
  expect(nav.ordinal).toBe(0);
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.displayed?.selected).toBe(edge);
});

test('view bindings cannot overwrite a derived navigation state', () => {
  const { nav } = fixture();
  expect(() => Reflect.set(nav, 'pending', 'random')).toThrow('read-only');
  expect(nav.pending).toBeUndefined();
});

test('a cancelled read settling late leaves the new request cancellable', async () => {
  const { nav, open } = fixture();
  const old = Promise.withResolvers<RecordNode>();
  const next = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(old.promise).mockReturnValueOnce(next.promise);
  const first = nav.inspect(address);
  const second = nav.follow([edge]);
  old.resolve(root);
  await first;
  expect(nav.pending).toBe('inspect');
  nav.back();
  expect(open.mock.calls[1]![1].aborted).toBe(true);
  next.resolve(child);
  await second;
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.canBack).toBe(false);
});

test('a later jump does not abort a completed transfer', async () => {
  const { nav, open } = fixture();
  await nav.inspect(address);
  const completed = open.mock.calls[0]![1];
  nav.cancel();
  await nav.inspect(address);
  nav.set(null);
  expect(completed.aborted).toBe(false);
  expect(open.mock.calls[1]![1].aborted).toBe(false);
});

test('Retry commits the original landing, colors and selection exactly once', async () => {
  const { nav, open } = fixture();
  await nav.inspect(address);
  const parent = nav.displayed!;
  expect(parent.current.edges.map((e) => e.piece)).toEqual([...BAG_ORDER]);
  expect(parent.stack).toEqual([{ piece: null, cells: [] }]);
  open.mockResolvedValueOnce(undefined).mockResolvedValueOnce(child);
  await nav.follow([edge]);
  expect(nav.failure?.message).toBe('Couldn’t open that position.');
  expect(nav.arrival).toBeUndefined();
  expect(nav.displayed).toBe(parent);
  expect(nav.awaitingPosition).toBe(false);
  await nav.retry();
  expect(open.mock.calls[2]![0]).toEqual(edge.after);
  expect(nav.failure).toBeUndefined();
  expect(nav.displayed?.current.id).toBe(edge.to);
  expect(nav.displayed?.stack).toEqual(settle(parent.stack, edge));
  expect(nav.displayed?.lastDraw).toBe(edge.piece);
  expect(nav.arrival).toEqual({ direction: 'forward', draws: [edge.piece] });
  expect(nav.ordinal).toBe(child.index);

  nav.back();
  await nav.set();
  expect(nav.displayed?.current).toBe(parent.current);
  expect(nav.arrival).toEqual({ direction: 'back', draws: [edge.piece] });
  expect(nav.displayed?.selected).toBe(edge);
  expect(nav.displayed?.stack).toBe(parent.stack);
  nav.back();
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.displayed?.selected).toBeUndefined();
  expect(open).toHaveBeenCalledTimes(3);
});

test('only successful visits consume one of the 32 history slots', async () => {
  const { nav, open } = fixture();
  // Stub the page boundary. Each record has its own ordinal, independent of the page cache.
  for (let index = 0; index <= 32; index++) {
    open.mockResolvedValueOnce({ ...root, index });
    await nav.inspect({ group: address.group, index });
  }
  open.mockRejectedValueOnce(new Error('offline'));
  await nav.inspect({ group: address.group, index: 33 });
  expect(nav.ordinal).toBe(32);
  expect(nav.failure?.lookup.kind).toBe('inspect');
  for (let index = 31; index >= 0; index--) {
    expect(nav.canBack).toBe(true);
    nav.back();
    await nav.set();
    expect(nav.ordinal).toBe(index);
  }
  expect(nav.failure).toBeUndefined();
  expect(nav.canBack).toBe(false);
  expect(nav.displayed?.source).toBe('index');
  const oldest = nav.displayed;
  nav.back();
  expect(nav.displayed).toBe(oldest);
  expect(nav.canBack).toBe(false);
  expect(open).toHaveBeenCalledTimes(34);
});

test('a failed network jump waits for a verified board before changing view or history', async () => {
  const { nav, open } = fixture();
  nav.close();
  expect(nav.interactive).toBe(false);
  open.mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(child);
  const pending = nav.inspect({ group: child.group, index: child.index });
  expect(nav.interactive).toBe(false);
  expect(nav.canBack).toBe(true);
  expect(nav.browsing).toBe(true);
  await pending;
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.browsing).toBe(false);
  expect(nav.interactive).toBe(false);
  expect(nav.canBack).toBe(false);
  await nav.retry();
  expect(nav.interactive).toBe(true);
  expect(nav.displayed?.current.id).toBe(child.id);
  expect(nav.canBack).toBe(true);
  nav.back();
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.browsing).toBe(false);
});

test('changing views retains the confirmed visit, its history and next draw without reads', async () => {
  const { nav, open } = fixture();
  const live = nav.displayed;
  await nav.inspect(address);
  const selected = nav.displayed!.current.edges[0]!;
  nav.select(selected);
  const parent = nav.displayed;
  for (let n = 0; n < 3; n++) {
    nav.showNetwork();
    expect(nav.displayed).toBe(parent);
    nav.showInteractive();
    expect(nav.displayed?.selected).toBe(selected);
  }
  expect(open).toHaveBeenCalledTimes(1);
  nav.showNetwork();
  open.mockResolvedValueOnce(child);
  await nav.follow([edge]);
  expect(nav.interactive).toBe(false);
  expect(nav.displayed?.current.id).toBe(child.id);
  expect(nav.ordinal).toBe(child.index);
  nav.showInteractive();
  nav.back();
  expect(nav.displayed?.current).toBe(parent?.current);
  expect(nav.displayed?.selected).toBe(edge);
  nav.back();
  expect(nav.displayed).toBe(live);
  expect(nav.canBack).toBe(false);
  expect(open).toHaveBeenCalledTimes(2);
});

test('switching to Network cancels an in-flight visit and discards even a successful late reply', async () => {
  const { nav, open } = fixture();
  expect(nav.interactive).toBe(true);
  const live = nav.displayed;
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const visit = nav.inspect(child);
  expect(nav.pending).toBe('inspect');
  nav.showNetwork();
  expect(open.mock.calls[0]![1].aborted).toBe(true);
  expect(nav.pending).toBeUndefined();
  gate.resolve(child);
  await visit;
  expect(nav.interactive).toBe(false);
  expect(nav.displayed).toBe(live);
  expect(nav.canBack).toBe(false);
});

test('a cancelled family lookup cannot reopen the inspector or replace its current visit', async () => {
  const { nav, open } = fixture();
  await nav.inspect(address);
  const parent = nav.displayed;
  nav.showNetwork();
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const pending = nav.inspect(child);
  expect(nav.interactive).toBe(false);
  nav.showInteractive();
  expect(open.mock.calls.at(-1)![1].aborted).toBe(true);
  nav.showNetwork();
  gate.resolve(child);
  await pending;
  expect(nav.interactive).toBe(false);
  expect(nav.displayed).toBe(parent);
  expect(nav.pending).toBeUndefined();
  nav.back();
  expect(nav.displayed).toBe(nav.scene);
});

test('a later State ID wins over a stale failure and searching the confirmed ID is free', async () => {
  const { nav, open, read } = fixture();
  expect(await nav.search(structuredClone(root.state))).toBe(true);
  expect(nav.displayed?.source).toBe('live');
  expect(nav.canBack).toBe(false);
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise).mockResolvedValueOnce(child);
  const old = nav.inspect(address);
  const search = nav.search(child.state);
  expect(nav.pending).toBe('search');
  expect(open.mock.calls[0]![1].aborted).toBe(true);
  expect(await search).toBe(true);
  gate.reject(new Error('late error'));
  await old;
  expect(nav.failure).toBeUndefined();
  const confirmed = nav.displayed;
  expect(nav.interactive).toBe(true);
  expect(confirmed?.current.id).toBe(child.id);
  expect(await nav.search(structuredClone(child.state))).toBe(true);
  expect(nav.displayed).toBe(confirmed);
  expect(open).toHaveBeenCalledTimes(2);
  expect(read).not.toHaveBeenCalled();
  nav.back();
  expect(nav.displayed).toBe(nav.scene);
});

test('abandoning a search cannot abort a newer inspection or leave a stale error', async () => {
  const { nav, open } = fixture();
  expect(await nav.search(child.state)).toBe(false);
  expect(nav.failure?.message).toBe('No indexed position has this State ID.');
  nav.cancelSearch();
  expect(nav.failure).toBeUndefined();
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const lookup = nav.search(child.state);
  nav.cancelSearch();
  const newer = nav.inspect(address);
  nav.cancelSearch();
  gate.resolve(child);
  expect(await lookup).toBe(false);
  await newer;
  expect(nav.displayed?.current.id).toBe(root.id);
  expect(nav.failure).toBeUndefined();
});

test('Escape drops the history and rejects a late reply, even after reopening', async () => {
  const { nav, open } = fixture();
  await nav.inspect(address);
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const lookup = nav.follow([edge]);
  nav.close();
  nav.showInteractive();
  gate.resolve(child);
  await lookup;
  expect(nav.interactive).toBe(true);
  expect(nav.canBack).toBe(false);
  expect(nav.displayed?.source).toBe('live');
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.pending).toBeUndefined();
});

test('a new game or selection cancels Random before it can start the worker', async () => {
  const { nav, archive } = fixture();
  const gate = Promise.withResolvers<RecordNode>();
  const draw = vi.spyOn(archive, 'atRank').mockReturnValueOnce(gate.promise);
  const random = nav.random();
  expect(nav.pending).toBe('random');
  expect(nav.awaitingPosition).toBe(true);
  const jump = nav.inspect(address);
  expect(draw.mock.calls[0]![1]?.aborted).toBe(true);
  gate.resolve(child);
  expect(await random).toBeUndefined();
  await jump;
  expect(nav.displayed?.current.id).toBe(root.id);
  expect(nav.pending).toBeUndefined();
  const chosen = await nav.random();
  expect(chosen?.current.id).toBe(root.id);
  expect(nav.displayed).not.toBe(chosen);
  expect(nav.canBack).toBe(true);
});

test('numbering a live board leaves the paint snapshot intact, including a changed preview', async () => {
  const { nav, open } = fixture();
  nav.install({ source: 'live', current: root, stack: [], canUndo: true });
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const number = nav.locate(root, new AbortController().signal);
  nav.select(edge);
  const before = nav.scene;
  expect(nav.ordinal).toBeUndefined();
  gate.resolve(root);
  await number;
  expect(nav.displayed).toBe(before);
  expect(nav.displayed?.selected).toBe(edge);
  expect(nav.ordinal).toBe(0);
  expect(nav.canBack).toBe(true);
  expect(nav.liveIssue).toBeUndefined();

  await nav.inspect(address);
  nav.back();
  await nav.set();
  expect(nav.displayed).toBe(before);
  expect(nav.ordinal).toBe(0);
  expect(open).toHaveBeenCalledTimes(2);
});

test('late numbering cannot attach an old offset or error to a new worker board', async () => {
  for (const fails of [false, true]) {
    const { nav, open } = fixture();
    const gate = Promise.withResolvers<RecordNode>();
    open.mockReturnValueOnce(gate.promise);
    const lookup = nav.locate(root, new AbortController().signal);
    nav.install({ source: 'live', current: child, stack, canUndo: true }, child.index);
    if (fails) gate.reject(new Error('late failure'));
    else gate.resolve(root);
    await lookup;
    expect(nav.ordinal).toBe(child.index);
    expect(nav.liveIssue).toBeUndefined();
    expect(nav.displayed?.current).toBe(child);
  }
});

test('cancel and retry live numbering without replacing the board or changing its undo history', async () => {
  const { nav, open } = fixture();
  const scene = { source: 'live' as const, current: root, stack: [], canUndo: true };
  nav.install(scene);
  const controller = new AbortController();
  const cancelled = nav.locate(root, controller.signal);
  controller.abort();
  await cancelled;
  expect(nav.ordinal).toBeUndefined();
  expect(nav.liveIssue).toBeUndefined();

  open.mockRejectedValueOnce(new Error('offline'));
  await nav.locate(root, new AbortController().signal);
  expect(nav.liveIssue).toBe('Couldn’t read this part of the graph.');
  await nav.retry();
  expect(nav.liveIssue).toBeUndefined();
  await nav.locate(root, new AbortController().signal);
  expect(nav.displayed).toBe(scene);
  expect(nav.ordinal).toBe(0);
  expect(nav.canBack).toBe(true);
});

test('unverified live IDs still require membership, even when the displayed ID matches', async () => {
  const { nav, open } = fixture();
  nav.install({ source: 'live', current: child, stack, canUndo: true });
  await nav.locate(child, new AbortController().signal);
  expect(nav.liveIssue).toBe('Outside the indexed preview.');
  expect(await nav.search(child.state)).toBe(false);
  expect(nav.failure?.message).toBe('No indexed position has this State ID.');
  open.mockResolvedValueOnce(child);
  expect(await nav.search(child.state)).toBe(true);
  expect(nav.ordinal).toBe(child.index);
  expect(nav.liveIssue).toBeUndefined();
  expect(nav.displayed?.source).toBe('live');
  expect(nav.displayed?.stack).toBe(stack);
  expect(nav.canBack).toBe(true);
});

test('loading, unavailable and standalone have distinct permissions even before a game starts', async () => {
  const { manifest } = singlePosition();
  const fetch = vi.fn(async () => Response.json(manifest));
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch });
  const nav = Navigation.new();
  expect(nav.index.status).toBe('loading');
  expect(nav.canChoosePosition).toBe(false);
  expect(nav.indexNotice).toBe('Loading position index…');
  expect(nav.reader).toBeUndefined();
  expect(nav.canBack).toBe(false);
  nav.cancelSearch();
  nav.select(edge);
  nav.back();
  nav.close();
  expect(nav.displayed).toBeUndefined();
  fetch.mockResolvedValueOnce(new Response(null, { status: 500 }));
  await nav.loadIndex();
  expect(nav.index.status).toBe('unavailable');
  expect(nav.indexNotice).toBe('Position index unavailable.');
  expect(nav.canChoosePosition).toBe(false);
  expect(nav.archive).toBeUndefined();

  fetch.mockResolvedValueOnce(new Response(null, { status: 204 }));
  const retry = nav.loadIndex();
  expect(nav.index.status).toBe('loading');
  await retry;
  expect(nav.index.status).toBe('standalone');
  expect(nav.indexNotice).toBeUndefined();
  expect(nav.canChoosePosition).toBe(true);
  await nav.loadIndex();
  expect(nav.index.status).toBe('ready');
  expect(nav.indexNotice).toBeUndefined();
  expect(nav.canChoosePosition).toBe(true);
  expect(nav.archive?.nodes).toBe(1);
  expect(await nav.inspect(address)).toBeUndefined();
  expect(nav.pending).toBeUndefined();
  expect(nav.failure).toBeUndefined();
  expect(await nav.search(root.state)).toBe(false);
  nav.set(null);
});

test('a superseded index response or error cannot replace the current index', async () => {
  for (const fails of [false, true]) {
    const gate = Promise.withResolvers<Response>();
    const fetch = vi.fn(async (_url: URL, _options: RequestInit) =>
      Response.json(singlePosition().manifest),
    );
    fetch.mockReturnValueOnce(gate.promise);
    using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch });
    const nav = Navigation.new();
    const old = nav.loadIndex();
    await nav.loadIndex();
    expect(fetch.mock.calls[0]![1].signal?.aborted).toBe(true);
    if (fails) gate.reject(new Error('late error'));
    else gate.resolve(new Response(null, { status: 204 }));
    await old;
    expect(nav.index.status).toBe('ready');
    expect(nav.canChoosePosition).toBe(true);
    nav.set(null);
  }
});

test('teardown aborts outstanding index and position reads', async () => {
  const gate = Promise.withResolvers<Response>();
  const fetch = vi.fn((_url: URL, _options: RequestInit) => gate.promise);
  using _browser = browserGlobals({ location: new URL('https://example.test/'), fetch });
  const loading = Navigation.new();
  const index = loading.loadIndex();
  loading.set(null);
  expect(fetch.mock.calls[0]![1].signal?.aborted).toBe(true);
  gate.resolve(new Response(null, { status: 204 }));
  await index;

  const { nav, open } = fixture();
  const record = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(record.promise);
  const position = nav.inspect(address);
  nav.set(null);
  expect(open.mock.calls[0]![1].aborted).toBe(true);
  record.resolve(root);
  expect(await position).toBeUndefined();
});

test('a pending search can be replaced by the confirmed ID or a one-click retry', async () => {
  const { nav, open } = fixture();
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const old = nav.search(child.state);
  expect(nav.failure).toBeUndefined();
  expect(await nav.search(root.state)).toBe(true);
  expect(open.mock.calls[0]![1].aborted).toBe(true);
  gate.resolve(child);
  expect(await old).toBe(false);
  expect(nav.pending).toBeUndefined();
  expect(nav.displayed).toBe(nav.scene);
  await nav.retry();
  expect(nav.ordinal).toBe(0);
  expect(open).toHaveBeenCalledTimes(1);
});

test('failure messages follow the action and leave the live game available', async () => {
  const { nav, archive, open } = fixture();
  const offline = new Error('offline');
  open.mockRejectedValueOnce(offline).mockRejectedValueOnce(offline);
  vi.spyOn(archive, 'atRank').mockRejectedValueOnce(offline);
  await nav.inspect(address);
  expect(nav.failure?.message).toBe('Couldn’t open that position.');
  expect(await nav.search(child.state)).toBe(false);
  expect(nav.failure?.message).toBe('Couldn’t read this part of the graph.');
  nav.close();
  expect(await nav.random()).toBeUndefined();
  expect(nav.interactive).toBe(false);
  expect(nav.failure?.message).toBe('Couldn’t load a random position. Try again.');
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.browsing).toBe(false);
  expect(nav.awaitingPosition).toBe(false);
});

test('while the index is absent the board stays local and no lookup can start', async () => {
  const nav = Navigation.new();
  const scene = { source: 'live' as const, current: root, stack: [], canUndo: true };
  nav.install(scene);
  await nav.locate(root, new AbortController().signal);
  expect(nav.liveIssue).toBeUndefined();
  expect(await nav.inspect(address)).toBeUndefined();
  expect(await nav.search(child.state)).toBe(false);
  expect(await nav.random()).toBeUndefined();
  expect(nav.failure).toBeUndefined();
  expect(nav.displayed).toBe(scene);
  nav.set(null);
});

test('an inspected preview is local to its board and cannot change the live selection', async () => {
  const { nav, open } = fixture();
  nav.select(edge);
  const live = nav.scene;
  nav.select(edge);
  nav.select({ ...edge });
  expect(nav.scene).toBe(live);
  await nav.inspect(address);
  expect(nav.browsing).toBe(true);
  const selected = nav.displayed!.current.edges[0]!;
  nav.select(selected);
  expect(nav.displayed?.selected).toBe(selected);
  expect(nav.scene).toBe(live);
  nav.select(edge);
  expect(nav.displayed?.selected).toBe(selected);
  expect(nav.follow([])).toBeUndefined();
  expect(nav.follow([{ ...selected, from: 'wrong' }])).toBeUndefined();
  expect(open).toHaveBeenCalledTimes(1);
  nav.back();
  await nav.set();
  expect(nav.displayed).toBe(live);
  expect(nav.displayed?.selected).toBe(edge);
});

test('switching to Network aborts a speculative read without opening a position', async () => {
  const { nav, archive } = fixture();
  const lookup = vi.spyOn(archive, 'at');
  const preview = nav.reader!.prefetch(address);
  const request = lookup.mock.calls[0]![2]!;
  const signal = request instanceof AbortSignal ? request : request.signal!;
  expect(signal.aborted).toBe(false);
  nav.showInteractive();
  expect(signal.aborted).toBe(false);
  nav.showNetwork();
  expect(signal.aborted).toBe(true);
  expect(await preview).toBeUndefined();
  expect(nav.displayed).toBe(nav.scene);
});

test('a live index error stays with that board and does not cover an inspected visit', async () => {
  const { nav, archive, open } = fixture();
  Object.defineProperty(archive, 'complete', { value: true });
  nav.install({ source: 'live', current: child, stack, canUndo: true });
  open.mockResolvedValueOnce(undefined);
  await nav.locate(child, new AbortController().signal);
  expect(nav.liveIssue).toBe('This position is missing from the index.');
  await nav.inspect(address);
  expect(nav.liveIssue).toBeUndefined();
  nav.back();
  await nav.set();
  expect(nav.liveIssue).toBe('This position is missing from the index.');
});

test('confirmed draws and visits keep their direction through previews and delayed replies', async () => {
  const { nav, open } = fixture();
  expect(nav.arrival).toBeUndefined();
  nav.install({ source: 'live', current: child, stack, canUndo: true }, child.index, undefined, {
    direction: 'forward',
    draws: [edge.piece],
  });
  expect(nav.arrival).toEqual({ direction: 'forward', draws: [edge.piece] });
  nav.install({ source: 'live', current: root, stack: [], canUndo: false }, root.index);
  expect(nav.arrival).toBeUndefined();

  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const pending = nav.follow([edge]);
  expect(nav.arrival).toBeUndefined();
  gate.resolve(child);
  await pending;
  expect(nav.arrival).toEqual({ direction: 'forward', draws: [edge.piece] });
  nav.install({ source: 'live', current: root, stack: [], canUndo: false }, 0, undefined, {
    direction: 'forward',
    draws: ['T', 'S'],
  });
  expect(nav.arrival).toEqual({ direction: 'forward', draws: [edge.piece] });
  nav.back();
  expect(nav.arrival).toEqual({ direction: 'back', draws: [edge.piece] });
});

test('Back retraces the exact indexed route even after exploring a different position', async () => {
  const { nav, open } = fixture();
  const second = root.edges[1]!;
  const next = placement(child.id, draw(child.state, second.piece)!, second.move);
  const path = [edge, next];
  const draws = path.map((e) => e.piece);
  open.mockResolvedValueOnce({
    ...child,
    id: next.to,
    state: next.after,
    group: projectPartition(next.after),
    depth: 2,
  });
  await nav.follow(path);
  expect(nav.arrival).toEqual({ direction: 'forward', draws });
  const route = nav.displayed;
  await nav.inspect(address);
  expect(nav.arrival).toBeUndefined();
  nav.back();
  expect(nav.displayed).toBe(route);
  expect(nav.arrival).toBeUndefined();
  nav.back();
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.arrival).toEqual({ direction: 'back', draws });
  expect(open).toHaveBeenCalledTimes(2);
});

test('a late worker reply updates the suspended game without replacing the inspection', async () => {
  const { nav } = fixture();
  nav.close();
  await nav.inspect(address);
  const shown = nav.displayed;
  expect(nav.canBack).toBe(true);
  nav.showNetwork();
  expect(nav.displayed).toBe(shown);

  const live = { source: 'live' as const, current: child, stack, canUndo: true };
  nav.install(live, child.index);
  await nav.set();
  expect(nav.displayed).toBe(shown);
  expect(nav.scene).toBe(live);
  expect(nav.ordinal).toBe(0);
  expect(nav.canBack).toBe(true);
  nav.back();
  expect(nav.displayed).toBe(live);
  expect(nav.ordinal).toBe(child.index);
  expect(nav.canBack).toBe(true);
});

test('an out-of-order path cannot attach an unrelated colored stack to a valid record', async () => {
  const { nav, open } = fixture();
  await nav.follow([edge, root.edges[1]!]);
  expect(open).not.toHaveBeenCalled();
  expect(nav.displayed).toBe(nav.scene);
  expect(nav.failure).toBeUndefined();
});

test('Play replaces only the inspected board that requested it', async () => {
  const { nav, open } = fixture();
  const start = await nav.inspect(address);
  expect(start).toBeDefined();
  const live = { source: 'live' as const, current: child, stack, canUndo: false };
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const newer = nav.inspect({ group: child.group, index: child.index });
  nav.install(live, child.index, start);
  expect(nav.displayed).toBe(live);
  expect(nav.pending).toBe('inspect');
  gate.resolve(child);
  const visit = await newer;
  expect(nav.displayed).toBe(visit);
  expect(nav.canBack).toBe(true);
  nav.back();
  await nav.set();
  expect(nav.displayed).toBe(live);
  expect(nav.canBack).toBe(false);

  const prior = await nav.inspect(address);
  open.mockResolvedValueOnce(child);
  const next = await nav.inspect({ group: child.group, index: child.index });
  nav.install(live, child.index, prior);
  expect(nav.displayed).toBe(next);
  expect(nav.scene).toBe(live);
});

test('a search closing while the new selection loads cannot cancel that selection', async () => {
  const { nav, open } = fixture();
  const gate = Promise.withResolvers<RecordNode>();
  open.mockReturnValueOnce(gate.promise);
  const pending = nav.inspect(address);
  nav.cancelSearch();
  expect(open.mock.calls[0]![1].aborted).toBe(false);
  gate.resolve(root);
  await pending;
  expect(nav.displayed?.source).toBe('index');
});

test('before the worker is ready there is no ordinal or path to follow', async () => {
  const { archive } = fixture();
  const nav = Navigation.new({ index: { status: 'ready', archive } });
  expect(nav.ordinal).toBeUndefined();
  expect(nav.accepts([edge])).toBe(false);
  expect(await nav.follow([edge])).toBeUndefined();
  await nav.locate(root, new AbortController().signal);
  expect(nav.ordinal).toBeUndefined();
  expect(nav.liveIssue).toBeUndefined();
  expect(nav.displayed).toBeUndefined();
  nav.set(null);
});
