import { expect, test, vi } from 'bun:test';
import { draw, initState, nodeValid, play } from '../src/engine/board';
import { stateId } from '../src/engine/state-id';
import { Family } from '../src/engine/family';
import { available, FULL_BAG, rustDegrees } from '../src/engine/pieces';
import { randomIndex } from '../src/engine/random';
import { HISTORY_LIMIT, Session } from '../src/engine/session';
import { matchesBoard, occupied } from '../src/engine/stack';
import { loadGame, readGaps, testHost } from './fixture';

const gaps = readGaps();
const family = Family.decode(gaps);
const recording = loadGame();

function atDraw(n: number) {
  const { columns, remaining } = recording[n - 1]!;
  const board = Uint32Array.from(columns);
  return {
    state: { board, remaining: remaining || FULL_BAG },
    stack: [{ piece: null, cells: occupied(board) }],
  };
}

function checkChoices(session: Session) {
  const { state, stack } = session.snapshot;
  const node = session.choices();
  expect(node.id).toBe(stateId(state));
  expect(nodeValid(state)).toBe(true);
  expect(matchesBoard(stack, state.board)).toBe(true);
  expect(node.edges.map((edge) => edge.piece)).toEqual(available(state.remaining));
  for (const edge of node.edges) {
    const result = play(draw(state, edge.piece)!, edge.move);
    if (result.kind !== 'played') throw new Error('illegal edge');
    expect(edge.from).toBe(node.id);
    expect(edge.before).toEqual(state.board);
    expect(edge.after).toEqual(result.state);
    expect(edge.landed).toEqual(result.landed);
    expect(edge.fullRows).toBe(result.fullRows);
    expect(edge.lines).toBe(result.lines);
    expect(edge.to).toBe(stateId(result.state));
    if (!result.state.remaining) expect(family.has(result.state.board)).toBe(true);
  }
  return node;
}

test('graph identity uses every cell and the remaining bag', () => {
  const { state } = atDraw(66);
  const board = state.board.slice();
  board[0] = board[0]! ^ 1;
  expect(stateId(state)).not.toBe(stateId({ ...state, board }));
  expect(stateId(state)).not.toBe(stateId({ ...state, remaining: 1 }));
});

test('an indexed mid-bag game starts here, reaches a refill and can return exactly', () => {
  const { columns, remaining } = recording[4]!;
  const state = { board: Uint32Array.from(columns), remaining };
  const stack = [{ piece: null, cells: occupied(state.board) }];
  const session = new Session(family, { state, stack });
  const initial = session.snapshot;
  expect(initial.state.remaining).toBe(remaining);
  expect(checkChoices(session).id).toBe(stateId(state));
  expect(initial.canUndo).toBe(false);
  expect(initial.lastDraw).toBeUndefined();
  expect(() => session.back(1)).toThrow();
  expect(session.choices().edges).toHaveLength(2);
  session.advance(recording[5]!.piece);
  expect(session.snapshot.state.remaining).toBe(recording[5]!.remaining);
  expect(checkChoices(session).edges).toHaveLength(1);
  expect(session.snapshot.stack.map((block) => block.piece)).toEqual([null, recording[5]!.piece]);
  session.prepareRefill();
  session.advance(recording[6]!.piece);
  const refill = session.snapshot;
  expect([...refill.state.board]).toEqual(recording[6]!.columns);
  expect(refill.state.remaining).toBe(0);
  expect(family.has(refill.state.board)).toBe(true);
  expect(matchesBoard(refill.stack, refill.state.board)).toBe(true);
  expect(session.choices().edges).toHaveLength(7);
  const fresh = new Session(family, {
    state: { board: refill.state.board, remaining: FULL_BAG },
    stack: refill.stack,
  });
  expect(fresh.choices().id).toBe(stateId(refill.state));
  expect(fresh.choices().edges.map((edge) => edge.to)).toEqual(
    session.choices().edges.map((edge) => edge.to),
  );
  session.advance(recording[7]!.piece);
  expect([...session.snapshot.state.board]).toEqual(recording[7]!.columns);
  session.back(3);
  expect(session.snapshot).toEqual(initial);
});

test('a worker start rejects malformed masks, inconsistent cells and unlisted refills', () => {
  const board = Uint32Array.from(recording[0]!.columns);
  const stack = [{ piece: null, cells: occupied(board) }];
  for (const remaining of [0, -1, 1.5, FULL_BAG + 1, 2 ** 32 + 1]) {
    expect(() => new Session(family, { state: { board, remaining }, stack })).toThrow(
      /invalid indexed/,
    );
  }
  const state = { board, remaining: recording[0]!.remaining };
  expect(() => new Session(family, { state, stack: [] })).toThrow(/invalid indexed/);
  expect(() => new Session(family, { state, stack: [...stack, ...stack] })).toThrow(
    /invalid indexed/,
  );
  const hole = board.slice();
  hole[1] = 2;
  expect(
    () =>
      new Session(family, {
        state: { board: hole, remaining: FULL_BAG },
        stack: [{ piece: null, cells: occupied(hole) }],
      }),
  ).toThrow(/unlisted indexed refill/);
});

test.each([
  [66, [24]],
  [45, [1, 2, 2, 5, 5, 9]],
] as const)(
  'all 24 legal suffixes from draw %i end on the expected refill boards',
  (draws, counts) => {
    const session = new Session(family, atDraw(draws));
    const initial = session.snapshot;
    const paths = new Map<string, number>();
    const visit = () => {
      if (!session.snapshot.state.remaining) {
        const id = stateId(session.snapshot.state);
        paths.set(id, (paths.get(id) ?? 0) + 1);
        return;
      }
      for (const edge of checkChoices(session).edges) {
        session.advance(edge.piece);
        expect(stateId(session.snapshot.state)).toBe(edge.to);
        visit();
        session.back();
      }
    };
    expect(available(initial.state.remaining)).toEqual(['J', 'O', 'S', 'T']);
    visit();
    expect(session.snapshot).toEqual(initial);
    expect([...paths.values()].sort((a, b) => a - b)).toEqual([...counts]);
  },
  30_000,
);

test('live choices match the native game through the undo limit', () => {
  const s = new Session(family);
  const end = HISTORY_LIMIT + 1;
  for (const row of recording.slice(0, end)) {
    const node = checkChoices(s);
    const edge = node.edges.find((e) => e.piece === row.piece)!;
    expect([rustDegrees(row.piece, edge.move.rotation), edge.move.column]).toEqual([
      row.degrees,
      row.column,
    ]);
    s.advance(row.piece);
    expect([...s.snapshot.state.board]).toEqual(row.columns);
    expect(s.snapshot.state.remaining).toBe(row.remaining);
  }
  for (let i = end; i > 1; i--) {
    expect(s.snapshot.lastDraw).toBe(recording[i - 1]!.piece);
    s.back();
    expect([...s.snapshot.state.board]).toEqual(recording[i - 2]!.columns);
  }
  expect(s.snapshot.canUndo).toBe(false);
  expect(() => s.back()).toThrow('undo window');
}, 120_000);

test('sampling rejects the short tail of a random word and preserves both endpoints', () => {
  const words = [0, 2 ** 32 - 1, 6, 7, 2 ** 32 - 1];
  const random = vi.spyOn(crypto, 'getRandomValues').mockImplementation((array: Uint32Array) => {
    array[0] = words.shift()!;
    return array;
  });
  try {
    expect(randomIndex(7)).toBe(0);
    expect(randomIndex(7)).toBe(6);
    expect(randomIndex(7)).toBe(0);
    expect(randomIndex(2 ** 32)).toBe(2 ** 32 - 1);
    expect(random).toHaveBeenCalledTimes(5);
    for (const n of [0, -1, 1.5, NaN, 2 ** 32 + 1])
      expect(() => randomIndex(n)).toThrow(RangeError);
  } finally {
    random.mockRestore();
  }
});

test.each([1, 6, 7, 8, 14])(
  'offline random starts at the exact endpoint of %i legal draws',
  (n) => {
    const words = [n - 1, ...Array(n).fill(0)];
    const saved = vi.spyOn(crypto, 'getRandomValues').mockImplementation((array: Uint32Array) => {
      array[0] = words.shift()!;
      return array;
    });
    try {
      const random = new Session(family, 'random');
      const expected = new Session(family);
      for (let i = 0; i < n; i++) expected.advance(expected.choices().edges[0]!.piece);
      expect(random.snapshot).toEqual({
        state: expected.snapshot.state,
        stack: expected.snapshot.stack,
        canUndo: false,
      });
      expect(checkChoices(random)).toEqual(expected.choices());
      expect(words).toHaveLength(0);
      expect(() => random.back()).toThrow('undo window');
    } finally {
      saved.mockRestore();
    }
  },
  30_000,
);

test('corrupt and truncated lists fail closed', () => {
  const bad = gaps.slice();
  bad[0] = bad[0]! ^ 1;
  for (const input of [bad, gaps.subarray(0, 1000)]) {
    const { send, posted } = testHost(input);
    send({ type: 'load' });
    send({ type: 'start', token: 1, at: atDraw(66) });
    expect(posted).toEqual([{ type: 'failed', reason: 'data' }]);
  }
});

test('a bad reload discards the previous family and session until both are restored', () => {
  const bytes = gaps.slice();
  const { posted, send } = testHost(bytes);
  send({ type: 'load' });
  expect(posted).toEqual([{ type: 'ready' }]);
  send({ type: 'start', token: 1, at: atDraw(45) });
  expect(posted.at(-1)).toMatchObject({ type: 'scene', token: 1 });
  posted.length = 0;

  bytes[0] = bytes[0]! ^ 1;
  send({ type: 'load' });
  send({ type: 'draw', token: 2, pieces: ['O'] });
  send({ type: 'start', token: 3 });
  expect(posted).toEqual([{ type: 'failed', reason: 'data' }]);

  bytes[0] = gaps[0]!;
  send({ type: 'load' });
  send({ type: 'back', token: 4 });
  expect(posted.slice(1)).toEqual([{ type: 'ready' }]);
  send({ type: 'start', token: 5 });
  expect(posted.at(-1)).toMatchObject({
    type: 'scene', token: 5, snapshot: { state: initState(), canUndo: false },
  });
});

test('an opening prefix sends one complete scene and retains each real draw for undo', () => {
  const { send, posted } = testHost(gaps);
  send({ type: 'load' });
  send({ type: 'start', token: 1, at: { draws: ['I', 'S', 'J'] }, depth: 3 });
  expect(posted).toHaveLength(2);
  const scene = posted[1]!;
  if (scene.type !== 'scene') throw new Error('expected the complete opening');
  expect(scene.current.id).toBe('4MKPH5S');
  expect(scene.expansion?.depth).toBe(3);
  expect(scene.expansion?.replies?.size).toBeGreaterThan(0);
  expect(scene.snapshot.stack.map((block) => block.piece)).toEqual(['I', 'S', 'J']);
  expect(matchesBoard(scene.snapshot.stack, scene.current.state.board)).toBe(true);
  for (const [i, id] of ['KPH7S', '297X', '3Z'].entries()) {
    send({ type: 'back', token: i + 2 });
    expect(posted.at(-1)).toMatchObject({
      type: 'scene',
      current: { id },
      snapshot: { canUndo: i < 2 },
    });
  }
});

test('an illegal opening prefix fails without displaying a partial board', () => {
  const { send, posted } = testHost(gaps);
  send({ type: 'load' });
  send({ type: 'start', token: 1, at: { draws: ['I', 'I'] } });
  expect(posted).toEqual([{ type: 'ready' }, { type: 'failed', reason: 'play' }]);
});

test('the worker sends a consistent board and legal choices on start, draw and undo', () => {
  const { send, posted } = testHost(gaps);
  send({ type: 'draw', token: 0, pieces: ['I'] });
  expect(posted).toEqual([]);
  send({ type: 'load' });
  send({ type: 'start', token: 1, at: atDraw(45) });
  send({ type: 'draw', token: 2, pieces: ['T'] });
  send({ type: 'back', token: 3 });
  expect(posted).toMatchObject([
    { type: 'ready' },
    { type: 'scene', token: 1, snapshot: { canUndo: false, state: atDraw(45).state } },
    { type: 'scene', token: 2, snapshot: { lastDraw: 'T' } },
    { type: 'scene', token: 3, snapshot: { canUndo: false, state: atDraw(45).state } },
  ]);
  for (const scene of posted.slice(1)) {
    if (scene.type !== 'scene') throw new Error('expected a position');
    expect(scene).not.toHaveProperty('routes');
    expect(scene.current.id).toBe(stateId(scene.snapshot.state));
    expect(scene.current.edges.map((edge) => edge.piece)).toEqual(
      available(scene.snapshot.state.remaining),
    );
  }
  send({ type: 'draw', token: 4, pieces: ['I'] });
  expect(posted.at(-1)).toEqual({ type: 'failed', reason: 'play' });
});

test('worker restart clears indexed state, bag progress, and undo history', () => {
  const { send, posted } = testHost(gaps);
  send({ type: 'load' });
  send({ type: 'start', token: 1, at: atDraw(45) });
  send({ type: 'draw', token: 2, pieces: ['O'] });
  send({ type: 'start', token: 3 });
  expect(posted.at(-2)).toMatchObject({ type: 'scene', token: 2, snapshot: { canUndo: true } });
  const last = posted.at(-1)!;
  if (last.type !== 'scene') throw new Error('Expected a new session');
  expect(last.token).toBe(3);
  expect(last.snapshot).toEqual({ state: initState(), stack: [], canUndo: false });
  expect(last.current).toEqual(new Session(family).choices());
});

test('preparing the only remaining draw preserves state through undo and a different branch', () => {
  const a = new Session(family, atDraw(45));
  for (const piece of ['O', 'T', 'J'] as const) a.advance(piece);
  const before = a.snapshot;
  const current = a.choices();
  a.prepareRefill();
  expect(a.snapshot).toEqual(before);
  expect(a.choices()).toBe(current);
  a.back(3);
  for (const piece of ['J', 'O', 'S', 'T'] as const) a.advance(piece);
  const refill = a.choices();
  expect(refill.id).toBe(stateId(a.snapshot.state));
  expect(refill.edges).toHaveLength(7);
  expect(checkChoices(a)).toBe(refill);
}, 30_000);

test('preparing a refill preserves every live reply and undo path', () => {
  const session = new Session(family);
  for (const row of recording.slice(0, 14)) {
    const live = session.choices();
    expect(live).toBe(session.choices());
    session.prepareRefill();
    session.advance(row.piece);
    expect([...session.snapshot.state.board]).toEqual(row.columns);
    session.back(1);
    expect(session.choices()).toEqual(live);
    session.advance(row.piece);
  }
}, 30_000);
