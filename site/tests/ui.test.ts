import { expect, test, vi } from 'bun:test';
import { browserGlobals } from './globals';
import { draw, initState } from '../src/engine/board';
import { stateId } from '../src/engine/state-id';
import { Family } from '../src/engine/family';
import { project, network } from '../src/engine/network';
import { actions, PIECES, rustDegrees } from '../src/engine/pieces';
import { placement, type Edge } from '../src/engine/routes';
import { Session } from '../src/engine/session';
import { landing, settle, type Block } from '../src/engine/stack';
import { Clock } from '../src/ui/clock';
import { arrow } from '../src/ui/arrows';
import { outline } from '../src/ui/outline';
import { BEAT, LAND, stepDuration, timeline, turnTiming } from '../src/ui/timeline';
import { PIECE_COLOR } from '../src/ui/tokens';
import { loadGame, readGaps } from './fixture';

const family = Family.decode(readGaps());

test('every color and cell survives replay, clears and undo', () => {
  let state = initState();
  let stack: Block[] = [];
  const seen = new Set<string>();
  let clear: Edge | undefined;
  const session = new Session(family);
  for (const [i, move] of loadGame().entries()) {
    const { piece, column, degrees, columns } = move;
    const selected = actions(piece).find(
      (m) => rustDegrees(piece, m.rotation) === degrees && m.column === column,
    )!;
    const edge = placement(stateId(state), draw(state, piece)!, selected);
    const landed = landing(edge);
    seen.add(PIECE_COLOR[landed.piece]);
    expect(landed.cells).toHaveLength(4);
    expect(landed.piece).toBe(piece);
    if (edge.lines) clear = edge;
    stack = settle(stack, edge);
    const board = new Uint32Array(10);
    for (const block of stack) {
      for (const [col, y] of block.cells) {
        const bit = 1 << y;
        if (board[col]! & bit) throw new Error('overlapping cells');
        board[col] = board[col]! | bit;
      }
    }
    expect([...board]).toEqual(columns);
    if (i < 70) {
      session.advance(piece);
      expect(session.snapshot.stack).toEqual(stack);
    }
    expect(network[project(state)]!.edges.find((e) => e.piece === piece)?.to).toBe(
      project(edge.after),
    );
    state = edge.after;
  }
  expect(seen.size).toBe(PIECES.length);
  expect(clear).toBeDefined();
  const at = timeline(clear!);
  expect(at(0).offset).toBeGreaterThan(0);
  expect(at(16).offset).toBeLessThan(at(0).offset);
  expect(at(LAND)).toEqual({ offset: 0, flash: true, settled: false });
  expect(at(LAND + BEAT.flash)).toEqual({ offset: 0, flash: false, settled: true });
  expect(at(stepDuration(clear!)).settled).toBe(true);
  const normal = turnTiming(clear!, 1);
  expect(at(normal.frame(LAND)).flash).toBe(true);
  for (const rate of [4, 8]) {
    const fast = turnTiming(clear!, rate);
    expect(fast.wait).toBeGreaterThan(0);
    expect(fast.wait + fast.duration).toBe(normal.wait + normal.duration);
    expect(fast.duration / rate).toBeGreaterThanOrEqual(60);
    for (let time = 0; time <= fast.duration; time++)
      expect(at(fast.frame(time)).flash).toBe(false);
    expect(at(fast.frame(fast.duration)).settled).toBe(true);
  }
}, 60_000);

test('the boundary excludes both sides of a shared edge', () => {
  const square = outline([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ]);
  expect(square.match(/M/g)).toHaveLength(8);
  expect(square).not.toContain('M1 -1v1');
  expect(square).not.toContain('M0 -1h1');
  expect(
    outline([
      [0, 0],
      [2, 0],
    ]).match(/M/g),
  ).toHaveLength(8);
});

test('clock changes speed, suspends when hidden and completes exactly once', () => {
  const queue = new Map<number, FrameRequestCallback>();
  const elapsed: number[] = [];
  const finish = vi.fn();
  let speed = 1;
  let id = 0;
  const tick = (time: number) => {
    expect(queue.size).toBe(1);
    const next = queue.values().next().value!;
    queue.clear();
    next(time);
  };
  const doc = { hidden: true };
  using _browser = browserGlobals({
    document: doc,
    requestAnimationFrame(f: FrameRequestCallback) {
      queue.set(++id, f);
      return id;
    },
    cancelAnimationFrame: (frame: number) => queue.delete(frame),
  });
  const clock = new Clock(
    210,
    () => speed,
    (x) => elapsed.push(x),
    finish,
  );
  clock.start();
  expect(queue.size).toBe(0);
  doc.hidden = false;
  clock.start();
  clock.start();
  tick(10);
  tick(20);
  clock.stop();
  expect(queue.size).toBe(0);
  speed = 2;
  clock.start();
  tick(1000);
  tick(2000);
  expect(elapsed).toEqual([0, 10, 10, 210]);
  expect(finish).toHaveBeenCalledOnce();
  expect(queue.size).toBe(0);
});

test('waiting between drops uses no frames and keeps the remaining time across rate changes', () => {
  vi.useFakeTimers();
  const frame = vi.fn();
  const finish = vi.fn();
  const doc = { hidden: false };
  let speed = 1;
  try {
    using _browser = browserGlobals({
      document: doc,
      window: globalThis,
      requestAnimationFrame: frame,
    });
    const clock = new Clock(500, () => speed, undefined, finish);
    clock.start();
    clock.start();
    vi.advanceTimersByTime(200);
    clock.stop();
    doc.hidden = true;
    clock.start();
    vi.advanceTimersByTime(5000);
    expect(finish).not.toHaveBeenCalled();
    doc.hidden = false;
    speed = 4;
    clock.start();
    vi.advanceTimersByTime(74);
    expect(finish).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(finish).toHaveBeenCalledOnce();
    clock.start();
    vi.advanceTimersByTime(500);
    expect(finish).toHaveBeenCalledOnce();
    expect(frame).not.toHaveBeenCalled();
  } finally {
    vi.useRealTimers();
  }
});

test('interactive arrows are single closed paths with room for their badge and tip', () => {
  for (const selected of [false, true]) {
    for (const length of [4, 18, 50, 200]) {
      const { d, base } = arrow(10, 10 + length, selected);
      expect(base).toBeGreaterThan(10 + length / 2);
      expect(base).toBeLessThan(10 + length);
      expect(d).toMatch(/^M[^M]+Z$/);
      expect(d).toContain(`L${10 + length},0`);
      expect(d).not.toMatch(/NaN|Infinity/);
    }
  }
});
