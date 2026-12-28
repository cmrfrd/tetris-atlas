import { expect, test, vi } from 'bun:test';
import { draw, initState, play } from '../src/engine/board';
import { Family } from '../src/engine/family';
import { rustDegrees } from '../src/engine/pieces';
import { choose } from '../src/engine/player';
import { loadGame, readGaps } from './fixture';

const family = Family.decode(readGaps());

// Moves are compared after the J rotation renaming used by the recording.
function replay(count: number): void {
  let state = initState();
  for (const row of loadGame().slice(0, count)) {
    const turn = draw(state, row.piece)!;
    const move = choose(turn, family);
    expect([rustDegrees(row.piece, move.rotation), move.column]).toEqual([row.degrees, row.column]);
    const out = play(turn, move);
    if (out.kind !== 'played') throw new Error('not played');
    state = out.state;
  }
}

test('selector reproduces the first 50 bags of the recorded game', () => replay(350), 120_000);

test('recent moves are bounded, isolated by family and safe to recompute after eviction', () => {
  const rows = loadGame();
  const turns = rows.flatMap((row, i) => {
    if (row.remaining) return [];
    const previous = rows[i - 1]!;
    return [draw({ board: new Uint32Array(previous.columns), remaining: previous.remaining }, row.piece)!];
  });
  const local = Family.decode(readGaps());
  const has = vi.spyOn(local, 'has');
  const other = Family.decode(readGaps());
  const otherHas = vi.spyOn(other, 'has');
  const first = turns[0]!;
  const move = choose(first, local);
  expect(has).toHaveBeenCalled();
  has.mockClear();
  expect(choose({ ...first, board: first.board.slice() }, local)).toEqual(move);
  expect(has).not.toHaveBeenCalled();
  expect(choose(first, other)).toEqual(move);
  expect(otherHas).toHaveBeenCalled();
  // The 512 distinct last draws fill the cache. Another draw must evict
  // the oldest entry. Use a different mask and piece from this recording.
  for (const turn of turns.slice(1)) choose(turn, local);
  has.mockClear();
  expect(choose(first, local)).toEqual(move);
  expect(has).not.toHaveBeenCalled();
  const row = rows[4]!;
  choose(draw({ board: new Uint32Array(row.columns), remaining: row.remaining }, rows[5]!.piece)!, local);
  has.mockClear();
  expect(choose(first, local)).toEqual(move);
  expect(has).toHaveBeenCalled();
});

test.if(Bun.env.GOLDEN === 'full')(
  'selector reproduces all 3,584 moves',
  () => replay(3584),
  3_600_000,
);

test('throws when no move reaches a listed board', () => {
  // Last piece of a bag on a board with a ten-high column: no landing is listed.
  const board = new Uint32Array(10);
  board[0] = 0x3ff;
  const turn = draw({ board, remaining: 1 }, 'O')!;
  expect(() => choose(turn, family)).toThrow('no legal reply');
});
