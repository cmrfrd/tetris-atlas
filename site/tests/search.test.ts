import { expect, test, vi } from 'bun:test';
import * as game from '../src/engine/board';
import { draw, initState, play, ROWS, type State, type Turn } from '../src/engine/board';
import { Family } from '../src/engine/family';
import {
  actions,
  available,
  EVERY_MOVE,
  pieceMask,
  type Move,
  type Piece,
} from '../src/engine/pieces';
import { choose } from '../src/engine/player';
import { readGaps } from './fixture';

test('the first winning placement must answer both orders of the last two draws', () => {
  const family = Family.decode(readGaps());
  // Before the L on draw 54 of the native recording. Check this short suffix
  // with ordinary play, without the selector's pruning, hints or scratch boards.
  const turn: Turn = {
    board: Uint32Array.of(127, 127, 31, 31, 7, 3, 1, 1, 1, 0),
    current: 'L',
    remaining: pieceMask('S') | pieceMask('Z'),
  };

  function canAnswer(state: State, piece: Piece): boolean {
    const next = draw(state, piece)!;
    return EVERY_MOVE.some((move) => wins(next, move));
  }

  function wins(current: Turn, move: Move): boolean {
    const result = play(current, move);
    if (result.kind !== 'played') return false;
    const { state } = result;
    if (!state.remaining) return family.has(state.board);
    return available(state.remaining).every((piece) => canAnswer(state, piece));
  }

  const tempting = play(turn, { rotation: 0, column: 7 });
  if (tempting.kind !== 'played') throw new Error('expected legal L');
  expect(canAnswer(tempting.state, 'S')).toBe(true);
  expect(canAnswer(tempting.state, 'Z')).toBe(false);
  const winners = actions('L').filter((move) => wins(turn, move));
  expect(winners).toEqual([
    { rotation: 1, column: 6 },
    { rotation: 2, column: 7 },
    { rotation: 3, column: 3 },
  ]);
  const original = turn.board.slice();
  using drops = vi.spyOn(game, 'dropInto');
  expect(choose(turn, family)).toEqual(winners[0]!);
  expect(turn.board).toEqual(original);

  // Z at column six worked under the tempting L. On the next branch the
  // hint fails, so the search must still try every other Z exactly once.
  const attempts = drops.mock.calls;
  const start = attempts.findIndex(([, piece, move]) => piece === 'L' && move.rotation === 1);
  const catalog = actions('Z');
  const hint = catalog[6]!;
  const retry = attempts.slice(start + 2, start + 2 + catalog.length);
  expect(retry.every(([, piece]) => piece === 'Z')).toBe(true);
  expect(retry.map(([, , move]) => move)).toEqual([hint, ...catalog.filter((m) => m !== hint)]);
});

test('a winning continuation is shared across different moves reaching the same board and bag', () => {
  const family = Family.decode(readGaps());
  const has = vi.spyOn(family, 'has');
  const remaining = pieceMask('T');
  const first: Move = { rotation: 0, column: 0 };
  // O clears two rows. I clears one. Both leave an empty board with T left.
  const twoRows = initState().board.fill(3, 2);
  const oneRow = initState().board.fill(1, 4);
  expect(choose({ board: twoRows, current: 'O', remaining }, family)).toEqual(first);
  expect(has).toHaveBeenCalled();
  has.mockClear();
  expect(choose({ board: oneRow, current: 'I', remaining }, family)).toEqual(first);
  expect(has).not.toHaveBeenCalled();
});

test('both L and O can cover the gap after T at the right wall', () => {
  const family = Family.decode(readGaps());
  const turn: Turn = {
    board: Uint32Array.of(3, 3, 3, 0, 15, 7, 7, 3, 1, 1),
    current: 'T',
    remaining: pieceMask('L') | pieceMask('O'),
  };
  // Draw 131. A wrong span lookup skips this winner and returns a later T.
  expect(choose(turn, family)).toEqual({ rotation: 0, column: 7 });
});

test('the first recorded O prunes unreachable fills before dropping the remaining pieces', () => {
  const family = Family.decode(readGaps());
  const turn: Turn = {
    board: Uint32Array.of(1, 1, 3, 7, 4, 3, 1, 1, 0, 0),
    current: 'O',
    remaining: pieceMask('L') | pieceMask('T') | pieceMask('Z'),
  };
  using drops = vi.spyOn(game, 'dropInto');
  expect(choose(turn, family)).toEqual({ rotation: 0, column: 0 });
  // A cold search needs 42 drops. Missing either the material or placement
  // span check takes over 190. Bound the work independently of clock speed.
  expect(drops.mock.calls.length).toBeLessThan(100);
  const boards = new Set(drops.mock.calls.map(([, , , out]) => out));
  expect(boards.size).toBe(4);
  expect(boards.has(turn.board)).toBe(false);
});

test('neither a top-out now nor one on the next draw can reach a refill', () => {
  const family = Family.decode(readGaps());
  const has = vi.spyOn(family, 'has');
  const { board } = initState();
  // Only vertical I can fit. No O can follow it, even on the retry.
  for (let i = 0; i < board.length; i += 2) board[i] = (1 << ROWS) - 1;
  expect(() => choose({ board, current: 'O', remaining: 0 }, family)).toThrow('no legal reply');
  expect(() => choose({ board, current: 'I', remaining: pieceMask('O') }, family)).toThrow(
    'no legal reply',
  );
  expect(has).not.toHaveBeenCalled();
});

// An O at column eight overhangs this ten-cell tower. The last I cannot
// fill the holes. All other O placements leave solid columns.
function tower(): Turn {
  const { board } = initState();
  board[9] = 0x3ff;
  return { board, current: 'O', remaining: pieceMask('I') };
}

test('a failed search retries every rotation at both depths, even with cached losses', () => {
  const family = Family.decode(readGaps());
  const has = vi.spyOn(family, 'has');
  const turn = tower();
  const optimized = (actions('O').length - 1) * actions('I').length;
  // All four O rotations fit at nine columns. Each I has two horizontal
  // rotations at seven columns and two vertical rotations at ten columns.
  const exhaustive = 4 * 9 * (2 * 7 + 2 * 10);
  expect(() => choose(turn, family)).toThrow('no legal reply');
  expect(has).toHaveBeenCalledTimes(optimized + exhaustive);
  has.mockClear();
  expect(() => choose(turn, family)).toThrow('no legal reply');
  expect(has).toHaveBeenCalledTimes(exhaustive);
});

test('the last O tries distinct placements before retrying all four rotations', () => {
  const family = Family.decode(readGaps());
  const has = vi.spyOn(family, 'has');
  expect(() => choose({ ...tower(), remaining: 0 }, family)).toThrow('no legal reply');
  expect(has).toHaveBeenCalledTimes(9 + 4 * 9);
});

test('the exhaustive retry can return a move pruned by the solid-column assumption', () => {
  const family = Family.decode(readGaps());
  // Only this test admits a non-solid refill. It forces a successful retry
  // without changing either catalog or the production membership index.
  const turn = tower();
  const move = { rotation: 0, column: 8 } as const;
  const overhang = play(turn, move);
  if (overhang.kind !== 'played') throw new Error('expected legal O');
  const finish = play(draw(overhang.state, 'I')!, { rotation: 0, column: 6 });
  if (finish.kind !== 'played') throw new Error('expected legal I');
  expect(family.has(finish.state.board)).toBe(false);
  vi.spyOn(family, 'has').mockImplementation((board) =>
    board.every((bits, i) => bits === finish.state.board[i]),
  );
  expect(choose(turn, family)).toEqual(move);
});
