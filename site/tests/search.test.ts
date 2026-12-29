import { expect, test, vi } from 'bun:test';
import { draw, initState, play, type State, type Turn } from '../src/engine/board';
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
  expect(choose(turn, family)).toEqual(winners[0]!);
  expect(turn.board).toEqual(original);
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
