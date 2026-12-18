import { expect, test } from 'vitest';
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

test.runIf(process.env.GOLDEN === 'full')(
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
