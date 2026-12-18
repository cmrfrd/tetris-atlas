import { expect, test } from 'vitest';
import { draw, initState, play } from '../src/engine/board';
import { EVERY_MOVE, actions, rustDegrees } from '../src/engine/pieces';
import { loadGame } from './fixture';

test('fixture has 3,584 answers and starts with I', () => {
  const game = loadGame();
  expect(game.length).toBe(3584);
  expect(game[0]).toMatchObject({ piece: 'I', degrees: 0, column: 0, lines: 0, remaining: 125 });
});

test('engine reproduces every board of the recorded game', () => {
  let state = initState();
  let lines = 0;
  for (const row of loadGame()) {
    const turn = draw(state, row.piece)!;
    const move = actions(row.piece)
      .concat(EVERY_MOVE)
      .find((m) => rustDegrees(row.piece, m.rotation) === row.degrees && m.column === row.column)!;
    const out = play(turn, move);
    if (out.kind !== 'played') throw new Error('not played');
    expect(out.lines).toBe(row.lines);
    expect(out.state.remaining).toBe(row.remaining);
    expect(Array.from(out.state.board)).toEqual(row.columns);
    state = out.state;
    lines += out.lines;
  }
  expect(lines).toBe(1430);
});

test('draw rejects a piece already taken from the bag', () => {
  const t = draw(initState(), 'I')!;
  expect(draw({ board: t.board, remaining: t.remaining }, 'I')).toBeNull();
});

test('a move past the right wall is invalid, not a loss', () => {
  expect(play(draw(initState(), 'I')!, { rotation: 0, column: 7 }).kind).toBe('invalid');
});

test('catalog sizes', () => {
  expect(actions('O').length).toBe(9);
  expect(actions('I').length).toBe(17);
  expect(actions('T').length).toBe(34);
  expect(EVERY_MOVE.length).toBe(40);
});
