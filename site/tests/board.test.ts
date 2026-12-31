import { expect, test } from 'bun:test';
import {
  cellCount,
  COLUMNS,
  draw,
  dropInto,
  inBounds,
  initState,
  nodeValid,
  play,
  ROWS,
} from '../src/engine/board';
import { stateFromId, stateId } from '../src/engine/state-id';
import {
  EVERY_MOVE,
  FULL_BAG,
  PIECES,
  actions,
  pieceMask,
  piecesLeft,
  rustDegrees,
  shapeWidth,
} from '../src/engine/pieces';
import { loadGame } from './fixture';

test('an Atlas node must be in bounds and already cleared', () => {
  const state = initState();
  expect(nodeValid(state)).toBe(true);
  for (const remaining of [-1, 0.5, FULL_BAG + 1]) {
    expect(inBounds({ ...state, remaining })).toBe(false);
    expect(nodeValid({ ...state, remaining })).toBe(false);
  }
  state.board[0] = 1 << ROWS;
  expect(nodeValid(state)).toBe(false);
  state.board.fill(1);
  expect(inBounds(state)).toBe(true);
  expect(nodeValid(state)).toBe(false);
});

test('a vertical I clears four rows at either wall and rejects the adjacent outside column', () => {
  for (const column of [0, COLUMNS - 1]) {
    const state = initState();
    state.board.fill(0b1111);
    state.board[column] = 0;
    const turn = draw(state, 'I')!;
    const outside = column === 0 ? -1 : COLUMNS;
    const move = { column: outside, rotation: 1 } as const;
    expect(dropInto(state.board, 'I', move, new Uint32Array(COLUMNS))).toBe(false);
    expect(play(turn, move).kind).toBe('invalid');
    const out = play(turn, { column, rotation: 1 });
    expect(out).toMatchObject({ kind: 'played', lines: 4, fullRows: 0b1111 });
    if (out.kind === 'played') expect(out.state.board).toEqual(initState().board);
  }
});

test('an O rests on the taller column when its right side is one cell higher', () => {
  const { board } = initState();
  board[COLUMNS - 1] = 1;
  const landed = new Uint32Array(COLUMNS);
  expect(dropInto(board, 'O', { column: COLUMNS - 2, rotation: 0 }, landed)).toBe(true);
  expect(landed.slice(-2)).toEqual(Uint32Array.of(0b110, 0b111));
});

test('a row that clears can rescue an I above the ceiling', () => {
  const state = initState();
  state.board.fill(1 << (ROWS - 2));
  state.board[0] = 1 << (ROWS - 4);
  const turn = draw(state, 'I')!;
  const move = { column: 0, rotation: 1 } as const;
  const out = play(turn, move);
  expect(out.kind).toBe('played');
  if (out.kind !== 'played') return;
  expect(out.landed[0]! >>> ROWS).toBe(1);
  expect(out.fullRows).toBe(1 << (ROWS - 2));
  expect(out.state.board[0]! >>> (ROWS - 1)).toBe(1);
  state.board[1] = 0;
  expect(play(turn, move).kind).toBe('topout');
});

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
    expect(stateFromId(stateId(out.state))).toEqual({
      board: out.state.board,
      remaining: out.state.remaining || FULL_BAG,
    });
    expect(cellCount(out.state.board)).toBe(cellCount(state.board) + 4 - COLUMNS * row.lines);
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

test('the standard board and bag agree with the native graph', () => {
  expect(initState().board).toHaveLength(10);
  expect(ROWS).toBe(20);
  expect(initState().remaining).toBe(127);
  expect(PIECES).toEqual(['O', 'I', 'S', 'Z', 'T', 'L', 'J']);
  expect(PIECES.map(pieceMask)).toEqual([1, 2, 4, 8, 16, 32, 64]);
});

test('crossing a bag boundary immediately offers all seven draws', () => {
  expect(Array.from({ length: 15 }, (_, i) => piecesLeft(i))).toEqual([
    7, 6, 5, 4, 3, 2, 1, 7, 6, 5, 4, 3, 2, 1, 7,
  ]);
});

test('width and native rotation agree even for repeated orientations', () => {
  for (const piece of PIECES) {
    const rotations = [0, 1, 2, 3] as const;
    const horizontal = piece === 'I' ? 4 : piece === 'O' ? 2 : 3;
    const vertical = piece === 'I' ? 1 : 2;
    expect(rotations.map((r) => shapeWidth(piece, r))).toEqual([
      horizontal, vertical, horizontal, vertical,
    ]);
    expect(rotations.map((r) => rustDegrees(piece, r))).toEqual(
      piece === 'J' ? [0, 270, 180, 90] : [0, 90, 180, 270],
    );
  }
});

test('catalogs enumerate every fitting column in rotation order', () => {
  // Independent counts for each distinct orientation, in player order.
  function moves(...counts: number[]) {
    return ([0, 1, 2, 3] as const).flatMap((rotation) =>
      Array.from({ length: counts[rotation] ?? 0 }, (_, column) => ({ rotation, column })),
    );
  }
  expect(actions('O')).toEqual(moves(9));
  expect(actions('I')).toEqual(moves(7, 10));
  for (const piece of ['S', 'Z'] as const) expect(actions(piece)).toEqual(moves(8, 9));
  for (const piece of ['T', 'L', 'J'] as const) expect(actions(piece)).toEqual(moves(8, 9, 8, 9));
  // The exhaustive fallback also tries out-of-bounds and repeated shapes.
  expect(EVERY_MOVE).toEqual(moves(10, 10, 10, 10));
});
