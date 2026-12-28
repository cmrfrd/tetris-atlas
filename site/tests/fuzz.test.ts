import { expect, test } from 'bun:test';
import { COLUMNS, ROWS, draw, initState, play, type Board, type State } from '../src/engine/board';
import { classOf, cycle, projectPartition } from '../src/engine/network';
import { FULL_BAG, PIECES, ROTATIONS, shape, type Move, type Piece } from '../src/engine/pieces';
import { stateFromId, stateId } from '../src/engine/state-id';

const SEED = 0x41544c41;
const CASES = 512;

// Reproducible cases, independent of playback randomness and test order.
function generator(seed: number) {
  return (limit: number) => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return Math.floor(((seed >>> 0) / 2 ** 32) * limit);
  };
}

// Read only the shape from the engine. Slide individual cells until blocked,
// then compact complete rows from the bottom up, without the bitboard helpers.
function simulate(board: Board, piece: Piece, move: Move) {
  const cells: [number, number][] = [];
  shape(piece, move.rotation).forEach((mask, i) => {
    for (let y = 0; y < 4; y++) if (mask & (1 << (28 + y))) cells.push([move.column + i, y]);
  });
  if (cells.some(([x]) => x < 0 || x >= COLUMNS)) return { kind: 'invalid' } as const;
  let bottom = ROWS;
  while (cells.every(([x, y]) => bottom + y > 0 && !(board[x]! & (1 << (bottom + y - 1)))))
    bottom--;
  const landed = board.slice();
  for (const [x, y] of cells) landed[x]! |= 1 << (bottom + y);
  const next = new Uint32Array(COLUMNS);
  let fullRows = 0,
    lines = 0;
  for (let row = 0; row < ROWS + 4; row++) {
    if (landed.every((column) => column & (1 << row))) {
      fullRows |= 1 << row;
      lines++;
    } else {
      landed.forEach((column, x) => {
        if (column & (1 << row)) next[x]! |= 1 << (row - lines);
      });
    }
  }
  if (next.some((column) => column >= 2 ** ROWS)) return { kind: 'topout' } as const;
  return { kind: 'played', landed, fullRows, lines, board: next } as const;
}

test('seeded drops agree with a cell simulation including both walls, clears and topout', () => {
  const sample = generator(SEED);
  const seen = new Set<string>();
  for (let i = 0; i < CASES; i++) {
    const piece = PIECES[sample(PIECES.length)]!;
    const rotation = ROTATIONS[sample(ROTATIONS.length)]!;
    const column = sample(COLUMNS + 2) - 1;
    const state = initState();
    const height = sample(ROWS + 1);
    for (let row = 0; row < height; row++) {
      const gap = sample(COLUMNS);
      for (let x = 0; x < COLUMNS; x++) if (x !== gap && sample(4)) state.board[x]! |= 1 << row;
    }
    const before = state.board.slice();
    const ref = simulate(before, piece, { rotation, column });
    const out = play(draw(state, piece)!, { rotation, column });
    expect(out.kind).toBe(ref.kind);
    expect(state.board).toEqual(before);
    seen.add(ref.kind);
    if (out.kind === 'played' && ref.kind === 'played') {
      expect(out.fullRows).toBe(ref.fullRows);
      expect(out.lines).toBe(ref.lines);
      expect(out.landed).toEqual(ref.landed);
      expect(out.state.board).toEqual(ref.board);
      if (ref.lines) seen.add('clear');
    }
  }
  expect([...seen].sort()).toEqual(['clear', 'invalid', 'played', 'topout']);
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

test('seeded boards and damaged IDs never silently lose cells or bag bits', () => {
  const sample = generator(SEED);
  for (let i = 0; i < CASES; i++) {
    const board = Uint32Array.from({ length: COLUMNS }, () => sample(1 << ROWS));
    const remaining = sample(FULL_BAG + 1);
    const id = stateId({ board, remaining });
    expect(stateFromId(id)).toEqual({ board, remaining: remaining || FULL_BAG });
    const k = sample(id.length);
    expect(stateFromId(id.slice(0, k) + '!' + id.slice(k + 1))).toBeUndefined();
    const decoded = stateFromId(id.slice(0, k) + id.slice(k + 1));
    // Edits may form another valid ID. Such values must remain canonicalizable.
    if (decoded) expect(stateFromId(stateId(decoded))).toEqual(decoded);
  }
});

test('draw legality, refills and cell class advance agree for all bag masks', () => {
  for (let remaining = 0; remaining <= FULL_BAG; remaining++) {
    const state: State = { ...initState(), remaining };
    const group = cycle[projectPartition(state)]!;
    const mask = remaining || FULL_BAG;
    for (const [i, piece] of PIECES.entries()) {
      const turn = draw(state, piece);
      const edge = group.edges.find((e) => e.piece === piece);
      if (!(mask & (1 << i))) {
        expect(turn).toBeNull();
        expect(edge).toBeUndefined();
      } else {
        const next = mask ^ (1 << i);
        expect(turn?.remaining).toBe(next);
        expect(cycle[edge!.to]!.remaining).toBe(next || FULL_BAG);
        expect(classOf(edge!.to)).toBe(4);
      }
    }
  }
});
