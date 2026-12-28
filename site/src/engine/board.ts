// The fixed game: 10 columns by 20 rows, hard drop, no hold, no preview.
// A board is ten column masks, left to right, with bit 0 at the floor.
// Ported from proofs-bend/Tetris/Game.bend.
import { FULL_BAG, pieceMask, shape, type Move, type Piece } from './pieces.ts';

export const COLUMNS = 10;
export const ROWS = 20;

export type Board = Uint32Array;

/** `remaining` uses bits 0..6. Zero means the next draw opens a fresh bag. */
export interface State {
  board: Board;
  remaining: number;
}

export interface Turn {
  board: Board;
  remaining: number;
  current: Piece;
}

type Outcome =
  | { kind: 'invalid' }
  | { kind: 'topout' }
  | {
      kind: 'played';
      state: State;
      lines: number;
      /** The board after the drop and before any row clears. */
      landed: Board;
      /** Rows of `landed` that cleared, as a mask. */
      fullRows: number;
    };

const INVALID: Outcome = { kind: 'invalid' };
const TOPOUT: Outcome = { kind: 'topout' };
const CELLS = 0xf0000000;

export function initState(): State {
  return { board: new Uint32Array(COLUMNS), remaining: FULL_BAG };
}

export function cellCount(board: Board): number {
  let count = 0;
  for (let bits of board) for (; bits; bits &= bits - 1) count++;
  return count;
}

/** Null rejects a piece already taken from this bag. */
export function draw(state: State, piece: Piece): Turn | null {
  const mask = state.remaining === 0 ? FULL_BAG : state.remaining;
  const bit = pieceMask(piece);
  if ((mask & bit) === 0) return null;
  return { board: state.board, remaining: mask & ~bit, current: piece };
}

export function columnHeight(bits: number): number {
  return 32 - Math.clz32(bits);
}

export function fullRows(board: Board): number {
  let mask = 0xffffffff;
  for (let i = 0; i < COLUMNS; i++) mask &= board[i]!;
  return mask >>> 0;
}

export function isLost(board: Board): boolean {
  let any = 0;
  for (let i = 0; i < COLUMNS; i++) any |= board[i]!;
  return any >>> ROWS !== 0;
}

/**
 * Drop `piece` at `move` onto `board`, writing the result into `out`.
 * Returns false, leaving `out` unspecified, when the shape does not fit
 * between the walls.
 */
export function dropInto(board: Board, piece: Piece, move: Move, out: Board): boolean {
  const columns = shape(piece, move.rotation);
  const width = columns.length;
  if (move.column < 0 || move.column > COLUMNS - width) return false;
  // How far each packed column must shift down before it rests on the stack.
  let shift = 32;
  for (let i = 0; i < width; i++) {
    const packed = columns[i]!;
    const distance = 28 + (packed & 3) - columnHeight(board[move.column + i]!);
    if (distance < shift) shift = distance;
  }
  out.set(board);
  for (let i = 0; i < width; i++) {
    out[move.column + i] = out[move.column + i]! | ((columns[i]! & CELLS) >>> shift);
  }
  return true;
}

/** Remove the rows in `mask` from `board` in place; returns how many. */
export function clearRows(board: Board, mask: number): number {
  let lines = 0;
  while (mask !== 0) {
    const keep = ((mask & -mask) >>> 0) - 1;
    for (let i = 0; i < COLUMNS; i++) {
      const bits = board[i]!;
      board[i] = (bits & keep) | ((bits >>> 1) & ~keep);
    }
    mask = ((mask & keep) | ((mask >>> 1) & ~keep)) >>> 0;
    lines++;
  }
  return lines;
}

/** Rows clear before the loss test. Invalid is not a loss. */
export function play(turn: Turn, move: Move): Outcome {
  const landed = new Uint32Array(COLUMNS);
  if (!dropInto(turn.board, turn.current, move, landed)) return INVALID;
  const full = fullRows(landed);
  const board = landed.slice();
  const lines = clearRows(board, full);
  if (isLost(board)) return TOPOUT;
  return {
    kind: 'played',
    state: { board, remaining: turn.remaining },
    lines,
    landed,
    fullRows: full,
  };
}

/** IDs describe cell occupancy even before checking the graph's clear rule. */
export function inBounds({ board, remaining }: State): boolean {
  return (
    board.length === COLUMNS &&
    Number.isInteger(remaining) &&
    remaining >= 0 &&
    remaining <= FULL_BAG &&
    !isLost(board)
  );
}

/** No full row, nothing at row 20 or above, and a well-formed bag mask. */
export function nodeValid(state: State): boolean {
  return inBounds(state) && fullRows(state.board) === 0;
}
