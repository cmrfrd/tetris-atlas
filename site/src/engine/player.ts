// One turn of play. After seeing the current piece, pick the first placement
// from which every possible order of the rest of the bag can still be played
// through to a resting board. Nothing is stored between turns.
// Ported from proofs-bend/Tetris/RefillPlayer.bend and RefillExact.bend.
import { COLUMNS, clearRows, dropInto, fullRows, isLost, type Board, type State, type Turn } from './board';
import type { Family } from './family';
import { EVERY_MOVE, PIECES, actions, pieceMask, type Move, type Piece } from './pieces';

const I_BIT = pieceMask('I');
const O_BIT = pieceMask('O');

// Cells above the lowest gap of a column: `c & (c + 1)` drops the solid run
// at the bottom. A hard drop cannot fill a covered hole, so every row holding
// such a cell must clear before the board can be hole-free again.
function forcedRows(board: Board): number {
  let rows = 0;
  for (let i = 0; i < COLUMNS; i++) rows |= board[i]! & (board[i]! + 1);
  return rows;
}

// One bit per column that lacks a cell on some forced row.
function gapColumns(board: Board, rows: number): number {
  let columns = 0;
  for (let i = 0; i < COLUMNS; i++) if ((board[i]! & rows) !== rows) columns |= 1 << i;
  return columns;
}

// Spend one piece of width `w` starting at the first uncovered column.
function cover(gaps: number, w: number): number {
  const first = gaps & -gaps;
  return gaps & ~((first << w) - 1);
}

function possible(gaps: number, x: number, y: number): boolean {
  return cover(cover(gaps, x), y) === 0 || cover(cover(gaps, y), x) === 0;
}

const widest = (bag: number): number => ((bag & I_BIT) === 0 ? 3 : 4);
const narrowest = (bag: number): number => ((bag & O_BIT) === 0 ? 3 : 2);

function two(gaps: number, bag: number): boolean {
  return possible(gaps, widest(bag), narrowest(bag));
}

function three(gaps: number, bag: number): boolean {
  const x = widest(bag);
  const y = narrowest(bag);
  return (
    two(cover(gaps, 3), bag) || possible(cover(gaps, x), y, 3) || possible(cover(gaps, y), x, 3)
  );
}

// Can the pieces still to come reach every column that needs a cell?
function reachable(left: number, gaps: number, bag: number): boolean {
  if (left === 1) return cover(gaps, bag === O_BIT ? 2 : widest(bag)) === 0;
  if (left === 2) return two(gaps, bag);
  if (left === 3) return three(gaps, bag);
  return true;
}

// Every empty cell on a forced row costs one of the cells still to be placed.
function affordable(board: Board, rows: number, left: number): boolean {
  let cost = 0;
  for (let i = 0; i < COLUMNS; i++) {
    let missing = rows & ~board[i]!;
    while (missing !== 0) {
      missing &= missing - 1;
      cost++;
    }
  }
  return cost <= 4 * left;
}

/**
 * A quick rejection: false only when `left` more pieces cannot possibly
 * leave a hole-free board. It never denies a move on its own; `choose`
 * falls back to an unpruned search when the pruned one finds nothing.
 */
export function feasible(left: number, state: State): boolean {
  const rows = forcedRows(state.board);
  if (!reachable(left, gapColumns(state.board, rows), state.remaining)) return false;
  return rows === 0 || affordable(state.board, rows, left);
}

// One scratch board per ply, so the search allocates nothing.
const scratch: Board[] = Array.from({ length: 9 }, () => new Uint32Array(COLUMNS));

const CATALOG: readonly (readonly Move[])[] = PIECES.map((piece) => actions(piece));

/**
 * `board` is a position reached with `left` pieces still in the bag `bag`.
 * True when every order of those pieces can be answered through to a
 * resting board.
 */
function wins(family: Family, pruned: boolean, left: number, board: Board, bag: number): boolean {
  if (left === 0) return bag === 0 && family.has(board);
  if (pruned && !feasible(left, { board, remaining: bag })) return false;
  const next = scratch[left]!;
  for (let p = 0; p < PIECES.length; p++) {
    const bit = 1 << p;
    if ((bag & bit) === 0) continue;
    const piece = PIECES[p]!;
    const moves = pruned ? CATALOG[p]! : EVERY_MOVE;
    let answered = false;
    for (let m = 0; m < moves.length; m++) {
      if (!dropInto(board, piece, moves[m]!, next)) continue;
      clearRows(next, fullRows(next));
      if (isLost(next)) continue;
      if (wins(family, pruned, left - 1, next, bag & ~bit)) {
        answered = true;
        break;
      }
    }
    if (!answered) return false;
  }
  return true;
}

function firstWinning(
  family: Family,
  pruned: boolean,
  turn: Turn,
  left: number,
  moves: readonly Move[],
): Move | null {
  const next = scratch[left + 1]!;
  for (const move of moves) {
    if (!dropInto(turn.board, turn.current, move, next)) continue;
    clearRows(next, fullRows(next));
    if (isLost(next)) continue;
    if (wins(family, pruned, left, next, turn.remaining)) return move;
  }
  return null;
}

function popcount(bits: number): number {
  let count = 0;
  for (; bits !== 0; bits &= bits - 1) count++;
  return count;
}

/** The move to play. Throws when no placement keeps every order playable. */
export function choose(turn: Turn, family: Family): Move {
  const left = popcount(turn.remaining);
  const move =
    firstWinning(family, true, turn, left, actions(turn.current as Piece)) ??
    firstWinning(family, false, turn, left, EVERY_MOVE);
  if (!move) throw new Error('no legal reply');
  return move;
}
