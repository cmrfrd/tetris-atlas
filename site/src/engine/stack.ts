import { ROWS, type Board } from './board';
import type { Piece } from './pieces';
import type { Edge } from './routes';

export type Cell = [column: number, row: number];

/** Visual provenance only. Ownership has no effect on legal moves or merging. */
export interface Block {
  piece: Piece | null;
  cells: Cell[];
}

/** Collect occupied cells, optionally excluding the stack before a drop. */
export function occupied(board: Board, before?: Board): Cell[] {
  const cells: Cell[] = [];
  board.forEach((bits, col) => {
    if (before) bits &= ~before[col]!;
    for (; bits; bits &= bits - 1) cells.push([col, 31 - Math.clz32(bits & -bits)]);
  });
  return cells;
}

/** An indexed start may combine indigo cells with later colored placements.
 * Check that each occupied cell appears exactly once before resuming play. */
export function matchesBoard(stack: Block[], board: Board): boolean {
  const unseen = board.slice();
  for (const block of stack) {
    for (const [col, row] of block.cells) {
      if (!Number.isInteger(col) || !Number.isInteger(row) || row < 0 || row >= ROWS) return false;
      const bit = 1 << row;
      if (!(unseen[col]! & bit)) return false;
      unseen[col] = unseen[col]! ^ bit;
    }
  }
  return unseen.every((column) => column === 0);
}

export function landing(edge: Edge) {
  return { piece: edge.piece, cells: occupied(edge.landed, edge.before) };
}

export function settle(stack: Block[], edge: Edge): Block[] {
  const blocks = [...stack, landing(edge)];
  return edge.fullRows ? clearBlocks(blocks, edge.fullRows) : blocks;
}

/** Compact an already landed stack, preserving each cell's original color. */
export function clearBlocks(blocks: Block[], fullRows: number): Block[] {
  const result: Block[] = [];
  for (const block of blocks) {
    const cells: Cell[] = [];
    for (const [col, row] of block.cells) {
      const bit = 1 << row;
      if (fullRows & bit) continue;
      let y = row;
      for (let below = fullRows & (bit - 1); below; below &= below - 1) y--;
      cells.push([col, y]);
    }
    if (cells.length) result.push({ piece: block.piece, cells });
  }
  return result;
}
