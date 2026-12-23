// Real play, replayed. The moves come from the certificate's stored replies
// (tools/make-graph.py writes src/components/tetris/data/walk.json), so every stack drawn from
// here is a position the strategy actually reaches.
import {Node} from '@canvas-commons/2d';

import data from './data/walk.json';
import {slate} from '../base/base';
import {COLOR} from '../base/tokens';
import {block, type Cell, PIECE_COLOR, type PieceName} from './pieces';

/** One cell of a stack, and the placement that put it there. */
/** Cells that came from no piece: a stack a scene starts from. They are drawn in the board's neutral colour. */
export const GROUND = 'ground' as const;
export type Owned = [col: number, row: number, piece: PieceName | typeof GROUND, placement: number];

export interface Step {
  piece: PieceName;
  /** Where the piece lands, before any line clears. */
  cells: Cell[];
  /** The rows this piece completes. */
  clears: number[];
}

export interface Bag {
  order: string;
  steps: Step[];
  /** The stack once the bag is played. */
  rest: Owned[];
  heights: number[];
  /** Cells on the board, and lines cleared since the start, once the bag is played. */
  cells: number;
  lines: number;
  /** The last digit of `cells`. */
  digit: number;
  /** An address for the resting board inside its group: the left five column heights, and the right five, each read as a base-7 number. */
  address: [number, number];
  /** How many boards this bag could have ended on, over all 5,040 orders. */
  landings: number;
  /** The column heights of six of the other boards it could have ended on. */
  others: number[][];
  /** For each of those, one order of the bag that ends on it. */
  otherOrders: string[];
}

/** Fifteen bags from the empty board. */
export const WALK = data.bags as unknown as Bag[];

/** A stack drawn as the pieces that built it: one outlined block for each placement still on the board. */
export function stack(cells: Owned[], cell: number): Node {
  const placements = new Map<number, {name: PieceName | typeof GROUND; cells: Cell[]}>();
  for (const [col, row, name, placement] of cells) {
    if (!placements.has(placement)) placements.set(placement, {name, cells: []});
    placements.get(placement)!.cells.push([col, row]);
  }
  const node = new Node({});
  for (const {name, cells: own} of placements.values()) node.add(block(own, name === GROUND ? slate(COLOR.sky) : PIECE_COLOR[name], {cell}));
  return node;
}

/** The stack after a step: the new cells added, full rows removed, the rest moved down. */
export function after(cells: Owned[], step: Step, placement: number): Owned[] {
  const all: Owned[] = [...cells, ...step.cells.map(([col, row]): Owned => [col, row, step.piece, placement])];
  return all
    .filter(([, row]) => !step.clears.includes(row))
    .map(([col, row, name, n]): Owned => [col, row - step.clears.filter(full => full < row).length, name, n]);
}
