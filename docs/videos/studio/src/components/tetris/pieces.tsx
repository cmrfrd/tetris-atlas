// The Tetris kit: the parts this video needs on top of the base kit.
import {Line, Node, Rect, Txt} from '@canvas-commons/2d';
import {type ThreadGenerator} from '@canvas-commons/core';

import {serif} from '../base/base';
import {ease, hidden, note} from '../base/motion';
import {ACCENT, COLOR, LINE, RADIUS, STEP_BACK, TIME, U, px} from '../base/tokens';

/**
 * What the seven accents mean in a Tetris video: the seven pieces. None
 * matches the arcade game's colouring.
 */
export const PIECE_COLOR = {
  I: ACCENT.rose,
  O: ACCENT.blue,
  T: ACCENT.yellow,
  S: ACCENT.violet,
  Z: ACCENT.green,
  L: ACCENT.teal,
  J: ACCENT.coral,
} as const;
export type PieceName = keyof typeof PIECE_COLOR;

/** The outline of a board: twice the weight of the pieces inside it. */
export const WALL = 2 * LINE;

export type Cell = [col: number, row: number];

/** Each piece lying flat, row 0 at the bottom. */
export const SHAPE: Record<PieceName, Cell[]> = {
  I: [[0, 0], [1, 0], [2, 0], [3, 0]],
  O: [[0, 0], [1, 0], [0, 1], [1, 1]],
  T: [[0, 0], [1, 0], [2, 0], [1, 1]],
  S: [[0, 0], [1, 0], [1, 1], [2, 1]],
  Z: [[1, 0], [2, 0], [0, 1], [1, 1]],
  L: [[0, 0], [1, 0], [2, 0], [2, 1]],
  J: [[0, 0], [1, 0], [2, 0], [0, 1]],
};
export const BAG = [...'IJLOSTZ'] as PieceName[];

/** The cell size of a full-size well. */
export const CELL = 1.2 * U;

interface BlockOptions {
  cell?: number;
  line?: number;
}

/**
 * A shape made of cells: a flat fill, then an ink line on every edge that
 * faces outside. The origin is the bottom-left corner of cell (0, 0).
 */
export function block(cells: Cell[], colour: string, {cell = CELL, line = LINE}: BlockOptions = {}): Node {
  const has = new Set(cells.map(([c, r]) => `${c},${r}`));
  const edges: [[number, number], [number, number]][] = [];
  for (const [c, r] of cells) {
    const l = c * cell;
    const b = -r * cell;
    const [rt, t] = [l + cell, b - cell];
    if (!has.has(`${c - 1},${r}`)) edges.push([[l, t], [l, b]]);
    if (!has.has(`${c + 1},${r}`)) edges.push([[rt, t], [rt, b]]);
    if (!has.has(`${c},${r - 1}`)) edges.push([[l, b], [rt, b]]);
    if (!has.has(`${c},${r + 1}`)) edges.push([[l, t], [rt, t]]);
  }
  return (
    <Node>
      {cells.map(([c, r]) => <Rect position={[(c + 0.5) * cell, -(r + 0.5) * cell]} size={cell + 1} fill={colour} />)}
      {edges.map(points => <Line points={points} stroke={COLOR.ink} lineWidth={line} lineCap="round" />)}
    </Node>
  ) as Node;
}

/** A piece by name, lying flat. */
export const piece = (name: PieceName, options: BlockOptions = {}): Node => block(SHAPE[name], PIECE_COLOR[name], options);

/**
 * The floor and walls of a well, heavier than the pieces, and its open top as
 * a row of dots. The origin is the well's bottom-left corner. The wall line
 * sits outside the well, so its inner edge meets the outer edge of a piece's
 * outline and covers nothing.
 *
 *        ·  ·  ·  ·  ·  ·  ·  ·    the top: dots of weight `line`, wall to wall
 *     ┃                        ┃
 *     ┃                        ┃   the walls and floor: weight 2 × `line`
 *     ┗━━━━━━━━━━━━━━━━━━━━━━━━┛
 *
 * Every board has its top drawn this way, whatever its height. The dots are a
 * child of the wall line, so they show and fade with it, and draw on with it:
 * when a scene draws the walls (`undrawn`, then `draw`), the dots come in from
 * the left as the walls go round, and finish together.
 */
export function walls(cols: number, rows: number, cell = CELL, line = LINE): Node {
  const wall = (<Line points={wallPoints(cols, rows, cell, line)} stroke={COLOR.ink} lineWidth={2 * line} lineCap="round" lineJoin="round" />) as Line;
  const top = dottedTop(cols, rows, cell, line);
  top.end(() => wall.end());
  wall.add(top);
  return wall;
}

/** The space between the centres of two dots of the top, for a line of weight `line`: about three dots' width clear between them. */
const DOT_PITCH = 4;

/**
 * The top of a board: round dots of weight `line` across from the inner face
 * of one wall to the other, at the height of the top row's upper edge. The
 * dots are spread evenly, so the clear space at each wall matches the space
 * between dots. (Dots, not dashes: a dashed outline means "still open, or an
 * empty slot".)
 */
function dottedTop(cols: number, rows: number, cell: number, line: number): Line {
  const [left, right] = [line / 2, cols * cell - line / 2];
  const gaps = Math.max(2, Math.round((right - left) / (DOT_PITCH * line)));
  const pitch = (right - left) / gaps;
  // A dash of length zero at the very end of a path may not be drawn, so the path runs a hair past the last dot.
  const points: [number, number][] = [[left + pitch, -rows * cell], [right - pitch + 0.5, -rows * cell]];
  return (<Line points={points} stroke={COLOR.ink} lineWidth={line} lineCap="round" lineDash={[0, pitch]} />) as Line;
}

/** The path of the walls, for scenes that draw them on. The walls are twice the weight `line` of the cells' outline. */
export function wallPoints(cols: number, rows: number, cell = CELL, line = LINE): [number, number][] {
  const out = line / 2;
  const [left, right, floor, top] = [-out, cols * cell + out, out, -rows * cell];
  return [[left, top], [left, floor], [right, floor], [right, top]];
}

/** One lettered tile of the bag. A spent tile keeps its letter and loses its fill. */
export function bagTile(name: PieceName, {spent = false, size = 0.95 * U}: {spent?: boolean; size?: number} = {}): Node {
  return (
    <Node>
      <Rect size={size} radius={RADIUS} fill={spent ? null : PIECE_COLOR[name]} stroke={COLOR.ink} lineWidth={LINE} />
      <Txt {...serif} fontSize={0.63 * size} fontStyle="italic" text={name} />
    </Node>
  ) as Node;
}

interface RowOptions {
  /** A tile's width. */
  size?: number;
  /** From the centre of one tile to the next. */
  pitch?: number;
  /** The tiles, left to right: the bag (I J L O S T Z) unless the row shows an order it was dealt in, or part of one. */
  order?: PieceName[];
}

/**
 * The bag as a row of tiles centred on the origin, tiles `size` wide and
 * `pitch` apart, one for each piece of `order`. Pieces already played are
 * spent. When one piece is the focus, the other tiles step back. Below 0.8
 * units a tile's letter falls under the 30 px floor, so a smaller row is not
 * made by scaling this one. The tiles are the row's children, in order.
 */
export function bagRow(played: PieceName[] = [], focus?: PieceName, {size = 0.95 * U, pitch = 1.45 * U, order = BAG}: RowOptions = {}): Node {
  const row = new Node({});
  order.forEach((name, i) => {
    const tile = bagTile(name, {spent: played.includes(name), size});
    tile.x((i - (order.length - 1) / 2) * pitch);
    if (focus && name !== focus) tile.opacity(STEP_BACK);
    row.add(tile);
  });
  return row;
}

/**
 * The bag above its board: a row of small tiles (0.8 units, the smallest
 * whose letters stay at the 30 px floor, 0.92 apart) centred at (x, y) in
 * units. Pieces already played are spent. It starts hidden. Over the standard
 * board, `BAG_ABOVE` (in well.tsx) is the place.
 */
export function bagAbove(played: PieceName[], x: number, y: number, {size = 0.8 * U, pitch = 0.92 * U, order}: RowOptions = {}): Node {
  const row = hidden(bagRow(played, undefined, {size, pitch, order}));
  row.position(px(x, y));
  return row;
}

/** The pieces already played from a bag, given those still left in it. */
export const playedFrom = (left: PieceName[]): PieceName[] => BAG.filter(name => !left.includes(name));

/** The left edge of each piece when `order` stands in a row centred on x = 0, `gap` apart, in engine pixels. */
export function pieceLefts(order: PieceName[], cell: number, gap: number): Map<PieceName, number> {
  const total = order.reduce((sum, name) => sum + extent(name)[0] * cell, 0) + gap * (order.length - 1);
  const lefts = new Map<PieceName, number>();
  let x = -total / 2;
  for (const name of order) {
    lefts.set(name, x);
    x += extent(name)[0] * cell + gap;
  }
  return lefts;
}

/** The seven pieces standing in a row on y = 0, centred on the origin. The pieces are the row's children, in order. */
export function pieceRow(cell: number, gap: number, order: PieceName[] = [...'IOTSZLJ'] as PieceName[]): Node {
  const lefts = pieceLefts(order, cell, gap);
  const row = new Node({});
  for (const name of order) {
    const shape = piece(name, {cell});
    shape.x(lefts.get(name)!);
    row.add(shape);
  }
  return row;
}

/** The opening the sample slides use: L, O, I, Z, J placed, T to come. */
export const OPENING: [piece: PieceName, cells: Cell[]][] = [
  ['L', [[5, 0], [6, 0], [7, 0], [7, 1]]],
  ['O', [[8, 0], [9, 0], [8, 1], [9, 1]]],
  ['I', [[4, 0], [4, 1], [4, 2], [4, 3]]],
  ['Z', [[0, 1], [1, 1], [1, 0], [2, 0]]],
  ['J', [[5, 1], [6, 1], [6, 2], [6, 3]]],
];
/** T, turned, lands here and completes the second row. */
export const OPENING_T: Cell[] = [[2, 1], [3, 0], [3, 1], [3, 2]];

const ABOVE = 18 * U;

/** Start a piece above the frame; `land` brings it down. The Tetris entrance. */
export function raised<T extends Node>(node: T): T {
  node.y(node.y() - ABOVE);
  return node;
}
export function* land(node: Node, time: number = TIME.move, chime?: Chime): ThreadGenerator {
  yield* node.y(node.y() + ABOVE, time, ease);
  if (chime !== undefined) ring(chime);
}

/**
 * The note a piece rings as it lands: its step on the scale, or the step with
 * a gain and an octave (as `note` takes them). It sounds on the frame the
 * piece comes to rest, never as it starts to fall.
 */
export type Chime = number | readonly [step: number, gain?: number, octave?: number];

/** Ring a chime now. */
export const ring = (chime: Chime): void => (typeof chime === 'number' ? note(chime) : note(...chime));

/** A bag tile that has been played loses its fill; a fresh bag gives it back. */
export function* spend(tile: Node, name: PieceName, time: number = TIME.quick): ThreadGenerator {
  yield* (tile.children()[0] as Rect).fill(`${PIECE_COLOR[name]}00`, time, ease);
}
export function* refill(tile: Node, name: PieceName, time: number = TIME.move): ThreadGenerator {
  yield* (tile.children()[0] as Rect).fill(PIECE_COLOR[name], time, ease);
}

/** A piece's width and height in cells. */
export const extent = (name: PieceName): [number, number] => [
  Math.max(...SHAPE[name].map(([col]) => col)) + 1,
  Math.max(...SHAPE[name].map(([, row]) => row)) + 1,
];

/** A small piece centred on a point given in units. It starts hidden. */
export function glyph(name: PieceName, centre: [number, number], cell: number): Node {
  const [width, height] = extent(name);
  const node = hidden(piece(name, {cell}));
  const [x, y] = px(centre[0], centre[1]);
  node.position([x - (width * cell) / 2, y + (height * cell) / 2]);
  return node;
}

/** A piece standing on the line y, centred across on x (both in units). It starts hidden. */
export function standing(name: PieceName, x: number, y: number, cell: number): Node {
  const node = hidden(piece(name, {cell}));
  node.position([px(x, 0)[0] - (extent(name)[0] * cell) / 2, px(0, y)[1]]);
  return node;
}

/** A hole's mark: a small ink cross, its arms 0.2 of a cell, centred on its own origin. */
export function holeCross(cell: number): Node {
  const arm = 0.2 * cell;
  const mark = new Node({});
  mark.add(<Line points={[[-arm, -arm], [arm, arm]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
  mark.add(<Line points={[[-arm, arm], [arm, -arm]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
  return mark;
}
