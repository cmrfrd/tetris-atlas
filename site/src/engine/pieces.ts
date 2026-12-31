// Pieces, their shapes and the move catalogs. Order and geometry follow
// proofs-bend/Tetris/Game.bend, which follows crates/tetris-game.
import { COLUMNS } from './geometry.ts';

export const PIECE_CELLS = 4;
export const PIECES = ['O', 'I', 'S', 'Z', 'T', 'L', 'J'] as const;
export type Piece = (typeof PIECES)[number];

/** R0, R90, R180, R270 in the Bend naming. */
type Rotation = 0 | 1 | 2 | 3;
export const ROTATIONS: readonly Rotation[] = [0, 1, 2, 3];

export interface Move {
  rotation: Rotation;
  column: number;
}

export const BAG_SIZE = PIECES.length;
export const FULL_BAG = (1 << BAG_SIZE) - 1;
export const BAG_ORDER: readonly Piece[] = ['I', 'J', 'L', 'O', 'S', 'T', 'Z'];

/** The next draw after a bag boundary sees a full bag. */
export function piecesLeft(draws: number) {
  return BAG_SIZE - (draws % BAG_SIZE);
}

/** Zero marks a completed bag in the solver. The next draw sees all seven pieces. */
export function maskForNextDraw(remaining: number): number {
  return remaining === 0 ? FULL_BAG : remaining;
}

export function available(remaining: number): Piece[] {
  const mask = maskForNextDraw(remaining);
  return BAG_ORDER.filter((piece) => (mask & pieceMask(piece)) !== 0);
}

const MASKS: Record<Piece, number> = { O: 1, I: 2, S: 4, Z: 8, T: 16, L: 32, J: 64 };

export function pieceMask(piece: Piece): number {
  return MASKS[piece];
}

// One packed word per shape column. The high four bits are the cells, already
// aligned for the drop; the low two bits are how far the lowest cell sits
// above the bottom of that four-bit window.
const C1000 = 0x80000003;
const C1100 = 0xc0000002;
const C0100 = 0x40000002;
const C1111 = 0xf0000000;
const C0110 = 0x60000001;
const C1110 = 0xe0000001;
const C0010 = 0x20000001;

/** Shape columns left to right; the array length is the shape's width. */
type Shape = readonly number[];

const HORIZONTAL_I: Shape = [C1000, C1000, C1000, C1000];
const VERTICAL_I: Shape = [C1111];
const S_FLAT: Shape = [C0100, C1100, C1000];
const S_UP: Shape = [C1100, C0110];
const Z_FLAT: Shape = [C1000, C1100, C0100];
const Z_UP: Shape = [C0110, C1100];

const SHAPES: Record<Piece, readonly [Shape, Shape, Shape, Shape]> = {
  O: [
    [C1100, C1100],
    [C1100, C1100],
    [C1100, C1100],
    [C1100, C1100],
  ],
  I: [HORIZONTAL_I, VERTICAL_I, HORIZONTAL_I, VERTICAL_I],
  S: [S_FLAT, S_UP, S_FLAT, S_UP],
  Z: [Z_FLAT, Z_UP, Z_FLAT, Z_UP],
  T: [
    [C1000, C1100, C1000],
    [C0100, C1110],
    [C0100, C1100, C0100],
    [C1110, C0100],
  ],
  L: [
    [C0100, C0100, C1100],
    [C1110, C0010],
    [C1100, C1000, C1000],
    [C1000, C1110],
  ],
  J: [
    [C1100, C0100, C0100],
    [C0010, C1110],
    [C1000, C1000, C1100],
    [C1110, C1000],
  ],
};

export function shape(piece: Piece, rotation: Rotation): Shape {
  return SHAPES[piece][rotation];
}

export function shapeWidth(piece: Piece, rotation: Rotation): number {
  return SHAPES[piece][rotation].length;
}

// Rotations that give distinct shapes: half turns repeat for I, S and Z.
const DISTINCT: Record<Piece, readonly Rotation[]> = {
  O: [0],
  I: [0, 1],
  S: [0, 1],
  Z: [0, 1],
  T: [0, 1, 2, 3],
  L: [0, 1, 2, 3],
  J: [0, 1, 2, 3],
};

function catalog(piece: Piece): readonly Move[] {
  const moves: Move[] = [];
  for (const rotation of DISTINCT[piece]) {
    const last = COLUMNS - shapeWidth(piece, rotation);
    for (let column = 0; column <= last; column++) moves.push({ rotation, column });
  }
  return moves;
}

const ACTIONS: Record<Piece, readonly Move[]> = {
  O: catalog('O'),
  I: catalog('I'),
  S: catalog('S'),
  Z: catalog('Z'),
  T: catalog('T'),
  L: catalog('L'),
  J: catalog('J'),
};

/** Every in-bounds placement with a distinct shape, in selection order. */
export function actions(piece: Piece): readonly Move[] {
  return ACTIONS[piece];
}

/** All rotations at every column, including moves that do not fit. */
export const EVERY_MOVE: readonly Move[] = ROTATIONS.flatMap((rotation) =>
  Array.from({ length: COLUMNS }, (_, column) => ({ rotation, column })),
);

/** The rotation as the canonical Rust engine names it; vertical J is swapped. */
export function rustDegrees(piece: Piece, rotation: Rotation): 0 | 90 | 180 | 270 {
  if (piece === 'J' && rotation === 1) return 270;
  if (piece === 'J' && rotation === 3) return 90;
  return (rotation * 90) as 0 | 90 | 180 | 270;
}
