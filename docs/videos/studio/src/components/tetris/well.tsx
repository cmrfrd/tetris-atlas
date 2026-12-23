// A well that plays: pieces come down from above, a full row flashes and
// goes, and what is left moves down. Every move it shows is one the caller
// took from recorded play, so the well never invents a position.
import {Line, Node, Rect, type Txt} from '@canvas-commons/2d';
import {all, type ThreadGenerator} from '@canvas-commons/core';

import {slate, text} from '../base/base';
import {ease, hidden} from '../base/motion';
import {COLOR, FINE, LINE, TIME, TYPE, U, px} from '../base/tokens';
import {CELL, PIECE_COLOR, block, holeCross, land, raised, walls, type Cell, type Chime} from './pieces';
import {GROUND, after, stack, type Owned, type Step} from './replay';

type Point = [number, number];

/** The cells of a board given as one bit mask per column, bit 0 at the floor. */
export function cellsOf(masks: number[]): Cell[] {
  return masks.flatMap((mask, col) => Array.from({length: 32 - Math.clz32(mask)}, (_, row): Cell => [col, row]).filter(([, row]) => mask & (1 << row)));
}

/** The height of each column of a board given as one bit mask per column: the row above its highest cell. */
export const heightsOf = (masks: number[]): number[] => masks.map(mask => 32 - Math.clz32(mask));

/** A board of solid columns, given by their heights, as one bit mask per column. */
export const masksOf = (heights: number[]): number[] => heights.map(height => 2 ** height - 1);

/** A board known only by its cells, drawn as one solid shape on `ground`, outlined at `line`. The origin is its bottom-left corner. */
export function silhouette(masks: number[], ground: string, cell: number = CELL, line: number = LINE): Node {
  const cells = cellsOf(masks);
  return cells.length > 0 ? block(cells, slate(ground), {cell, line}) : new Node({});
}

/** The cell size of the standard board; a board drawn smaller is a miniature. */
export const STANDARD_CELL = 0.62 * U;

/**
 * A small board for showing many at once: its floor and walls, and its cells as one solid shape. The origin is its
 * bottom-left corner. A miniature (cells smaller than the standard board's) takes the fine weight, as the brief asks.
 */
export function miniBoard(masks: number[], ground: string, cell: number, rows: number = 6): Node {
  const line = cell < STANDARD_CELL ? FINE : LINE;
  const node = new Node({});
  node.add([silhouette(masks, ground, cell, line), walls(masks.length, rows, cell, line)]);
  return node;
}

export class Well {
  /** The whole well. Its origin is the bottom-left corner of the floor. */
  public readonly node = new Node({});
  /** The floor and walls, with the dotted top (pieces.tsx, `walls`), so that a scene can draw them on. */
  public readonly wall: Line;
  private readonly pile = new Node({});
  private readonly marks = new Node({});
  private board: Owned[] = [];
  private placed = 0;
  /** Rows completed by the last piece and not yet cleared. */
  private full: number[] = [];

  public constructor(
    public readonly rows: number = 7,
    public readonly cell: number = CELL,
    public readonly cols: number = 10,
  ) {
    this.wall = walls(cols, rows, cell) as Line;
    this.node.add([this.pile, this.marks, this.wall]);
  }

  /** The centre of a cell, in the well's own coordinates. */
  public at(col: number, row: number): Point {
    return [(col + 0.5) * this.cell, -(row + 0.5) * this.cell];
  }

  /** The cells now on the board. */
  public get cells(): number {
    return this.board.length;
  }

  /** Put the board as it stands after `steps`, with no motion. */
  public set(steps: Step[]): this {
    this.board = [];
    this.placed = 0;
    for (const step of steps) this.board = after(this.board, step, ++this.placed);
    this.redraw();
    return this;
  }

  /** Start from a stack that came from no piece: `cells` in the neutral colour, which clear like any other row. */
  public ground(cells: Cell[]): this {
    this.board = cells.map(([col, row]): Owned => [col, row, GROUND, 0]);
    this.placed = 0;
    this.redraw();
    return this;
  }

  /** Put one piece where it lands, with no motion. A row it completes stays until `clear`. */
  public put(step: Step): this {
    this.placed += 1;
    this.board = after(this.board, {...step, clears: []}, this.placed);
    this.full = step.clears;
    this.redraw();
    return this;
  }

  /** The piece comes down from above and lands, ringing `chime` as it comes to rest. A row it completes stays until `clear`. */
  public *place(step: Step, time: number = TIME.move, chime?: Chime): ThreadGenerator {
    const falling = raised(block(step.cells, PIECE_COLOR[step.piece], {cell: this.cell}));
    this.pile.add(falling);
    yield* land(falling, time, chime);
    this.put(step);
  }

  /**
   * The rows completed by the last piece flash and go, and the rest moves down. `gone`, if given, runs at the
   * instant the rows disappear, between the flash coming on and going off (a counter, a note).
   */
  public *clear(gone?: () => void): ThreadGenerator {
    if (this.full.length === 0) return;
    const rows = this.full;
    this.full = [];
    const flashes = rows.map(row => {
      const flash = (<Rect fill={COLOR.flash} stroke={COLOR.ink} lineWidth={LINE} opacity={0} size={[this.cols * this.cell, this.cell]} position={[(this.cols / 2) * this.cell, -(row + 0.5) * this.cell]} />) as Rect;
      this.marks.add(flash);
      return flash;
    });
    yield* all(...flashes.map(flash => flash.opacity(1, TIME.quick, ease)));
    this.board = this.board.filter(([, row]) => !rows.includes(row)).map(([col, row, name, n]): Owned => [col, row - rows.filter(full => full < row).length, name, n]);
    this.redraw();
    gone?.();
    yield* all(...flashes.map(flash => flash.opacity(0, TIME.quick, ease)));
    flashes.forEach(flash => flash.remove());
  }

  /** One whole move: the piece lands (ringing `chime` as it does), and any row it completes clears. */
  public *drop(step: Step, time: number = TIME.move, chime?: Chime): ThreadGenerator {
    yield* this.place(step, time, chime);
    yield* this.clear();
  }

  /** A small cross in a cell: a hole (`holeCross`). It starts hidden. */
  public cross(col: number, row: number): Node {
    const mark = hidden(holeCross(this.cell));
    mark.position(this.at(col, row));
    this.marks.add(mark);
    return mark;
  }

  /**
   * A label under each column, `below` the floor: a column's number, height or value. `fill` is one colour, or one
   * for each column. Each starts hidden.
   */
  public under(labels: (string | number)[], {size = TYPE.small, below = 0.6 * U, fill = COLOR.ink}: {size?: number; below?: number; fill?: string | string[]} = {}): Txt[] {
    return labels.map((label, col) => {
      const node = hidden(text({fontSize: size, fill: typeof fill === 'string' ? fill : fill[col]!, text: `${label}`, position: [this.at(col, 0)[0], below]}));
      this.node.add(node);
      return node;
    });
  }

  /** An outline round `width` cells of a row, starting at `col`. It starts hidden. */
  public band(col: number, row: number, width: number): Rect {
    const band = hidden((<Rect size={[width * this.cell, this.cell]} position={[(col + width / 2) * this.cell, -(row + 0.5) * this.cell]} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" />) as Rect);
    this.marks.add(band);
    return band;
  }

  private redraw(): void {
    this.pile.removeChildren();
    this.pile.add(stack(this.board, this.cell));
  }
}

/**
 * The full board, twenty rows of ten, on the left of the frame. It starts hidden. The two rules chapters show it with
 * the usual game view round it (game-view.tsx) and keep it further right, at `VIEW_BOARD_LEFT`, to fit the hold box.
 */
export function standardWell(withBag = false): Well {
  const well = new Well(20, STANDARD_CELL);
  well.node.position(px(4.6, withBag ? BAGGED_FLOOR : 16.4));
  hidden(well.node);
  return well;
}

/** The floor of a standard board shown with its bag: low enough that the bag's row fits above it, under the heading. */
const BAGGED_FLOOR = 17.0;

/**
 * Where the bag's row is centred, in units, over a standard board made with `standardWell(true)`: the bag of
 * seven always sits above its board. Tiles of 0.8 units, 0.92 apart, span the board's width.
 */
export const BAG_ABOVE: [number, number] = [4.6 + 5 * 0.62, BAGGED_FLOOR - 20 * 0.62 - 0.75];
