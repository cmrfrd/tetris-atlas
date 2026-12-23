// The view most falling-block games put around their board: a hold box on the
// left, and on the right a column of three boxes with the pieces that come
// next. Our game has neither. A chapter shows the view with its board, draws a
// cross over each part as the narration says "hold" and "preview", and then
// lets both parts leave, so the board stands alone where it always stood.
//
//      hold                             next
//    ╭───────╮  ┃                  ┃  ╭───────╮
//    │  ▄█▄  │  ┃                  ┃  │  ▄▄▄▄ │
//    ╰───────╯  ┃                  ┃  ╰───────╯
//               ┃                  ┃  ╭───────╮
//               ┃      board       ┃  │  █▄▄  │
//               ┃                  ┃  ╰───────╯
//               ┃                  ┃  ╭───────╮
//               ┃                  ┃  │  ▄▄█  │
//               ┃                  ┃  ╰───────╯
//               ┗━━━━━━━━━━━━━━━━━━┛
//
// Everything is drawn in the house style: boxes from the base kit filled with
// the panel tint, pieces from the Tetris kit at miniature size, and the labels
// in lowercase house type. Nothing imitates a commercial game's screen.
import {Line, Node} from '@canvas-commons/2d';
import {all, type ThreadGenerator} from '@canvas-commons/core';

import {box, text, tint} from '../base/base';
import {draw, enter, hidden, to, undrawn} from '../base/motion';
import {COLOR, FINE, LINE, TIME, TYPE, U} from '../base/tokens';
import {extent, piece, type PieceName} from './pieces';
import {STANDARD_CELL, type Well} from './well';

/** The cell of a piece in a box: smaller than the board's, so its outline takes the fine weight. */
const MINI = 0.36 * U;
/** The space round a piece in its box. */
const PAD = 0.3 * U;
/** One box: room for a lying I, or any piece two cells high. */
const BOX: [number, number] = [4 * MINI + 2 * PAD, 2 * MINI + 2 * PAD];
/** Between the board's walls and a box beside it. */
const GAP = 0.5 * U;
/** Between the boxes of the next column. */
const STACK = 0.25 * U;
/** Below the board's top: the centre of a label, and the top of the first box. */
const LABEL_DROP = 0.35 * U;
const BOX_DROP = 0.8 * U;
/** How far a cross reaches past the corners of what it covers. */
const REACH = 0.12 * U;

/** What the view takes beyond the board's walls on each side: the gap and one box, in pixels. */
export const BESIDE = GAP + BOX[0];

/**
 * Where a standard board shown with this view keeps its left edge for the
 * whole chapter, in units: far enough right that the hold box (3.1 to 5.2)
 * stays inside the margin at 3. The next column then ends at 14.7.
 */
export const VIEW_BOARD_LEFT = 5.8;
/** Where words beside a board with this view start, in units: clear of the next column, with room to 29 for a line of 13 units. */
export const VIEW_TEXT_LEFT = 15.6;

/** The pieces the view shows. */
export interface GameViewPieces {
  /** The piece in the hold box. Our game has no hold, so this one only shows what the box is for. */
  hold: PieceName;
  /** The pieces that come next in the chapter's own sequence, the first at the top. Three of them. */
  next: readonly PieceName[];
}

/** A piece centred on a point, at miniature size. */
function mini(name: PieceName, [x, y]: [number, number]): Node {
  const [width, height] = extent(name);
  const node = piece(name, {cell: MINI, line: MINI < STANDARD_CELL ? FINE : LINE});
  node.position([x - (width * MINI) / 2, y + (height * MINI) / 2]);
  return node;
}

/** A labelled box holding a piece, its centre at `at`. */
function boxed(name: PieceName, at: [number, number], ground: string): Node {
  const node = new Node({position: at});
  node.add(box(BOX, tint(ground)));
  node.add(mini(name, [0, 0]));
  return node;
}

/** Two diagonal strokes over a rectangle given by two corners; each starts undrawn. */
function cross([left, top]: [number, number], [right, bottom]: [number, number]): [Line, Line] {
  const stroke = (from: [number, number], end: [number, number]) =>
    undrawn((<Line points={[from, end]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  return [
    stroke([left - REACH, top - REACH], [right + REACH, bottom + REACH]),
    stroke([right + REACH, top - REACH], [left - REACH, bottom + REACH]),
  ];
}

export class GameView {
  /** The hold section on the board's left: its label and its box. It starts hidden. */
  public readonly hold = hidden(new Node({}));
  /** The next column on the board's right: its label and its three boxes. It starts hidden. */
  public readonly next = hidden(new Node({}));
  private readonly holdCross: [Line, Line];
  private readonly nextCross: [Line, Line];

  /**
   * The view round `well`, which must already stand where it will stay: the
   * sections are placed beside it once, in the coordinates of the well's parent.
   * The scene adds `nodes` beside the well.
   */
  public constructor(well: Well, {hold, next}: GameViewPieces, ground: string = COLOR.sky) {
    if (next.length !== 3) throw new Error(`the next column shows three pieces, not ${next.length}`);
    const [x, floor] = well.node.position();
    const top = floor - well.rows * well.cell;
    // The walls are drawn outside the well, 1.5 lines past its edge.
    const outside = 1.5 * LINE;
    const holdX = x - outside - GAP - BOX[0] / 2;
    const nextX = x + well.cols * well.cell + outside + GAP + BOX[0] / 2;
    const first = top + BOX_DROP + BOX[1] / 2;
    const label = (words: string, centre: number) =>
      text({fontSize: TYPE.small, fill: COLOR.second, text: words, position: [centre, top + LABEL_DROP]});

    this.hold.add([label('hold', holdX), boxed(hold, [holdX, first], ground)]);
    this.holdCross = cross([holdX - BOX[0] / 2, first - BOX[1] / 2], [holdX + BOX[0] / 2, first + BOX[1] / 2]);
    this.hold.add(this.holdCross);

    this.next.add(label('next', nextX));
    next.forEach((name, i) => this.next.add(boxed(name, [nextX, first + i * (BOX[1] + STACK)], ground)));
    const last = first + 2 * (BOX[1] + STACK);
    this.nextCross = cross([nextX - BOX[0] / 2, first - BOX[1] / 2], [nextX + BOX[0] / 2, last + BOX[1] / 2]);
    this.next.add(this.nextCross);
  }

  /** Both sections, for the scene to add. */
  public get nodes(): Node[] {
    return [this.hold, this.next];
  }

  /** Both sections arrive together, the base entrance. Silent: a box's entrance is not something to notice. */
  public *enter(): ThreadGenerator {
    yield* all(enter(this.hold), enter(this.next));
  }

  /** The hold section comes back to full strength and a cross is drawn over its box, one stroke and then the other. */
  public *crossHold(time: number = TIME.move): ThreadGenerator {
    yield* crossOut(this.hold, this.holdCross, time);
  }

  /** The next column comes back to full strength and one cross is drawn over all three boxes. */
  public *crossNext(time: number = TIME.move): ThreadGenerator {
    yield* crossOut(this.next, this.nextCross, time);
  }

  /** Both sections fade out together and are taken off the scene; the board does not move. */
  public *leave(time: number = TIME.move): ThreadGenerator {
    yield* all(to(this.hold, 0, time), to(this.next, 0, time));
    this.hold.remove();
    this.next.remove();
  }
}

function* crossOut(section: Node, [one, two]: [Line, Line], time: number): ThreadGenerator {
  yield* all(to(section, 1, time / 2), draw(one, time / 2));
  yield* draw(two, time / 2);
}
