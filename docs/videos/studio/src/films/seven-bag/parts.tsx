// Parts that more than one chapter of the seven-bag film uses.
import {Circle, Line, Node} from '@canvas-commons/2d';
import {all, type ThreadGenerator} from '@canvas-commons/core';

import {LEFT, arrow, box, text, tint} from '../../components/base/base';
import {hidden, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {COLOR, DASH, FINE, LINE, TIME, U, px} from '../../components/base/tokens';
import {glyph, type PieceName} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import {Well, miniBoard} from '../../components/tetris/well';
import {SAMPLES, SECOND, S_FIRST, T_FIRST} from './data';

export const EMPTY = Array.from({length: 10}, () => 0);

/** How many squares a board given as column masks holds. */
export const squares = (masks: number[]): number => masks.reduce((sum, mask) => sum + mask.toString(2).split('1').length - 1, 0);

/** Nine boards of the family: the empty board, the three endings the film plays, and five more of the first bag's landings. */
export const FAMILY_BOARDS = [EMPTY, T_FIRST[6]!.after, S_FIRST[6]!.after, SECOND[6]!.after, ...SAMPLES.slice(5, 10)];

/** The family as a panel of nine small boards, centred at a unit position. Everything starts hidden. */
export function family(x: number, y: number): {panel: Node; members: Node[]} {
  const panel = hidden(box([15 * U, 9.4 * U], tint(COLOR.sky)));
  panel.position(px(x, y));
  const members = FAMILY_BOARDS.map((masks, i) => {
    const member = hidden(miniBoard(masks, tint(COLOR.sky), 0.36 * U));
    member.position(px(x + ((i % 3) - 1) * 4.6 - 1.8, y - 1.7 + Math.floor(i / 3) * 2.9));
    return member;
  });
  return {panel, members};
}

/** A board marker that has been removed is an empty slot: its outline turns to dashes and its fill goes. */
export function* removed(marker: Node): ThreadGenerator {
  const circle = marker.children()[0] as Circle;
  circle.lineDash(DASH);
  yield* circle.fill(`${COLOR.sky}00`, TIME.move);
}

type Point = [number, number];

/**
 * An arrow between two points given in units, with the piece that makes the move beside it, above or below, at
 * `along` of the way from the tail (the middle by default). Both start hidden.
 */
export function pieceArrow(from: Point, tip: Point, name: PieceName, above: boolean, along = 0.5): {way: Node; piece: Node} {
  const [dx, dy] = [tip[0] - from[0], tip[1] - from[1]];
  const d = Math.hypot(dx, dy);
  let [nx, ny] = [dy / d, -dx / d];
  if (above ? ny > 0 : ny < 0) [nx, ny] = [-nx, -ny];
  const centre: Point = [from[0] + along * dx + nx * 0.85, from[1] + along * dy + ny * 0.85];
  return {way: undrawnArrow(arrow(px(...from), px(...tip))), piece: glyph(name, centre, 0.42 * U)};
}

/** A small four-row well holding the board after `steps`, its bottom-left corner at a point in units. It starts hidden. */
export function smallWell(steps: Step[], x: number, y: number): Node {
  const well = new Well(4, 0.45 * U);
  well.set(steps);
  well.node.position(px(x, y));
  return hidden(well.node);
}

/** The dashed line a reflection is taken in, at x = 16 from one height to another (units). It starts undrawn. */
export const mirrorLine = (top: number, bottom: number): Line =>
  undrawn((<Line points={[px(16, top), px(16, bottom)]} stroke={COLOR.second} lineWidth={FINE} lineDash={DASH} lineCap="round" />) as Line);

/** Two strokes across the box from (x1, y1) to (x2, y2), in units: a board that cannot happen. They start undrawn. */
export const crossOut = (x1: number, y1: number, x2: number, y2: number): Line[] =>
  [[x1, y1, x2, y2], [x1, y2, x2, y1]].map(([a, b, c, d]) =>
    undrawn((<Line points={[px(a!, b!), px(c!, d!)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line),
  );

// Shared with other films; kept here under the names the chapters already use.
export {screens, source, title} from '../../components/base/film';
export {bagAbove, extent, glyph} from '../../components/tetris/pieces';
