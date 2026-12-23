// Parts for the proposed motifs (docs/design/style-research.md, second pass). They
// live here, apart from the kit, until the author picks which to adopt; an
// adopted part moves into base/ or tetris/.
import {Layout, Line, Node, Rect, Txt} from '@canvas-commons/2d';
import {sequence, type ThreadGenerator} from '@canvas-commons/core';

import {arrow, serif, tint} from '../../../components/base/base';
import {draw, undrawn} from '../../../components/base/motion';
import {COLOR, DASH, FINE, LINE, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {WALL, block, type Cell} from '../../../components/tetris/pieces';
import type {Well} from '../../../components/tetris/well';

type Point = [number, number];

/**
 * How long a silent example holds a line of text before the next thing arrives: about 200 words a minute, the pace a
 * narrator would set. A film times these from its voice instead.
 */
export const read = (words: string): number => 0.5 + 0.3 * words.trim().split(/\s+/).length;

/** Where a claim stands: proved by the kernel, checked by running programs, or still open. */
export type Status = 'proved' | 'checked' | 'open';
const WORDS: Record<Status, string> = {proved: 'proved', checked: 'checked by programs', open: 'open'};

/**
 * A status tag at (x, y) in units: a pill sized to its words, in the fill the film already gives that status (the
 * kernel's lilac for proved, sky for checked by programs) or dashed with no fill for open. `align` says whether (x, y)
 * is its centre or its left end, so that a column of tags can start on one line. It starts as placed; hide it to enter.
 */
export function tag(status: Status, x: number, y: number, align: 'centre' | 'left' = 'centre'): Node {
  return (
    <Rect
      layout
      alignItems="center"
      height={0.8 * U}
      padding={[0, 0.35 * U]}
      radius={0.4 * U}
      fill={status === 'open' ? null : tint(status === 'proved' ? COLOR.lilac : COLOR.sky)}
      stroke={COLOR.ink}
      lineWidth={FINE}
      lineDash={status === 'open' ? DASH : []}
      anchor={align === 'left' ? [-1, 0] : [0, 0]}
      position={px(x, y)}
    >
      <Txt {...serif} fontSize={TYPE.fine} text={WORDS[status]} />
    </Rect>
  ) as Node;
}

/** The ruled-out mark: one ink stroke drawn across, from a to b in units. It starts undrawn. */
export const strike = (a: Point, b: Point): Line =>
  undrawn((<Line points={[px(...a), px(...b)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);

/** A span between two points in units: an arrow from the middle out to each end, leaving room for a label of `gap` units. */
export function span(a: Point, b: Point, gap: number): Node {
  const [mx, my] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const [ux, uy] = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
  const node = new Node({});
  node.add(arrow(px(mx - (ux * gap) / 2, my - (uy * gap) / 2), px(...a)));
  node.add(arrow(px(mx + (ux * gap) / 2, my + (uy * gap) / 2), px(...b)));
  return node;
}

/** A horizontal curly brace under the span x1..x2 at height y (units), its point `depth` units below. It starts undrawn. */
export function brace(x1: number, x2: number, y: number, depth = 0.5): Line {
  const mid = (x1 + x2) / 2;
  const half = depth / 2;
  const points: Point[] = [[x1, y], [x1 + 0.3, y + half], [mid - 0.3, y + half], [mid, y + depth], [mid + 0.3, y + half], [x2 - 0.3, y + half], [x2, y]];
  return undrawn((<Line points={points.map(p => px(...p))} stroke={COLOR.ink} lineWidth={FINE} lineCap="round" lineJoin="round" radius={0.25 * U} />) as Line);
}

/**
 * A check (good) or a cross, `size` units wide, centred on its own origin. Its strokes start undrawn; `drawMark`
 * draws them, so a check and a cross arrive the same way.
 */
export function mark(good: boolean, size = 0.55): Node {
  const s = size * U;
  const strokes: Point[][] = good
    ? [[[-s / 2, 0], [-s / 8, s / 3], [s / 2, -s / 2.5]]]
    : [[[-s / 2.4, -s / 2.4], [s / 2.4, s / 2.4]], [[-s / 2.4, s / 2.4], [s / 2.4, -s / 2.4]]];
  const node = new Node({});
  for (const points of strokes) node.add(undrawn((<Line points={points} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" lineJoin="round" />) as Line));
  return node;
}

/** Draw a mark's strokes one after the other, in `time` altogether. */
export function* drawMark(node: Node, time: number = TIME.quick): ThreadGenerator {
  const strokes = node.children() as Line[];
  yield* sequence(time / strokes.length, ...strokes.map(stroke => draw(stroke, time / strokes.length)));
}

/**
 * A verdict: a check and its words in one row, centred at (x, y) in units, the words measured so the pair is centred
 * whatever they say. Enter `node` and draw `tick` together.
 */
export function verdict(words: string, x: number, y: number): {node: Node; tick: Node} {
  const tick = mark(true, 0.6);
  const node = (
    <Layout layout direction="row" alignItems="center" gap={0.35 * U} position={px(x, y)}>
      <Rect size={[0.6 * U, 0.6 * U]}>{tick}</Rect>
      <Txt {...serif} text={words} />
    </Layout>
  ) as Node;
  return {node, tick};
}

/** A ghost of a board: its cells' outline only, no fill. The origin is its bottom-left corner. */
export const ghost = (cells: Cell[], cell: number): Node => block(cells, `${COLOR.sky}00`, {cell, line: LINE});

/**
 * A well whose falling pieces show only inside it: each comes in over the top of the walls, never across what sits
 * above the board, such as its bag. `at` is the well's bottom-left corner in units; add the returned node to the view
 * in place of `well.node`.
 */
export function enclosed(well: Well, at: Point): Node {
  const [width, height] = [well.cols * well.cell, well.rows * well.cell];
  // The clip reaches the walls' outer edges and their round tops, and no higher. The dotted top (pieces.tsx, `walls`)
  // lies on the top edge, its dots LINE wide, so they reach LINE / 2 above it: inside the walls' caps, WALL / 2 above.
  const [left, right, top, bottom] = [-WALL, width + WALL, -height - WALL / 2, WALL];
  const centre: Point = [(left + right) / 2, (top + bottom) / 2];
  const [x, y] = px(...at);
  const frame = new Rect({clip: true, size: [right - left, bottom - top], position: [x + centre[0], y + centre[1]]});
  well.node.position([-centre[0], -centre[1]]);
  frame.add(well.node);
  return frame;
}
