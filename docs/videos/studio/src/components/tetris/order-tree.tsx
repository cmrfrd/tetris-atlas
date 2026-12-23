// Every order of one bag, as a tree. Seven choices for the first piece, six
// for the second, and so on down: 7 x 6 x 5 x 4 x 3 x 2 x 1 = 5,040 paths.
// All 13,699 branches are drawn. By the fifth piece they are closer than a
// pixel, so the lower rows read as a band; that is the point.
import {Line, Node, Rect} from '@canvas-commons/2d';
import {all, sequence, type ThreadGenerator} from '@canvas-commons/core';

import {commas, RIGHT, text} from '../base/base';
import {draw, ease, enter, enterEach, hidden, note, to, undrawn} from '../base/motion';
import {Strokes} from '../base/strokes';
import {COLOR, FINE, LINE, px, STEP_BACK, TIME, TYPE, U} from '../base/tokens';
import {BAG, bagTile, PIECE_COLOR, type PieceName} from './pieces';

// The tree's width in units, and the height of each row: the bag, then one
// row for each piece dealt.
const [X0, X1] = [1.6, 24.6];
const ROW = [4.9, 6.9, 8.6, 10.2, 11.7, 13.1, 14.5, 15.9];
// How each row of branches is drawn: heavier and darker near the root.
const BRANCH: [width: number, alpha: string][] = [
  [4, 'FF'],
  [3, 'FF'],
  [2, 'E6'],
  [1.25, 'B3'],
  [1, '80'],
  [1, '66'],
  [1, '66'],
];
// The one order followed at the end: the opening used elsewhere, then S.
const FOLLOW: PieceName[] = ['L', 'O', 'I', 'Z', 'J', 'T', 'S'];

interface Spot {
  name: PieceName;
  x: number;
  y: number;
}

/** Lay the whole tree out. Children share their parent's width evenly. */
function layout() {
  const branches = BRANCH.map((): number[] => []);
  const spots = BRANCH.map((): Spot[] => []);
  const followed: Spot[] = [];
  const walk = (left: PieceName[], lo: number, hi: number, depth: number, from: [number, number], onPath: boolean) => {
    const span = (hi - lo) / left.length;
    left.forEach((name, i) => {
      const a = lo + i * span;
      const [x, y] = px(a + span / 2, ROW[depth + 1]!);
      branches[depth]!.push(from[0], from[1], x, y);
      spots[depth]!.push({name, x, y});
      const here = onPath && name === FOLLOW[depth];
      if (here) followed.push({name, x, y});
      if (left.length > 1) walk(left.filter(other => other !== name), a, a + span, depth + 1, [x, y], here);
    });
  };
  const root = px((X0 + X1) / 2, ROW[0]!);
  walk(BAG, X0, X1, 0, root, true);
  return {branches, spots, followed, root};
}

/** The corner of the smallest squares: the house radius would round them into dots. */
const DOT_CORNER = 3;

export interface OrderTree {
  /** Every part, in drawing order. */
  nodes: Node[];
  /** The full bag at the root, and the heading of the running count. */
  bag: Node;
  counts: Node;
  /** The running count beside each row; the last is the total. */
  tallies: Node[];
  /** Row `depth` (0 to 6) grows: its branches sweep in from the left and its count arrives. */
  grow(depth: number): ThreadGenerator;
  /** The tree and its counts step back, and one order is followed from the top. */
  follow(): ThreadGenerator;
}

export function orderTree(): OrderTree {
  const {branches, spots, followed, root} = layout();

  // The root: the full bag, as seven small squares.
  const bag = hidden(new Node({position: [root[0], root[1] - 0.32 * U]}));
  BAG.forEach((name, i) => {
    bag.add(<Rect size={0.4 * U} radius={DOT_CORNER} fill={PIECE_COLOR[name]} stroke={COLOR.ink} lineWidth={FINE} x={(i - 3) * 0.52 * U} />);
  });

  // The branches, one node for each row.
  const rows = branches.map((segments, depth) => {
    const [lineWidth, alpha] = BRANCH[depth]!;
    const row = new Strokes({segments, stroke: `${COLOR.ink}${alpha}`, lineWidth});
    row.progress(0);
    return row;
  });
  // The first piece: seven lettered tiles. The second: forty-two squares.
  // Below that the nodes are too close to mark.
  const firsts = spots[0]!.map(({name, x, y}) => {
    const tile = hidden(bagTile(name, {size: 0.9 * U}));
    tile.position([x, y]);
    return tile;
  });
  const seconds = hidden(new Node({}));
  for (const {name, x, y} of spots[1]!) {
    seconds.add(<Rect size={0.4 * U} radius={DOT_CORNER} fill={PIECE_COLOR[name]} stroke={COLOR.ink} lineWidth={FINE} position={[x, y]} />);
  }
  const tree = new Node({});
  tree.add([...rows.slice().reverse(), seconds, ...firsts]);

  // The running count, one line for each row.
  const counts = hidden(text({fill: COLOR.second, fontSize: TYPE.fine, text: 'orders so far', anchor: RIGHT, position: px(31, ROW[0]!)}));
  let ways = 1;
  const tallies = spots.map((_, depth) => {
    const choices = 7 - depth;
    ways *= choices;
    const line = depth === 0 ? `${ways}` : `× ${choices} = ${commas(ways)}`;
    return hidden(text({text: line, anchor: RIGHT, position: px(31, ROW[depth + 1]!)}));
  });

  // One order, followed from the top: a heavy line and a lettered tile at each step.
  const points = [root, ...followed.map(({x, y}): [number, number] => [x, y])];
  const steps = points.slice(1).map((point, i) => undrawn((<Line points={[points[i]!, point]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line));
  const tiles = followed.map(({name, x, y}, depth) => {
    // The first tile covers the one already there, so it is the same size.
    const tile = hidden(bagTile(name, {size: (depth === 0 ? 0.9 : 0.8) * U}));
    tile.position([x, y]);
    return tile;
  });
  return {
    nodes: [tree, bag, counts, ...tallies, ...steps, ...tiles],
    bag,
    counts,
    tallies,
    *grow(depth) {
      const sweep = depth < 2 ? TIME.slow : TIME.move;
      yield* all(
        rows[depth]!.progress(1, sweep, ease),
        enter(tallies[depth]!),
        ...(depth === 0 ? [enterEach(firsts, 0.08)] : []),
        ...(depth === 1 ? [to(seconds, 1, TIME.slow)] : []),
      );
    },
    *follow() {
      yield* all(to(tree, STEP_BACK, TIME.move), ...tallies.slice(0, -1).map(tally => to(tally, STEP_BACK, TIME.move)));
      yield* sequence(
        TIME.quick,
        ...steps.map((step, i) =>
          (function* () {
            yield* draw(step, TIME.quick);
            note(i, -12);
            yield* to(tiles[i]!, 1);
          })(),
        ),
      );
    },
  };
}
