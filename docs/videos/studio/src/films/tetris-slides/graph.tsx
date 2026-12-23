// The whole strategy as a graph, at three depths.
//
// Wide: the 4,628,646 boards the game can rest on between bags, as five
// clusters of dots in a ring. A bag adds 28 cells and a line removes 10, so
// the last digit of the cell count steps 0, 8, 6, 4, 2, 0, and every bag
// moves a board to the next cluster.
// The dive: one unbroken move of the camera into a single dot, the empty
// board. The dot stays on a straight path across the screen, the dots around
// it thin out as they pass, and the dot itself grows into the board's tile.
// Close: that board as a node, with edges to boards its next bag can end on;
// the view then walks five real bags from node to node, once round the ring.
//
// What is exact: the counts of each cluster, the boards on the walk, the
// pieces that built them, how many boards each bag can end on, the three
// neighbours shown beside each step and the bag order written on each edge (tools/make-graph.py).
// What is drawn for clarity, not measured: one dot stands for about a
// thousand boards, the dots of a cluster are laid out as a seed head, and
// the place of a board inside its cluster means nothing. The slide says so.
// This is the one slide where the camera moves.
import {Circle, CubicBezier, Line, Node, Rect} from '@canvas-commons/2d';
import {all, createSignal, delay, sequence, waitFor, type ThreadGenerator} from '@canvas-commons/core';

import family from '../../components/tetris/data/family.json';
import {arrow, box, commas, curvedArrow, heading, LEFT, mix, RIGHT, text, tint} from '../../components/base/base';
import {Dots} from '../../components/base/dots';
import {draw, drawArrow, ease, enter, enterEach, hidden, note, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {WALK, stack} from '../../components/tetris/replay';
import {bagRow, type PieceName, walls} from '../../components/tetris/pieces';
import {masksOf, silhouette} from '../../components/tetris/well';
import {ACCENT, COLOR, FINE, HAIR, LINE, px, RADIUS as CORNER, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

type Point = [number, number];

const GROUPS = family.groups;

// The ring, in the engine's pixels at the wide view. Clusters run clockwise from the top.
const RING = px(19.5, 9.9);
const RADIUS = 5.6 * U;
const DISC = 2.0 * U;
const angle = (i: number) => (i * 72 * Math.PI) / 180;
const onRing = (a: number): Point => [RING[0] + RADIUS * Math.sin(a), RING[1] - RADIUS * Math.cos(a)];
const centre = (i: number): Point => onRing(angle(i % 5));

// One dot for about a thousand boards, laid out as a seed head.
const PER_DOT = 1000;
const DOT = 2.3;
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const dotsIn = (i: number) => Math.round(GROUPS[i % 5]!.boards / PER_DOT);
const dotAt = (i: number, j: number): Point => {
  const [x, y] = centre(i);
  const r = (DISC - 0.22 * U) * Math.sqrt((j + 0.5) / dotsIn(i));
  return [x + r * Math.cos(j * GOLDEN), y + r * Math.sin(j * GOLDEN)];
};

// The walk: the empty board, then the board each of five bags ends on.
const BAGS = WALK.slice(0, 5);
/** The dot that stands for each board of the walk. The empty board is the heart of the first cluster; the rest are spread by their address. */
const STOPS: Point[] = [
  dotAt(0, 0),
  ...BAGS.map((bag, k) => dotAt(k + 1, 40 + Math.floor((bag.address[0] / family.side) * (dotsIn(k + 1) - 80)))),
];

// The close view: how far in, and where things sit on screen.
const DEPTH = 6; // the camera doubles its scale six times: 64 x
/** However far in the camera is, a dot is drawn no larger than this on screen: the space between dots opens up instead. */
const DOT_ON_SCREEN = 14;
/** A lit dot, at rest. */
const MARK = 0.5 * U;
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const HERE = px(6.5, 8.1);
const CARD: Point = [7 * U, 5 * U];
const WELL = 0.6 * U;
const MINI = 0.5;
/**
 * Five edges leave a node: to the board this bag ends on (in the middle), to
 * three other boards, each by its own order of the bag, and to an ellipsis
 * that stands for all the rest.
 */
const SLOTS = 5;
const CHOSEN = 2;
const MORE = 4;
const OTHERS = [0, 2, 5];
const SHOWN = SLOTS - 1;
const SLOT_X = 24.9;
const slotY = (j: number) => 9.4 + (j - CHOSEN) * 2.9;

/** A node of the graph, close up: a board in its well, on a tile. */
function card(board: Node): Node {
  const node = new Node({});
  node.add(box(CARD, tint(COLOR.sky)));
  const well = new Node({position: [-5 * WELL, 1.95 * U]});
  well.add([board, walls(10, 6, WELL)]);
  node.add(well);
  return node;
}

/** A board known only by its column heights: one solid shape. */
const outline = (heights: number[]): Node => silhouette(masksOf(heights), COLOR.sky, WELL);

/** The size of a label on an edge: the word and seven tiles. Its letters are at the 30 px floor. */
const TILE = 0.8 * U;
const TILE_PITCH = 0.88 * U;
const WORD = 1.2 * U;
const LABEL = WORD + 6 * TILE_PITCH + TILE;

/** What an edge is: a bag, in one order. The word and seven tiles, level, starting at `left`. */
function bagLabel(order: string, left: Point): Node {
  const node = new Node({position: left});
  node.add(text({fontSize: TYPE.small, text: 'bag', anchor: LEFT}));
  const tiles = bagRow([], undefined, {size: TILE, pitch: TILE_PITCH, order: [...order] as PieceName[]});
  tiles.x(WORD + TILE / 2 + ((order.length - 1) / 2) * TILE_PITCH);
  node.add(tiles);
  return node;
}

/** An arrow along the ring from cluster `i` to the next, clear of both. */
function ringArrow(i: number): Node {
  const clear = (a: number, of: number) => {
    const [x, y] = onRing(a);
    const [cx, cy] = centre(of);
    return Math.hypot(x - cx, y - cy) > DISC + 0.4 * U;
  };
  let [from, until] = [angle(i), angle(i + 1)];
  while (!clear(from, i)) from += 0.005;
  while (!clear(until, i + 1)) until -= 0.005;
  const reach = (4 / 3) * Math.tan((until - from) / 4) * RADIUS;
  const [p0, tip] = [onRing(from), onRing(until)];
  const tangent = (a: number): Point => [Math.cos(a), Math.sin(a)];
  const [t0, t1] = [tangent(from), tangent(until)];
  return curvedArrow(p0, [p0[0] + reach * t0[0], p0[1] + reach * t0[1]], [tip[0] - reach * t1[0], tip[1] - reach * t1[1]], tip);
}

export default slide(COLOR.sky, function* (view) {
  // The camera: how deep (scale 2^depth), which point of the world, and where on screen it sits.
  const [depth, fx, fy, cx, cy] = [createSignal(0), createSignal(0), createSignal(0), createSignal(0), createSignal(0)];
  const zoom = () => 2 ** depth();
  const world = (<Node scale={() => zoom()} position={() => [cx() - zoom() * fx(), cy() - zoom() * fy()]} />) as Node;
  /**
   * Hold one point of the world under the camera. Until the camera moves the
   * view is unchanged; from then on that point is exactly where (cx, cy) is.
   */
  const hold = (point: Point, at: Point) => {
    fx(point[0]);
    fy(point[1]);
    cx(at[0]);
    cy(at[1]);
  };
  /** Go to a depth while the held point travels straight to `at` on screen. */
  function* travel(level: number, at: Point, time: number): ThreadGenerator {
    yield* all(depth(level, time, ease), cx(at[0], time, ease), cy(at[1], time, ease));
  }
  /** A line that keeps its weight on screen however far in the camera is. */
  const weight = () => LINE / zoom();

  // The five clusters. Nothing in the world is ever faded by opacity while the
  // camera is in: a cluster's ground turns into the slide's ground by colour,
  // and its dots thin out by their own strength.
  const ground = () => mix(tint(COLOR.sky), COLOR.sky, Math.max(0, Math.min(1, depth() / 2)));
  const discs = GROUPS.map((_, i) => hidden((<Circle size={2 * DISC} fill={ground} stroke={COLOR.ink} lineWidth={weight} position={centre(i)} />) as Circle));
  const clusters = GROUPS.map((_, i) => {
    const dots = new Dots({points: Array.from({length: dotsIn(i)}, (_, j) => dotAt(i, j)).flat(), radius: () => Math.min(DOT, DOT_ON_SCREEN / zoom()), fill: COLOR.ink});
    dots.progress(0);
    return dots;
  });
  const legs = BAGS.map((_, k) => undrawn((<Line points={[STOPS[k]!, STOPS[k + 1]!]} stroke={COLOR.ink} lineWidth={weight} lineCap="round" />) as Line));
  // A stop on the walk: a lit dot, the same size on screen at any depth.
  const stops = STOPS.map(at =>
    hidden((<Circle size={() => MARK / zoom()} fill={ACCENT.yellow} stroke={COLOR.ink} lineWidth={weight} position={at} />) as Circle),
  );
  world.add([...discs, ...clusters, ...legs, ...stops]);

  // The wide view's words, on screen (the camera is at rest whenever they show).
  const head = hidden(heading('The whole strategy', 'Every board the game can rest on between bags.'));
  const labels = GROUPS.map((group, i) => {
    const side = i < 3 ? 1 : -1;
    const [x, y] = centre(i);
    const [first, second] = i === 0 ? [-1.25, -0.4] : [-0.43, 0.43];
    const label = hidden(new Node({}));
    const at = (dy: number): Point => [x + side * (DISC + 0.45 * U), y + dy * U];
    label.add(text({fontSize: TYPE.small, text: `cells end in ${group.digit}`, anchor: side > 0 ? LEFT : RIGHT, position: at(first)}));
    label.add(text({fontSize: TYPE.small, fill: COLOR.second, text: `${commas(group.boards)} boards`, anchor: side > 0 ? LEFT : RIGHT, position: at(second)}));
    return label;
  });
  const arrows = GROUPS.map((_, i) => undrawnArrow(ringArrow(i)));
  const total = hidden(new Node({}));
  total.add(text({fontSize: TYPE.large, text: commas(family.total), position: [RING[0], RING[1] - 0.4 * U]}));
  total.add(text({fontSize: TYPE.small, text: 'boards, in five groups', position: [RING[0], RING[1] + 0.6 * U]}));
  const why = ['Every bag adds 28 cells;', 'every line removes 10.', 'So each bag moves a board', 'to the next group.'].map((line, i) =>
    hidden(text({text: line, anchor: LEFT, position: px(3, 10.1 + i + (i > 1 ? 0.3 : 0))})),
  );
  const key = hidden(text({fill: COLOR.second, fontSize: TYPE.fine, text: 'Each dot stands for about 1,000 boards. Where a dot sits in its group means nothing.', anchor: LEFT, position: px(3, 17.2)}));
  const round = hidden(new Node({}));
  const lastBag = BAGS[BAGS.length - 1]!;
  ['Five bags, once round:', `35 pieces, ${lastBag.lines} lines,`, 'back in the first group.'].forEach((line, i) =>
    round.add(text({text: line, anchor: LEFT, position: px(3, 10.1 + i)})),
  );

  // The seed: the lit dot the camera goes into. It is drawn on screen, tied to
  // a point of the world, and grows from a dot into the tile of a board.
  const [grown, seedX, seedY] = [createSignal(0), createSignal(STOPS[0]![0]), createSignal(STOPS[0]![1])];
  const dotSize = () => Math.max(MARK, 2 * Math.min(DOT * zoom(), DOT_ON_SCREEN) + 6);
  const seed = hidden(
    (
      <Rect
        position={() => [cx() + zoom() * (seedX() - fx()), cy() + zoom() * (seedY() - fy())]}
        size={() => [lerp(dotSize(), CARD[0], grown()), lerp(dotSize(), CARD[1], grown())]}
        radius={() => lerp(dotSize() / 2, CORNER, grown())}
        fill={() => mix(ACCENT.yellow, tint(COLOR.sky), grown())}
        stroke={COLOR.ink}
        lineWidth={LINE}
      />
    ) as Rect,
  );

  // The close view: one node of the graph with its edges.
  const [name, count, digit, reach, where] = [createSignal('The empty board'), createSignal(0), createSignal(0), createSignal(0), createSignal(0)];
  const close = hidden(new Node({}));
  close.add(text({fontSize: TYPE.title, text: () => name(), anchor: LEFT, position: px(3, 2.5)}));
  close.add(text({fill: COLOR.second, text: () => `${count()} cells: the count ends in ${digit()}.`, anchor: LEFT, position: px(3, 3.9)}));
  const next = hidden(new Node({}));
  next.add(text({text: 'Each edge is one bag, in one order.', anchor: LEFT, position: px(3, 11.9)}));
  next.add(text({fontSize: TYPE.small, fill: COLOR.second, text: () => `This bag can end on ${reach()} boards.`, anchor: LEFT, position: px(3, 13)}));
  close.add(next);
  // Where we are on the ring.
  const mini = new Node({position: px(28.7, 3.3)});
  mini.add(<Circle size={2.1 * U} stroke={COLOR.second} lineWidth={HAIR} />);
  GROUPS.forEach((_, i) => {
    const a = angle(i);
    mini.add(<Circle size={0.62 * U} fill={() => (where() === i ? ACCENT.yellow : tint(COLOR.sky))} stroke={COLOR.ink} lineWidth={FINE} position={[1.05 * U * Math.sin(a), -1.05 * U * Math.cos(a)]} />);
  });
  mini.add(text({fontSize: TYPE.fine, fill: COLOR.second, text: 'the five groups', position: [0, 1.95 * U]}));
  close.add(mini);
  // The boards and edges of the close view. They sit over the seed.
  const stage = new Node({});
  let current = hidden(card(new Node({})));
  current.position(HERE);
  stage.add(current);

  view.add([world, head, ...labels, ...arrows, total, ...why, key, round, seed, stage, close]);

  // Wide: one cluster, then five in a ring.
  yield* enter(head);
  yield* all(to(discs[0]!, 1, TIME.move), clusters[0]!.progress(1, TIME.slow, ease), delay(0.3, enter(labels[0]!)));
  yield* waitFor(TIME.quick);
  yield* sequence(
    0.24,
    ...[1, 2, 3, 4].map(i =>
      (function* () {
        yield* all(to(discs[i]!, 1, TIME.move), clusters[i]!.progress(1, TIME.move, ease), delay(0.2, enter(labels[i]!)));
      })(),
    ),
  );
  yield* sequence(0.12, ...arrows.map(arrow => drawArrow(arrow)));
  note(0);
  yield* enter(total);
  yield* enterEach(why.slice(0, 2), 0.25);
  yield* waitFor(TIME.quick);
  yield* enterEach(why.slice(2), 0.25);
  yield* enter(key);
  yield* waitFor(TIME.slow);

  // The dive: into one dot, the empty board.
  yield* to(seed, 1);
  yield* waitFor(TIME.move);
  // One move: the words fall away as it starts, the dots thin out as they pass,
  // and over its second half the dot grows into the board's tile.
  const DIVE = 3.6;
  hold(STOPS[0]!, STOPS[0]!);
  yield* all(
    travel(DEPTH, HERE, DIVE),
    ...[head, key, total, ...why, ...labels, ...arrows].map(node => to(node, 0, 0.5)),
    delay(0.5 * DIVE, all(grown(1, 0.5 * DIVE, ease), ...clusters.map(dots => dots.strength(0, 0.4 * DIVE, ease)))),
  );
  // The tile is the board: its walls and its words arrive on it.
  yield* all(to(current, 1, TIME.move), enter(close));
  seed.opacity(0);
  yield* waitFor(TIME.move);

  // Close: walk five bags, node to node.
  for (const [k, bag] of BAGS.entries()) {
    // Five edges: the bag as it comes, three other orders of it, and an ellipsis for the rest.
    reach(bag.landings);
    const from: Point = [HERE[0] + CARD[0] / 2 + 0.15 * U, HERE[1]];
    const at = (j: number): Point => px(SLOT_X, slotY(j));
    const other = (j: number) => OTHERS[j < CHOSEN ? j : j - 1]!;
    // An edge leaves the board as a curve, carries its bag as a level label, and arrives with an arrow.
    const door = (j: number) => at(j)[0] - (MINI * CARD[0]) / 2 - 0.15 * U;
    const labelLeft = (j: number): Point => [door(j) - 0.95 * U - LABEL, at(j)[1]];
    const curveTo = (j: number): Point => [labelLeft(j)[0] - 0.25 * U, at(j)[1]];
    const ends = Array.from({length: SLOTS}, (_, j) => {
      if (j === MORE) {
        // The rest: an ellipsis where a label would start, so its edge crosses nothing.
        const more = hidden(new Node({position: [labelLeft(j)[0] + 0.55 * U, at(j)[1]]}));
        more.add(text({fontSize: TYPE.display, text: '…', position: [0, -0.35 * U]}));
        more.add(text({fontSize: TYPE.small, fill: COLOR.second, text: `${commas(bag.landings - SHOWN)} more`, anchor: LEFT, position: [1.0 * U, 0]}));
        return more;
      }
      const end = hidden(card(j === CHOSEN ? stack(bag.rest, WELL) : outline(bag.others[other(j)]!)));
      end.scale(MINI);
      end.position(at(j));
      return end;
    });
    const edges = ends.map((_, j) => {
      const tip = curveTo(j);
      const reach = 0.55 * (tip[0] - from[0]);
      return undrawn(
        (<CubicBezier p0={from} p1={[from[0] + reach, from[1]]} p2={[tip[0] - reach, tip[1]]} p3={tip} stroke={COLOR.ink} lineWidth={j === CHOSEN ? LINE : FINE} lineCap="round" />) as CubicBezier,
      );
    });
    const names = ends.flatMap((_, j) => (j === MORE ? [] : [hidden(bagLabel(j === CHOSEN ? bag.order : bag.otherOrders[other(j)]!, labelLeft(j)))]));
    const arrivals = ends.flatMap((_, j) => (j === MORE ? [] : [undrawnArrow(arrow([door(j) - 0.8 * U, at(j)[1]], [door(j), at(j)[1]]))]));
    const [ours, arrival] = [names[CHOSEN]!, arrivals[CHOSEN]!];
    stage.add([...edges, ...names, ...arrivals, ...ends]);
    const others = [
      ...ends.filter((_, j) => j !== CHOSEN),
      ...edges.filter((_, j) => j !== CHOSEN),
      ...names.filter(name => name !== ours),
      ...arrivals.filter(node => node !== arrival),
    ];

    yield* to(next, 1, TIME.quick);
    yield* all(
      sequence(0.06, ...edges.map(edge => draw(edge, TIME.move))),
      delay(0.35, enterEach(names, 0.06)),
      delay(0.6, all(sequence(0.06, ...arrivals.map(node => drawArrow(node, TIME.quick))), enterEach(ends, 0.06))),
    );
    yield* waitFor(TIME.slow);
    // The bag is played: this is the board it ends on.
    note(k + 1);
    yield* all(...others.map(node => to(node, STEP_BACK, TIME.quick)));
    yield* waitFor(TIME.quick);
    // Move along the edge: that board becomes the node in view.
    const chosen = ends[CHOSEN]!;
    const before = current;
    yield* all(
      to(before, 0, TIME.move),
      before.position.x(before.position.x() - 3 * U, TIME.move, ease),
      to(next, 0, TIME.quick),
      ...others.map(node => to(node, 0, TIME.quick)),
      to(edges[CHOSEN]!, 0, TIME.quick),
      to(ours, 0, TIME.quick),
      to(arrival, 0, TIME.quick),
      delay(0.15, all(chosen.position(HERE, TIME.slow, ease), chosen.scale(1, TIME.slow, ease))),
    );
    [before, ...others, edges[CHOSEN]!, ours, arrival].forEach(node => node.remove());
    current = chosen;
    name(`After ${k + 1} bag${k > 0 ? 's' : ''}`);
    count(bag.cells);
    digit(bag.digit);
    where((k + 1) % 5);
    yield* waitFor(TIME.move);
  }

  // Pull back out: the walk went once round the ring.
  // The same move in reverse: the board empties to its tile, the tile shrinks
  // to a dot of the first cluster, and the dots return around it.
  hold(STOPS[5]!, HERE);
  seedX(STOPS[5]![0]);
  seedY(STOPS[5]![1]);
  seed.opacity(1);
  yield* all(to(current, 0, TIME.move), to(close, 0, TIME.move));
  current.remove();
  stops[0]!.opacity(1);
  const RISE = 3.2;
  yield* all(
    travel(0, STOPS[5]!, RISE),
    grown(0, 0.5 * RISE, ease),
    delay(0.15 * RISE, all(...clusters.map(dots => dots.strength(1, 0.45 * RISE, ease)))),
  );
  stops[5]!.opacity(1);
  seed.opacity(0);
  yield* all(to(head, 1, TIME.move), ...labels.map(label => to(label, 1, TIME.move)), ...arrows.map(arrow => to(arrow, 1, TIME.move)));
  for (const k of BAGS.keys()) {
    yield* draw(legs[k]!, 0.4);
    if (k < 4) yield* to(stops[k + 1]!, 1, 0.15);
  }
  yield* all(enter(round), enter(key));
});
