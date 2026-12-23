// The longer sample: the "soft and outlined" look in motion, several slides joined. A tinted ground
// that changes with the mode, pastel fills with a dark outline on every
// shape, one centred subject, a fixed strip for the statement under
// discussion, and a soft pitched note on each motion. Focus is kept by
// stepping back: whatever the moment is about stays at full strength and
// the rest fades to STEP_BACK.
import {Line, Node, Rect, Txt, makeScene2D} from '@canvas-commons/2d';
import {all, createRef, easeInOutCubic, easeInQuad, sequence, waitFor} from '@canvas-commons/core';

import {commas, formula, LEFT, serif as serifBase, strip as stripOf, tint} from '../../components/base/base';
import {enter, note} from '../../components/base/motion';
import {BAG, bagRow, block, CELL, type Cell, OPENING as PLACED, OPENING_T as LIVE, PIECE_COLOR, type PieceName, spend, walls as wallsOf} from '../../components/tetris/pieces';
import {COLOR, LINE, px, SLIDE, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
// The seven-bag film's numbers, as src/films/seven-bag/tools/check.py wrote them.
import {CERTIFICATE, RECORD, STAGES} from '../seven-bag/data';
import {invariantStatement} from '../../components/tetris/invariant';

const ABOVE = -20 * CELL;

export default makeScene2D(function* (view) {
  view.fill(COLOR.sky);
  const serif = serifBase;
  const ease = easeInOutCubic;
  function* leave(node: Node) {
    yield* all(node.opacity(0, TIME.move, ease), node.y(node.y() - SLIDE, TIME.move, ease));
  }

  // ---- the title ---------------------------------------------------------
  const title = createRef<Txt>();
  const sub = createRef<Txt>();
  view.add(
    <>
      <Txt ref={title} {...serif} fontSize={TYPE.display} text="A family that closes" position={px(16, 8)} opacity={0} />
      <Txt ref={sub} {...serif} fontSize={TYPE.large} text="Every bag ends on a board where another can begin." position={px(16, 10.2)} opacity={0} />
    </>,
  );

  // ---- the well, centred -------------------------------------------------
  const origin = px(10, 15.4);
  const well = createRef<Node>();
  const stack = createRef<Node>();
  const flash = createRef<Rect>();
  // The kit's walls, with the board's dotted top; drawn on below.
  const walls = wallsOf(10, 8) as Line;
  walls.position(origin);
  walls.end(0);
  walls.opacity(0);
  view.add(
    <Node ref={well}>
      <Node ref={stack} position={origin} />
      <Rect ref={flash} position={[origin[0] + 5 * CELL, origin[1] - 1.5 * CELL]} size={[10 * CELL, CELL]} fill={COLOR.flash} stroke={COLOR.ink} lineWidth={LINE} opacity={0} />
      {walls}
    </Node>,
  );
  const placed = PLACED.map(([piece, cells]) => block(cells, PIECE_COLOR[piece]));
  const live = block(LIVE, PIECE_COLOR.T);
  for (const root of [...placed, live]) {
    root.y(ABOVE);
    stack().add(root);
  }

  // ---- the bag -----------------------------------------------------------
  // The kit's bag row. It sits above its board (the board's top is at 15.4 - 8 x 1.2 = 5.8).
  const bag = bagRow();
  bag.position(px(16, 5.0));
  const tiles = new Map<PieceName, Node>();
  BAG.forEach((piece, i) => {
    const tile = bag.children()[i]!;
    tile.opacity(0);
    tiles.set(piece, tile);
  });
  view.add(bag);

  // ---- the strip: what is under discussion stays put ----------------------
  const strip = stripOf(COLOR.sky, formula(invariantStatement, 66, [0, 0]));
  strip.y(-3.2 * U);
  const stripGround = strip.children()[0] as Rect;
  view.add(strip);

  // ---- the recap, on the other ground -------------------------------------
  const heading = createRef<Txt>();
  const lines: Txt[] = [];
  const line = (y: number, text: string) => (
    <Txt ref={node => lines.push(node)} {...serif} fontSize={TYPE.large} text={text} anchor={LEFT} position={px(6, y)} opacity={0} />
  );
  view.add(
    <>
      <Txt ref={heading} {...serif} fontSize={TYPE.title} text="Recap" anchor={LEFT} position={px(6, 6.4)} opacity={0} />
      {line(9.2, `A bag is seven pieces, in one of ${commas(RECORD.orders)} orders.`)}
      {line(11.2, `The family is ${commas(CERTIFICATE.family)} boards.`)}
      {line(13.2, 'Whatever the order, the bag ends inside the family.')}
    </>,
  );

  // ---- motion ------------------------------------------------------------
  yield* waitFor(TIME.quick);
  yield* enter(title());
  yield* enter(sub());
  yield* waitFor(TIME.slow);
  yield* all(leave(title()), leave(sub()));

  yield* strip.y(0, TIME.move, ease);
  // A line of zero length with round ends still draws a dot, so it is hidden until now.
  walls.opacity(1);
  yield* all(walls.end(1, TIME.move, ease), sequence(0.05, ...BAG.map(piece => enter(tiles.get(piece)!))));
  yield* waitFor(TIME.quick);

  // The piece being placed is the focus. Its tile and the piece itself stay
  // at full strength; the other tiles step back, and a piece that has
  // landed steps back with them. A spent tile loses its fill.
  const first = PLACED[0]![0];
  yield* all(...BAG.filter(piece => piece !== first).map(piece => tiles.get(piece)!.opacity(STEP_BACK, TIME.quick, ease)));
  function* settle(shape: Node, piece: PieceName) {
    const tile = tiles.get(piece)!;
    yield* all(shape.opacity(STEP_BACK, TIME.quick, ease), spend(tile, piece), tile.opacity(STEP_BACK, TIME.quick, ease));
  }
  function* arrive(i: number) {
    const [piece] = PLACED[i]!;
    const shape = placed[i]!;
    yield* all(tiles.get(piece)!.opacity(1, TIME.quick, ease), shape.y(0, TIME.move, ease));
    note(i);
    yield* settle(shape, piece);
  }
  yield* sequence(TIME.move, ...PLACED.map((_, i) => arrive(i)));
  yield* waitFor(TIME.quick);

  yield* all(tiles.get('T')!.opacity(1, TIME.quick, ease), live.y(-4 * CELL, TIME.move, ease));
  yield* waitFor(TIME.slow);
  yield* live.y(0, TIME.quick, easeInQuad);
  note(5);
  // The second row is complete. The focus is now the whole board, so every
  // piece returns to full strength; the row turns white, then it goes.
  const spent = tiles.get('T')!;
  yield* all(
    flash().opacity(1, TIME.quick, ease),
    ...placed.map(shape => shape.opacity(1, TIME.quick, ease)),
    spend(spent, 'T'),
    spent.opacity(STEP_BACK, TIME.quick, ease),
  );
  // What is left of each piece: the part below the row stays, the part above falls.
  stack().removeChildren();
  const upper: Node[] = [];
  for (const [piece, cells] of [...PLACED, ['T', LIVE] as [PieceName, Cell[]]]) {
    const below = cells.filter(([, r]) => r < 1);
    const above = cells.filter(([, r]) => r > 1);
    if (below.length > 0) stack().add(block(below, PIECE_COLOR[piece]));
    if (above.length > 0) {
      const part = block(above, PIECE_COLOR[piece]);
      upper.push(part);
      stack().add(part);
    }
  }
  [2, 3, 5].forEach(step => note(step, -13));
  yield* all(flash().opacity(0, TIME.quick, ease), flash().height(0, TIME.quick, ease));
  yield* all(...upper.map(root => root.y(CELL, TIME.quick, ease)));
  yield* waitFor(TIME.slow);

  // A change of mode is a change of ground. The statement stays where it is.
  yield* all(
    view.fill(COLOR.lilac, TIME.slow, ease),
    stripGround.fill(tint(COLOR.lilac), TIME.slow, ease),
    well().opacity(0, TIME.move, ease),
    bag.opacity(0, TIME.move, ease),
  );
  yield* enter(heading());
  // Each line is the focus while it is spoken; the one before it steps back.
  for (const [i, row] of lines.entries()) {
    yield* all(enter(row), ...(i > 0 ? [lines[i - 1]!.opacity(STEP_BACK, TIME.move, ease)] : []));
    yield* waitFor(TIME.move);
  }
  // The recap ends with every line back in full.
  yield* waitFor(TIME.quick);
  yield* all(...lines.map(row => row.opacity(1, TIME.move, ease)));
  yield* waitFor(2 * TIME.slow);
});
