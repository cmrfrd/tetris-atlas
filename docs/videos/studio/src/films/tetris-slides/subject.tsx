// The usual slide: one centred subject, with the strip holding the
// statement under discussion. The piece being placed is the focus, so the
// stack and the rest of the bag step back.
import {Line, Node} from '@canvas-commons/2d';
import {all, sequence, waitFor} from '@canvas-commons/core';

import {formula, strip} from '../../components/base/base';
import {draw, ease, enterEach, note, to, undrawn} from '../../components/base/motion';
import {BAG, bagRow, block, CELL, land, OPENING, OPENING_T, PIECE_COLOR, type PieceName, raised, spend, walls} from '../../components/tetris/pieces';
import {COLOR, px, STEP_BACK, TIME, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';
import {invariantStatement} from '../../components/tetris/invariant';

export default slide(COLOR.sky, function* (view) {
  const well = new Node({position: px(10, 15.4)});
  const placed = OPENING.map(([name, cells]) => raised(block(cells, PIECE_COLOR[name])));
  // T stops four cells above its place and waits there.
  const live = block(OPENING_T, PIECE_COLOR.T);
  live.y(-4 * CELL);
  raised(live);
  const wall = undrawn(walls(10, 8) as Line);
  well.add([...placed, live, wall]);

  const tiles = new Map<PieceName, Node>();
  // The bag sits above its board (the board's top is at 15.4 - 8 x 1.2 = 5.8).
  const bag = bagRow();
  bag.position(px(16, 5.0));
  BAG.forEach((name, i) => {
    const tile = bag.children()[i]!;
    tile.opacity(0);
    tiles.set(name, tile);
  });

  const top = strip(COLOR.sky, formula(invariantStatement, 66, [0, 0]));
  top.y(-3.2 * U);
  view.add([well, bag, top]);

  yield* top.y(0, TIME.move, ease);
  yield* all(draw(wall), enterEach([...tiles.values()], 0.05));
  yield* waitFor(TIME.quick);

  // A tile already played loses its fill and steps back with its piece.
  function* settle(name: PieceName, piece: Node) {
    const tile = tiles.get(name)!;
    yield* all(to(piece, STEP_BACK), to(tile, STEP_BACK), spend(tile, name));
  }
  const first = OPENING[0]![0];
  yield* all(...BAG.filter(name => name !== first).map(name => to(tiles.get(name)!, STEP_BACK)));
  yield* sequence(
    TIME.move,
    ...OPENING.map(([name], i) =>
      (function* () {
        yield* all(to(tiles.get(name)!, 1), land(placed[i]!));
        note(i);
        yield* settle(name, placed[i]!);
      })(),
    ),
  );
  yield* all(to(tiles.get('T')!, 1), land(live));
});
