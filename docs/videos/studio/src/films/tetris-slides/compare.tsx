// Two things side by side that differ in one respect. The strip states the
// definition; each side gets a caption. Each side is the focus while it is
// built, and both stand in full at the end.
import {Line, Node} from '@canvas-commons/2d';
import {all, sequence, waitFor} from '@canvas-commons/core';

import {strip, text} from '../../components/base/base';
import {draw, ease, enter, hidden, note, to, undrawn} from '../../components/base/motion';
import {block, type Cell, land, PIECE_COLOR, type PieceName, raised, walls} from '../../components/tetris/pieces';
import {COLOR, LINE, px, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

const CELL = 1.5 * U;
const O: Cell[] = [[0, 0], [1, 0], [0, 1], [1, 1]];
const I: Cell[] = [[5, 0], [5, 1], [5, 2], [5, 3]];
const SIDES: {x: number; caption: string; third: [PieceName, Cell[]]; hole?: Cell}[] = [
  {x: 5.5, caption: 'one hole', third: ['S', [[2, 0], [3, 0], [3, 1], [4, 1]]], hole: [4, 0]},
  {x: 17.5, caption: 'no holes', third: ['L', [[2, 0], [3, 0], [4, 0], [4, 1]]]},
];

export default slide(COLOR.sky, function* (view) {
  const top = strip(COLOR.sky, text({fontSize: TYPE.large, text: 'A hole is an empty cell with a filled cell above it.'}));
  top.y(-3.2 * U);

  const sides = SIDES.map(({x, caption, third, hole}) => {
    const root = new Node({position: px(x, 13.3)});
    const pieces = [
      block(O, PIECE_COLOR.O, {cell: CELL}),
      block(third[1], PIECE_COLOR[third[0]], {cell: CELL}),
      block(I, PIECE_COLOR.I, {cell: CELL}),
    ].map(raised);
    // The hole is marked with a small ink cross.
    const cross: Line[] = [];
    if (hole) {
      const [cx, cy, d] = [(hole[0] + 0.5) * CELL, -(hole[1] + 0.5) * CELL, 0.17 * CELL];
      for (const s of [1, -1]) {
        cross.push(undrawn((<Line points={[[cx - d, cy - s * d], [cx + d, cy + s * d]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line));
      }
    }
    const wall = undrawn(walls(6, 5, CELL) as Line);
    const label = hidden(text({fontSize: TYPE.large, text: caption, position: [3 * CELL, 1.6 * U]}));
    root.add([...pieces, ...cross, wall, label]);
    return {root, pieces, cross, wall, label};
  });
  view.add([...sides.map(side => side.root), top]);

  yield* top.y(0, TIME.move, ease);
  for (const [i, side] of sides.entries()) {
    if (i > 0) yield* to(sides[i - 1]!.root, STEP_BACK);
    yield* draw(side.wall);
    yield* sequence(
      0.2,
      ...side.pieces.map((piece, k) =>
        (function* () {
          yield* land(piece);
          note(k + 3 * i, -13);
        })(),
      ),
    );
    yield* all(...side.cross.map(stroke => draw(stroke, TIME.quick)));
    yield* enter(side.label);
    yield* waitFor(TIME.move);
  }
  yield* to(sides[0]!.root, 1, TIME.move);
});
