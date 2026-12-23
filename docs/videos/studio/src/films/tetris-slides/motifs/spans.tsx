// Motif: span arrows and braces in place of loose labels. Parity chapter 5:
// the first game's last board, nine cells in every one of twenty rows.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {heading, text} from '../../../components/base/base';
import {draw, enter, hidden, note, to} from '../../../components/base/motion';
import {COLOR, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {Well} from '../../../components/tetris/well';
import {FOURS} from '../../parity/data';
import {brace, span} from './parts';

// A full twenty-row board, a little under standard size so the brace and its label fit under it and keep a unit of
// margin: cells 0.55 units, its bottom-left corner at (4.6, 15.4), so its top is at 4.4 and its right wall at 10.1.
const [LEFT_X, FLOOR, CELL, ROWS] = [4.6, 15.4, 0.55, 20];
const TOP = FLOOR - ROWS * CELL;
const SPAN_X = LEFT_X + 10 * CELL + 1.5;

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('At most one hundred eighty'));
  const well = new Well(ROWS, CELL * U);
  well.node.position(px(LEFT_X, FLOOR));
  well.set(FOURS);
  hidden(well.node);
  const rows = hidden(span([SPAN_X, TOP], [SPAN_X, FLOOR], 1.0));
  const rowsName = hidden(text({fontSize: TYPE.small, text: `${ROWS} rows`, position: px(SPAN_X, (TOP + FLOOR) / 2)}));
  // Column 0 stays empty; the brace gathers the other nine.
  const nine = brace(LEFT_X + CELL, LEFT_X + 10 * CELL, FLOOR + 0.25, 0.55);
  const nineName = hidden(text({fontSize: TYPE.small, text: '9 cells in each row', position: px(LEFT_X + 5.5 * CELL, FLOOR + 1.25)}));
  const product = hidden(text({fontSize: TYPE.display, text: `${ROWS} × 9 = ${FOURS[FOURS.length - 1]!.count}`, position: px(21, (TOP + FLOOR) / 2)}));
  view.add([head, well.node, rows, rowsName, nine as Node, nineName, product]);

  yield* all(enter(head), to(well.node, 1, TIME.move));
  yield* waitFor(TIME.quick);
  yield* all(enter(rows), enter(rowsName));
  yield* waitFor(TIME.quick);
  yield* all(draw(nine, TIME.move), enter(nineName));
  yield* waitFor(TIME.move);
  // The one sound: the product.
  note(4);
  yield* enter(product);
});
