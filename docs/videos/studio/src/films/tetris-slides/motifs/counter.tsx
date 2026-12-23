// Motif: a running counter with a status mark. Seven-bag chapter 13: bag 2
// played on the end of bag 1, the squares counted as each piece lands and each
// row clears, and a check when the board is back in the family.
import {all, createSignal, waitFor} from '@canvas-commons/core';

import {heading, text} from '../../../components/base/base';
import {enter, hidden, to} from '../../../components/base/motion';
import {COLOR, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {bagAbove, spend, BAG} from '../../../components/tetris/pieces';
import {Well} from '../../../components/tetris/well';
import {PLAY, T_FIRST} from '../../seven-bag/data';
import {squares} from '../../seven-bag/parts';
import {drawMark, enclosed, verdict} from './parts';

// The counter's column: its name, the number, and the verdict, centred on one x.
const COUNT_X = 21;

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Playing the second bag'));
  const well = new Well(7, 0.75 * U);
  well.set(PLAY.tFirst);
  hidden(well.node);
  // A falling piece shows only inside the well, so it never passes behind the bag above it.
  const board = enclosed(well, [3, 14.6]);
  // The bag sits above its board (the board's top is at 14.6 - 7 x 0.75 = 9.35).
  const bag = bagAbove([], 6.75, 8.55);
  const count = createSignal(squares(T_FIRST[6]!.after));
  const label = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'squares on the board', position: px(COUNT_X, 7.4)}));
  const number = hidden(text({fontSize: TYPE.display, text: () => `${count()}`, position: px(COUNT_X, 9.4)}));
  const back = verdict('back in the family', COUNT_X, 11.4);
  hidden(back.node);
  view.add([head, board, bag, label, number, back.node]);

  yield* all(enter(head), to(well.node, 1, TIME.move), enter(bag), enter(label), enter(number));
  yield* waitFor(TIME.quick);
  for (const [i, step] of PLAY.second.entries()) {
    // Each piece rings as it lands; the counter adds its four squares, then takes off ten for each cleared row.
    yield* all(well.place(step, TIME.move, [i, -13]), spend(bag.children()[BAG.indexOf(step.piece)]!, step.piece));
    count(count() + 4);
    if (step.clears.length) {
      yield* waitFor(TIME.quick);
      yield* well.clear();
      count(count() - 10 * step.clears.length);
    }
    yield* waitFor(TIME.quick);
  }
  yield* all(enter(back.node), drawMark(back.tick));
});
