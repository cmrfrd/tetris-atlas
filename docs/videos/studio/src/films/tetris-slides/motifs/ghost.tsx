// Motif: a ghost overlay. Seven-bag chapters 5 and 13: the board after bag 2
// lifts off as an outline and lands on its match in the family.
import {all, waitFor} from '@canvas-commons/core';

import {heading, text} from '../../../components/base/base';
import {ease, enter, hidden, note, to} from '../../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {Well, cellsOf} from '../../../components/tetris/well';
import {PLAY, SECOND} from '../../seven-bag/data';
import {family} from '../../seven-bag/parts';
import {drawMark, ghost, verdict} from './parts';

const CELL = 0.6;
const ORIGIN: [number, number] = [3.4, 13.0];

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Back in the family'));
  const well = new Well(6, CELL * U);
  well.node.position(px(...ORIGIN));
  well.set([...PLAY.tFirst, ...PLAY.second]);
  hidden(well.node);
  const after = hidden(text({fontSize: TYPE.small, text: 'the board after bag 2', position: px(ORIGIN[0] + 5 * CELL, 13.8)}));
  const {panel, members} = family(22, 9.6);
  const name = hidden(text({fontSize: TYPE.small, text: 'the family: boards a bag may end on', position: px(22, 4.3)}));
  // Its match is member 3 of the panel: the ending of bag 2, drawn at 0.36-unit cells, its corner at (15.6, 10.8).
  const end = SECOND[6]!.after;
  const outline = ghost(cellsOf(end), CELL * U);
  outline.position(px(...ORIGIN));
  outline.opacity(0);
  // Centred under the panel (its bottom is at 9.6 + 4.7 = 14.3).
  const back = verdict('back in the family', 22, 15.3);
  hidden(back.node);
  view.add([head, well.node, after, panel, ...members, name, outline, back.node]);

  yield* all(enter(head), to(well.node, 1, TIME.move), enter(after));
  yield* all(enter(panel), enter(name), ...members.map(member => to(member, 1, TIME.move)));
  yield* waitFor(TIME.move);
  // The outline lifts off the board, then travels to its match and shrinks to the panel's scale.
  outline.opacity(1);
  yield* outline.y(outline.y() - 0.8 * U, TIME.move, ease);
  yield* all(outline.position(px(15.6, 10.8), TIME.slow, ease), outline.scale(0.36 / CELL, TIME.slow, ease), ...members.filter((_, i) => i !== 3).map(member => to(member, STEP_BACK, TIME.slow)));
  // The one sound: it lands on its match.
  note(4);
  yield* all(enter(back.node), drawMark(back.tick));
});
