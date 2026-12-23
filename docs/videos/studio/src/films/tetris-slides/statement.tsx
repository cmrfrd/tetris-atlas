// A formal statement: the formula from LaTeX, the same thing in words, and
// what each symbol stands for. On the other ground.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {box, commas, formula, LEFT, text, tint} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, px, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';
// The seven-bag film's numbers, as src/films/seven-bag/tools/check.py wrote them.
import {CERTIFICATE, RECORD, STAGES} from '../seven-bag/data';
import {invariantStatement, playedBoard} from '../../components/tetris/invariant';

// [formula, what it stands for]
const LEGEND: [string, string][] = [
  ['K', `the family, ${commas(CERTIFICATE.family)} boards`],
  ['S_7', `the ${commas(RECORD.orders)} orders of one bag`],
  [playedBoard, 'the board left once the whole bag is played'],
];
const SYMBOL = 46;

export default slide(COLOR.lilac, function* (view) {
  const title = hidden(text({fontSize: TYPE.title, text: 'The claim', position: px(16, 2.7)}));
  const claim = hidden(new Node({}));
  const panel = box([27 * U, 3.6 * U], tint(COLOR.lilac));
  panel.position(px(16, 6.1));
  claim.add(panel);
  claim.add(formula(invariantStatement, 86, px(16, 6.1)));
  const words = hidden(text({text: 'From any board in the family, any order of the bag ends on a board in the family.', position: px(16, 9.4)}));
  const rows = LEGEND.map(([tex, meaning], i) => {
    const row = hidden(new Node({}));
    const [right, y] = px(11.3, 11.8 + 1.5 * i);
    row.add(formula(tex, SYMBOL, [right, y]).anchor([1, 0]));
    row.add(text({text: meaning, anchor: LEFT, position: px(12.1, 11.8 + 1.5 * i)}));
    return row;
  });
  view.add([title, claim, words, ...rows]);

  yield* enter(title);
  note(2);
  yield* enter(claim);
  yield* waitFor(TIME.move);
  yield* enter(words);
  // Each symbol is the focus while it is explained.
  for (const [i, row] of rows.entries()) {
    yield* all(enter(row), ...(i > 0 ? [to(rows[i - 1]!, STEP_BACK, TIME.move)] : []));
    yield* waitFor(TIME.move);
  }
  yield* all(...rows.map(row => to(row, 1, TIME.move)));
});
