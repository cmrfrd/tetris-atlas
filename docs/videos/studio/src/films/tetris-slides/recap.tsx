// Recap: what has been said so far, one line at a time. The line being
// spoken is the focus; the line before it steps back. When the recap ends,
// every line returns in full.
import {all, waitFor} from '@canvas-commons/core';

import {commas, formula, LEFT, strip, text} from '../../components/base/base';
import {enter, hidden, to} from '../../components/base/motion';
import {COLOR, px, STEP_BACK, TIME, TYPE} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';
// The seven-bag film's numbers, as src/films/seven-bag/tools/check.py wrote them.
import {CERTIFICATE, RECORD, STAGES} from '../seven-bag/data';
import {invariantStatement} from '../../components/tetris/invariant';

const LINES = [
  `A bag is seven pieces, in one of ${commas(RECORD.orders)} orders.`,
  `The family is ${commas(CERTIFICATE.family)} boards.`,
  'Whatever the order, the bag ends inside the family.',
];

export default slide(COLOR.lilac, function* (view) {
  const head = hidden(text({fontSize: TYPE.title, text: 'Recap', anchor: LEFT, position: px(6, 6.4)}));
  const lines = LINES.map((line, i) => hidden(text({fontSize: TYPE.large, text: line, anchor: LEFT, position: px(6, 9.2 + 2 * i)})));
  // The statement in the strip was already there; it does not arrive again.
  view.add([strip(COLOR.lilac, formula(invariantStatement, 66, [0, 0])), head, ...lines]);

  yield* enter(head);
  for (const [i, line] of lines.entries()) {
    yield* all(enter(line), ...(i > 0 ? [to(lines[i - 1]!, STEP_BACK, TIME.move)] : []));
    yield* waitFor(TIME.slow);
  }
  yield* all(...lines.map(line => to(line, 1, TIME.move)));
});
