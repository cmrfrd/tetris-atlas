// Steps and what passes between them. A solid outline is settled; a dashed
// outline is still open. Each step is the focus while it is introduced.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {arrow, box, commas, heading, text, tint} from '../../components/base/base';
import {drawArrow, enter, hidden, to, undrawnArrow} from '../../components/base/motion';
import {ACCENT, COLOR, px, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';
// The seven-bag film's numbers, as src/films/seven-bag/tools/check.py wrote them.
import {CERTIFICATE, RECORD, STAGES} from '../seven-bag/data';

const STEPS: {name: string; fill: string; does: [string, string]; status: string; open?: boolean}[] = [
  {name: 'Search', fill: ACCENT.blue, does: [`prunes ${commas(STAGES[0]!)} boards`, `down to ${commas(CERTIFICATE.family)}`], status: 'need not be trusted'},
  {name: 'Checker', fill: ACCENT.yellow, does: ['reads the family', 'and accepts it'], status: 'run, not yet proved', open: true},
  {name: 'Proof', fill: ACCENT.green, does: ['accepted means every', 'sequence survives'], status: 'checked by the kernel'},
];
const X = [6.2, 16, 25.8];

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('How the result is checked'));
  const steps = STEPS.map(({name, fill, does}, i) => {
    const x = X[i]!;
    const step = hidden(new Node({}));
    const body = box([7.4 * U, 3.2 * U], fill);
    body.position(px(x, 8));
    step.add([body, text({fontSize: TYPE.large, text: name, position: px(x, 8)}), text({text: does[0], position: px(x, 10.7)}), text({text: does[1], position: px(x, 11.65)})]);
    return step;
  });
  const tags = STEPS.map(({status, open}, i) => {
    const tag = hidden(new Node({}));
    const pill = box([7 * U, 1.15 * U], open ? null : tint(COLOR.sky), {open, radius: 0.575 * U});
    pill.position(px(X[i]!, 13.9));
    tag.add([pill, text({fontSize: TYPE.small, text: status, position: px(X[i]!, 13.9)})]);
    return tag;
  });
  const arrows = [1, 2].map(i => undrawnArrow(arrow(px(X[i - 1]! + 4.2, 8), px(X[i]! - 4.15, 8))));
  const key = hidden(text({fill: COLOR.second, fontSize: TYPE.fine, text: 'A dashed outline marks what is still open.', position: px(16, 16.3)}));
  view.add([head, ...steps, ...tags, ...arrows, key]);

  yield* enter(head);
  for (const [i, step] of steps.entries()) {
    if (i > 0) {
      yield* all(to(steps[i - 1]!, STEP_BACK), to(tags[i - 1]!, STEP_BACK), drawArrow(arrows[i - 1]!));
    }
    yield* enter(step);
    yield* enter(tags[i]!);
    yield* waitFor(TIME.move);
  }
  yield* all(...[...steps, ...tags].map(node => to(node, 1, TIME.move)));
  yield* enter(key);
});
