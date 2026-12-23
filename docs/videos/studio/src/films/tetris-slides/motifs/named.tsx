// Motif: a named formula, called back by its name. Seven-bag chapter 5's rule,
// named "the bag balance", and its use in chapter 13.
import {all, waitFor} from '@canvas-commons/core';

import {box, heading, text, tint} from '../../../components/base/base';
import {enter, hidden, note, to} from '../../../components/base/motion';
import {COLOR, STEP_BACK, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {PLAY, T_FIRST} from '../../seven-bag/data';
import {squares} from '../../seven-bag/parts';
import {read} from './parts';

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Playing the second bag'));
  const name = hidden(text({text: 'the bag balance', position: px(16, 4.9)}));
  const rule = hidden(box([25 * U, 1.6 * U], tint(COLOR.sky)));
  rule.position(px(16, 6.5));
  const RULE = 'squares after a bag  =  squares before  +  28  −  10 × rows cleared';
  const ruleWords = hidden(text({text: RULE, position: px(16, 6.5)}));
  // The numbers of bag 2, from the recorded play.
  const before = squares(T_FIRST[6]!.after);
  const placed = 4 * PLAY.second.length;
  const cleared = 10 * PLAY.second.reduce((sum, step) => sum + step.clears.length, 0);
  const instance = hidden(text({fontSize: TYPE.display, text: `${before}  +  ${placed}  −  ${cleared}  =  ${before + placed - cleared}`, position: px(16, 11.2)}));
  const callback = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'by the bag balance', position: px(16, 12.9)}));
  view.add([head, rule, ruleWords, name, instance, callback]);

  yield* enter(head);
  // The rule is introduced with its name above it.
  yield* all(enter(rule), enter(ruleWords), enter(name));
  yield* waitFor(read(RULE));
  yield* all(to(rule, STEP_BACK), to(ruleWords, STEP_BACK), to(name, STEP_BACK));
  // Later, the same rule is called back by name under a use of it.
  note(4);
  yield* enter(instance);
  yield* enter(callback);
});
