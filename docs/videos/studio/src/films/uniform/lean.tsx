// Slide 4, "The same step, in Lean": our proofs library states the paper's key
// step for the standard board. The statement is quoted as it stands in the
// file (src/films/uniform/tools/check.py reads it; nothing is built for this slide), with
// what it covers and what it does not.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {LEFT, commas, heading, text} from '../../components/base/base';
import {codePanel} from '../../components/base/code';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {chapter} from './film';
import {COLOR, STEP_BACK, TIME, TYPE, px} from '../../components/base/tokens';
import {LEAN, NUMBERS} from './data';

/** The panel's text starts here; the panel's own edge is 0.6 to the left. */
const X = 4.6;

export default chapter(4, function* (view, voice) {
  view.fill(COLOR.lilac);
  const head = hidden(heading('The same step, in Lean'));
  const where = `${LEAN.source.path}, branch ${LEAN.source.branch}, commit ${LEAN.source.commit.slice(0, 8)}`;
  const {panel, lines, caption} = codePanel(LEAN.statement, X, 5.7, 23.4, where, TYPE.fine);
  const block = (words: string[], y: number, small = false) => {
    const node = hidden(new Node({}));
    node.add(words.map((line, i) => text({fontSize: small ? TYPE.small : TYPE.text, text: line, anchor: LEFT, position: px(X - 0.6, y + i * (small ? 0.9 : 1))})));
    return node;
  };
  const SAYS = ['Dealt S, Z, S, Z, … from the empty 10 by 20 board, every way of placing', `the pieces is lost within ${commas(LEAN.bound)} pieces.`];
  const LOOSER = [`A looser count than the paper’s ${commas(NUMBERS.stated)}, whose own bounds it calls “very loose”.`];
  const NOT = ['Not in this theorem: the step from one run to “with probability 1”,', 'and whether the Lean game matches the engine move for move.'];
  const [says, looser, not] = [block(SAYS, 11.4), block(LOOSER, 13.7, true), block(NOT, 15.1, true)];
  view.add([head, panel, ...lines, caption!, says, looser, not]);

  yield* voice.say('formal');
  yield* enter(head);
  // The one sound: the statement.
  note(2, -21);
  yield* all(enter(panel), enterEach(lines, 0.08), enter(caption!));
  yield* waitFor(TIME.slow);
  yield* voice.say('empty_board');
  yield* enter(says);
  yield* voice.say('bound');
  yield* all(to(says, 0), enter(looser));
  yield* voice.say('scope');
  yield* all(to(looser, 0), enter(not));
});
