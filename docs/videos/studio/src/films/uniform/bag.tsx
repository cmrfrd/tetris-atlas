// Slide 6, "The bag changes the question": a seven-bag deals each piece once,
// so S and Z can come in turn for four pieces at most (the end of one bag and
// the start of the next), and the long run the paper's argument needs is never
// dealt. The slide stops at the question; it does not say the seven-bag game
// is solved. The two bags and their placements are from src/films/uniform/tools/check.py.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {chapter} from './film';
import {COLOR, STEP_BACK, TIME, px} from '../../components/base/tokens';
import {bagAbove, spend} from '../../components/tetris/pieces';
import {BAG_ABOVE, standardWell} from '../../components/tetris/well';
import {enclosed} from '../tetris-slides/motifs/parts';
import {BAGS} from './data';

/** The column the words start in. */
const COLUMN = 13.5;
/** The bag's row is 0.75 above the board's top, and the standard board is twenty rows of 0.62. */
const BOARD: [number, number] = [4.6, BAG_ABOVE[1] + 0.75 + 20 * 0.62];

export default chapter(6, function* (view, voice) {
  view.fill(COLOR.sky);
  const {first, second, steps, longest} = BAGS;
  const head = hidden(heading('The bag changes the question'));
  // The board after the first five pieces of the first bag; its S and Z are still to come.
  const already = first.length - 2;
  const well = standardWell(true);
  well.set(steps.slice(0, already));
  const board = enclosed(well, BOARD);
  // The bag sits above its board, its tiles in the order they are dealt.
  const bags = [bagAbove(first.slice(0, already), ...BAG_ABOVE, {order: first}), bagAbove([], ...BAG_ABOVE, {order: second})];
  const lines = (words: string[], y: number) => {
    const node = hidden(new Node({}));
    node.add(words.map((line, i) => text({text: line, anchor: LEFT, position: px(COLUMN, y + i)})));
    return node;
  };
  const ONCE = ['A bag deals each of the seven pieces once.'];
  const FRESH = ['Then a fresh bag is dealt, in any order.'];
  const MOST = [`S and Z can come in turn for ${longest} pieces at most:`, 'after that, the bag holds neither.'];
  const NEVER = ['The paper’s argument needs a long run of S and Z.', 'A bag never deals one, so it does not apply.'];
  const ASK = ['Can the seven-bag game be played for ever?'];
  const [once, fresh, most, never, ask] = [lines(ONCE, 6.2), lines(FRESH, 7.5), lines(MOST, 9.3), lines(NEVER, 11.8), lines(ASK, 14.6)];
  view.add([head, board, ...bags, once, fresh, most, never, ask]);

  /** The next piece lands, ringing as it does, and its tile in `bag` loses its fill. */
  function* play(n: number, bag: Node, order: typeof first, chime: number) {
    const step = steps[n]!;
    yield* all(well.place(step, TIME.move, [chime, -19]), spend(bag.children()[order.indexOf(step.piece)]!, step.piece));
    yield* waitFor(0.15);
  }

  yield* voice.say('bag_rule');
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(bags[0]!), enter(once));
  // The first bag ends S, Z.
  yield* voice.at('Watch the last two');
  yield* play(already, bags[0]!, first, 0);
  yield* play(already + 1, bags[0]!, first, 1);
  // A fresh bag, and it begins S, Z.
  yield* voice.say('boundary');
  yield* all(to(once, 0), enter(fresh), to(bags[0]!, 0, TIME.move), enter(bags[1]!));
  yield* play(already + 2, bags[1]!, second, 2);
  yield* play(already + 3, bags[1]!, second, 3);
  yield* voice.say('four');
  yield* all(to(fresh, 0), enter(most));
  yield* voice.say('contrast');
  yield* all(to(most, 0), enter(never));
  // The one sound besides the landings: the question the films are about.
  yield* voice.say('question');
  note(5, -17);
  yield* all(to(never, STEP_BACK), enter(ask));
});
