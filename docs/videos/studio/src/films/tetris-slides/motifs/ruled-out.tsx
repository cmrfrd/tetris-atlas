// Motif: the ruled-out mark and the picture equation. Markov chapter 4: the
// same board, different bags, so the board alone is not the state.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {heading, text} from '../../../components/base/base';
import {draw, enter, hidden, note, to} from '../../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {bagAbove, playedFrom} from '../../../components/tetris/pieces';
import {HOLD, slide} from '../../../components/base/slide';
import {Well} from '../../../components/tetris/well';
import {BAG_ONE, BAG_TWO, GAME_ONE, GAME_TWO} from '../../markov-state/data';
import {read, strike} from './parts';

/** A game's small board: six rows of 0.55-unit cells, its bottom-left corner at (x, 12.6). */
function board(steps: typeof GAME_ONE, x: number): Well {
  const well = new Well(6, 0.55 * U);
  well.node.position(px(x, 12.6));
  well.set(steps);
  hidden(well.node);
  return well;
}

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Why the bag matters'));
  const question = hidden(text({fontSize: TYPE.large, text: 'Keep just the board?', position: px(16, 5.0)}));
  const [one, two] = [board(GAME_ONE, 6), board(GAME_TWO, 20.5)];
  // Each board's bag sits above it (the boards' tops are at 12.6 - 6 x 0.55 = 9.3).
  const bags = [bagAbove(playedFrom(BAG_ONE), 8.75, 8.35), bagAbove(playedFrom(BAG_TWO), 23.25, 8.35)];
  const boardsEqual = hidden(text({fontSize: TYPE.display, text: '=', position: px(16, 11.0)}));
  const bagsDiffer = hidden(text({fontSize: TYPE.display, text: '≠', position: px(16, 8.35)}));
  const ANSWER = 'The same board with a different bag has a different future.';
  const answer = hidden(text({text: ANSWER, position: px(16, 14.6)}));
  // The stroke runs across the question, a little rising, as a pen would.
  const ruled = strike([11.6, 5.15], [20.4, 4.85]);
  view.add([head, question, one.node, two.node, boardsEqual, ...bags, bagsDiffer, answer, ruled as Node]);

  yield* all(enter(head), enter(question));
  yield* waitFor(TIME.quick);
  yield* all(to(one.node, 1, TIME.move), to(two.node, 1, TIME.move));
  yield* enter(boardsEqual);
  yield* waitFor(TIME.move);
  yield* all(enter(bags[0]!), enter(bags[1]!));
  yield* enter(bagsDiffer);
  yield* waitFor(TIME.move);
  // The one sound: the question is ruled out.
  note(4);
  yield* all(draw(ruled, TIME.move), to(question, STEP_BACK, TIME.move));
  yield* enter(answer);
  // Time to read the answer; the slide's own hold follows.
  yield* waitFor(read(ANSWER) - HOLD);
});
