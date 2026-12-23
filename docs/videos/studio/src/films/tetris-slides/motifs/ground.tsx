// Motif: the ground as the mode. A board in play on sky; stepping back to
// state the claim formally, the ground turns lilac and the claim carries its tag.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {box, formula, heading, text, tint} from '../../../components/base/base';
import {ease, enter, hidden, note, to} from '../../../components/base/motion';
import {COLOR, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {bagAbove} from '../../../components/tetris/pieces';
import {miniBoard} from '../../../components/tetris/well';
import {SECOND} from '../../seven-bag/data';
import {read, tag} from './parts';
import {invariantStatement} from '../../../components/tetris/invariant';

export default slide(COLOR.sky, function* (view) {
  // Looking at the subject: a board of the family, and the bag above it.
  const head = hidden(heading('One bag at a time'));
  const board = hidden(miniBoard(SECOND[6]!.after, COLOR.sky, 0.7 * U));
  board.position(px(12.5, 13.2));
  const bag = bagAbove([], 16, 7.9);
  const CAPTION = 'a board of the family, and a fresh bag';
  const caption = hidden(text({fontSize: TYPE.small, text: CAPTION, position: px(16, 14.2)}));
  // Stepping back: the claim, on the other ground.
  const claim = hidden(new Node({}));
  const panel = box([27 * U, 3.6 * U], tint(COLOR.lilac));
  panel.position(px(16, 7.2));
  claim.add([panel, formula(invariantStatement, 86, px(16, 7.2))]);
  const WORDS = 'From any board in the family, any order of the bag ends on a board in the family.';
  const words = hidden(text({text: WORDS, position: px(16, 10.6)}));
  const status = hidden(tag('checked', 16, 12.4));
  view.add([head, board, bag, caption, claim, words, status]);

  yield* all(enter(head), enter(board), enter(bag), enter(caption));
  yield* waitFor(read(CAPTION));
  // The change of mode: the subject leaves and the ground changes with it.
  yield* all(to(head, 0, TIME.move), to(board, 0, TIME.move), to(bag, 0, TIME.move), to(caption, 0, TIME.move), view.fill(COLOR.lilac, TIME.slow, ease));
  // The one sound: the claim.
  note(2);
  yield* enter(claim);
  yield* enter(words);
  yield* waitFor(read(WORDS) - TIME.move);
  yield* enter(status);
});
