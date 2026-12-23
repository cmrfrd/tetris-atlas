// Chapter 8 of the Markov-state film, "What is proved": not that a winning
// player exists, but that if one does, it can be a table over 207-bit states:
// the shape of the Atlas. Where the proofs are; and the answer: the board and
// the bag.
import {Line, Node} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {LEFT, heading, plate, text} from '../../components/base/base';
import {dated, screens} from '../../components/base/film';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {COLOR, FINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {bagAbove, playedFrom} from '../../components/tetris/pieces';
import {BAG_ABOVE, standardWell} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {BITS, KEEP, KEEP_BAG, SOURCE} from './data';


export default chapter(8, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[7]!.title));
  const show = screens(view);
  view.add(head);

  // Not proved: that a winner exists.
  const not = hidden(plate('Not proved: that a winning player exists.', [18 * U, 1.5 * U], null, {open: true, fontSize: TYPE.large}));
  not.position(px(16, 6.4));
  const ifOne = hidden(text({fontSize: TYPE.large, text: 'If one exists, it can be a lookup table on 207-bit states.', position: px(16, 8.4)}));

  // "What this does not prove: that a winning player exists. It says that if
  // one exists, it can be a lookup table on these two hundred seven bit states."
  yield* voice.say('caveat');
  yield* show([not, ifOne]);
  // The one thing to notice here.
  note(4);
  yield* all(enter(head), enter(not));
  yield* voice.at('if one exists');
  yield* enter(ifOne);

  // The table: the shape of the Atlas.
  const columns = [[`a state (${BITS.state} bits)`, 8.4], ['a piece', 16.2], ['the move that keeps you alive', 23.4]] as const;
  const header = hidden(new Node({}));
  columns.forEach(([words, x]) => header.add(text({fontSize: TYPE.small, fill: COLOR.second, text: words, position: px(x, 10.4)})));
  header.add(<Line points={[px(3.6, 11.0), px(28.4, 11.0)]} stroke={COLOR.ink} lineWidth={FINE} />);
  const rows = [0, 1, 2].map(i => {
    const row = hidden(new Node({}));
    // The rows are only placeholders: the film shows the table's shape, not entries of it.
    columns.forEach(([, x]) => row.add(text({fontSize: TYPE.small, text: '…', position: px(x, 11.8 + i * 0.9)})));
    return row;
  });
  const shape = hidden(text({text: 'The shape of the Atlas: history never needs to be stored.', position: px(16, 15.0)}));

  // "That's exactly the shape of the Atlas: for every state and every piece,
  // the move that keeps you alive forever. History never needs to be stored."
  yield* voice.say('atlas');
  view.add([header, ...rows, shape]);
  yield* all(to(not, STEP_BACK), to(ifOne, STEP_BACK));
  yield* voice.at('every state');
  yield* all(enter(header), enterEach(rows, 0.15));
  yield* voice.at('history never');
  yield* enter(shape);

  // Where the proofs are.
  const lean = hidden(text({fontSize: TYPE.large, text: 'Checked by Lean, with the standard axioms and no skipped proofs.', position: px(16, 7.4)}));
  const where = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `${SOURCE.path}, branch ${SOURCE.branch}, commit ${SOURCE.commit.slice(0, 8)} (${dated(SOURCE.date)})`, position: px(16, 8.7)}));

  // "Every result here is checked by Lean, using only the standard axioms,
  // with no skipped proofs and no shortcuts."
  yield* voice.say('trust');
  yield* all(...[header, ...rows, shape, not, ifOne].map(node => to(node, 0, TIME.move)));
  yield* show([lean, where]);
  yield* voice.at('checked by lean');
  yield* all(enter(lean), enter(where));

  // The answer.
  const well = standardWell(true);
  well.set(KEEP);
  const bag = bagAbove(playedFrom(KEEP_BAG), ...BAG_ABOVE);
  const answer = hidden(text({fontSize: TYPE.title, text: 'The board, and the bag.', anchor: LEFT, position: px(13.6, 9.6)}));
  const nothing = hidden(text({fontSize: TYPE.large, text: 'Nothing else.', anchor: LEFT, position: px(13.6, 11.6)}));

  // "So what do you need to remember? The board, and the bag. Nothing else."
  yield* voice.say('close');
  yield* show([well.node, bag, answer, nothing]);
  yield* voice.at('the board');
  yield* all(to(well.node, 1, TIME.move), enter(bag), enter(answer));
  yield* voice.at('nothing else');
  yield* enter(nothing);
  yield* voice.at(1, 0);
  yield* all(...[well.node, bag, answer, nothing, head].map(node => to(node, 0, TIME.slow)));
});
