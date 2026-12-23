// Chapter 1 of the BoardSet film, "Cells become column integers": a cell is a
// bit; a column is a 32-bit integer; the example's columns are 3, 3 and zeros.
import {Node, Txt} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {KEY} from './data';
import {caption, chips, exampleBoard} from './parts';

export default chapter(1, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[0]!.title));
  // The board's bottom-left corner at (3.5, 12); cells one unit wide.
  const well = exampleBoard(3.5, 12, 1);
  const bits = hidden(new Node({}));
  for (let col = 0; col < 10; col++) for (let row = 0; row < 4; row++) {
    const on = (KEY[col]! >> row) & 1;
    bits.add(text({fontSize: TYPE.small, fill: on ? COLOR.ink : COLOR.second, text: `${on}`, position: well.at(col, row)}));
  }
  // The worth of each bit, beside column 0.
  const weights = hidden(new Node({}));
  [1, 2, 4, 8].forEach(worth => weights.add(text({fontSize: TYPE.small, fill: COLOR.second, text: `${worth}`, position: [well.at(-1, 0)[0] - 0.1 * U, well.at(0, Math.log2(worth))[1]]})));
  weights.add(text({fontSize: TYPE.fine, fill: COLOR.second, text: 'worth', position: [well.at(-1, 0)[0] - 0.1 * U, well.at(0, 4)[1]]}));
  // Each column's value under it.
  const values = KEY.map((value, col) => hidden(text({fontSize: TYPE.small, text: `${value}`, position: [well.at(col, 0)[0], 0.75 * U]})) as Txt);
  well.node.add([bits, weights, ...values]);
  const crop = caption('the bottom four of twenty rows; the rows above are empty', 8.5, 14.0);
  const lines = [
    'Each cell is one bit: empty or occupied.',
    'The engine stores a column as a 32-bit integer.',
    'Column 0 has the bits worth 1 and 2: 1 + 2 = 3.',
    'Column 1 is also 3; every other column is 0.',
  ].map((words, i) => hidden(text({text: words, anchor: LEFT, position: px(16.4, 6.4 + i * 1.2)})));
  const key = chips(KEY, 16, 15.6, 1.0);
  const keyName = caption('the key: ten column integers', 16, 16.8);
  view.add([head, well.node, crop, ...lines, key.node, keyName]);

  // "Start with a board. Each cell is either empty or occupied, so one bit
  // represents one cell. The engine stores one column in a thirty two bit
  // integer. Here, the bottom two cells are occupied: one plus two equals
  // three. The next column is also three. All other columns are zero."
  yield* voice.say('cells');
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(crop));
  yield* voice.at('one bit');
  yield* all(to(bits, 1), enter(lines[0]!));
  yield* voice.at('thirty two bit');
  yield* enter(lines[1]!);
  yield* voice.at('one plus two');
  yield* all(enter(weights), enter(lines[2]!), enter(values[0]!));
  yield* voice.at('next column');
  yield* all(enter(lines[3]!), enter(values[1]!));
  yield* voice.at('all other');
  yield* sequence(0.05, ...values.slice(2).map(value => enter(value)));
  // The one thing to notice here.
  note(4);
  yield* all(to(weights, STEP_BACK), enter(key.node), enter(keyName));
});
