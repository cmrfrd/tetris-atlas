// Motif: a trade-off scorecard built a line at a time. Two ways to be sure a
// strategy survives, with check and cross marks that are both drawn on.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {LEFT, heading, plate, text, tint} from '../../../components/base/base';
import {enter, hidden, note} from '../../../components/base/motion';
import {COLOR, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {drawMark, mark, read} from './parts';

// [column, good?, words], in the order they are said.
const LINES: [0 | 1, boolean, string][] = [
  [0, true, 'easy to run, and to run again'],
  [1, true, 'covers every sequence of bags'],
  [0, false, 'covers only the pieces it was dealt'],
  [1, true, 'two programs replayed every record'],
  [0, false, 'a loss could still come later'],
  [1, false, 'the full check is not yet a kernel proof'],
];
// Two columns 11 units wide, centred at x 9.5 and 23. The block (plates and three lines) is centred in the space
// under the heading.
const COLUMN = [9.5, 23];
const [PLATE_Y, FIRST_Y, PITCH] = [6.6, 8.9, 1.5];

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Two ways to be sure'));
  const heads = ['a long run', 'a certificate'].map((words, i) => {
    const node = hidden(plate(words, [11 * U, 1.4 * U], tint(COLOR.sky)));
    node.position(px(COLUMN[i]!, PLATE_Y));
    return node;
  });
  const rows = [0, 0];
  const lines = LINES.map(([column, good, words]) => {
    const y = FIRST_Y + PITCH * rows[column]!++;
    // The mark sits under the plate's left end, the words after it.
    const x = COLUMN[column]! - 5.1;
    const sign = mark(good);
    sign.position(px(x, y));
    const node = hidden(new Node({}));
    node.add([sign, text({fontSize: TYPE.small, text: words, anchor: LEFT, position: px(x + 0.7, y)})]);
    return {node, sign, words};
  });
  view.add([head, ...heads, ...lines.map(line => line.node)]);

  yield* enter(head);
  yield* all(...heads.map(node => enter(node)));
  for (const [i, line] of lines.entries()) {
    // The one sound: the last line, the open part of the certificate.
    if (i === lines.length - 1) note(4);
    yield* all(enter(line.node), drawMark(line.sign));
    yield* waitFor(read(line.words) - TIME.move);
  }
});
