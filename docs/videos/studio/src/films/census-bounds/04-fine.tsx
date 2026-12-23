// Chapter 4 of the census film, "The last bits": the lower bound from 196.2
// to 197.02 bits (steps 7 to 11), the upper bound from 198 to 197.57 bits
// (leftovers, the budget law, and tables of top rows closed under moves).
import {all} from '@canvas-commons/core';

import {commas, heading} from '../../components/base/base';
import {enter, hidden, to} from '../../components/base/motion';
import {TIME} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {LOWER, ROWS, SIZES, UPPER} from './data';
import {beats} from './lines';
import {bitsLine, marker, rowChart} from './parts';

export default chapter(4, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[3]!.title));
  const line = bitsLine(196, 198, 0.25, 2, 5.2, false);
  const high = marker(line, true, 'U5', UPPER['5']!);
  const low = marker(line, false, 'L6', LOWER['6']!, 3, 1.3);
  const chart = rowChart();
  view.add([head, line.node, high.node, low.node, chart.node]);
  yield* chart.show(6, 0);

  const start = function* () {
    yield* all(enter(head), to(line.node, 1, TIME.move), enter(high.node), enter(low.node), to(chart.node, 1, TIME.move));
  };
  yield* beats(view, voice, [
    {key: 'l7', at: 'step seven', words: ['Step 7: the new caps on mirrored rows.'], change: start, then: [['one ninety six point six', () => all(low.move('L7', LOWER['7']!), chart.show(7))]]},
    {key: 'l7', at: 'top three', words: ['The bottom rows are nearly full;', 'what is missing is in the top three.']},
    {key: 'u6', at: 'three cells', words: ['A leftover is at most 3 cells wide;', 'new pieces stay out of its columns.'], then: [['a tenth', () => high.move('U6', UPPER['6']!)]]},
    {key: 'u7', at: 'budget law', words: ['The budget law: a lone top cell needs', 'at least 3 cells in the second row.'], then: [['at least three', () => high.move('U7', UPPER['7']!)]]},
    {key: 'u8', at: 'top two rows', words: ['A table of top-row pairs holding the empty', 'pair, closed under every move.']},
    {key: 'u8', at: 'lean checks', words: [`Lean checks it is closed: ${commas(SIZES.pairs)} pairs`, 'of about a million.'], then: [['five hundred ninety two', () => high.move('U8', UPPER['8']!)]]},
    {key: 'u9', at: 'four hundred forty eight', words: [`Three rows deep: ${commas(SIZES.triples)} triples`, `of about a billion; ${SIZES.hours} hours to check.`], then: [['one ninety seven point five seven', () => high.move('U9', UPPER['9']!)]]},
    {key: 'l8', at: 'step eight', words: ['Step 8: a second word for the rows', 'that fail the first; none counted twice.'], then: [['seven percent', () => all(low.move('L8', LOWER['8']!), chart.show(8))]]},
    {key: 'l9', at: 'step nine', words: ['Step 9: four rows of room, no anchor:', `all ${commas(SIZES.patterns)} rows, in ${ROWS['9']![0]} layers.`], then: [['as free', () => all(low.move('L9', LOWER['9']!), chart.show(9))]]},
    {key: 'l10', at: 'step ten', words: ['Step 10: those rows with the two-word caps.'], change: () => all(low.move('L10', LOWER['10']!), chart.show(10))},
    {key: 'l11', at: 'step eleven', words: ['Step 11: a cap’s last piece or two', 'can fall into a hole of the last row.']},
    {key: 'l11_count', at: 'thirteen percent', words: [`About ${Math.round(100 * (2 ** (ROWS['11']![3] - ROWS['10']![3]) - 1))}% more tops.`], then: [['one ninety seven point zero two', () => all(low.move('L11', LOWER['11']!), chart.show(11))]]},
  ], 8.0);
});
