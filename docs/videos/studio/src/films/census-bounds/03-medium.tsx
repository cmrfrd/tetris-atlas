// Chapter 3 of the census film, "Under two bits": the upper bound from 199 to
// 198 bits (no full row, no empty row under a filled one, resting top cells);
// the lower bound from 192 to 196 bits (the word law, mirrors, caps that need
// only conditions on the row below).
import {all} from '@canvas-commons/core';

import {commas, heading, text} from '../../components/base/base';
import {enter, hidden, to} from '../../components/base/motion';
import {TIME, TYPE, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {LOWER, ROWS, SIZES, UPPER} from './data';
import {beats} from './lines';
import {bitsLine, marker, rowChart} from './parts';

export default chapter(3, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[2]!.title));
  const line = bitsLine(190, 200, 1, 0, 5.2, false);
  const high = marker(line, true, 'U1', UPPER['1']!);
  const low = marker(line, false, 'L3', LOWER['3']!, 3, 1.3);
  const chart = rowChart();
  view.add([head, line.node, high.node, low.node, chart.node]);
  yield* chart.show(3, 0);
  const gap = hidden(text({fontSize: TYPE.large, text: `The gap: ${(UPPER['5']! - LOWER['6']!).toFixed(2)} bits, under two.`, position: px(9.8, 13.6)}));
  view.add(gap);

  const start = function* () {
    yield* all(enter(head), to(line.node, 1, TIME.move), enter(high.node), enter(low.node), to(chart.node, 1, TIME.move));
  };
  yield* beats(view, voice, [
    {key: 'u3', at: 'two more', words: ['Two rules from play:'], change: start},
    {key: 'u3', at: 'no row is ever full', words: ['no row is ever full;'], change: () => high.move('U2', UPPER['2']!)},
    {key: 'u3', at: 'no empty row', words: ['no empty row under a filled one.'], change: () => high.move('U3', UPPER['3']!)},
    {key: 'u5', at: 'ceiling', words: ['At the ceiling: a top cell cannot float.'], then: [['one ninety eight', () => high.move('U5', UPPER['5']!)]]},
    {key: 'u5', at: 'whole piece', words: ['It is part of a piece that rests,', 'or a short leftover of a clear.']},
    {key: 'u5_note', at: 'nearly all', words: ['(for boards that reach the top row:', 'nearly all of them)']},
    {key: 'l4', at: 'step four', words: ['Step 4: a word that never fills the', 'bottom row reads it only where it rests.']},
    {key: 'l4', at: 'rides along', words: ['Every other cell rides along.']},
    {key: 'l4_count', at: 'thousand rows', words: [`About ${commas(Math.round(2 ** (ROWS['4']![1] / ROWS['4']![0]) / 100) * 100)} rows per layer.`], change: () => chart.show(4), then: [['one ninety five', () => low.move('L4', LOWER['4']!)]]},
    {key: 'l5', at: 'step five', words: ['Step 5: mirror a word, S for Z, L for J.']},
    {key: 'l5', at: 'every column', words: [`Every column can anchor: about ${commas(SIZES.mirrored)} rows.`], change: () => chart.show(5), then: [['four tenths', () => low.move('L5', LOWER['5']!)]]},
    {key: 'l6', at: 'step six', words: ['Step 6: a flat piece across columns lands', 'at the same height if any one is filled.']},
    {key: 'l6', at: 'few conditions', words: ['A cap needs only a few conditions below.']},
    {key: 'l6_count', at: 'twenty seven', words: [`Last row and cap: about ${Math.round(ROWS['6']![3])} bits of ${10 * ROWS['6']![2]}.`], change: () => chart.show(6), then: [['one ninety six', () => low.move('L6', LOWER['6']!)]]},
    {key: 'medium_gap', at: 'under two', words: [], change: () => enter(gap)},
  ]);
});
