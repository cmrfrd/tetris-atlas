// Chapter 5 of the census film, "Where it stands": the count is between
// 2^197.020 and 2^197.568, a factor under 1.5; between 13% and 19% of all
// patterns; the room left is in the top rows. Every number is a theorem.
import {Line} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {heading, text} from '../../components/base/base';
import {dated, screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, LINE, STEP_BACK, TIME, TYPE, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {LOWER, ROWS, SOURCE, UPPER} from './data';
import {bitsLine, marker, rowChart} from './parts';


export default chapter(5, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[4]!.title));
  const show = screens(view);
  const [lo, hi] = [LOWER['11']!, UPPER['9']!];
  const line = bitsLine(196, 198, 0.25, 2, 5.2, false);
  const high = marker(line, true, 'U9', hi);
  const low = marker(line, false, 'L11', lo, 3, 1.3);
  view.add([head, line.node, high.node, low.node]);

  // The gap.
  const [x0, x1] = [line.x(lo), line.x(hi)];
  const bracket = hidden((<Line points={[px(x0, 7.4), px(x0, 7.8), px(x1, 7.8), px(x1, 7.4)]} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" />) as Line);
  const gapBits = hi - lo;
  const gap = hidden(text({fontSize: TYPE.large, text: `${gapBits.toFixed(3)} bits: a factor of ${(2 ** gapBits).toFixed(2)}`, position: px((x0 + x1) / 2, 8.7)}));
  const share = hidden(text({fontSize: TYPE.large, text: `between ${(100 * 2 ** (lo - 200)).toFixed(0)}% and ${(100 * 2 ** (hi - 200)).toFixed(0)}% of all 2²⁰⁰ patterns`, position: px(16, 11.2)}));

  // "So the true count is between two to the one ninety seven point zero two,
  // and two to the one ninety seven point five seven. That's just over half a
  // bit, a factor of less than one and a half."
  yield* voice.say('result_gap');
  yield* show([bracket, gap, share]);
  yield* all(enter(head), to(line.node, 1, TIME.move), enter(high.node), enter(low.node));
  yield* voice.at('half a bit');
  // The one thing to notice here.
  note(4);
  yield* all(to(bracket, 1), enter(gap));

  // "In other words, between about thirteen and nineteen percent of all patterns are reachable."
  yield* voice.say('share');
  yield* voice.at('thirteen');
  yield* enter(share);

  // Where the room is.
  const chart = rowChart();
  const bottom = hidden(text({fontSize: TYPE.small, text: `The bottom ${ROWS['11']![0]} rows are as full as they can be:`, position: px(9.5, 9.0)}));
  const top = hidden(text({fontSize: TYPE.small, text: `any further gain must come from the top ${ROWS['11']![2]}.`, position: px(9.5, 9.8)}));

  // "And the chart shows where to look next. The bottom seventeen rows can't
  // get any better, so every further gain for the lower bound has to come from
  // the top three rows, right under the ceiling."
  yield* voice.say('where');
  yield* show([chart.node, bottom, top]);
  yield* chart.show(11, 0);
  yield* to(chart.node, 1, TIME.move);
  yield* voice.at('bottom seventeen');
  yield* enter(bottom);
  yield* voice.at('top three');
  yield* enter(top);

  // Every number a theorem.
  const theorems = hidden(text({fontSize: TYPE.large, text: 'Every bound here is a theorem.', position: px(16, 9.2)}));
  const search = hidden(text({text: 'Search programs only suggest the words and tables; Lean’s kernel replays each one.', position: px(16, 10.6)}));
  const where = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `The ledger: ${SOURCE.path}, commit ${SOURCE.commit.slice(0, 8)} (${dated(SOURCE.date)})`, position: px(16, 11.8)}));

  // "Every number here is a theorem. Search programs only suggest the words
  // and tables, and Lean's kernel replays every one of them."
  yield* voice.say('trust');
  yield* show([theorems, search, where]);
  yield* voice.at('every number');
  yield* enter(theorems);
  yield* voice.at('kernel');
  yield* all(enter(search), enter(where));

  // "From two to the two hundred, down to a factor of one and a half. Closing that last half bit is the next puzzle."
  const close = hidden(text({fontSize: TYPE.large, text: `From 2²⁰⁰ to a factor of ${(2 ** gapBits).toFixed(2)}.`, position: px(16, 13.8)}));
  yield* voice.say('close');
  view.add(close);
  yield* all(to(theorems, STEP_BACK), to(search, STEP_BACK));
  yield* voice.at('one and a half');
  yield* enter(close);
  yield* voice.at(1, 0);
  yield* all(...[head, line.node, high.node, low.node, theorems, search, where, close].map(node => to(node, 0, TIME.slow)));
});
