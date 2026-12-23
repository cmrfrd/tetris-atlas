// Chapter 1 of the census film, "Trapping the count": 2^200 patterns, few of
// them reachable by a real game; the count is trapped between a lower and an
// upper bound, each a theorem, and measured in bits.
import {Rect} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {LEFT, faint, heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {Well, silhouette, standardWell} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {REACHABLE} from './data';
import {bitsLine, marker} from './parts';

export default chapter(1, function* (view, voice) {
  const show = screens(view);

  // The title.
  const title = ['How many Tetris boards', 'can a real game reach?'].map((words, i) => hidden(text({fontSize: TYPE.display, text: words, position: px(16, 7.4 + 2.2 * i)})));

  // "How many different Tetris boards can a real game reach?"
  yield* voice.say('title');
  yield* show(title);
  yield* all(...title.map(line => enter(line)));

  // Every pattern of 200 cells.
  const head = hidden(heading(CHAPTERS[0]!.title));
  const well = standardWell();
  view.add([head, well.node]);
  const cells = hidden(text({text: '200 cells, each filled or empty:', anchor: LEFT, position: px(13.6, 6.4)}));
  const patterns = hidden(text({fontSize: TYPE.display, text: '2²⁰⁰ patterns', anchor: LEFT, position: px(13.6, 8.4)}));

  // "A board is ten cells wide and twenty tall. Two hundred cells, each filled or empty. That's two to the two hundred patterns."
  yield* voice.say('patterns');
  yield* show([cells, patterns]);
  yield* all(enter(head), to(well.node, 1, TIME.move));
  yield* voice.at('two hundred cells');
  yield* enter(cells);
  yield* voice.at('two to the');
  note(3);
  yield* enter(patterns);

  // Most can never appear: a board counts only if a real game builds it.
  const real = new Well(8, 0.42 * U);
  real.node.position(px(13.8, 14.6));
  real.set(REACHABLE);
  hidden(real.node);
  const realName = hidden(text({fontSize: TYPE.small, text: 'built by a real game: it counts', position: px(15.9, 15.4)}));
  const floating = new Well(8, 0.42 * U);
  floating.node.position(px(22.0, 14.6));
  floating.node.add(silhouette(Array.from({length: 10}, (_, col) => (col === 4 || col === 5 ? 1 << 6 : 0)), COLOR.sky, 0.42 * U));
  hidden(floating.node);
  const floatName = hidden(text({fontSize: TYPE.small, text: 'no game can build it', position: px(24.1, 15.4)}));
  const never = hidden(text({text: 'Most of them can never appear.', anchor: LEFT, position: px(13.6, 9.8)}));

  // "But most of them can never appear. A board counts only if some legal game
  // can build it, starting from empty, with pieces dealt from the seven bag
  // and dropped straight down."
  yield* voice.say('reach');
  view.add([never, real.node, realName, floating.node, floatName]);
  yield* voice.at('never appear');
  yield* all(to(cells, STEP_BACK), to(patterns, STEP_BACK), enter(never));
  yield* voice.at('counts only');
  yield* all(to(real.node, 1, TIME.move), enter(realName));
  yield* voice.at('starting from empty');
  yield* all(to(floating.node, 1, TIME.move), enter(floatName));

  // Two bounds, on a line of bits.
  const line = bitsLine(0, 200, 25, 0);
  const low = marker(line, false, 'lower', 0, 0);
  const high = marker(line, true, 'upper', 200, 0);
  const lowSays = hidden(text({text: 'A lower bound: at least this many boards are reachable.', position: px(16, 11.0)}));
  const highSays = hidden(text({text: 'An upper bound: at most this many.', position: px(16, 12.0)}));
  const theorem = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'each one a theorem in Lean', position: px(16, 13.4)}));

  // "Nobody can list them all. So instead, we trap the answer between two
  // bounds, each one a theorem in Lean. A lower bound says at least this many
  // boards are reachable. An upper bound says at most this many."
  yield* voice.say('squeeze');
  yield* all(...[well.node, never, real.node, realName, floating.node, floatName, cells, patterns].map(node => to(node, 0, TIME.move)));
  yield* show([line.node, low.node, high.node, lowSays, highSays, theorem]);
  yield* voice.at('two bounds');
  yield* all(to(line.node, 1, TIME.move), enter(theorem));
  yield* voice.at('lower bound');
  yield* all(enter(low.node), enter(lowSays));
  yield* voice.at('upper bound');
  yield* all(enter(high.node), enter(highSays));

  // Bits.
  const bit = hidden(text({fontSize: TYPE.large, text: 'One more bit: twice as many boards.', position: px(16, 15.2)}));

  // "Everything here is measured in bits, the power of two. One more bit means twice as many boards."
  yield* voice.say('bits');
  view.add(bit);
  yield* all(to(lowSays, STEP_BACK), to(highSays, STEP_BACK), to(theorem, STEP_BACK));
  yield* voice.at('one more bit');
  yield* enter(bit);

  // "We'll start with the biggest jumps, then zoom in as the gap gets smaller."
  // The gap between the bounds, as a guide behind the line.
  const gap = hidden((<Rect size={[24 * U, 0.6 * U]} fill={faint(COLOR.sky)} position={px(16, line.y)} />) as Rect);
  yield* voice.say('order');
  view.add(gap);
  gap.moveToBottom();
  yield* voice.at('zoom in');
  yield* to(gap, 1, TIME.move);
});
