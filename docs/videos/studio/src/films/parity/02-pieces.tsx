// Chapter 2 of the parity film, "Every piece adds four": each piece is four
// cells, so each drop adds four; the only other change is a row clearing,
// which takes ten. The second game's opening shows both: 4, 8, 12, then 2.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, glyph} from '../../components/tetris/pieces';
import {CHAPTERS, chapter} from './film';
import {TWOS} from './data';
import {board, counter} from './parts';

export default chapter(2, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[1]!.title));
  const show = screens(view);
  view.add(head);

  // The seven pieces, four cells each.
  const xs = BAG.map((_, i) => 16 + (i - 3) * 3.7);
  const pieces = BAG.map((name, i) => glyph(name, [xs[i]!, 8.6], 0.62 * U));
  const fours = BAG.map((_, i) => hidden(text({fontSize: TYPE.large, text: '4', position: px(xs[i]!, 11.0)})));
  const cells = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'cells in each piece', position: px(16, 12.4)}));

  // "Let's start counting. Look at the seven pieces. Every one of them is made of exactly four cells."
  yield* voice.say('four');
  yield* show([...pieces, ...fours, cells]);
  yield* enter(head);
  yield* voice.at('look at');
  yield* sequence(0.12, ...pieces.map((shape, i) => all(enter(shape))));
  yield* voice.at('exactly four');
  yield* all(...fours.map(four => enter(four)), enter(cells));

  // Dropping adds four; a full row takes ten.
  const well = board();
  const count = counter(21, 6.6);
  view.add([well.node, count.node]);
  const [l, j, i] = TWOS;
  const only = hidden(text({text: 'The only other change: a row clearing.', position: px(21, 9.6)}));
  // The counts of the second game: J leaves 8 cells, I adds 4 and clears one row of 10.
  if (i!.clears.length !== 1 || i!.count !== j!.count + 4 - 10) throw new Error('the I no longer clears one row');
  const plus = hidden(text({fontSize: TYPE.large, text: `${j!.count} + 4 = ${j!.count + 4}`, position: px(21, 11.4)}));
  const minus = hidden(text({fontSize: TYPE.large, text: `${j!.count + 4} − 10 = ${i!.count}`, position: px(21, 12.8)}));
  const wide = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'ten cells: the board is ten wide', position: px(21, 14.0)}));
  const bottom = well.band(0, 0, 10);
  const fullRow = hidden(text({fontSize: TYPE.small, text: '← a full row', anchor: LEFT, position: px(11.2, 16.0)}));
  view.add(fullRow);

  // "So each piece you drop adds exactly four to the count. Four. Then eight."
  yield* voice.say('add');
  yield* show([only, plus, minus, wide]);
  yield* all(to(well.node, 1, TIME.move), enter(count.node));
  yield* voice.at('four then');
  yield* well.place(l!, TIME.quick, 1);
  count.set(l!.count);
  yield* voice.at('eight');
  yield* well.place(j!, TIME.quick, 2);
  count.set(j!.count);

  // "There's only one other thing that ever changes the count: clearing a row."
  yield* voice.say('only');
  yield* voice.at('clearing');
  yield* enter(only);

  // "Drop this I piece here, and the bottom row is full. For a moment, there are twelve cells."
  yield* voice.say('full');
  yield* voice.at('here');
  yield* well.place(i!, undefined, 4);
  count.set(12);
  yield* voice.at('bottom row');
  yield* all(to(bottom, 1), enter(fullRow), to(only, STEP_BACK));
  yield* voice.at('twelve');
  yield* enter(plus);

  // "Next, the row vanishes, and it takes exactly ten cells with it, because
  // the board is ten wide. Two cells are left."
  yield* voice.say('ten');
  yield* voice.at('vanishes');
  yield* all(to(bottom, 0), to(fullRow, 0), well.clear());
  count.set(i!.count);
  yield* voice.at('exactly ten');
  yield* all(to(plus, STEP_BACK), enter(minus));
  yield* voice.at('ten wide');
  yield* enter(wide);
  yield* voice.at('two cells');
  const number = count.node.children()[1] as Node;
  yield* number.scale(1.15, TIME.quick).to(1, TIME.quick);
});
