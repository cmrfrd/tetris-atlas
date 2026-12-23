// Chapter 1 of the parity film, "A simple question": the title, the game in
// four lines (pieces fall, full rows vanish, the top is the limit (the board's
// dotted top), pieces come in bags of seven), and the question: could the board hold exactly 7 cells?
import {all, sequence} from '@canvas-commons/core';

import {LEFT, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, bagAbove, refill, spend} from '../../components/tetris/pieces';
import {BAG_ABOVE} from '../../components/tetris/well';
import {chapter} from './film';
import {TWOS} from './data';
import {board} from './parts';

export default chapter(1, function* (view, voice) {
  const show = screens(view);

  // The title.
  const title = ['How many cells can a', 'Tetris board hold?'].map((words, i) => hidden(text({fontSize: TYPE.display, text: words, position: px(16, 7.4 + 2.2 * i)})));

  // "How many cells can a Tetris board hold?"
  yield* voice.say('title');
  yield* show(title);
  yield* sequence(0.3, ...title.map(line => enter(line)));

  // The board, and the three openings moves of the second game: L, J, then an I that fills the bottom row.
  const well = board(true);
  view.add(well.node);
  const wide = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: '10 wide', position: px(7.7, 17.65)}));
  const tall = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: '20 tall', anchor: LEFT, position: px(11.3, 10.8)}));
  const [l, j, i] = TWOS;

  // "Here's Tetris. Pieces fall, one at a time, onto a board ten cells wide and twenty tall."
  yield* voice.say('falls');
  view.add([wide, tall]);
  yield* show([]);
  yield* to(well.node, 1, TIME.move);
  yield* voice.at('pieces fall');
  yield* well.place(l!, undefined, 0);
  yield* voice.at('ten cells wide');
  yield* enter(wide);
  yield* voice.at('twenty tall');
  yield* enter(tall);
  yield* well.place(j!, undefined, 1);

  // "When a row is completely full, it vanishes, and everything above it drops down."
  yield* voice.say('clears');
  const bottom = well.band(0, 0, 10);
  yield* well.place(i!, undefined, 2);
  yield* voice.at('completely full');
  yield* to(bottom, 1);
  yield* voice.at('vanishes');
  yield* all(to(bottom, 0), well.clear());

  // The top of the board is the limit: the board's own dotted top, there since the board arrived.
  const over = hidden(text({text: 'Past the top, the game is over.', anchor: LEFT, position: px(11.8, 4.6)}));

  // "If the stack spills over the top, the game is over."
  yield* voice.say('over');
  view.add(over);
  yield* all(to(wide, STEP_BACK), to(tall, STEP_BACK));
  yield* voice.at('game is over');
  yield* enter(over);

  // Pieces come in bags.
  // The bag sits above the board, as everywhere.
  const bag = bagAbove([], ...BAG_ABOVE);
  const tiles = bag.children();
  const oneBag = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'one bag, above the board: each of the seven shapes once', position: px(21, 8.6)}));
  const shuffled = [3, 6, 0, 5, 1, 4, 2];

  // "Pieces are dealt in bags. Each bag holds all seven shapes once, in some
  // order, and when it runs out you get a new one."
  yield* voice.say('bag');
  yield* show([bag, oneBag]);
  yield* enter(oneBag);
  yield* voice.at('all seven');
  tiles.forEach(tile => tile.opacity(0));
  bag.opacity(1);
  yield* sequence(0.1, ...tiles.map((tile, k) => all(to(tile, 1, TIME.quick))));
  yield* voice.at('some order');
  yield* all(...tiles.map((tile, k) => tile.x((shuffled[k]! - 3) * 0.92 * U, TIME.move)));
  yield* voice.at('runs out');
  yield* sequence(0.08, ...tiles.map((tile, k) => spend(tile, BAG[k]!)));
  yield* voice.at('new one');
  yield* sequence(0.05, ...tiles.map((tile, k) => refill(tile, BAG[k]!)));

  // The question.
  const seven = hidden(text({fontSize: TYPE.display, text: 'Exactly 7 cells?', position: px(21, 8.6)}));
  const no = hidden(text({fontSize: TYPE.display, text: 'No.', position: px(21, 11.2)}));
  const which = hidden(text({fill: COLOR.second, text: 'Which counts are possible?', position: px(21, 13.2)}));

  // "Now, a simple question. Could the board ever hold exactly seven filled cells?"
  yield* voice.say('question');
  yield* show([seven, no, which]);
  yield* voice.at('exactly seven');
  note(3);
  yield* enter(seven);

  // "The answer is no. And by the end, we'll know exactly which counts are possible."
  yield* voice.say('tease');
  yield* voice.at('no');
  note(1, -11, -1);
  yield* enter(no);
  yield* voice.at('which counts');
  yield* enter(which);
});
