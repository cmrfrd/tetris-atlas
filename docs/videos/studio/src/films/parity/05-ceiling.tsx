// Chapter 5 of the parity film, "At most one hundred eighty": a full row
// clears at once, so a live board has at most 9 cells in each of its 20 rows,
// 180 in all; that rules out 182 to 200 and leaves 91 candidates.
import {all, sequence} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, px} from '../../components/base/tokens';
import {silhouette} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {CANDIDATES, FOURS} from './data';
import {board, countTiles, strike} from './parts';

export default chapter(5, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[4]!.title));
  const show = screens(view);
  const well = board();
  const cover = hidden(silhouette(Array.from({length: 10}, () => 2 ** 20 - 1), COLOR.sky, well.cell));
  well.node.add(cover);
  view.add([head, well.node]);

  // "How high can the count go? The board has two hundred cells, so you might guess two hundred."
  const guess = hidden(text({fontSize: TYPE.display, text: '200 cells?', position: px(21, 8.6)}));
  yield* voice.say('guess');
  yield* show([guess]);
  yield* all(enter(head), to(well.node, 1, TIME.move));
  yield* voice.at('two hundred cells');
  yield* to(cover, 1, TIME.move);
  yield* voice.at('might guess');
  yield* enter(guess);

  // A finished move leaves no full row: at most nine cells in each.
  const row = 12;
  const band = well.band(1, row, 9);
  const gap = well.cross(0, row);
  const rowName = hidden(text({fontSize: TYPE.small, text: '← 9 cells', anchor: LEFT, position: px(11.2, 16.4 - (row + 0.5) * 0.62)}));
  view.add(rowName);
  const nine = hidden(text({fontSize: TYPE.large, text: 'At most 9 cells in each row', position: px(21, 8.6)}));
  const times = hidden(text({fontSize: TYPE.display, text: '20 × 9 = 180', position: px(21, 10.8)}));
  const full = FOURS[FOURS.length - 1]!;
  if (full.count !== 180) throw new Error(`the first game ends with ${full.count} cells`);
  const shown = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the first game of the Lean file, at its end: 180 cells', position: px(21, 12.4)}));

  // "But a full row clears right away. Once a move has finished, no row is
  // full, so every row holds nine cells at most."
  yield* voice.say('nine');
  yield* show([nine, times, shown]);
  yield* voice.at('full row');
  yield* to(cover, 0, TIME.move);
  yield* voice.at('no row is full');
  well.set(FOURS);
  yield* enter(shown);
  yield* voice.at('nine cells');
  yield* all(to(band, 1), to(gap, 1), enter(rowName), enter(nine));

  // "Twenty rows, with at most nine cells each. That's one hundred eighty."
  yield* voice.say('times');
  yield* voice.at('one hundred eighty');
  note(4);
  yield* enter(times);

  // 182 to 200 never appear; 91 candidates remain.
  const {node: grid, tiles} = countTiles(17, 5.6, 6.2);
  const above = [...tiles.keys()].filter(count => count > 180);
  const ninetyOne = hidden(text({fontSize: TYPE.large, text: `${CANDIDATES} candidates: the even counts from 0 to 180`, position: px(16, 12.2)}));
  const happen = hidden(text({fill: COLOR.second, text: 'Can every one of them actually happen?', position: px(16, 13.6)}));
  if (tiles.size - above.length !== CANDIDATES) throw new Error('the grid does not leave the candidates');

  // "So while the game is still alive, one eighty two through two hundred can never appear."
  yield* voice.say('strike');
  yield* all(to(well.node, 0, TIME.move), to(rowName, 0, TIME.move));
  yield* show([grid, ninetyOne, happen]);
  yield* to(grid, 1, TIME.move);
  yield* voice.at('one eighty two');
  yield* sequence(0.08, ...above.map(count => strike(tiles.get(count)!)));

  // "That leaves ninety one candidates. But so far, we've only ruled things
  // out. Nothing yet says that all of these can actually happen."
  yield* voice.say('left');
  yield* voice.at('ninety one');
  yield* enter(ninetyOne);
  yield* voice.at('nothing yet');
  yield* all(to(ninetyOne, STEP_BACK), enter(happen));
});
