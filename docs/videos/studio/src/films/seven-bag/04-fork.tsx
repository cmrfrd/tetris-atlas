// Chapter 4, "Two ways to clear the same row": five moves of the stored
// strategy, the row with two gaps, and the two endings the last two pieces
// give, one for each order.
import {all, createSignal} from '@canvas-commons/core';

import {LEFT, arrow, heading, text} from '../../components/base/base';
import {draw, drawArrow, enter, enterEach, hidden, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, bagRow, spend, type PieceName} from '../../components/tetris/pieces';
import {Well, heightsOf} from '../../components/tetris/well';
import {PLAY, S_FIRST, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {squares} from './parts';

const CELL = 0.95 * U;
const FLOOR = 14.4;
/** The words beside the first board start here. */
const COLUMN = 15.2;

/** A number under each column of a well, small and close to the floor. Hidden until entered. */
const under = (well: Well, labels: (number | string)[], fill: string = COLOR.second) => well.under(labels, {size: TYPE.fine, below: 0.55 * U, fill});

export default chapter(4, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[3]!.title));

  const left = new Well(7, CELL);
  left.node.position(px(3.2, FLOOR));
  const wall = undrawn(left.wall);
  const numbers = under(left, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

  // The bag above the board: a tile loses its fill when its piece is played.
  const tiles = bagRow([], undefined, {pitch: 1.3 * U});
  tiles.position(px(3.2 + 6, 5.15));
  const bag = BAG.map((name, i) => ({name, tile: hidden(tiles.children()[i]!)}));
  const tileOf = (name: PieceName) => bag.find(entry => entry.name === name)!.tile;
  const move = createSignal('');
  const said = hidden(text({fontSize: TYPE.large, text: () => move(), anchor: LEFT, position: px(COLUMN, 8.4)}));
  const gaps = hidden(text({text: 'The second row has two gaps.', anchor: LEFT, position: px(COLUMN, 10.4)}));
  const goes = hidden(text({text: 'Fill both, and the block above the hole goes with the row.', anchor: LEFT, position: px(COLUMN, 11.4)}));
  const row = left.band(0, 1, 10);
  const two = left.band(2, 1, 2);
  const hole = left.cross(0, 0);
  const onto = undrawnArrow(arrow(left.at(0, 6), [left.at(0, 2)[0], left.at(0, 2)[1] + 0.35 * CELL]));
  left.node.add(onto);
  view.add([head, left.node, tiles, said, gaps, goes]);

  /** One recorded move of the opening: the piece lands, its tile is spent, and the move is named. */
  function* play(i: number) {
    const [name, , col] = T_FIRST[i]!.move;
    move(`${name}: left edge in column ${col}`);
    yield* all(left.drop(PLAY.tFirst[i]!, undefined, [i, -13]), spend(tileOf(name), name));
  }

  // "Watch five moves from the saved strategy. The first piece is an L. Number
  // the columns from zero on the left. Its left edge lands in column five."
  yield* voice.say('rewind');
  yield* all(enter(head), draw(wall), enterEach(bag.map(entry => entry.tile), 0.05));
  yield* voice.at('first piece');
  yield* all(play(0), enter(said));
  yield* voice.at('zero');
  yield* enterEach(numbers, 0.04);

  // "The O goes on the right. The I stands upright. The Z leaves that hole on
  // the left. Now the J drops into place."
  yield* voice.say('build');
  for (const [i, word] of ['the o', 'the i', 'the z', 'the j'].entries()) {
    yield* voice.at(word);
    yield* play(i + 1);
  }

  // "Count up from the floor. The second row has two missing squares. Fill
  // both, and the block above the hole disappears with the row."
  yield* voice.say('two');
  yield* voice.at('second');
  yield* all(to(row, 1), to(said, STEP_BACK));
  yield* voice.at('missing');
  yield* all(to(row, 0), to(two, 1), enter(gaps));
  yield* voice.at('block');
  yield* all(to(hole, 1), drawArrow(onto), to(gaps, STEP_BACK), enter(goes));

  // The same five moves twice: one board for each order of the last two pieces.
  const right = new Well(7, CELL);
  right.node.position(px(19.3, FLOOR));
  right.set(PLAY.sFirst.slice(0, 5));
  hidden(right.node);
  const pair = right.band(2, 1, 2);
  const names = ['T first, then S', 'S first, then T'].map((words, i) => hidden(text({text: words, position: px([7.95, 24.05][i]!, 6.9)})));
  // The narration says both boards have eighteen squares, so the data must still give that.
  if ([T_FIRST, S_FIRST].some(moves => squares(moves[6]!.after) !== 18)) throw new Error('the two endings no longer hold 18 squares');
  const counts = [T_FIRST, S_FIRST].map((moves, i) => hidden(text({text: `${squares(moves[6]!.after)} squares`, position: px([7.95, 24.05][i]!, 16.6)})));
  const [tall, other] = [heightsOf(T_FIRST[6]!.after), heightsOf(S_FIRST[6]!.after)];
  const differ = tall.map((height, col) => height !== other[col]);
  const shapes = [under(left, tall, COLOR.ink), under(right, other, COLOR.ink)];
  const both = hidden(text({fontSize: TYPE.large, text: 'Do we need both endings?', position: px(16, 4.6)}));
  view.add([right.node, ...names, ...counts, both]);

  // "Suppose we get the T first. Turn it on its side. It fills both gaps, the
  // row clears, and the S finishes the bag."
  yield* voice.say('firstT');
  yield* all(...[said, gaps, goes, two, hole, onto, ...numbers, ...bag.map(entry => entry.tile)].map(node => to(node, 0, TIME.move)));
  yield* all(to(right.node, 1, TIME.move), enterEach(names, 0.1));
  yield* voice.at('turn');
  yield* left.drop(PLAY.tFirst[5]!, undefined, [4, -13]);
  yield* voice.at('the s finishes');
  yield* left.drop(PLAY.tFirst[6]!, undefined, [5, -13]);

  // "What if the opponent reverses the order? Start from exactly the same
  // position. The S can stand upright and clear that same row. Now the T
  // fits."
  yield* voice.say('firstS');
  yield* to(left.node, STEP_BACK);
  yield* voice.at('exactly');
  yield* to(pair, 1);
  yield* voice.at('the s can');
  yield* to(pair, 0);
  yield* right.drop(PLAY.sFirst[5]!, undefined, [4, -13]);
  yield* voice.at('now the t');
  yield* right.drop(PLAY.sFirst[6]!, undefined, [5, -13]);

  // "Both boards have eighteen squares. Each column is solid, with no empty
  // space beneath a block. The outlines differ. Do we need both endings?"
  yield* voice.say('solid');
  yield* all(to(left.node, 1), enterEach(counts, 0.1));
  yield* voice.at('outlines');
  // The height of every column; the two that differ stay at full strength.
  yield* all(...shapes.flatMap(row => row.map((node, col) => enter(node, differ[col] ? 1 : STEP_BACK))), ...counts.map(count => to(count, STEP_BACK)));
  yield* voice.at('do we');
  yield* enter(both);
});
