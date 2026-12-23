// Chapter 1, "Would you leave this hole?": the saved strategy's opening after
// five pieces, the two pieces still to come, and the title of the film.
import {Line, Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {arrow, LEFT, text} from '../../components/base/base';
import {draw, drawArrow, enter, enterEach, hidden, note, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {COLOR, px, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
import {bagAbove, block, CELL, holeCross, piece, PIECE_COLOR, walls} from '../../components/tetris/pieces';
import {WALK} from '../../components/tetris/replay';
import {chapter} from './film';

/** The first five moves of the stored strategy for the order L O I Z J T S. */
const OPENING = WALK[0]!.steps.slice(0, 5);
/** The words beside the board start here. */
const COLUMN = 19;

export default chapter(1, function* (view, voice) {
  // The board: a well seven rows deep, its floor at the bottom left.
  const well = new Node({position: px(4.2, 13.6)});
  const wall = undrawn(walls(10, 7) as Line);
  const pieces = OPENING.map(step => hidden(block(step.cells, PIECE_COLOR[step.piece])));
  const mark = hidden(holeCross(CELL));
  mark.position([0.5 * CELL, -0.5 * CELL]);
  const blocked = undrawnArrow(arrow([0.5 * CELL, -6.6 * CELL], [0.5 * CELL, -2.12 * CELL]));
  well.add([...pieces, wall, mark, blocked]);

  // The words beside it.
  const line = (words: string, y: number, size: number = TYPE.text) => hidden(text({fontSize: size, text: words, anchor: LEFT, position: px(COLUMN, y)}));
  const asked = line('Would you have left that hole?', 5.9, TYPE.large);
  const answer = line('We did.', 7.2, TYPE.large);
  const trapped = line('An empty square, with a block above it.', 9);
  const closed = line('Nothing can fall into it.', 10);
  const left = line('Two pieces are left in the bag.', 11.5);
  const two = (['T', 'S'] as const).map((name, i) => {
    const shape = hidden(piece(name, {cell: 0.7 * U}));
    shape.position(px(COLUMN + 0.05 + i * 3.4, 13.6));
    return shape;
  });
  const chooses = line('The opponent chooses which comes next.', 14.8);

  // The title: the board gives way to it, on the same ground, as on the title slide.
  const title = ['How we built a strategy', 'that plays forever'].map((words, i) => hidden(text({fontSize: TYPE.display, text: words, position: px(16, 5.2 + 2.1 * i)})));
  const rules = hidden(new Node({}));
  ['Ten columns, twenty rows, hard drops, no hold, no preview.', 'The opponent picks each piece from a bag of seven.'].forEach((words, i) =>
    rules.add(text({fill: COLOR.second, text: words, position: px(16, 9.6 + i)})),
  );
  const bags = [0, 1, 2].map(i => {
    // Tiles of 0.8 units: the smallest whose letters stay at the 30 px floor.
    return bagAbove([], 16 + (i - 1) * 7.6, 13.1, {pitch: 0.95 * U});
  });
  const more = hidden(text({fontSize: TYPE.large, text: '…', position: px(28.2, 13.0)}));
  const seven = hidden(text({fill: COLOR.second, text: 'seven moves at a time', position: px(16, 14.7)}));
  const channel = hidden(text({fill: COLOR.second, text: 'The Art of Abstraction', position: px(16, 16.6)}));

  view.add([well, asked, answer, trapped, closed, left, ...two, chooses, ...title, rules, ...bags, more, seven, channel]);

  // "Look at the empty square in the bottom left corner. The block above it
  // stops any piece from falling into that space."
  yield* voice.say('hole');
  yield* all(draw(wall), enterEach(pieces, 0.06));
  yield* voice.at('empty');
  yield* all(enter(mark), enter(trapped));
  yield* voice.at('above');
  yield* all(drawArrow(blocked), enter(closed));

  // "Only two shapes remain. Our opponent chooses which one comes next. Would
  // you have left that hole?"
  yield* voice.say('threat');
  yield* all(to(trapped, STEP_BACK), to(closed, STEP_BACK), enter(left), sequence(0.15, ...two.map((shape, i) => all(enter(shape)))));
  yield* voice.at('opponent');
  yield* all(to(left, STEP_BACK), enter(chooses));
  yield* voice.at('would');
  yield* all(to(chooses, STEP_BACK), enter(asked));

  // "We did. This position comes from a strategy that keeps the game going
  // forever, starting from an empty board."
  yield* voice.say('tease');
  // The one thing to notice here.
  note(4);
  yield* enter(answer);
  yield* voice.at('strategy');
  yield* all(...[well, asked, answer, trapped, closed, left, ...two, chooses].map(node => to(node, 0, TIME.move)));
  yield* enterEach(title, 0.3);

  // "How can a computer check a game that never ends? We found a way to break
  // the problem into groups of seven moves."
  yield* voice.say('promise');
  yield* enter(rules);
  yield* voice.at('groups');
  yield* sequence(0.3, ...bags.map((bag, i) => all(enter(bag))));
  yield* all(enter(more), enter(seven));
  yield* enter(channel);
});
