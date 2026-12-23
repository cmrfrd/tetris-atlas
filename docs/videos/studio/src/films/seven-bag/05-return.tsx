// Chapter 5, "Why we changed the target": a bag cannot end on an empty board,
// the last digit of the count of squares, and a family of endings in place of
// one.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, arrow, box, curvedArrow, heading, text} from '../../components/base/base';
import {draw, drawArrow, enter, enterEach, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, PIECE_COLOR, bagAbove, block, pieceRow} from '../../components/tetris/pieces';
import {miniBoard} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {EMPTY, crossOut, family} from './parts';

/** The last digit of the count of squares after 0, 1, 2, ... bags. */
const DIGITS = [0, 8, 6, 4, 2, 0];

export default chapter(5, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[4]!.title));

  // One bag from empty to empty: the target that cannot be met.
  const small = 0.7 * U;
  const ends = [3.5, 21.5].map(x => {
    const board = hidden(miniBoard(EMPTY, COLOR.sky, small, 4));
    board.position(px(x, 11));
    return board;
  });
  const labels = ['empty', 'empty again?'].map((words, i) => hidden(text({text: words, position: px([7, 25][i]!, 12)})));
  const bag = bagAbove([], 16, 8.4, {pitch: 1.05 * U});
  const across = undrawnArrow(arrow(px(11.3, 9.8), px(20.7, 9.8)));
  const no = crossOut(21.5, 8.2, 28.5, 11);
  view.add([head, ...ends, ...labels, bag, across, ...no]);

  // "If every bag ended with an empty board, we could repeat the opening
  // forever. A count of the squares shows why that can't happen."
  yield* voice.say('reset');
  yield* all(enter(head), enter(ends[0]!), enter(labels[0]!));
  yield* voice.at('every bag');
  yield* all(drawArrow(across), enter(bag), enter(ends[1]!), enter(labels[1]!));
  yield* voice.at("can't");
  yield* all(...no.map(stroke => draw(stroke, TIME.quick)), to(labels[1]!, STEP_BACK));

  // Twenty-eight squares in, ten out for each row.
  const pieces = hidden(pieceRow(0.8 * U, 0.6 * U, BAG));
  pieces.position(px(16, 7));
  const unit = 0.8 * U;
  const squares = Array.from({length: 28}, (_, i) => {
    const square = hidden(block([[i % 10, 2 - Math.floor(i / 10)]], PIECE_COLOR[BAG[Math.floor(i / 4)]!], {cell: unit}));
    square.position(px(4, 14));
    return square;
  });
  const missing = [8, 9].map(col => {
    const slot = hidden(box([unit, unit], null, {open: true, radius: 0}));
    slot.position([px(4, 14)[0] + (col + 0.5) * unit, px(4, 14)[1] - 0.5 * unit]);
    return slot;
  });
  const sums = ['7 pieces of 4 squares: 28 in.', 'Two full rows: 20 out, 8 left.', 'A third row would need 30.'].map((words, i) =>
    hidden(text({text: words, anchor: LEFT, position: px(15, 11.9 + i * 1.05)})),
  );
  view.add([pieces, ...squares, ...missing, ...sums]);

  // "Seven pieces add twenty eight squares. Each full row removes ten. Clear
  // two rows and eight squares remain. Clearing a third would require thirty
  // squares in total."
  yield* voice.say('material');
  yield* all(...[...ends, ...labels, bag, across, ...no].map(node => to(node, 0, TIME.move)));
  yield* enter(pieces);
  yield* voice.at('twenty');
  yield* all(enterEach(squares, 0.02), enter(sums[0]!));
  yield* voice.at('two rows');
  yield* all(...squares.slice(0, 20).map(square => to(square, 0, TIME.move)), to(sums[0]!, STEP_BACK), enter(sums[1]!));
  yield* voice.at('third');
  yield* all(...missing.map(slot => to(slot, 1)), to(sums[1]!, STEP_BACK), enter(sums[2]!));

  // The last digit, bag after bag.
  const rule = hidden(text({text: 'squares after a bag  =  squares before  +  28  −  10 × rows cleared', position: px(16, 5.6)}));
  const digit = hidden(text({fill: COLOR.second, text: 'Each bag adds 8 to the last digit. Clearing rows never changes it.', position: px(16, 6.8)}));
  const stops = DIGITS.map((value, i) => {
    const x = 16 + (i - 2.5) * 4.4;
    const stop = hidden(new Node({}));
    stop.add(text({fontSize: TYPE.display, text: `${value}`, position: px(x, 10.4)}));
    stop.add(text({fontSize: TYPE.small, fill: COLOR.second, text: i === 1 ? '1 bag' : `${i} bags`, position: px(x, 11.9)}));
    return stop;
  });
  const hops = DIGITS.slice(1).map((_, i) => undrawnArrow(arrow(px(16 + (i - 2.5) * 4.4 + 1.1, 10.4), px(16 + (i - 1.5) * 4.4 - 1.1, 10.4))));
  const fourteen = hidden(text({fontSize: TYPE.large, text: '5 bags × 28 squares  =  14 rows × 10', position: px(16, 14.4)}));
  const when = hidden(text({fill: COLOR.second, text: 'The count says when. It does not give the moves.', position: px(16, 15.8)}));
  view.add([rule, digit, ...stops, ...hops, fourteen, when]);

  // "Keep just the last digit of the number of squares. Every bag adds eight
  // to that digit, and clearing rows never changes it. From zero we go to
  // eight, six, four, two, and back to zero."
  yield* voice.say('cycle');
  yield* all(...[pieces, ...squares.slice(20), ...missing, ...sums].map(node => to(node, 0, TIME.move)));
  yield* enter(rule);
  yield* voice.at('adds eight');
  yield* enter(digit);
  for (const [i, word] of ['from zero', 'eight', 'six', 'four', 'two', 'back to zero'].entries()) {
    yield* voice.at(i === 1 ? 'to eight' : word);
    yield* all(enter(stops[i]!), ...(i > 0 ? [drawArrow(hops[i - 1]!, TIME.quick)] : []));
  }

  // "Five bags give us the first chance to return to empty. We'd need fourteen
  // clears. Counting tells us when that could happen. It doesn't give us the
  // moves."
  yield* voice.say('necessary');
  yield* all(...stops.slice(1, 5).map(stop => to(stop, STEP_BACK)), to(rule, STEP_BACK), to(digit, STEP_BACK));
  yield* voice.at('fourteen');
  // The one thing to notice here.
  note(4);
  yield* enter(fourteen);
  yield* voice.at('counting');
  yield* all(to(fourteen, STEP_BACK), enter(when));

  // A family of endings, each of them also a beginning.
  const start = hidden(miniBoard(EMPTY, COLOR.sky, small, 4));
  start.position(px(2.4, 10.4));
  const from = hidden(text({text: 'start: the empty board', position: px(5.9, 11.4)}));
  const oneBag = undrawnArrow(arrow(px(10, 9), px(13.6, 9)));
  const during = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'one bag', position: px(11.8, 8.2)}));
  const {panel, members} = family(22, 9.3);
  const named = hidden(text({text: 'the family: boards a bag may end on', position: px(22, 3.9)}));
  const loop = undrawnArrow(curvedArrow(px(18, 14.2), px(18, 16.6), px(26, 16.6), px(26, 14.2)));
  const closure = hidden(text({fontSize: TYPE.large, text: 'Closure', position: px(22, 17)}));
  view.add([start, from, oneBag, during, panel, named, ...members, loop, closure]);

  // "Allow several endings. We call this list our family of boards. Each
  // ending must also work as a starting point for the next bag."
  yield* voice.say('instead');
  yield* all(...[rule, digit, ...stops, ...hops, fourteen, when].map(node => to(node, 0, TIME.move)));
  yield* all(enter(start), enter(from));
  yield* voice.at('family');
  yield* all(enter(panel), enter(named), enterEach(members, 0.06));
  yield* voice.at('each ending');
  yield* all(drawArrow(oneBag), enter(during));

  // "Start with the empty board in the family. From every member, we must
  // survive any order and finish back in the family. That guarantee is called
  // closure."
  yield* voice.say('closed');
  yield* voice.at('empty');
  yield* all(...members.slice(1).map(member => to(member, STEP_BACK)), to(start, STEP_BACK), to(from, STEP_BACK), to(oneBag, STEP_BACK), to(during, STEP_BACK));
  yield* voice.at('every member');
  yield* all(...members.map(member => to(member, 1)));
  yield* voice.at('back');
  yield* drawArrow(loop, TIME.slow);
  yield* voice.at('closure');
  yield* enter(closure);
});
