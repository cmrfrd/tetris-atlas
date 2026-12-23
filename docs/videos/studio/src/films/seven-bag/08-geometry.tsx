// Chapter 8, "What to keep between bags": why the pool cannot be every
// pattern of squares, the smaller game the method was tried on, and the
// description that worked: ten heights at the end of a bag, exact squares
// inside it.
import {Circle, Line, Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, arrow, commas, heading, plate, text, tint} from '../../components/base/base';
import {draw, drawArrow, enter, enterEach, hidden, note, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {COLOR, FINE, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, pieceRow, walls, type PieceName} from '../../components/tetris/pieces';
import {Well, heightsOf, miniBoard} from '../../components/tetris/well';
import {PLAY, RECORD, SEARCH, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';

/** The words beside a board start here. */
const COLUMN = 15.2;

/** An arbitrary pattern of filled squares: one mask of twenty bits for each column, from a fixed seed. */
function anyPattern(): number[] {
  let state = 20261221;
  const next = () => (state = (state * 1103515245 + 12345) >>> 0) >>> 12;
  return Array.from({length: 10}, () => next() & 0xfffff);
}

export default chapter(8, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[7]!.title));
  const line = (words: string, y: number, size: number = TYPE.text) => hidden(text({fontSize: size, text: words, anchor: LEFT, position: px(COLUMN, y)}));

  // Every pattern of two hundred squares.
  const tall = 0.62 * U;
  const any = hidden(miniBoard(anyPattern(), COLOR.sky, tall, 20));
  any.position(px(4.6, 16.4));
  const power = line('2²⁰⁰ patterns', 8.4, TYPE.display);
  const filled = line('200 squares, each empty or filled', 6.4);
  const never = line('Most of them could never come up in play.', 10.4);
  view.add([head, any, filled, power, never]);

  // "Which boards should go in the pool? Two hundred squares, each empty or
  // filled, give two to the power of two hundred patterns. Most of those
  // aren't even legal positions."
  yield* voice.say('vast');
  yield* enter(head);
  yield* voice.at('two hundred');
  yield* all(enter(any), enter(filled));
  yield* voice.at('give');
  note(3);
  yield* all(to(filled, STEP_BACK), enter(power));
  yield* voice.at('most');
  yield* all(to(power, STEP_BACK), enter(never));

  // The smaller game.
  const {kinds, rows, family} = SEARCH.smaller;
  const five = hidden(pieceRow(0.8 * U, 0.7 * U, [...kinds] as PieceName[]));
  five.position(px(9.5, 8));
  const low = hidden(walls(10, rows, 0.7 * U));
  low.position(px(6, 13.4));
  const size = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: `${kinds.length} kinds of piece, ${rows} rows`, position: px(9.5, 14.4)}));
  const gives = undrawnArrow(arrow(px(14.6, 10.6), px(18.4, 10.6)));
  const found = hidden(new Node({}));
  found.add(text({fontSize: TYPE.display, text: commas(family), position: px(23.4, 9.8)}));
  found.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'boards in a closed family', position: px(23.4, 11.4)}));
  view.add([five, low, size, gives, found]);

  // "We tested the method on a smaller game. With five kinds of pieces in four
  // rows, we found a closed family of seven hundred ninety six boards."
  yield* voice.say('small');
  yield* all(...[any, filled, power, never].map(node => to(node, 0, TIME.move)));
  yield* voice.at('five');
  yield* all(enter(five), enter(low), enter(size));
  yield* voice.at('we found');
  note(4);
  yield* all(drawArrow(gives), enter(found));

  // Choices stored as branches of a diagram: it grows too fast.
  const seven = hidden(pieceRow(0.7 * U, 0.6 * U, BAG));
  seven.position(px(16, 6.4));
  const levels = [0, 1, 2, 3, 4].map(depth => {
    const level = new Node({});
    const count = 2 ** depth;
    const at = (d: number, j: number) => px(16 + ((j + 0.5) / 2 ** d - 0.5) * 22, 8 + d * 1.25);
    const lines: Line[] = [];
    for (let j = 0; j < count; j++) {
      if (depth > 0) {
        const branch = undrawn((<Line points={[at(depth - 1, Math.floor(j / 2)), at(depth, j)]} stroke={COLOR.ink} lineWidth={FINE} lineCap="round" />) as Line);
        lines.push(branch);
        level.add(branch);
      }
    }
    const dots = Array.from({length: count}, (_, j) => hidden((<Circle size={0.3 * U} fill={COLOR.ink} position={at(depth, j)} />) as Circle));
    level.add(dots);
    return {level, lines, dots};
  });
  const limit = hidden(plate('more memory than we had set aside', [12 * U, 1.2 * U], tint(COLOR.sky)));
  limit.position(px(16, 14.8));
  const smaller = hidden(text({text: 'We needed a smaller way to describe a board.', position: px(16, 16.6)}));
  view.add([seven, ...levels.map(l => l.level), limit, smaller]);

  // "We tried storing the choices as branches in a diagram. With seven pieces,
  // even a version with fewer rows needed more memory than we had set aside.
  // We needed a smaller way to describe a board."
  yield* voice.say('scale');
  yield* all(...[five, low, size, gives, found].map(node => to(node, 0, TIME.move)));
  yield* enter(seven);
  yield* voice.at('branches');
  yield* sequence(0.3, ...levels.map((l, depth) => all(...l.lines.map(branch => draw(branch, TIME.quick)), ...l.dots.map(dot => to(dot, 1)))));
  yield* voice.at('memory');
  yield* enter(limit);
  yield* voice.at('we needed');
  yield* all(to(limit, STEP_BACK), enter(smaller));

  // Ten heights at the end of a bag.
  const well = new Well(7, 0.95 * U);
  well.node.position(px(3.2, 14.4));
  well.set(PLAY.tFirst);
  hidden(well.node);
  const heights = well.under(heightsOf(T_FIRST[6]!.after));
  const cap = undrawn((<Line points={[[0, -6 * well.cell], [10 * well.cell, -6 * well.cell]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  well.node.add(cap);
  const between = line('at the end of a bag', 6.6, TYPE.large);
  const solid = line('Solid columns: nothing empty under a block.', 8.4);
  const six = line('Each column at most 6 high.', 9.4);
  const ten = line('Ten heights describe the whole board.', 10.4);
  view.add([well.node, between, solid, six, ten]);

  // "At the end of a bag, require solid columns at most six squares high. A
  // column of height three has its bottom three squares filled. Ten heights
  // now describe the whole board."
  yield* voice.say('heights');
  yield* all(...[seven, ...levels.map(l => l.level), limit, smaller].map(node => to(node, 0, TIME.move)));
  yield* all(to(well.node, 1, TIME.move), enter(between));
  yield* voice.at('solid');
  yield* enter(solid);
  yield* voice.at('six');
  yield* all(to(solid, STEP_BACK), enter(six), draw(cap));
  yield* voice.at('ten');
  yield* all(to(six, STEP_BACK), enter(ten), enterEach(heights, 0.04));

  // Inside a bag: every square, and holes allowed.
  const inside = line('inside a bag', 6.6, TYPE.large);
  const exact = line('Every square is kept; all twenty rows are open.', 8.4);
  const temporary = line('A hole is allowed for now.', 9.4);
  const hole = well.cross(0, 0);
  const common = hidden(new Node({}));
  common.add(text({fontSize: TYPE.display, text: `${commas(SEARCH.holes)} of ${commas(RECORD.orders)}`, anchor: LEFT, position: px(COLUMN, 11.8)}));
  common.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'opening orders pass through a board with a hole', anchor: LEFT, position: px(COLUMN, 13.2)}));
  view.add([inside, exact, temporary, common]);

  // "During a bag we keep every square and allow all twenty rows. A rule
  // against temporary holes would reject our opening before we could clear
  // the blocked row."
  yield* voice.say('inside');
  yield* all(...[well.node, between, solid, six, ten].map(node => to(node, 0, TIME.move)));
  well.set(PLAY.tFirst.slice(0, 5));
  cap.opacity(0);
  heights.forEach(node => node.opacity(0));
  yield* all(to(well.node, 1, TIME.move), enter(inside), enter(exact));
  yield* voice.at('holes');
  yield* all(to(hole, 1), to(exact, STEP_BACK), enter(temporary));
  yield* voice.at('before we could');
  yield* to(hole, 0);
  yield* well.drop(PLAY.tFirst[5]!, undefined, [4, -13]);

  // "Holes like this are common. Of the five thousand forty opening orders,
  // two thousand eight hundred eighty seven pass through a board with a hole."
  yield* voice.say('often');
  yield* voice.at('two thousand');
  note(5);
  yield* all(to(temporary, STEP_BACK), enter(common));
});
