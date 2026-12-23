// Chapter 9, "Counting the candidates": ten heights of 0 to 6, the half with
// an even count of squares, less those with a full bottom row: 111,004,537
// boards, each with an address, four bits to an address.
//
// Every number shown is computed here and checked against the search's own
// starting count, so none is typed.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, commas, heading, plate, text, tint} from '../../components/base/base';
import {draw, enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {Well, cellsOf, heightsOf, miniBoard} from '../../components/tetris/well';
import {PLAY, STAGES, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {crossOut, squares} from './parts';

const ALL = 7 ** 10;
const EVEN = (ALL + 1) / 2;
const FULL = 6 ** 10 / 2;
const POOL = EVEN - FULL;
if (POOL !== STAGES[0]) throw new Error(`the count ${POOL} is not the search's starting count ${STAGES[0]}`);
/** The ending the film has followed, as ten heights, and its address: those heights read in base seven. */
const HEIGHTS = heightsOf(T_FIRST[6]!.after);
const ADDRESS = HEIGHTS.reduce((value, height) => value * 7 + height, 0);
/** A solid board with an odd count of squares, and one with every column at least one high: made up for the example. */
const ODD = [0, 3, 7, 7, 7, 1, 7, 1, 1, 0];
const POSITIVE = [1, 3, 7, 7, 7, 1, 7, 1, 1, 1];
const sign = (height: number) => (height % 2 === 0 ? '+' : '−');

export default chapter(9, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[8]!.title));
  const centred = (words: string, y: number, size: number = TYPE.text, fill: string = COLOR.ink) => hidden(text({fontSize: size, fill, text: words, position: px(16, y)}));
  const beside = (words: string, y: number, size: number = TYPE.text, fill: string = COLOR.ink) => hidden(text({fontSize: size, fill, text: words, anchor: LEFT, position: px(15.2, y)}));
  let shown: Node[] = [];
  /** Clear the frame of everything but the heading, then stage the next nodes. Call it once the new line has begun. */
  function* next(nodes: Node[]) {
    yield* all(...shown.map(node => to(node, 0, TIME.move)));
    shown.forEach(node => node.remove());
    shown = nodes;
    view.add(nodes);
  }

  // Seven choices for each of ten heights.
  const well = new Well(7, 0.95 * U);
  well.node.position(px(3.2, 14.4));
  well.set(PLAY.tFirst);
  hidden(well.node);
  const under = well.under(HEIGHTS);
  const seven = beside('Each height is 0 to 6: seven choices.', 7);
  const power = beside('7¹⁰', 9.4, TYPE.display);
  const patterns = beside(`= ${commas(ALL)} patterns`, 11.4, TYPE.large);
  view.add(head);
  // "Each height has seven choices, from zero through six. Ten columns give
  // seven multiplied by itself ten times. That's over two hundred eighty two
  // million patterns."
  yield* voice.say('choices');
  yield* next([well.node, seven, power, patterns]);
  yield* all(enter(head), to(well.node, 1, TIME.move), enterEach(under, 0.04));
  yield* voice.at('zero');
  yield* enter(seven);
  yield* voice.at('ten columns');
  note(3);
  yield* all(to(seven, STEP_BACK), enter(power));
  yield* voice.at('million');
  yield* enter(patterns);

  // Odd counts never occur.
  const boards = [ODD, T_FIRST[6]!.after].map((masks, i) => {
    const board = hidden(miniBoard(masks, COLOR.sky, 0.6 * U, 5));
    board.position(px([6, 20][i]!, 11.6));
    return board;
  });
  const counted = [ODD, T_FIRST[6]!.after].map((masks, i) => hidden(text({text: `${squares(masks)} squares: ${['odd', 'even'][i]}`, position: px([9, 23][i]!, 12.6)})));
  const strike = crossOut(6, 8.6, 12, 11.6);
  const total = centred('squares on the board  =  4 × pieces  −  10 × rows cleared', 5.8);
  const always = centred('always even', 15, TYPE.large);

  // "We can cross out every board with an odd number of squares. We start at
  // zero, add four at a time, and subtract ten. The total stays even."
  yield* voice.say('parity');
  yield* next([...boards, ...counted, ...strike, total, always]);
  yield* all(enterEach(boards, 0.1), enterEach(counted, 0.1));
  yield* voice.at('odd');
  yield* all(...strike.map(stroke => draw(stroke, TIME.quick)));
  yield* voice.at('zero');
  yield* enter(total);
  yield* voice.at('stays even');
  yield* enter(always);

  // A sign for each height.
  const asks = centred('A plus for an even height, a minus for an odd one.', 5.6);
  const marks = [0, 1, 2, 3, 4, 5, 6].map(height => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.large, text: `${height}`, position: px(16 + (height - 3) * 2.2, 7.4)}));
    node.add(text({fontSize: TYPE.large, text: sign(height), position: px(16 + (height - 3) * 2.2, 8.7)}));
    return node;
  });
  const example = HEIGHTS.map((height, i) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.large, text: `${height}`, position: px(16 + (i - 4.5) * 1.5, 11.4)}));
    node.add(text({fontSize: TYPE.large, text: sign(height), position: px(16 + (i - 4.5) * 1.5, 12.6)}));
    return node;
  });
  const minus = HEIGHTS.filter(height => height % 2 === 1).length;
  const product = centred(`${minus} minus signs: the product is plus, and the total is even.`, 14.6);

  // "How many have even totals? Assign a plus sign to each even height and a
  // minus sign to each odd height. Multiply the signs. Pairs of minus signs
  // cancel, so a positive result means an even total."
  yield* voice.say('even');
  yield* next([asks, ...marks, ...example, product]);
  yield* voice.at('assign');
  yield* all(enter(asks), enterEach(marks, 0.08));
  yield* voice.at('multiply');
  yield* all(...marks.map(mark => to(mark, STEP_BACK)), to(asks, STEP_BACK), enterEach(example, 0.05));
  yield* voice.at('positive');
  yield* enter(product);

  // Even patterns less odd patterns.
  const difference = centred('even patterns  −  odd patterns', 5.8, TYPE.large);
  const bracket = centred('=  (1 + 1 + 1 + 1 − 1 − 1 − 1)¹⁰', 8, TYPE.large);
  const columns = centred('one bracket for each column: four even heights, three odd', 9.3, TYPE.small, COLOR.second);
  const expanding = centred('Expanding it picks one height in each column, so every board adds its sign once.', 10.9);
  const one = centred('=  1', 12.8, TYPE.large);
  const both = centred(`even + odd = ${commas(ALL)}, and even − odd = 1`, 14.4);
  const even = centred(`even  =  (7¹⁰ + 1) ÷ 2  =  ${commas(EVEN)}`, 16.2, TYPE.large);

  // "To count all patterns, multiply ten copies of the same sum. Each sum has
  // four positive ones and three negative ones. Expanding the product picks
  // one height per column. Every possible board contributes its sign exactly
  // once."
  yield* voice.say('difference');
  yield* next([difference, bracket, columns, expanding, one, both, even]);
  yield* enter(difference);
  yield* voice.at('multiply');
  yield* enter(bracket);
  yield* voice.at('each sum');
  yield* enter(columns);
  yield* voice.at('expanding');
  yield* enter(expanding);

  // "Each sum equals one. The product is one. So even boards outnumber odd
  // boards by one. Add one to the total and divide by two to count the even
  // boards."
  yield* voice.say('balance');
  yield* all(to(expanding, STEP_BACK), to(columns, STEP_BACK), enter(one));
  yield* voice.at('outnumber');
  yield* enter(both);
  yield* voice.at('add one');
  yield* all(to(both, STEP_BACK), to(one, STEP_BACK), enter(even));

  // Boards whose bottom row is full do not occur either.
  const low = new Well(5, 0.8 * U);
  low.node.position(px(3.5, 12.6));
  // A board known only by its cells: the well's neutral ground, under its marks, so that the band round the bottom row shows.
  low.ground(cellsOf(POSITIVE));
  hidden(low.node);
  const bottom = low.band(0, 0, 10);
  const every = beside('Every height at least 1: the bottom row is full.', 7.4);
  const gone = beside('The game would already have cleared it.', 8.4);
  const half = beside(`6¹⁰ ÷ 2  =  ${commas(FULL)}`, 10.6, TYPE.large);
  const why = beside('Heights 1 to 6: three even, three odd, so exactly half are even.', 12, TYPE.small, COLOR.second);

  // "If every column has a positive height, the bottom row is full. The game
  // would have cleared it. Exactly half of these patterns have even totals.
  // Each column has three even and three odd choices."
  yield* voice.say('bottom');
  yield* next([low.node, every, gone, half, why]);
  yield* all(to(low.node, 1, TIME.move), enter(every));
  yield* voice.at('bottom');
  yield* to(bottom, 1);
  yield* voice.at('cleared');
  yield* all(to(every, STEP_BACK), enter(gone));
  yield* voice.at('half');
  yield* all(to(gone, STEP_BACK), enter(half));
  yield* voice.at('three even');
  yield* enter(why);

  // What is left, and its address.
  const less = centred(`${commas(EVEN)}  −  ${commas(FULL)}`, 5.8, TYPE.large);
  const pool = centred(commas(POOL), 8.6, 2.6 * U);
  const candidates = centred('candidate boards', 10.5, TYPE.text, COLOR.second);
  const digits = centred(HEIGHTS.join('  '), 12.8, TYPE.large);
  const base = centred('ten heights, read as one number in base seven', 14, TYPE.small, COLOR.second);
  const address = centred(`its address in memory: ${commas(ADDRESS)}`, 15.8);

  // "Subtract those patterns. That leaves just over one hundred eleven million
  // candidates. Treat the ten heights as digits. Since each digit has seven
  // choices, we call this base seven. Each pattern gets its own address in
  // memory."
  yield* voice.say('pool');
  yield* next([less, pool, candidates, digits, base, address]);
  yield* enter(less);
  yield* voice.at('one hundred');
  yield* all(to(less, STEP_BACK), enter(pool), enter(candidates));
  yield* voice.at('digits');
  yield* enter(digits);
  yield* voice.at('base seven');
  yield* enter(base);
  yield* voice.at('address');
  yield* enter(address);

  // Four bits for each address.
  const forEach = centred('What the search keeps for each address', 5.8);
  const bits = ['in the pool', 'still alive', 'status', 'status'].map((words, i) => {
    const bit = hidden(plate(words, [4.6 * U, 1.4 * U], tint(COLOR.sky)));
    bit.position(px(16 + (i - 1.5) * 5.2, 8.6));
    return bit;
  });
  const table = centred(`${commas(ALL)} addresses  ×  4 bits`, 12);
  const megabytes = centred(`≈ ${Math.round((ALL * 4) / 8 / 1e6)} MB`, 14.4, TYPE.display);

  // "For each address the search stores four bits. They record whether the
  // board is in the pool and whether it has survived so far. The whole table
  // takes about one hundred forty megabytes."
  yield* voice.say('bits');
  yield* next([forEach, ...bits, table, megabytes]);
  yield* enter(forEach);
  yield* voice.at('four bits');
  yield* sequence(0.1, ...bits.map((bit, i) => all(enter(bit, i < 2 ? 1 : STEP_BACK))));
  yield* voice.at('whole table');
  note(4);
  yield* enter(table);
  yield* enter(megabytes);
});
