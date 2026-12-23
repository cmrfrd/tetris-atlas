// Chapter 15, "From seven moves to forever": where draw 100 falls (the second
// draw of bag 15), why it is safe (every complete bag ends back in the family,
// and the next record's first moves are safe), the same for any draw number,
// and why that leaves no place for a first loss.
import {Circle, Line, Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {arrow, heading, plate, text, tint} from '../../components/base/base';
import {drawArrow, enter, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {ACCENT, COLOR, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {screens} from './parts';

const BAGS = 14;
const DRAW = 100;
const EXTRA = DRAW - 7 * BAGS;
/** Where draw `j` (from 0) of bag `i` (from 0) sits in the grid, in units. */
const spot = (i: number, j: number): [number, number] => [17 + (i - 7) * 1.45, 5.6 + j * 0.8];

/** A check mark, centred on a point in units. It starts hidden. */
function tick(x: number, y: number, size = 0.2 * U): Node {
  const [cx, cy] = px(x, y);
  return hidden((<Line points={[[cx - size, cy], [cx - 0.3 * size, cy + 0.75 * size], [cx + 1.1 * size, cy - 0.9 * size]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" lineJoin="round" />) as Line);
}

export default chapter(15, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[14]!.title));
  const show = screens(view);
  view.add(head);

  // The claim.
  const claim = hidden(text({fontSize: TYPE.large, text: 'Suppose someone says the strategy loses on', position: px(16, 7.4)}));
  const hundred = hidden(text({fontSize: 2.4 * U, text: `draw ${DRAW}`, position: px(16, 10.2)}));
  const where = hidden(text({fill: COLOR.second, text: 'Where would that draw be?', position: px(16, 12.6)}));

  // "Imagine someone claims they can make this strategy lose on draw number
  // one hundred. Where would that draw be?"
  yield* voice.say('lose');
  yield* show([claim, hundred, where]);
  yield* all(enter(head), enter(claim));
  yield* voice.at('one hundred');
  yield* enter(hundred);
  yield* voice.at('where');
  yield* enter(where);

  // One dot per draw, one column per bag. The grid stays for the next line.
  const columns = Array.from({length: BAGS + 1}, (_, i) => {
    const column = hidden(new Node({}));
    const draws = i < BAGS ? 7 : EXTRA;
    for (let j = 0; j < draws; j++) {
      const last = i === BAGS;
      column.add(<Circle size={(last ? 0.42 : 0.3) * U} fill={last ? ACCENT.yellow : COLOR.ink} stroke={COLOR.ink} lineWidth={last ? LINE : 0} position={px(...spot(i, j))} />);
    }
    column.add(text({fontSize: TYPE.fine, fill: COLOR.second, text: `${i + 1}`, position: px(spot(i, 0)[0], 11.8)}));
    return column;
  });
  const legend = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'one dot for each draw, one column for each bag', position: px(17, 12.6)}));
  const full = hidden(text({fontSize: TYPE.large, text: `${BAGS} bags × 7 = ${7 * BAGS} draws`, position: px(17, 14.2)}));
  const ring = hidden((<Circle size={0.9 * U} stroke={COLOR.ink} lineWidth={LINE} position={px(...spot(BAGS, EXTRA - 1))} />) as Circle);
  const second = hidden(text({fontSize: TYPE.large, text: `draw ${DRAW}: draw ${EXTRA} of bag ${BAGS + 1}`, position: px(17, 15.4)}));
  view.add([...columns, ring]);

  // "Fourteen complete bags take us through ninety eight pieces. Draw number
  // one hundred is the second draw of the next bag."
  yield* voice.say('hundred');
  yield* show([legend, full, second]);
  yield* sequence(0.08, ...columns.slice(0, BAGS).map((column, i) => all(to(column, 1, TIME.quick))));
  yield* enter(legend);
  yield* voice.at('ninety eight');
  yield* enter(full);
  yield* voice.at('second draw');
  yield* all(to(columns[BAGS]!, 1), to(ring, 1), to(full, STEP_BACK), enter(second));

  // Each complete bag ends back in the family; the next record's first moves are safe.
  const startIn = hidden(new Node({}));
  startIn.add(text({fontSize: TYPE.small, text: 'start:', position: px(3.6, 7.9)}));
  startIn.add(text({fontSize: TYPE.small, text: 'in the family', position: px(3.6, 8.7)}));
  const backIn = Array.from({length: BAGS}, (_, i) => tick(spot(i, 0)[0], 11.1));
  const safe = Array.from({length: EXTRA}, (_, j) => tick(spot(BAGS, j)[0] + 0.75, spot(BAGS, j)[1], 0.16 * U));
  const eachBag = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a tick: the bag ended back in the family', position: px(17, 12.6)}));
  const andSafe = hidden(text({fontSize: TYPE.large, text: `and the next record's first ${EXTRA} moves are safe`, position: px(17, 14.2)}));

  // "We start inside the family. Each complete bag keeps us alive and puts us
  // back inside. After fourteen bags we still have a record, and its first
  // two moves are safe too."
  yield* voice.say('induct');
  yield* show([startIn, ...backIn, ...safe, eachBag, andSafe]);
  yield* enter(startIn);
  yield* voice.at('each complete');
  yield* all(enter(eachBag), sequence(0.1, ...backIn.map((mark, i) => all(to(mark, 1, TIME.quick)))));
  yield* voice.at('first two');
  yield* all(enter(andSafe), ...safe.map(mark => to(mark, 1)));

  // Any draw number.
  const example = hidden(text({fontSize: TYPE.display, text: `${DRAW}  =  7 × ${BAGS}  +  ${EXTRA}`, position: px(16, 6.6)}));
  const general = hidden(text({fontSize: TYPE.display, text: 'n  =  7 × q  +  r', position: px(16, 9.4)}));
  const q = hidden(text({text: 'q: complete bags, each ending in the family', position: px(16, 11.4)}));
  const r = hidden(text({text: 'r: moves to follow in the next record, from 0 to 6', position: px(16, 12.5)}));

  // "Replace a hundred with any draw number. Divide by seven to count complete
  // bags. The remainder tells us how many more moves to follow in the next
  // record."
  yield* voice.say('any');
  yield* all(...[...columns, ring].map(node => to(node, 0, TIME.move)));
  yield* show([example, general, q, r]);
  note(0);
  yield* enter(example);
  yield* voice.at('any draw');
  note(2);
  yield* all(to(example, STEP_BACK), enter(general));
  yield* voice.at('divide');
  yield* enter(q);
  yield* voice.at('remainder');
  yield* enter(r);

  // No place for a first loss.
  const lineY = 9.2;
  const axis = hidden((<Line points={[px(3, lineY), px(27.4, lineY)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  const draws = Array.from({length: 32}, (_, k) => hidden((<Circle size={0.3 * U} fill={COLOR.ink} position={px(3.6 + k * 0.76, lineY)} />) as Circle));
  const onwards = hidden(text({fontSize: TYPE.large, text: '…', position: px(28.6, lineY - 0.2)}));
  const drawsName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'draws 1, 2, 3, and so on, without end', position: px(16, 8.2)}));
  const blind = hidden(text({text: 'The strategy never needs to know which draw it is on.', position: px(16, 6.4)}));
  const suspectX = 3.6 + 21 * 0.76;
  const suspect = undrawnArrow(arrow(px(suspectX, 12.6), px(suspectX, 9.8)));
  const suspectName = hidden(text({fontSize: TYPE.small, text: 'the first losing draw?', position: px(suspectX, 13.2)}));
  const none = hidden(plate('Every draw is safe, so there is no first loss.', [16 * U, 1.4 * U], tint(COLOR.sky)));
  none.position(px(16, 14.6));

  // "The strategy never needs to know that number. If it ever lost, there
  // would be a first losing draw. We've just ruled out every possible place
  // for that draw."
  yield* voice.say('forever');
  yield* show([axis, ...draws, onwards, drawsName, blind, suspect, suspectName, none]);
  yield* all(to(axis, 1), sequence(0.03, ...draws.map(dot => to(dot, 1, TIME.quick))), enter(onwards), enter(drawsName));
  yield* voice.at('never needs');
  yield* enter(blind);
  yield* voice.at('first losing');
  yield* all(drawArrow(suspect), enter(suspectName));
  yield* voice.at('ruled out');
  yield* all(to(suspect, STEP_BACK), to(suspectName, STEP_BACK), enter(none));
});
