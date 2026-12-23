// Chapter 3 of the parity film, "Always even": the count changes only by +4
// and −10, starts at 0, and an even number stays even under both; by
// induction every count is even, so 7, and every odd number, never appears.
import {Circle, Line, Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {curvedArrow, heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {drawArrow, enter, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {ACCENT, COLOR, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';

/** Where n sits on the number line, in units; the line runs at y = 12.4. */
const at = (n: number) => 3.6 + n * 1.8;
const LINE_Y = 12.4;

/** An arc on the number line from a to b: above it when the count goes up, below the numbers when it goes down. */
function hop(a: number, b: number): Node {
  const [y0, y1] = b > a ? [LINE_Y - 0.35, LINE_Y - 1.7] : [LINE_Y + 1.4, LINE_Y + 2.8];
  return undrawnArrow(curvedArrow(px(at(a), y0), px(at(a), y1), px(at(b), y1), px(at(b), y0)));
}

export default chapter(3, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[2]!.title));
  const show = screens(view);
  view.add(head);

  // The two kinds of move.
  const rule = (big: string, small: string, x: number) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.display, text: big, position: px(x, 5.6)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: small, position: px(x, 7.1)}));
    return node;
  };
  const add = rule('+4', 'for each piece', 10);
  const take = rule('−10', 'for each full row', 22);

  // "So the whole game comes down to two kinds of moves. Add four. Or, for each full row, remove ten."
  yield* voice.say('rules');
  view.add([add, take]);
  yield* enter(head);
  yield* voice.at('add four');
  yield* enter(add);
  yield* voice.at('remove ten');
  yield* enter(take);

  // The number line, even and odd.
  const axis = hidden((<Line points={[px(at(0) - 0.5, LINE_Y), px(at(14) + 0.5, LINE_Y)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  const numbers = Array.from({length: 15}, (_, n) => hidden(text({fontSize: TYPE.small, text: `${n}`, position: px(at(n), LINE_Y + 0.9)})));
  const marks = Array.from({length: 15}, (_, n) => (<Line points={[px(at(n), LINE_Y - 0.18), px(at(n), LINE_Y + 0.18)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  marks.forEach(mark => axis.add(mark));
  const dot = hidden((<Circle size={0.5 * U} fill={ACCENT.yellow} stroke={COLOR.ink} lineWidth={LINE} position={px(at(0), LINE_Y)} />) as Circle);
  const evenOdd = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'even counts in ink, odd ones stepped back', position: px(16, LINE_Y - 2.6)}));

  // "Now ask whether the count is even or odd. The board starts empty. Zero cells, which is even."
  yield* voice.say('start');
  view.add([axis, ...numbers, evenOdd, dot]);
  yield* all(to(axis, 1, TIME.move), sequence(0.04, ...numbers.map(number => to(number, 1, TIME.quick))));
  yield* voice.at('even or odd');
  yield* all(...numbers.filter((_, n) => n % 2).map(number => to(number, STEP_BACK)), enter(evenOdd));
  yield* voice.at('zero cells');
  yield* to(dot, 1);

  // Steps of +4 and −10.
  const hops = [hop(0, 4), hop(4, 8), hop(8, 12), hop(12, 2)];

  // "Add four to an even number, and it stays even. Take away ten, and it stays even."
  yield* voice.say('steps');
  view.add(hops);
  for (const [k, to2] of [4, 8, 12].entries()) {
    yield* all(drawArrow(hops[k]!, TIME.quick), dot.x(px(at(to2), 0)[0], TIME.quick));
  }
  yield* voice.at('take away');
  yield* all(drawArrow(hops[3]!, TIME.move), dot.x(px(at(2), 0)[0], TIME.move));

  // Even stays even: induction.
  const evenToEven = hidden(text({fontSize: TYPE.display, text: 'even  →  even', position: px(16, 9.2)}));
  const start = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'true at the start, kept by every move', position: px(16, 10.6)}));
  const induction = hidden(text({fontSize: TYPE.large, text: 'a proof by induction, for every game anyone could play', position: px(16, 16.0)}));

  // "So if the count is even before a move, it's even after that move. It's
  // true at the start, and every move preserves it. That's a proof by
  // induction, and it covers every game anyone could ever play."
  yield* voice.say('induction');
  yield* show([evenToEven, start, induction]);
  yield* all(...hops.map(arc => to(arc, 0, TIME.move)), to(add, STEP_BACK), to(take, STEP_BACK), to(evenOdd, 0, TIME.move));
  note(0);
  yield* enter(evenToEven);
  yield* voice.at('true at the start');
  yield* all(dot.x(px(at(0), 0)[0], TIME.move), enter(start));
  yield* voice.at('every move preserves');
  yield* evenToEven.scale(1.06, TIME.quick).to(1, TIME.quick);
  yield* voice.at('proof by induction');
  yield* enter(induction);

  // Every odd number is ruled out.
  const crosses = Array.from({length: 7}, (_, k) => {
    const n = 2 * k + 1;
    const [x, y] = px(at(n), LINE_Y + 0.9);
    const s = 0.32 * U;
    const node = hidden(new Node({}));
    node.add(<Line points={[[x - s, y - s], [x + s, y + s]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
    node.add(<Line points={[[x - s, y + s], [x + s, y - s]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
    return {n, node};
  });

  // "So seven is impossible. So is every other odd number."
  yield* voice.say('odd');
  view.add(crosses.map(cross => cross.node));
  yield* voice.at('seven');
  yield* to(crosses.find(cross => cross.n === 7)!.node, 1);
  yield* voice.at('every other');
  yield* sequence(0.1, ...crosses.filter(cross => cross.n !== 7).map(cross => to(cross.node, 1, TIME.quick)));
});
