// A chart, drawn by the chart rules in the style brief: a title that says
// what is shown, both axes named with their units, even ticks from zero, a
// legend for every kind of mark, the values that matter written out, and
// the source. Nothing is drawn where nothing was recorded.
import {Circle, Line, Node, Rect} from '@canvas-commons/2d';
import {all, sequence, waitFor} from '@canvas-commons/core';

import {commas, heading, LEFT, RIGHT, text} from '../../components/base/base';
import {chart, type Area, type Axis} from '../../components/base/chart';
import {draw, enter, hidden, note, to, undrawn} from '../../components/base/motion';
import {ACCENT, COLOR, LINE, px, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';
// The seven-bag film's numbers, as src/films/seven-bag/tools/check.py wrote them.
import {CERTIFICATE, RECORD, STAGES} from '../seven-bag/data';

// The recorded search: the boards before the first pass, and after some of the passes (STAGES[p] is after pass p).
const START = STAGES[0]!;
const COUNTS: [pass: number, boards: number][] = [1, 2, 5, 10, 14, 32].map(pass => [pass, STAGES[pass]!]);

// The plot area in units, and the scales: passes 0 to 33, boards 0 to 20 million.
const AREA: Area = [7, 28, 14.2, 5.8];
const PASSES: Axis = {span: [0, 33], ticks: [5, 10, 15, 20, 25, 30], name: 'pass of the search'};
const BOARDS: Axis = {span: [0, 20_000_000], ticks: [0, 5, 10, 15, 20].map(millions => millions * 1e6), label: boards => commas(boards / 1e6), name: 'boards remaining (millions)'};

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Boards remaining after each pass of the search', `The search began with ${commas(START)} boards, above the top of this scale.`));

  // The scales: both axes, their ticks and their names.
  const {scales, axes, at} = chart(AREA, PASSES, BOARDS, COLOR.sky);

  // The series: a fill, the line over it, and a dot at each recorded count.
  const points = COUNTS.map(([pass, boards]) => at(pass, boards));
  const [first, last] = [points[0]!, points[points.length - 1]!];
  const floor = px(0, AREA[2])[1];
  const outline: [number, number][] = [[first[0], floor], ...points, [last[0], floor]];
  const area = hidden((<Line points={outline} closed fill={ACCENT.blue} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" />) as Line);
  const edge = undrawn((<Line points={outline} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" lineCap="round" />) as Line);
  const dots = points.map(at => hidden((<Circle size={0.44 * U} fill={ACCENT.yellow} stroke={COLOR.ink} lineWidth={LINE} position={at} />) as Circle));

  // The values that matter, written beside their points.
  const start = hidden(text({text: `pass 1: ${commas(COUNTS[0]![1])}`, anchor: LEFT, position: [first[0] + 0.5 * U, first[1]]}));
  const finish = hidden(new Node({}));
  finish.add(text({fontSize: TYPE.large, text: commas(COUNTS[COUNTS.length - 1]![1]), anchor: RIGHT, position: [last[0] + 0.3 * U, last[1] - 1.62 * U]}));
  finish.add(text({text: 'after pass 32, the last', anchor: RIGHT, position: [last[0] + 0.3 * U, last[1] - 0.72 * U]}));

  // The legend: one row for each kind of mark.
  const [lx, ly] = [17.4, 6.5];
  const legend = hidden(new Node({}));
  legend.add(<Circle size={0.44 * U} fill={ACCENT.yellow} stroke={COLOR.ink} lineWidth={LINE} position={px(lx, ly)} />);
  legend.add(text({fontSize: TYPE.small, text: 'a count recorded in the search log', anchor: LEFT, position: px(lx + 0.8, ly)}));
  legend.add(<Rect size={[0.9 * U, 0.5 * U]} fill={ACCENT.blue} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" position={px(lx, ly + 1.07)} />);
  legend.add(text({fontSize: TYPE.small, text: 'a straight line between recorded counts', anchor: LEFT, position: px(lx + 0.8, ly + 1)}));

  const source = hidden(text({fill: COLOR.second, fontSize: TYPE.fine, text: 'Source: the search run of 14 December 2026, proofs-bend/solution/README.md.', anchor: LEFT, position: px(AREA[0], 17.1)}));
  view.add([head, scales, area, edge, axes, ...dots, start, finish, legend, source]);

  yield* enter(head);
  yield* all(to(axes, 1, TIME.move), to(scales, 1, TIME.move));
  // The line is drawn from the first pass to the last; each dot lands as the line reaches it.
  yield* all(
    draw(edge, 2),
    sequence(
      0.28,
      ...dots.map((dot, i) =>
        (function* () {
          yield* to(dot, 1);
        })(),
      ),
    ),
  );
  yield* to(area, 1, TIME.move);
  yield* enter(start);
  note(0);
  yield* enter(finish);
  yield* waitFor(TIME.quick);
  yield* enter(legend);
  yield* enter(source);
});
