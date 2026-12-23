// The clear-rate law as a chart: lines cleared against pieces placed. The
// board holds between 0 and 200 cells, and cells = 4 x pieces - 10 x lines,
// so the count of lines is trapped between two parallel lines of slope 0.4.
// The game drawn is real: fifteen bags replayed from the certificate.
//
// Source of the bounds: Proofs/Survival/ClearRate.lean, bags_sandwich.
import {Circle, Line, Node, Rect} from '@canvas-commons/2d';
import {all, delay, waitFor} from '@canvas-commons/core';

import {heading, LEFT, RIGHT, text} from '../../components/base/base';
import {chart, scale, type Area, type Axis} from '../../components/base/chart';
import {draw, enter, hidden, note, to, undrawn} from '../../components/base/motion';
import {WALK} from '../../components/tetris/replay';
import {ACCENT, CASING, COLOR, LINE, px, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

// The plot area in units, and the scales: 0 to 105 pieces, 0 to 45 lines.
const AREA: Area = [7, 28, 14.4, 5.7];
const [X0, X1, Y0, Y1] = AREA;
const [PIECES, TOP] = [105, 45];
const ACROSS: Axis = {span: [0, PIECES], ticks: [0, 20, 40, 60, 80, 100], name: 'pieces placed'};
const UP: Axis = {span: [0, TOP], ticks: [0, 10, 20, 30, 40], name: 'lines cleared'};
const {at} = scale(AREA, ACROSS, UP);
/** How far the bounding lines tilt on screen: slope 0.4 in these scales. */
const TILT = (-Math.atan((0.4 * (Y0 - Y1)) / TOP / ((X1 - X0) / PIECES)) * 180) / Math.PI;
/** The board's size in lines: 200 cells at 10 a line. */
const ROOM = 20;
const GAME = ACCENT.coral;

/** The game as a staircase: one step right for each piece, one step up for each line. */
function staircase(): {points: [number, number][]; pieces: number; lines: number; cells: number} {
  const points: [number, number][] = [at(0, 0)];
  let [pieces, lines] = [0, 0];
  for (const bag of WALK) {
    for (const step of bag.steps) {
      pieces += 1;
      points.push(at(pieces, lines));
      if (step.clears.length > 0) {
        lines += step.clears.length;
        points.push(at(pieces, lines));
      }
    }
  }
  return {points, pieces, lines, cells: 4 * pieces - 10 * lines};
}

/** A label written along one of the bounding lines, `off` units to its upper left. */
function along(label: string, pieces: number, lines: number, off: number): Node {
  const angle = (TILT * Math.PI) / 180;
  const [x, y] = at(pieces, lines);
  return text({fontSize: TYPE.small, text: label, rotation: TILT, position: [x + Math.sin(angle) * off * U, y - Math.cos(angle) * off * U]});
}

export default slide(COLOR.sky, function* (view) {
  const game = staircase();
  const head = hidden(heading('Lines cleared stay in a corridor', 'The board holds 0 to 200 cells, so after n pieces the lines cleared lie within 20 of 0.4 n.'));

  // The scales: both axes, their ticks and their names.
  const {scales, axes} = chart(AREA, ACROSS, UP, COLOR.sky);

  // The corridor: everything between an empty board and a full one.
  const full = ROOM / 0.4;
  const band = hidden((<Line points={[at(0, 0), at(PIECES, 0.4 * PIECES), at(PIECES, 0.4 * PIECES - ROOM), at(full, 0)]} closed fill={ACCENT.blue} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" />) as Line);
  const upper = undrawn((<Line points={[at(0, 0), at(PIECES, 0.4 * PIECES)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  const lower = undrawn((<Line points={[at(full, 0), at(PIECES, 0.4 * PIECES - ROOM)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  const empty = hidden(along('0.4 lines per piece: the board is empty', 62, 0.4 * 62, 0.6));
  const brim = hidden(along('20 lines behind: the board is full', 84, 0.4 * 84 - ROOM, -0.62));

  // One real game, cased in ink like every filled shape.
  const casing = undrawn((<Line points={game.points} stroke={COLOR.ink} lineWidth={CASING} lineJoin="round" lineCap="round" />) as Line);
  const path = undrawn((<Line points={game.points} stroke={GAME} lineWidth={LINE} lineJoin="round" lineCap="round" />) as Line);
  const last = game.points[game.points.length - 1]!;
  const dot = hidden((<Circle size={0.44 * U} fill={ACCENT.yellow} stroke={COLOR.ink} lineWidth={LINE} position={last} />) as Circle);
  const finish = hidden(new Node({}));
  // The end of the game gets its own row in the legend, where nothing else is drawn.
  finish.add(<Circle size={0.44 * U} fill={ACCENT.yellow} stroke={COLOR.ink} lineWidth={LINE} position={px(8.1, 8.05)} />);
  finish.add(text({fontSize: TYPE.small, text: `after ${game.pieces} pieces: ${game.lines} lines, ${game.cells} cells`, anchor: LEFT, position: px(8.9, 8.05)}));

  // The legend: one row for each kind of mark.
  const [lx, ly] = [8.1, 6.15];
  const legend = hidden(new Node({}));
  legend.add(<Rect size={[0.9 * U, 0.5 * U]} fill={ACCENT.blue} stroke={COLOR.ink} lineWidth={LINE} position={px(lx, ly)} />);
  legend.add(text({fontSize: TYPE.small, text: 'allowed: the board holds between 0 and 200 cells', anchor: LEFT, position: px(lx + 0.8, ly)}));
  legend.add(<Line points={[px(lx - 0.45, ly + 0.95), px(lx + 0.45, ly + 0.95)]} stroke={COLOR.ink} lineWidth={CASING} lineCap="round" />);
  legend.add(<Line points={[px(lx - 0.45, ly + 0.95), px(lx + 0.45, ly + 0.95)]} stroke={GAME} lineWidth={LINE} lineCap="round" />);
  legend.add(text({fontSize: TYPE.small, text: `one game: ${WALK.length} bags played by the stored strategy`, anchor: LEFT, position: px(lx + 0.8, ly + 0.95)}));

  const source = hidden(text({fill: COLOR.second, fontSize: TYPE.fine, text: 'Sources: ClearRate.lean, bags_sandwich; play replayed from the certificate of 15 December 2026.', anchor: LEFT, position: px(X0, 17.1)}));
  view.add([head, scales, band, upper, lower, empty, brim, axes, casing, path, dot, finish, legend, source]);

  yield* enter(head);
  yield* all(to(axes, 1, TIME.move), to(scales, 1, TIME.move));
  // The two limits, then the room between them.
  yield* all(draw(upper, TIME.slow), delay(TIME.move, enter(empty)));
  yield* all(draw(lower, TIME.slow), delay(TIME.move, enter(brim)));
  yield* to(band, 1, TIME.move);
  yield* waitFor(TIME.move);
  // The game climbs inside it, a note for every five bags.
  yield* all(
    draw(casing, 3),
    draw(path, 3),
  );
  yield* to(dot, 1);
  note(5);
  yield* enter(legend);
  yield* waitFor(TIME.quick);
  yield* enter(finish);
  yield* enter(source);
});
