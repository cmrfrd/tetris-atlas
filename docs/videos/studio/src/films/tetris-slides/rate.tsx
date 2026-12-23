// Why a player that never loses clears 0.4 lines per piece: cells are
// conserved. A piece adds 4, a line removes 10, and the board holds between
// 0 and 200. The two bags played are real (the stored strategy's replies).
//
// Source of the argument: Proofs/Survival/ClearRate.lean on the proofs
// branch (init_ledger, cols_mul_cleared_le, le_cols_mul_cleared,
// survival_forces_clear_rate).
import {Layout, Line, Node, Txt} from '@canvas-commons/2d';
import {all, createSignal, waitFor} from '@canvas-commons/core';

import {box, formula, heading, LEFT, serif, text, tint} from '../../components/base/base';
import {draw, enter, hidden, note, to, undrawn} from '../../components/base/motion';
import {WALK, type Step} from '../../components/tetris/replay';
import {block, type Cell, type Chime, piece} from '../../components/tetris/pieces';
import {Well} from '../../components/tetris/well';
import {COLOR, LINE, px, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

const bounds = String.raw`0 \;\le\; 4\,n - 10\,L \;\le\; 200`;
const law = String.raw`0.4\,n - 20 \;\;\le\;\; L \;\;\le\;\; 0.4\,n`;
const ledger = String.raw`\text{cells on the board} \;=\; 4\,n \;-\; 10\,L`;

/** The well is drawn whole, all twenty rows, so the 200-cell limit is visible. */
const CELL = 0.55 * U;
const [WELL_X, WELL_Y] = [2.6, 16.7];
const FORMULA = 50;
const LEFT_EDGE = 12;

/** A counter: a number that changes, over its name. */
function counter(x: number, value: () => number, name: string, symbol?: string): Node {
  const node = new Node({});
  node.add(text({fontSize: TYPE.large, text: () => `${value()}`, position: px(x, 8.75)}));
  node.add(
    <Layout layout direction="row" gap={0.28 * TYPE.small} alignItems="center" position={px(x, 9.75)}>
      <Txt {...serif} fontSize={TYPE.small} fill={COLOR.second} text={symbol ? `${name},` : name} />
      {symbol ? <Txt {...serif} fontSize={TYPE.small} fill={COLOR.second} fontStyle="italic" text={symbol} /> : null}
    </Layout>,
  );
  return node;
}

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Why 0.4 lines per piece', 'True of any player that never loses.'));

  const well = new Well(20, CELL);
  well.node.position(px(WELL_X, WELL_Y));
  const wall = undrawn(well.wall);

  // The limit: twenty rows of ten.
  const limit = hidden(new Node({}));
  const [bx, top] = [WELL_X + 10 * (CELL / U) + 0.55, WELL_Y - 20 * (CELL / U)];
  limit.add(<Line points={[px(bx - 0.2, top), px(bx, top), px(bx, WELL_Y), px(bx - 0.2, WELL_Y)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" lineJoin="round" />);
  limit.add(text({fontSize: TYPE.small, text: '20 rows of 10: at most 200 cells', rotation: -90, position: px(bx + 0.65, (top + WELL_Y) / 2)}));

  // What goes in and what comes out.
  const adds = hidden(new Node({}));
  const icon = piece('T', {cell: 0.4 * U});
  icon.position(px(11, 6.25));
  adds.add(icon);
  adds.add(text({text: 'Each piece adds 4 cells.', anchor: LEFT, position: px(13.2, 5.85)}));
  const removes = hidden(new Node({}));
  const row = block(Array.from({length: 10}, (_, col): Cell => [col, 0]), tint(COLOR.sky), {cell: 0.2 * U});
  row.position(px(10.6, 7.3));
  removes.add(row);
  removes.add(text({text: 'Each cleared line removes 10 cells.', anchor: LEFT, position: px(13.2, 7.2)}));

  const [pieces, lines, cells] = [createSignal(0), createSignal(0), createSignal(0)];
  const counters = hidden(new Node({}));
  counters.add(counter(14, pieces, 'pieces placed', 'n'));
  counters.add(counter(20, lines, 'lines cleared', 'L'));
  counters.add(counter(26.2, cells, 'cells on the board'));

  // The argument, one line at a time.
  const balance = hidden(formula(ledger, FORMULA, px(LEFT_EDGE, 11.4)).anchor(LEFT));
  const between = hidden(new Node({}));
  between.add(formula(bounds, FORMULA, px(LEFT_EDGE, 12.9)).anchor(LEFT));
  between.add(text({fontSize: TYPE.small, fill: COLOR.second, text: '0 is an empty board, 200 a full one', anchor: LEFT, position: px(21.2, 12.9)}));
  const result = hidden(new Node({}));
  const panel = box([13.5 * U, 2 * U], tint(COLOR.sky));
  panel.position(px(18.15, 14.75));
  result.add(panel);
  result.add(formula(law, 62, px(18.15, 14.75)));
  result.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the same, divided by 10', anchor: LEFT, position: px(25.4, 14.75)}));
  const close = hidden(text({text: 'In the long run: exactly 0.4 lines per piece, 2.8 per bag.', anchor: LEFT, position: px(11.4, 16.65)}));

  view.add([well.node, limit, adds, removes, counters, balance, between, result, close, head]);

  // One real move: the piece comes down, and any full row flashes and goes; the counters change as the rows go.
  function* play(step: Step, time: number, chime?: Chime) {
    yield* well.place(step, time, chime);
    pieces(pieces() + 1);
    cells(cells() + 4);
    if (step.clears.length === 0) return;
    yield* well.clear(() => {
      lines(lines() + step.clears.length);
      cells(cells() - 10 * step.clears.length);
      note(4, -12);
    });
  }

  yield* enter(head);
  yield* all(draw(wall), enter(limit), enter(counters));

  // Five pieces: twenty cells in.
  const [first, second] = [WALK[0]!, WALK[1]!];
  yield* enter(adds);
  for (const [i, step] of first.steps.slice(0, 5).entries()) {
    yield* play(step, 0.42, [i, -14]);
  }
  yield* waitFor(TIME.quick);

  // The sixth completes a row: ten cells out.
  yield* all(enter(removes), to(adds, STEP_BACK, TIME.move));
  for (const step of first.steps.slice(5)) yield* play(step, 0.42);
  yield* waitFor(TIME.quick);
  // A second bag, quicker: four more lines.
  for (const step of second.steps) yield* play(step, 0.26);
  yield* waitFor(TIME.move);

  yield* all(enter(balance), to(removes, STEP_BACK, TIME.move));
  yield* waitFor(TIME.slow);
  yield* all(enter(between), to(balance, STEP_BACK, TIME.move));
  yield* waitFor(TIME.slow);
  note(3);
  yield* all(enter(result), to(between, STEP_BACK, TIME.move));
  yield* waitFor(TIME.slow);
  yield* enter(close);
  yield* waitFor(TIME.move);
  yield* all(...[adds, removes, balance, between].map(node => to(node, 1, TIME.move)));
});
