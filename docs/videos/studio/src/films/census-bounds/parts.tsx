// Parts that more than one chapter of the census film uses: a number line of
// bits with a marker for each bound, and the chart of bits held by each row.
import {Circle, Line, Node, Rect} from '@canvas-commons/2d';
import {all, type ThreadGenerator} from '@canvas-commons/core';

import {LEFT, text} from '../../components/base/base';
import {chart, type Area} from '../../components/base/chart';
import {dated, source} from '../../components/base/film';
import {hidden, note} from '../../components/base/motion';
import {ACCENT, COLOR, FINE, LINE, TIME, TYPE, U, px} from '../../components/base/tokens';
import {LOWER, MAX_ROW, ROWS, SOURCE} from './data';

/** The colours of the two bounds, used for their markers and nowhere else in the film. */
export const LOW = ACCENT.blue;
export const HIGH = ACCENT.yellow;
/** The bars of the row chart: rows held by words, and rows held by caps. */
const WORD_ROWS = ACCENT.violet;
const CAP_ROWS = ACCENT.green;

/**
 * A number line of bits from `lo` to `hi`, ticks every `step`, at height y
 * (units), from x = 4 to 28. With `caption`, what a bit is is written under
 * it; without, only the unit, at its right end. It starts hidden.
 */
export function bitsLine(lo: number, hi: number, step: number, decimals: number, y = 6.4, caption = true): {node: Node; x(bits: number): number; y: number} {
  const x = (bits: number) => 4 + ((bits - lo) / (hi - lo)) * 24;
  const node = hidden(new Node({}));
  node.add(<Line points={[px(3.6, y), px(28.4, y)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
  for (let v = lo; v <= hi + 1e-9; v += step) {
    node.add(<Line points={[px(x(v), y - 0.18), px(x(v), y + 0.18)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
    node.add(text({fontSize: TYPE.fine, text: v.toFixed(decimals), position: px(x(v), y + 0.75)}));
  }
  node.add(
    caption
      ? text({fontSize: TYPE.fine, fill: COLOR.second, text: 'bits: log₂ of the number of reachable boards', position: px(16, y + 1.5)})
      : text({fontSize: TYPE.fine, fill: COLOR.second, text: 'bits', anchor: LEFT, position: px(28.8, y)}),
  );
  return {node, x, y};
}

/**
 * A bound on the line: a dot, and its name and value above (upper) or `below` units under (lower) it. It starts
 * hidden; `move` slides it to a new bound and chimes as it arrives (each move is a new theorem: the thing to notice).
 */
export function marker(line: {x(bits: number): number; y: number}, upper: boolean, name: string, bits: number, decimals = 3, below = 2.3) {
  const node = hidden(new Node({}));
  const dot = (<Circle size={0.5 * U} fill={upper ? HIGH : LOW} stroke={COLOR.ink} lineWidth={LINE} position={px(line.x(bits), line.y)} />) as Circle;
  const label = text({fontSize: TYPE.small, text: `${name}  ${bits.toFixed(decimals)}`, position: px(line.x(bits), line.y + (upper ? -0.9 : below))});
  node.add([dot, label]);
  return {
    node,
    *move(to: string, value: number, time: number = TIME.move): ThreadGenerator {
      const x = px(line.x(value), 0)[0];
      label.text(`${to}  ${value.toFixed(decimals)}`);
      yield* all(dot.x(x, time), label.x(x, time));
      note(upper ? 4 : 2, -13);
    },
  };
}

/** The bits each of the 20 rows holds under lower bound `k`: stack rows share the stack's bits, top rows the caps'. */
function perRow(k: number): number[] {
  const [layers, stack, top, cap] = ROWS[k]!;
  return Array.from({length: 20}, (_, row) => (row < layers ? stack / layers : row < layers + top ? cap / top : 0));
}

/**
 * The bits each row of the board holds under a lower bound, as a bar per row
 * from the floor up, on the right of the frame below the number line. Built
 * on the chart kit, with the chart rules: a title (with the most a row can
 * hold, log2 1022), named axes, a legend for each kind of bar shown, the total
 * written out, and the ledger as its source at the foot of the frame. It
 * starts hidden; `show(k)` sets the bars to lower bound k.
 *
 *          Bits in each row (most 9.997)
 *          [] word rows  [] caps
 *       20 ┃▆▆▆▆▆▆▆▆
 *   row    ┃▆▆▆▆▆▆▆▆▆▆
 *        1 ┗━━━━┳━━━━┳
 *          0    5    10
 *           bits per row
 *         196.587 bits in all
 */
export function rowChart(): {node: Node; show(k: number, time?: number): ThreadGenerator} {
  const area: Area = [20.6, 28.6, 14.8, 8.6];
  const frame = chart(
    area,
    {span: [0, 10], ticks: [0, 5, 10], name: 'bits per row'},
    // Row r (from 0) is centred on r + 0.5; the ticks name rows 1, 10 and 20.
    {span: [0, 20], ticks: [0.5, 9.5, 19.5], label: value => `${value + 0.5}`, name: 'row, from the floor', grid: false},
    COLOR.sky,
  );
  const node = hidden(new Node({}));
  const middle = (area[0] + area[1]) / 2;
  const title = text({fontSize: TYPE.small, text: `Bits in each row (most ${MAX_ROW.toFixed(3)})`, position: px(middle, 7.25)});
  const swatch = (fill: string, words: string, x: number) => {
    const item = new Node({});
    item.add(<Rect size={[0.7 * U, 0.4 * U]} fill={fill} stroke={COLOR.ink} lineWidth={LINE} position={px(x, 7.95)} />);
    item.add(text({fontSize: TYPE.fine, text: words, anchor: LEFT, position: px(x + 0.55, 7.95)}));
    return item;
  };
  const words = swatch(WORD_ROWS, 'word rows', 21.2);
  const caps = swatch(CAP_ROWS, 'caps', 25.0);
  const step = (area[2] - area[3]) / 20;
  const bars = Array.from({length: 20}, (_, row) => {
    const bar = (<Rect size={[0, 0.7 * step * U]} fill={WORD_ROWS} stroke={COLOR.ink} lineWidth={FINE} position={frame.at(0, row + 0.5)} />) as Rect;
    return bar;
  });
  const total = text({fontSize: TYPE.small, text: '', position: px(middle, 17.3)});
  const ledger = source(`The ledger: ${SOURCE.path}, commit ${SOURCE.commit.slice(0, 8)}, ${dated(SOURCE.date)}`);
  frame.scales.opacity(1);
  frame.axes.opacity(1);
  ledger.opacity(1);
  node.add([frame.scales, ...bars, frame.axes, title, words, caps, total, ledger]);
  return {
    node,
    *show(k: number, time: number = TIME.move): ThreadGenerator {
      const bits = perRow(k);
      const [layers, , , cap] = ROWS[k]!;
      // The ledger's value: the split into rows is the earlier film's and adds up to it within 0.002 bits.
      total.text(`${LOWER[String(k)]!.toFixed(3)} bits in all`);
      caps.opacity(cap > 0 ? 1 : 0);
      yield* all(...bars.map((bar, row) => {
        const width = bits[row]! * (frame.x(1) - frame.x(0)) * U;
        bar.fill(row < layers ? WORD_ROWS : CAP_ROWS);
        return all(bar.width(width, time), bar.x(frame.at(0, 0)[0] + width / 2, time));
      }));
    },
  };
}
