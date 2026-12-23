// The frame every chart shares, built by the chart rules in the style brief:
// both axes named with the unit in the name, ticks at even steps, faint grid
// lines across the plot, numbers written with thousands separators. A chart
// adds its own marks, values, legend and source on top of the frame.
//
//      20 ┫┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄    a tick, its number, a faint grid line
//  n      ┃
//  a   10 ┫┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄
//  m      ┃
//  e    0 ┗━━━━━━┳━━━━━━━┳━━━━━━    the axes: one stroke, laid over the marks
//                5      10
//                  name
//
// A category axis (the bars of a bar chart) has names in place of numbers,
// no ticks, and its own name written above them.
import {Line, Node} from '@canvas-commons/2d';

import {RIGHT, commas, faint, text} from './base';
import {hidden} from './motion';
import {COLOR, HAIR, LINE, TYPE, px} from './tokens';

/** How far a tick stands out from its axis, in units. */
const TICK = 0.22;

/** One axis of a chart. */
export interface Axis {
  /** The values at its two ends. */
  span: [number, number];
  /** The values that get a tick and a number. */
  ticks: number[];
  /** Its name, with the unit in it. */
  name: string;
  /** How a tick's value is written. Defaults to the number with thousands separators. */
  label?: (value: number) => string;
  /** Faint lines across the plot at each tick but the one on the axis. Defaults to on for the vertical axis, off for the horizontal. */
  grid?: boolean;
  /** A category axis: names without ticks or grid lines, and the axis name above them. The vertical axis only. */
  categories?: boolean;
}

/** Where the plot sits, in units: its left and right edges, then its bottom and top. */
export type Area = [left: number, right: number, bottom: number, top: number];

/** Where values fall: along each axis in units, and as a point in engine pixels. */
export interface Scale {
  x(value: number): number;
  y(value: number): number;
  at(x: number, y: number): [number, number];
}

export interface Chart extends Scale {
  /** Ticks, numbers, axis names and grid lines. It starts hidden. */
  scales: Node;
  /** Both axis lines as one stroke, to be laid over the marks. It starts hidden. */
  axes: Line;
}

/** The scale alone, for work done before any node exists. `across` is the horizontal axis, `up` the vertical one. */
export function scale([left, right, bottom, top]: Area, across: Axis, up: Axis): Scale {
  const x = (value: number) => left + ((value - across.span[0]) / (across.span[1] - across.span[0])) * (right - left);
  const y = (value: number) => bottom - ((value - up.span[0]) / (up.span[1] - up.span[0])) * (bottom - top);
  return {x, y, at: (a, b) => px(x(a), y(b))};
}

/** The frame of a chart on `ground`, with the scale it is drawn to. */
export function chart(area: Area, across: Axis, up: Axis, ground: string): Chart {
  const [left, right, bottom, top] = area;
  const {x, y, at} = scale(area, across, up);
  const write = (axis: Axis, value: number) => (axis.label ?? commas)(value);
  const scales = hidden(new Node({}));
  for (const value of up.ticks) {
    const height = y(value);
    if (!up.categories) {
      if ((up.grid ?? true) && value !== up.span[0]) scales.add(<Line points={[px(left, height), px(right, height)]} stroke={faint(ground)} lineWidth={HAIR} />);
      scales.add(<Line points={[px(left - TICK, height), px(left, height)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
    }
    scales.add(text({fontSize: TYPE.small, text: write(up, value), anchor: RIGHT, position: px(left - 0.5, height)}));
  }
  scales.add(
    up.categories
      ? text({fontSize: TYPE.small, text: up.name, anchor: RIGHT, position: px(left - 0.5, top - 0.9)})
      : text({fontSize: TYPE.small, text: up.name, rotation: -90, position: px(left - 2.2, (bottom + top) / 2)}),
  );
  for (const value of across.ticks) {
    const along = x(value);
    if ((across.grid ?? false) && value !== across.span[0]) scales.add(<Line points={[px(along, bottom), px(along, top)]} stroke={faint(ground)} lineWidth={HAIR} />);
    scales.add(<Line points={[px(along, bottom), px(along, bottom + TICK)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />);
    scales.add(text({fontSize: TYPE.small, text: write(across, value), position: px(along, bottom + 0.8)}));
  }
  scales.add(text({fontSize: TYPE.small, text: across.name, position: px((left + right) / 2, bottom + 1.75)}));
  const axes = hidden((<Line points={[px(left, top - 0.3), px(left, bottom), px(right, bottom)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" lineJoin="round" />) as Line);
  return {scales, axes, x, y, at};
}
