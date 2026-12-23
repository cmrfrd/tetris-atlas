// The base kit: parts every video in the series can use, whatever its
// subject. Nothing here knows about Tetris.
import {Circle, CubicBezier, Line, Node, Rect, Latex, Txt, type TxtProps} from '@canvas-commons/2d';

import {COLOR, DASH, FONT, HAIR, LINE, px, RADIUS, TYPE, U} from './tokens';

export const LEFT: [number, number] = [-1, 0];
export const RIGHT: [number, number] = [1, 0];

/** Text in the house face. Spread into a `Txt`. */
export const serif = {fontFamily: FONT.serif, fill: COLOR.ink, fontSize: TYPE.text} as const;
export const mono = {fontFamily: FONT.mono, fill: COLOR.ink, fontSize: TYPE.code} as const;

/** A line of text in the house face. */
export const text = (props: TxtProps): Txt => (<Txt {...serif} {...props} />) as Txt;

/** Blend two hex colours; `t` is the share of the second. */
export const mix = (a: string, b: string, t: number): string =>
  `#${[1, 3, 5]
    .map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t))
    .map(v => v.toString(16).padStart(2, '0'))
    .join('')}`;

/** The fill of a panel or strip lying on a ground: the ground, lightened toward white (the flash colour's value). */
export const tint = (ground: string): string => mix(ground, COLOR.flash, 0.55);

/** A guide behind the content, such as a grid line: the secondary colour, thinned into the ground. */
export const faint = (ground: string): string => mix(ground, COLOR.second, 0.35);

/** The fill of a shape whose parts are not told apart: a board known only by its outline. */
export const slate = (ground: string): string => mix(ground, COLOR.ink, 0.3);

/** A count as it is written: 4,628,646. */
export const commas = (n: number): string => n.toLocaleString('en-US');

/** A whole number as superscript digits, for powers written as text: `2${superscript(207)}` is 2²⁰⁷. */
export const superscript = (n: number): string => [...`${n}`].map(d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]).join('');

/** Typeset a scene's equation in the studio ink. */
export function formula(tex: string, fontSize: number, position: [number, number], fill: string = COLOR.ink): Latex {
  return new Latex({tex, fontSize, position, fill});
}

/** The heading of a frame that has one: top left, always in the same place. */
export function heading(text: string, sub?: string): Node {
  const node = new Node({});
  node.add(<Txt {...serif} fontSize={TYPE.title} text={text} anchor={LEFT} position={px(3, 2.5)} />);
  if (sub) node.add(<Txt {...serif} fill={COLOR.second} text={sub} anchor={LEFT} position={px(3, 3.9)} />);
  return node;
}

/**
 * The strip: a band across the top that holds whatever is under discussion
 * (a statement, a line of code, a definition) while the subject changes
 * below it. Three units tall.
 */
export function strip(ground: string, content: Node): Node {
  return (
    <Node>
      <Rect position={px(16, 1.5)} size={[32 * U, 3 * U]} fill={tint(ground)} />
      <Line points={[px(0, 3), px(32, 3)]} stroke={COLOR.ink} lineWidth={LINE} />
      <Node position={px(16, 1.5)}>{content}</Node>
    </Node>
  ) as Node;
}

interface BoxOptions {
  /** Not yet settled: no fill and a dashed line. */
  open?: boolean;
  radius?: number;
}

/** A box, tile, band or panel: a flat fill with an ink outline. */
export function box(size: [number, number], fill: string | null, {open, radius = RADIUS}: BoxOptions = {}): Node {
  return (
    <Rect size={size} radius={radius} fill={fill} stroke={COLOR.ink} lineWidth={LINE} lineDash={open ? DASH : []} lineCap="round" />
  ) as Node;
}

/** A box with words on it: a step, a verdict, a name. An open one is dashed and unfilled. */
export function plate(words: string, size: [number, number], fill: string | null, options: BoxOptions & {fontSize?: number} = {}): Node {
  const node = new Node({});
  node.add(box(size, fill, options));
  node.add(<Txt {...serif} fontSize={options.fontSize ?? TYPE.text} text={words} />);
  return node;
}

/** A round marker with a letter or a sign on it: one thing in a diagram of many. */
export function disc(words: string, fill: string, size: number = 1.3 * U): Node {
  const node = new Node({});
  node.add(<Circle size={size} fill={fill} stroke={COLOR.ink} lineWidth={LINE} />);
  node.add(<Txt {...serif} fontSize={0.48 * size} text={words} />);
  return node;
}

type Point = [number, number];

/** The house arrowhead: small, and as wide as it is long (0.32 units). */
const HEAD = {length: 0.32 * U, half: 0.16 * U} as const;

/**
 * A small ink arrowhead with its tip at `tip`, pointing the way `from` to
 * `tip` points. Returns the head and the point where the shaft should stop.
 */
function head(from: Point, tip: Point): {node: Node; stop: Point} {
  const [dx, dy] = [tip[0] - from[0], tip[1] - from[1]];
  const d = Math.hypot(dx, dy) || 1;
  const [ux, uy] = [dx / d, dy / d];
  const base: Point = [tip[0] - ux * HEAD.length, tip[1] - uy * HEAD.length];
  const points: Point[] = [
    tip,
    [base[0] - uy * HEAD.half, base[1] + ux * HEAD.half],
    [base[0] + uy * HEAD.half, base[1] - ux * HEAD.half],
  ];
  const node = (<Line points={points} closed fill={COLOR.ink} stroke={COLOR.ink} lineWidth={HAIR} lineJoin="round" />) as Node;
  // The shaft runs a little way into the head so no gap shows.
  return {node, stop: [tip[0] - ux * HEAD.length * 0.7, tip[1] - uy * HEAD.length * 0.7]};
}

/** A straight arrow from `from` to `tip`, in engine pixels. */
export function arrow(from: Point, tip: Point): Node {
  const {node, stop} = head(from, tip);
  return (
    <Node>
      <Line points={[from, stop]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />
      {node}
    </Node>
  ) as Node;
}

/** A curved arrow: a cubic from `p0` to `tip` with control points `p1`, `p2`. */
export function curvedArrow(p0: Point, p1: Point, p2: Point, tip: Point): Node {
  const {node, stop} = head(p2, tip);
  return (
    <Node>
      <CubicBezier p0={p0} p1={p1} p2={p2} p3={stop} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />
      {node}
    </Node>
  ) as Node;
}
