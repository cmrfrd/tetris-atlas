// Parts for the "why random pieces always lose" slides: a paper shown as the
// real thing. A page is an image cut from the source by src/films/uniform/tools/check.py,
// never redrawn; these parts only frame it, move it and mark it.
import {Img, Line, Node, Rect} from '@canvas-commons/2d';

import {faint} from '../../components/base/base';
import {undrawn} from '../../components/base/motion';
import {ACCENT, COLOR, LINE} from '../../components/base/tokens';

/** The ground that shows between two pages in a reading window, in pixels. */
const GUTTER = 24;

/** A page standing upright: the image, outlined in ink like every filled shape. The outline lies outside the page, so it covers none of it. */
export function page(source: string, size: [number, number]): Node {
  return (
    <Rect size={[size[0] + LINE, size[1] + LINE]} fill={COLOR.flash} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round">
      <Img src={source} size={size} />
    </Rect>
  ) as Node;
}

/**
 * Pages one under another, as a reader scrolls them: each `width` by `pageHeight` pixels. The column's origin is the
 * top of the first page, at its middle across. Marks added to `node` move with the pages.
 */
export function pageColumn(sources: string[], width: number, pageHeight: number): {node: Node} {
  const node = new Node({});
  sources.forEach((source, i) => node.add(<Img src={source} size={[width, pageHeight]} y={i * (pageHeight + GUTTER) + pageHeight / 2} />));
  return {node};
}

/** Rows of one page (numbered from 1), as heights in its column: top, bottom and middle. */
export function rowsAt({page: n, top, bottom}: {page: number; top: number; bottom: number}, pageHeight: number): {top: number; bottom: number; middle: number} {
  const above = (n - 1) * (pageHeight + GUTTER);
  return {top: above + top, bottom: above + bottom, middle: above + (top + bottom) / 2};
}

/**
 * A reading window: `content` seen through a frame of `size`, outlined in ink. To bring a height of the content to
 * the middle of the window, move the content up by it.
 */
export function paperFrame(size: [number, number], content: Node, ground: string = COLOR.lilac): Node {
  return (
    <Node>
      <Rect size={size} fill={faint(ground)} clip>
        {content}
      </Rect>
      <Rect size={[size[0] + LINE, size[1] + LINE]} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" />
    </Node>
  ) as Node;
}

/**
 * The mark on a key sentence: a band of the "one we follow" yellow behind one line of type, from `across[0]` to
 * `across[1]` pixels of a page `width` wide, at height `y`. It multiplies with the page, so the type stays black on
 * it. It starts undrawn and is drawn on from the left.
 */
export function highlight(across: [number, number], y: number, thickness: number, width: number): Line {
  const points: [number, number][] = [[across[0] - width / 2, y], [across[1] - width / 2, y]];
  return undrawn((<Line points={points} stroke={ACCENT.yellow} lineWidth={thickness} compositeOperation="multiply" />) as Line);
}
