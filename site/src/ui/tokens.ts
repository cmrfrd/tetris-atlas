// The design system's values, and the only file allowed to hold them.
// See docs/design.md, "Design system". Everything else reads these through
// the exports below or the CSS custom properties that applyTokens publishes.

export const COLOR = {
  /** The ground, everywhere. */
  paper: '#7E8B90',
  /** Settled cells, map points, lines and all text. */
  graphite: '#161C1F',
  /** Played bag letters and the older end of the trail. */
  graphiteSoft: '#4A5458',
  /** What is happening now: the live piece, clearing rows, the map marker. */
  chalk: '#F6F4EE',
} as const;

/** Type sizes as fractions of a cell. Text sits on a one-cell line, the title on two. */
export const TYPE = { text: 0.62, title: 1.24 } as const;

/**
 * Distances in cells. All whole, except the gap between bag letters: seven
 * one-cell letters with six half-cell gaps span the board's ten cells exactly.
 */
export const SPACE = {
  margin: 2,
  marginStacked: 1,
  titleGap: 1,
  mapGap: 2,
  blockGap: 1,
  bagGap: 0.5,
} as const;

/** Radius of the two map marks, the ring and the disc, as a fraction of a cell. */
export const MARK = 0.25;

/** A trail line is cased in paper this many line widths wide. */
export const CASING = 3;

/** The one stroke weight, in CSS pixels. */
export function lineWidth(cell: number): number {
  return Math.max(1, Math.round(cell / 14));
}

function luminance(hex: string): number {
  const channel = (offset: number): number => {
    const c = parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
}

function channels(hex: string): [number, number, number] {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as [number, number, number];
}

/** Red, green, blue and full opacity as four bytes, for writing pixels. */
export function pixel(hex: string, alpha = 1): [number, number, number, number] {
  return [...channels(hex), Math.round(alpha * 255)];
}

/** The colour `t` of the way from `a` to `b`, as a CSS colour. */
export function mix(a: string, b: string, t: number): string {
  const [from, to] = [channels(a), channels(b)];
  const blend = from.map((c, i) => Math.round(c + (to[i]! - c) * t));
  return `rgb(${blend.join(' ')})`;
}

/** WCAG contrast ratio between two `#RRGGBB` colours. */
export function contrast(a: string, b: string): number {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (light + 0.05) / (dark + 0.05);
}

export function applyTokens(root: HTMLElement, cell: number, stacked: boolean): void {
  const set = (name: string, value: string): void => root.style.setProperty(name, value);
  set('--paper', COLOR.paper);
  set('--graphite', COLOR.graphite);
  set('--graphite-soft', COLOR.graphiteSoft);
  set('--chalk', COLOR.chalk);
  set('--cell', `${cell}px`);
  set('--line', `${lineWidth(cell)}px`);
  set('--text', `${TYPE.text * cell}px`);
  set('--title', `${TYPE.title * cell}px`);
  set('--margin', `${(stacked ? SPACE.marginStacked : SPACE.margin) * cell}px`);
  set('--title-gap', `${SPACE.titleGap * cell}px`);
  set('--map-gap', `${SPACE.mapGap * cell}px`);
  set('--block-gap', `${SPACE.blockGap * cell}px`);
  set('--bag-gap', `${SPACE.bagGap * cell}px`);
  set('--mark', `${MARK * cell}px`);
  root.dataset.layout = stacked ? 'stacked' : 'side';
}
