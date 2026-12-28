import type { Cell } from '../engine/stack';

/** Return just the boundary of the union of unit squares. No internal seams.
 * SVG and Canvas both consume the same path, with y increasing downwards. */
export function outline(cells: Cell[]): string {
  const contains = (x: number, y: number) => cells.some(([col, row]) => x === col && y === row);
  let d = '';
  for (const [x, y] of cells) {
    if (!contains(x, y + 1)) d += `M${x} ${-y - 1}h1`;
    if (!contains(x + 1, y)) d += `M${x + 1} ${-y - 1}v1`;
    if (!contains(x, y - 1)) d += `M${x} ${-y}h1`;
    if (!contains(x - 1, y)) d += `M${x} ${-y - 1}v1`;
  }
  return d;
}

/** A single nonzero-winding path also covers adjacent fractional pixels. */
export function fill(cells: Cell[]): string {
  return cells.map(([x, y]) => `M${x} ${-y - 1}h1v1h-1Z`).join('');
}
