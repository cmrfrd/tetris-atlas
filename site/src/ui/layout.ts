// The cell size, and whether the map sits beside the board or below it.

export interface Layout {
  /** The page's unit, in CSS pixels. */
  cell: number;
  stacked: boolean;
}

// Side by side, in cells: margin 2, board 10, gap 2, map 20, margin 2 across;
// margin 2, title 2, gap 1, board 20, gap 1, bag 2, gap 1, counters 3,
// margin 2 down.
const SIDE_ACROSS = 36;
const SIDE_DOWN = 34;
// Stacked: margin 1, map 20, margin 1 across; margin 1, title 2, board 20,
// margin 1 down, so the whole board fits on screen at once.
const STACKED_ACROSS = 22;
const STACKED_DOWN = 24;
const SIDE_MIN = 14;
const STACKED_MIN = 12;
const STACKED_MAX = 28;

export function computeLayout(width: number, height: number): Layout {
  const side = Math.floor(Math.min(width / SIDE_ACROSS, height / SIDE_DOWN));
  if (side >= SIDE_MIN) return { cell: side, stacked: false };
  const fit = Math.floor(Math.min(width / STACKED_ACROSS, height / STACKED_DOWN));
  return { cell: Math.min(STACKED_MAX, Math.max(STACKED_MIN, fit)), stacked: true };
}
