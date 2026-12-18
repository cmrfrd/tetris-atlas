// What the board shows at each instant of one piece's turn.
//
//   hold    the piece waits at the top of the well, above its column
//   drop    it falls onto the stack
//   flash   rows it completed light up (only when rows cleared)
//   rest    the piece is part of the stack
//
// With reduced motion the piece appears where it lands, then settles.
import type { Step } from '../engine/session';

/** Milliseconds. */
export const BEAT = { hold: 350, drop: 120, flash: 200, rest: 130 } as const;

const TOP_ROW = 19;

export type Phase = 'hold' | 'drop' | 'flash' | 'rest';

export interface BoardFrame {
  phase: Phase;
  /** Ten column masks drawn as the settled stack. */
  settled: number[];
  /** The piece in play: its landing cells, raised by `offsetRows`. */
  live: { cells: [col: number, row: number][]; offsetRows: number } | null;
  /** Rows of `settled` drawn as clearing, as a mask. */
  flashRows: number;
}

export function stepDuration(step: Step, reduced: boolean): number {
  if (reduced) return BEAT.hold + BEAT.rest;
  return BEAT.hold + BEAT.drop + (step.lines > 0 ? BEAT.flash : 0) + BEAT.rest;
}

function pieceCells(step: Step): [number, number][] {
  const cells: [number, number][] = [];
  step.landed.forEach((bits, col) => {
    let added = bits & ~step.before[col]!;
    while (added !== 0) {
      const low = added & -added;
      cells.push([col, 31 - Math.clz32(low)]);
      added ^= low;
    }
  });
  return cells;
}

export function frameAt(step: Step, t: number, reduced: boolean): BoardFrame {
  const rest: BoardFrame = { phase: 'rest', settled: step.after, live: null, flashRows: 0 };
  if (t < BEAT.hold) {
    const cells = pieceCells(step);
    const raised = reduced ? 0 : TOP_ROW - Math.max(...cells.map(([, row]) => row));
    return { phase: 'hold', settled: step.before, live: { cells, offsetRows: raised }, flashRows: 0 };
  }
  if (reduced) return rest;
  if (t < BEAT.hold + BEAT.drop) {
    const cells = pieceCells(step);
    const raised = TOP_ROW - Math.max(...cells.map(([, row]) => row));
    const progress = (t - BEAT.hold) / BEAT.drop;
    // Falls faster as it goes.
    const offsetRows = raised * (1 - progress * progress);
    return { phase: 'drop', settled: step.before, live: { cells, offsetRows }, flashRows: 0 };
  }
  if (step.lines > 0 && t < BEAT.hold + BEAT.drop + BEAT.flash) {
    return { phase: 'flash', settled: step.landed, live: null, flashRows: step.fullRows };
  }
  return rest;
}
