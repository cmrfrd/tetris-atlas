import { ROWS } from '../engine/board';
import type { Edge } from '../engine/routes';
import type { Block } from '../engine/stack';

export const BEAT = { flash: 85, rest: 20 } as const;
export const LAND = 155;
const FAST_SPEED = 4;
const MIN_DROP_MS = 65;
const DWELL = 540;

function clearTime(lines: number) {
  return LAND + (lines ? BEAT.flash : 0);
}

export function timeline(block: Block, lines: number) {
  // A clear can rescue a landing above the ceiling. Never animate it upward through the stack.
  const top = Math.max(...block.cells.map(([, y]) => y));
  const start = Math.max(0, ROWS - 1 - top);
  const clear = clearTime(lines);
  return (time: number) => {
    const fall = Math.min(1, Math.max(0, time / LAND));
    return {
      offset: start * (1 - fall) * (1 + 0.55 * fall),
      flash: time >= LAND && time < clear,
      settled: time >= clear,
    };
  };
}

/** Borrow time from the reading pause to keep a fast drop visible for
 * several frames without changing the total turn length. */
export function turnTiming(step: Edge, speed: number) {
  const duration = clearTime(step.lines) + BEAT.rest;
  if (speed < FAST_SPEED) return { wait: DWELL, duration, frame: (time: number) => time };

  const flight = MIN_DROP_MS * speed;
  return {
    wait: DWELL + duration - flight,
    duration: flight,
    // Going directly from falling to settled avoids a single-frame white flash.
    frame: (time: number) => (time < flight ? (time / flight) * LAND : duration),
  };
}
