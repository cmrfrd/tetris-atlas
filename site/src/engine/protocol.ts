// Messages between the page and the worker that plays the game.
import type { Step } from './session';

export type ToWorker =
  /** Decode and verify the embedded board list. */
  | { type: 'load' }
  /** Play one more piece. */
  | { type: 'next' }
  /** Count the resting boards falling in each cell of a size-by-size map. */
  | { type: 'raster'; size: number };

export type FromWorker =
  | { type: 'ready'; boards: number }
  | { type: 'step'; step: Step }
  | { type: 'raster'; size: number; counts: Uint32Array }
  /** The board list did not match its pin; the game cannot start. */
  | { type: 'failed' };
