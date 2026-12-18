// Paces the game. The worker computes moves as fast as it can; the page shows
// one piece at a time and asks for the next only when it has room for it.
import type { Step } from '../engine/session';
import { stepDuration } from './timeline';

/** Frames spent waiting for a move, in milliseconds, before the game counts as stopped. */
export const STALL_MS = 30_000;
// A gap longer than this between frames is the machine asleep or the tab
// throttled, not the page waiting; only this much of it counts.
const FRAME_CAP_MS = 100;

export interface RunnerDeps {
  /** Ask the worker for one more step. */
  request(): void;
  /** Draw `step` at `t` milliseconds into its turn. */
  show(step: Step, t: number): void;
  reduced(): boolean;
  visible(): boolean;
  /** Called once if no move arrives for STALL_MS of frames. */
  stalled?(): void;
}

export class Runner {
  private current: Step | null = null;
  private startedAt = 0;
  private queued: Step | null = null;
  private awaiting = false;
  private started = 0;
  private lastTick: number | null = null;
  private waited = 0;
  private reported = false;

  constructor(private readonly deps: RunnerDeps) {}

  /** Steps whose turn has begun on screen. */
  get shown(): number {
    return this.started;
  }

  receive(step: Step): void {
    this.queued = step;
    this.awaiting = false;
    this.waited = 0;
  }

  /**
   * Call once per animation frame. A new piece starts only here and only
   * while the page is visible, so a tab left hidden for hours resumes with
   * one piece, not a burst.
   */
  tick(now: number): void {
    const elapsed = this.lastTick === null ? 0 : Math.min(now - this.lastTick, FRAME_CAP_MS);
    this.lastTick = now;
    if (this.deps.visible()) {
      const reduced = this.deps.reduced();
      const over = !this.current || now - this.startedAt >= stepDuration(this.current, reduced);
      if (over && this.queued) {
        // Frames may have stopped mid-turn (a hidden tab, a sleeping laptop).
        // Show the outgoing piece settled before the next one starts, so
        // nothing that depends on its last frame is skipped.
        if (this.current) this.deps.show(this.current, stepDuration(this.current, reduced));
        this.current = this.queued;
        this.queued = null;
        this.startedAt = now;
        this.started += 1;
      }
      if (this.current) {
        const t = Math.min(now - this.startedAt, stepDuration(this.current, reduced));
        this.deps.show(this.current, t);
      }
    }
    if (!this.queued && !this.awaiting) {
      this.awaiting = true;
      this.waited = 0;
      this.deps.request();
    } else if (this.awaiting && !this.reported) {
      this.waited += elapsed;
      if (this.waited >= STALL_MS) {
        this.reported = true;
        this.deps.stalled?.();
      }
    }
  }
}
