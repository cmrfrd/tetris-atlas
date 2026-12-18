// Paces the game. The worker computes moves as fast as it can; the page shows
// one piece at a time and asks for the next only when it has room for it.
import type { Step } from '../engine/session';
import { stepDuration } from './timeline';

export interface RunnerDeps {
  /** Ask the worker for one more step. */
  request(): void;
  /** Draw `step` at `t` milliseconds into its turn. */
  show(step: Step, t: number): void;
  reduced(): boolean;
  visible(): boolean;
}

export class Runner {
  private current: Step | null = null;
  private startedAt = 0;
  private queued: Step | null = null;
  private awaiting = false;
  private started = 0;

  constructor(private readonly deps: RunnerDeps) {}

  /** Steps whose turn has begun on screen. */
  get shown(): number {
    return this.started;
  }

  receive(step: Step): void {
    this.queued = step;
    this.awaiting = false;
  }

  /**
   * Call once per animation frame. A new piece starts only here and only
   * while the page is visible, so a tab left hidden for hours resumes with
   * one piece, not a burst.
   */
  tick(now: number): void {
    if (this.deps.visible()) {
      const reduced = this.deps.reduced();
      const over = !this.current || now - this.startedAt >= stepDuration(this.current, reduced);
      if (over && this.queued) {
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
      this.deps.request();
    }
  }
}
