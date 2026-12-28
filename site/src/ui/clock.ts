// One turn at a time, shared by the well and the graph marker. While
// holding a board for reading there is nothing to repaint, so sleep until
// the next drop. Pausing and changing rate preserve elapsed playback time.
export class Clock {
  private frame = 0;
  private timer = 0;
  private elapsed = 0;
  private complete = false;
  private previous?: number;

  constructor(
    private readonly duration: number,
    private readonly rate: () => number,
    private readonly show: ((t: number) => void) | undefined,
    private readonly finish: () => void,
  ) {}

  start(): void {
    if (this.complete || this.frame || this.timer || document.hidden) return;
    if (this.show) this.frame = requestAnimationFrame(this.tick);
    else {
      this.previous = performance.now();
      this.timer = window.setTimeout(
        this.wake,
        Math.max(0, this.duration - this.elapsed) / this.rate(),
      );
    }
  }

  stop(): void {
    if (this.frame) cancelAnimationFrame(this.frame);
    if (this.timer) {
      window.clearTimeout(this.timer);
      this.elapsed += (performance.now() - this.previous!) * this.rate();
    }
    this.frame = this.timer = 0;
    this.previous = undefined;
  }

  private wake = (): void => {
    this.timer = 0;
    if (document.hidden) return;
    this.complete = true;
    this.finish();
  };

  private tick = (now: number): void => {
    this.frame = 0;
    if (this.previous !== undefined) {
      this.elapsed += Math.min(now - this.previous, 100) * this.rate();
    }
    this.previous = now;
    this.show!(Math.min(this.elapsed, this.duration));
    if (this.elapsed >= this.duration) {
      this.complete = true;
      this.finish();
    } else this.start();
  };
}
