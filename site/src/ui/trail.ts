// Where this game has rested: the recent jumps as a line, everything earlier
// as a set of visited boards.

export interface Jump {
  from: number;
  to: number;
  /** 0 for the newest jump. */
  age: number;
}

export class Trail {
  private readonly jumps: { from: number; to: number }[] = [];
  private readonly seen = new Set<number>([0]);
  private current = 0;

  /** The game starts on the empty board, key 0. */
  constructor(private readonly limit = 35) {}

  /** The key of the board the game last rested on. */
  get last(): number {
    return this.current;
  }

  /** Distinct boards rested on, counting the empty start. */
  get visited(): number {
    return this.seen.size;
  }

  push(key: number): void {
    if (key !== this.current) {
      this.jumps.push({ from: this.current, to: key });
      if (this.jumps.length > this.limit) this.jumps.shift();
    }
    this.current = key;
    this.seen.add(key);
  }

  /** Oldest first. */
  segments(): Jump[] {
    const newest = this.jumps.length - 1;
    return this.jumps.map((jump, i) => ({ ...jump, age: newest - i }));
  }
}
