// The block under the board: the bag as seven letters, then three counters.
import { pieceMask, type Piece } from '../engine/pieces';

/** Alphabetical, the order a reader expects, not the engine's bit order. */
export const BAG_ORDER: readonly Piece[] = ['I', 'J', 'L', 'O', 'S', 'T', 'Z'];

export type Mark = 'played' | 'current' | 'waiting';

/** `remaining` is the bag mask after `current` was drawn. */
export function bagMarks(remaining: number, current: Piece | null): { piece: Piece; mark: Mark }[] {
  return BAG_ORDER.map((piece) => ({
    piece,
    mark:
      piece === current ? 'current' : (remaining & pieceMask(piece)) !== 0 ? 'waiting' : 'played',
  }));
}

export function formatCount(n: number): string {
  return n.toLocaleString('en-US');
}

/** Bags opened so far: 1 during the first bag. */
export function bagsOpened(pieces: number): number {
  return Math.ceil(pieces / 7);
}

export const LOAD_FAILED = "The board list didn't load. Reload the page to try again.";
export const STOPPED = 'The game stopped. Reload the page to start again.';

export interface Status {
  pieces: number;
  lines: number;
  remaining: number;
  current: Piece | null;
}

export class StatusView {
  private readonly letters = new Map<Piece, HTMLElement>();
  private readonly values: Record<'pieces' | 'bags' | 'lines', HTMLElement>;
  private readonly counters: HTMLElement;
  private last = '';

  constructor(root: HTMLElement) {
    const bag = document.createElement('ol');
    bag.className = 'bag';
    bag.setAttribute('aria-label', 'The bag');
    for (const piece of BAG_ORDER) {
      const item = document.createElement('li');
      item.textContent = piece;
      bag.append(item);
      this.letters.set(piece, item);
    }
    this.counters = document.createElement('dl');
    this.counters.className = 'counts';
    const row = (label: string): HTMLElement => {
      const term = document.createElement('dt');
      term.textContent = label;
      const value = document.createElement('dd');
      this.counters.append(term, value);
      return value;
    };
    this.values = { pieces: row('pieces'), bags: row('bags'), lines: row('lines') };
    root.append(bag, this.counters);
    this.update({ pieces: 0, lines: 0, remaining: 127, current: null });
  }

  update(status: Status): void {
    const key = `${status.pieces}/${status.lines}/${status.remaining}/${status.current}`;
    if (key === this.last) return;
    this.last = key;
    for (const { piece, mark } of bagMarks(status.remaining, status.current)) {
      const letter = this.letters.get(piece)!;
      letter.dataset.mark = mark;
      if (mark === 'current') letter.setAttribute('aria-current', 'true');
      else letter.removeAttribute('aria-current');
    }
    this.values.pieces.textContent = formatCount(status.pieces);
    this.values.bags.textContent = formatCount(bagsOpened(status.pieces));
    this.values.lines.textContent = formatCount(status.lines);
  }

  /** Replace the counters with a plain message. Later calls change nothing. */
  fail(text: string): void {
    if (!this.counters.isConnected) return;
    const message = document.createElement('p');
    message.className = 'notice';
    message.setAttribute('role', 'alert');
    message.textContent = text;
    this.counters.replaceWith(message);
  }
}
