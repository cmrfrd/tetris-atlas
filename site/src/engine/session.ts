// One game without end: shuffled seven-piece bags answered by the selector.
import { draw, initState, play, type State } from './board';
import { boardKey, type Family } from './family';
import { PIECES, type Move, type Piece } from './pieces';
import { choose } from './player';

/** Everything the page needs to show one piece. Boards are ten column masks. */
export interface Step {
  /** Pieces played so far, counting this one; starts at 1. */
  index: number;
  piece: Piece;
  move: Move;
  /** The board the piece was dropped onto. */
  before: number[];
  /** The board with the piece resting, before any rows clear. */
  landed: number[];
  /** Rows of `landed` that cleared, as a mask. */
  fullRows: number;
  /** The board after clearing. */
  after: number[];
  lines: number;
  /** Rows cleared in the whole game so far, counting this piece. */
  totalLines: number;
  /** Bag mask after this piece; 0 when the bag is exhausted. */
  remaining: number;
  /** The resting board's key when this piece ended a bag, otherwise null. */
  restKey: number | null;
}

/** Fisher–Yates. `random` returns a float in [0, 1). */
export function shuffledBag(random: () => number): Piece[] {
  const bag: Piece[] = [...PIECES];
  for (let i = bag.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [bag[i], bag[j]] = [bag[j]!, bag[i]!];
  }
  return bag;
}

export function cryptoRandom(): number {
  return crypto.getRandomValues(new Uint32Array(1))[0]! / 4294967296;
}

export class Session {
  private state: State = initState();
  private queue: Piece[] = [];
  private index = 0;
  private totalLines = 0;

  constructor(
    private readonly family: Family,
    private readonly random: () => number,
  ) {}

  next(): Step {
    if (this.queue.length === 0) this.queue = shuffledBag(this.random);
    const piece = this.queue.shift()!;
    const turn = draw(this.state, piece);
    if (!turn) throw new Error(`piece ${piece} is not in the bag`);
    const move = choose(turn, this.family);
    const outcome = play(turn, move);
    if (outcome.kind !== 'played') throw new Error('the chosen move did not play');
    const before = Array.from(this.state.board);
    this.state = outcome.state;
    this.index += 1;
    this.totalLines += outcome.lines;
    return {
      index: this.index,
      piece,
      move,
      before,
      landed: Array.from(outcome.landed),
      fullRows: outcome.fullRows,
      after: Array.from(outcome.state.board),
      lines: outcome.lines,
      totalLines: this.totalLines,
      remaining: outcome.state.remaining,
      restKey: outcome.state.remaining === 0 ? boardKey(outcome.state.board) : null,
    };
  }
}
