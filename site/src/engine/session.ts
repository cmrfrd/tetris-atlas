import { initState, nodeValid, type State } from './board';
import { stateId } from './state-id';
import type { Family } from './family';
import { available, BAG_SIZE, FULL_BAG, type Piece } from './pieces';
import { randomIndex } from './random';
import { choices, reply } from './player';
import type { Vertex } from './routes';
import { matchesBoard, settle, type Block } from './stack';

export const HISTORY_LIMIT = 112;
const RANDOM_WALK_DRAWS = 2 * BAG_SIZE;

interface IndexedStart {
  state: State;
  stack: Block[];
}

export type SessionStart = IndexedStart | 'random' | { draws: readonly Piece[] };

interface Position extends IndexedStart {
  lastDraw?: Piece;
}

export interface Snapshot extends Position {
  canUndo: boolean;
}

/** The standalone file has no index. Walk a short legal prefix and keep
 * only its endpoint, so undo stops at the board the visitor first sees. */
function randomStart(family: Family): IndexedStart {
  let state = initState();
  let stack: Block[] = [];
  const draws = 1 + randomIndex(RANDOM_WALK_DRAWS);
  for (let i = 0; i < draws; i++) {
    const bag = available(state.remaining);
    const edge = reply(state, bag[randomIndex(bag.length)]!, family);
    stack = settle(stack, edge);
    state = edge.after;
  }
  return { state, stack };
}

export class Session {
  private readonly history: Position[];
  private live?: Vertex;
  private prepared?: Vertex;

  constructor(
    private readonly family: Family,
    start?: SessionStart,
  ) {
    if (start === 'random') {
      this.history = [randomStart(family)];
    } else if (start && 'state' in start) {
      const { board, remaining } = start.state;
      if (!remaining || !nodeValid(start.state) || !matchesBoard(start.stack, board))
        throw new Error('invalid indexed position');
      if (remaining === FULL_BAG && !family.has(board)) throw new Error('unlisted indexed refill');
      this.history = [start];
    } else {
      this.history = [{ state: initState(), stack: [] }];
      // Replaying a prefix preserves piece colors and lets Back reach the empty board.
      for (const piece of start?.draws ?? []) this.advance(piece);
    }
  }

  private get current(): Position {
    return this.history.at(-1)!;
  }

  get snapshot(): Snapshot {
    return { ...this.current, canUndo: this.history.length > 1 };
  }

  /** Both views use exactly the legal draws from the current position. */
  choices(): Vertex {
    const { state } = this.current;
    const key = stateId(state);
    if (this.live?.id !== key) {
      this.live = this.prepared?.id === key ? this.prepared : choices(state, this.family);
      this.prepared = undefined;
    }
    return this.live;
  }

  /** Prepare the forced refill's choices while the final piece is on screen. */
  prepareRefill(): void {
    const mask = this.current.state.remaining;
    if (!mask || mask & (mask - 1)) return;
    const edge = this.choices().edges[0]!;
    if (this.prepared?.id !== edge.to) this.prepared = choices(edge.after, this.family);
  }

  advance(piece: Piece): void {
    const edge = this.choices().edges.find((e) => e.piece === piece);
    if (!edge) throw new Error('draw outside the current graph');
    this.history.push({
      stack: settle(this.current.stack, edge),
      state: edge.after,
      lastDraw: piece,
    });
    if (this.history.length > HISTORY_LIMIT + 1) this.history.shift();
  }

  back(count = 1): void {
    if (!Number.isInteger(count) || count < 1 || count >= this.history.length)
      throw new Error('outside the undo window');
    this.history.length -= count;
  }
}
