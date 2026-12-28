import { def, Model } from '@expressive/mvc';
import { openArchive, type Archive, type RecordNode } from '../engine/archive';
import type { State } from '../engine/board';
import { BAG_ORDER, type Piece } from '../engine/pieces';
import { PositionReader, type Position } from '../engine/position-reader';
import type { Expansion } from '../engine/protocol';
import { randomIndex } from '../engine/random';
import type { Edge, Vertex } from '../engine/routes';
import { stateId } from '../engine/state-id';
import { occupied, settle, type Block } from '../engine/stack';

const HISTORY_LIMIT = 32;
const LOOKUP_ERRORS = {
  inspect: 'Couldn’t open that position.',
  search: 'Couldn’t read this part of the graph.',
  random: 'Couldn’t load a random position. Try again.',
};

type IndexState =
  | { status: 'loading' | 'standalone' | 'unavailable'; archive?: never }
  | { status: 'ready'; archive: Archive };

interface BoardView {
  current: Vertex;
  stack: Block[];
  selected?: Edge;
  lastDraw?: Piece;
}

interface Scene extends BoardView {
  source: 'live';
  expansion?: Expansion;
  canUndo: boolean;
}

export interface Visit extends BoardView {
  source: 'index';
  current: RecordNode;
}

interface DrawPath {
  stack: Block[];
  first: Edge;
  lastDraw: Piece;
}

type Destination =
  | { kind: 'inspect'; target: Position; remember: boolean; path?: DrawPath }
  | { kind: 'search'; target: State; path?: never };

type Lookup = Destination | { kind: 'random' };

type SelectionRequest =
  | { status: 'pending'; lookup: Lookup }
  | { status: 'failed'; lookup: Lookup; message: string };

type LiveLocation = { ordinal?: number; issue?: never } | { issue: string; ordinal?: never };

// Starting a jump, reading the controls and cancelling can share one event.
// Expressive batches computed getters. These cheap checks need the current
// fields on every read, including reads between two writes in that batch.
function immediate<T>(read: (state: Navigation) => T) {
  return def<T>(() => ({ get: (state) => read(state as Navigation), set: false }));
}

function visit(node: RecordNode, path?: DrawPath): Visit {
  // Archive edges use engine order. Present them in the same order as the live bag.
  const edges = [...node.edges].sort(
    (a, b) => BAG_ORDER.indexOf(a.piece) - BAG_ORDER.indexOf(b.piece),
  );
  return {
    source: 'index',
    current: { ...node, edges },
    stack: path?.stack ?? [{ piece: null, cells: occupied(node.state.board) }],
    lastDraw: path?.lastDraw,
  };
}

/** The worker owns the live game. A visit overlays it until Back, Escape or Play.
 * A request never changes the displayed board or evicts a history entry. */
export class Navigation extends Model {
  displayed?: Scene | Visit;
  interactive = true;
  index: IndexState = { status: 'loading' };
  private request?: SelectionRequest;
  private suspended?: Scene;
  private previous: ('live' | Visit)[] = [];
  // Numbering the current live board must not repaint it or disturb a falling piece.
  private location: LiveLocation = {};
  private _indexRequest?: AbortController;
  private _selection?: AbortController;

  readonly scene = immediate(({ displayed, suspended }) =>
    displayed?.source === 'index' ? suspended : displayed,
  );

  readonly ordinal = immediate(({ displayed, location }) =>
    displayed?.source === 'index' ? displayed.current.index : location.ordinal,
  );

  readonly liveIssue = immediate(({ suspended, location }) => {
    if (!suspended) return location.issue;
  });

  readonly pending = immediate(({ request }) => {
    if (request?.status === 'pending') return request.lookup.kind;
  });

  readonly failure = immediate(({ request }) => {
    if (request?.status === 'failed') return request;
  });

  readonly awaitingPosition = immediate(
    ({ pending }) => pending === 'random' || pending === 'inspect',
  );

  readonly browsing = immediate(({ suspended, pending }) => !!suspended || pending === 'inspect');

  readonly canBack = immediate(({ pending, suspended, previous, scene }) => {
    if (pending === 'inspect') return true;
    return suspended ? previous.length > 0 : !!scene?.canUndo;
  });

  get archive() {
    return this.index.archive;
  }

  get reader() {
    const { archive } = this;
    if (archive) return new PositionReader(archive);
  }

  get canChoosePosition() {
    return this.index.status === 'ready' || this.index.status === 'standalone';
  }

  get indexNotice() {
    if (this.index.status === 'loading') return 'Loading position index…';
    if (this.index.status === 'unavailable') return 'Position index unavailable.';
  }

  /** Accept the worker reply without canceling any newer selection. A game start
   * replaces the visit it was issued from, never a subsequent inspection. */
  install(scene: Scene, ordinal?: number, replacing?: Visit) {
    if (replacing && this.displayed === replacing) {
      this.previous = [];
      this.suspended = undefined;
    }
    if (this.suspended) this.suspended = scene;
    else this.displayed = scene;
    this.location = { ordinal };
  }

  async loadIndex() {
    this._indexRequest?.abort();
    const request = (this._indexRequest = new AbortController());
    this.index = { status: 'loading' };
    try {
      const archive = await openArchive(request.signal);
      if (request.signal.aborted) return;
      this.index = archive ? { status: 'ready', archive } : { status: 'standalone' };
    } catch {
      if (!request.signal.aborted) this.index = { status: 'unavailable' };
    }
  }

  cancel() {
    this._selection?.abort();
    this._selection = undefined;
    this.request = undefined;
  }

  cancelSearch() {
    if (this.request?.lookup.kind === 'search') this.cancel();
  }

  close() {
    this.reset(false);
  }

  reset(interactive = this.interactive) {
    this.cancel();
    this.previous = [];
    if (this.suspended) this.displayed = this.suspended;
    this.suspended = undefined;
    this.interactive = interactive;
    if (!interactive) this.reader?.cancel();
  }

  back() {
    if (this.pending === 'inspect') return this.cancel();
    const prior = this.previous.at(-1);
    if (!prior) return;
    if (prior === 'live') return this.reset();
    this.cancel();
    this.previous = this.previous.slice(0, -1);
    this.displayed = prior;
  }

  select(selected: Edge) {
    const shown = this.displayed;
    if (!shown || selected === shown.selected || !shown.current.edges.includes(selected)) return;
    this.displayed = { ...shown, selected };
  }

  inspect(target: { group: number; index: number }) {
    return this.open({ kind: 'inspect', target, remember: this.interactive });
  }

  /** Both live commands and indexed visits must start here and follow connected draws. */
  accepts(edges: readonly Edge[]) {
    let from = this.displayed?.current.id;
    for (const edge of edges) {
      if (edge.from !== from) return false;
      from = edge.to;
    }
    return edges.length > 0;
  }

  follow(edges: readonly Edge[]) {
    if (!this.accepts(edges)) return;
    const last = edges.at(-1)!;
    const stack = edges.reduce(settle, this.displayed!.stack);
    const path = { first: edges[0]!, lastDraw: last.piece, stack };
    return this.open({ kind: 'inspect', target: last.after, path, remember: this.interactive });
  }

  async search(state: State) {
    if (this.displayed?.current.id === stateId(state) && this.ordinal !== undefined) {
      this.cancel();
      return true;
    }
    return !!(await this.open({ kind: 'search', target: state }));
  }

  random() {
    return this.open({ kind: 'random' });
  }

  retry() {
    const lookup = this.failure?.lookup;
    if (lookup?.kind === 'inspect') return this.open(lookup);
    if (this.liveIssue) this.location = {};
  }

  /** A live draw already has a board. Only its position in the family is missing. */
  async locate(current: Vertex, signal: AbortSignal) {
    const { reader } = this;
    if (!reader) return;
    let location: LiveLocation;
    try {
      const node = await reader.open(current.state, signal);
      location = node
        ? { ordinal: node.index }
        : {
            issue: reader.archive.complete
              ? 'This position is missing from the index.'
              : 'Outside the indexed preview.',
          };
    } catch {
      location = { issue: LOOKUP_ERRORS.search };
    }
    if (!signal.aborted && this.scene?.current.id === current.id) this.location = location;
  }

  private async open(lookup: Lookup) {
    const { reader } = this;
    if (!reader || !this.displayed) return;
    this._selection?.abort();
    this.request = { status: 'pending', lookup };
    this._selection = new AbortController();
    const { signal } = this._selection;
    if (lookup.kind === 'inspect') this.interactive = true;
    let node: RecordNode | undefined;
    try {
      // Sampling an absolute rank makes every indexed board equally likely.
      const { archive } = reader;
      node =
        lookup.kind === 'random'
          ? await archive.atRank(randomIndex(archive.nodes), signal)
          : await reader.open(lookup.target, signal);
    } catch {
      if (signal.aborted) return;
      this.request = { status: 'failed', lookup, message: LOOKUP_ERRORS[lookup.kind] };
      return;
    } finally {
      if (!signal.aborted) this._selection = undefined;
    }
    if (signal.aborted) return;
    if (!node) {
      const message =
        lookup.kind === 'search' ? 'No indexed position has this State ID.' : LOOKUP_ERRORS.inspect;
      this.request = { status: 'failed', lookup, message };
      return;
    }

    this.request = undefined;
    // Random starts a new worker session. Wait for its reply before showing it.
    if (lookup.kind === 'random') return visit(node);
    const next = visit(node, lookup.path);
    this.show(next, lookup);
    return next;
  }

  private show(next: Visit, lookup: Destination) {
    const prior = this.displayed!;
    if (lookup.kind === 'search' && next.current.id === prior.current.id) {
      this.location = { ordinal: next.current.index };
      return;
    }

    // A jump from Network starts a fresh trail. From Interactive, remember
    // the parent only after the destination and its colors are known.
    let entry: Visit | 'live';
    if (prior.source === 'live') {
      this.suspended = prior;
      entry = 'live';
    } else {
      const first = lookup.path?.first;
      entry = first ? { ...prior, selected: first } : prior;
    }
    if (lookup.kind === 'search' || lookup.remember) {
      this.previous = [...this.previous.slice(1 - HISTORY_LIMIT), entry];
    }
    this.displayed = next;
  }

  protected new() {
    return () => {
      this._indexRequest?.abort();
      this._selection?.abort();
    };
  }
}
