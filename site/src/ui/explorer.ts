import { Model } from '@expressive/mvc';
import { stateId } from '../engine/state-id';
import { openArchive, type Archive, type RecordNode } from '../engine/archive';
import { projectPartition, routeTo } from '../engine/network';
import { BAG_ORDER, type Piece } from '../engine/pieces';
import type { Expansion, FromWorker, PlayCommand, ToWorker } from '../engine/protocol';
import { randomIndex } from '../engine/random';
import type { DrawDepth, Edge, Vertex } from '../engine/routes';
import type { IndexedStart, Snapshot } from '../engine/session';
import { occupied, settle, type Block } from '../engine/stack';
import AtlasWorker from '../engine/worker.ts?worker&inline';
import { Clock } from './clock';
import { LAND, turnTiming } from './timeline';

export const SPEEDS = [0.25, 0.5, 1, 2, 4, 8] as const;
const PLAY_DELAY = 120;
const FIRST_LOOK = 950;
const STALL_MS = 30_000;
const INSPECTION_HISTORY = 32;

type IndexState =
  | { status: 'loading' }
  | { status: 'standalone' }
  | { status: 'unavailable' }
  | { status: 'ready'; archive: Archive };

export type Address =
  'current' | { group: number; index: number } | (IndexedStart & { lastDraw: Piece });

interface Inspected {
  address: Exclude<Address, 'current'>;
  current: RecordNode;
  selected?: Edge;
  stack: Block[];
}

/** One atomic update per position. Don't read a cached choice from the
 * previous position while a new snapshot and graph are being installed. */
interface Scene {
  snapshot: Snapshot;
  expansion?: Expansion;
  position?: RecordNode;
  current: Vertex;
  selected?: Edge;
}

function initialStack(node: RecordNode): Block[] {
  return [{ piece: null, cells: occupied(node.state.board) }];
}

export class Explorer extends Model {
  scene?: Scene;
  index: IndexState = { status: 'loading' };
  failedPosition?: Exclude<Address, 'current'>;
  inspection?: Address = 'current';
  inspected?: Inspected;
  previous: ('current' | Inspected)[] = [];
  error = '';
  sampling = false;
  sampleError = '';
  speed = 1;
  drawDepth: DrawDepth = 1;
  bagPreview?: Edge;
  playing = true;
  moving = false;
  busy = true;
  reduced = false;
  // Only the standalone viewer travels to a group by playing legal draws.
  route?: readonly Piece[];

  private _worker?: Worker;
  private _indexRequest?: AbortController;
  private _sampleRequest?: AbortController;
  private _preferred?: Piece;
  private _token = 0;
  private _expansion = 0;
  private _onBranches?: (replies?: Map<string, Edge[]>) => void;
  private _starting?: { position?: RecordNode };
  private _clock?: Clock;
  private _timeout?: number;
  private _first = true;
  private _motion = 0;
  private _draw = new Set<(time: number, fraction: number) => void>();

  get archive() {
    if (this.index.status === 'ready') return this.index.archive;
  }

  get canChoosePosition() {
    return this.index.status === 'ready' || this.index.status === 'standalone';
  }

  get indexNotice() {
    if (this.index.status === 'loading') return 'Loading position index…';
    if (this.index.status === 'unavailable') return 'Position index unavailable.';
  }

  get browsing() {
    return !!this.inspection && this.inspection !== 'current';
  }

  // Keep the last decoded board painted while reading the next page.
  // Only a matching record may supply moves or become a new game.
  get awaitingPosition() {
    return this.sampling || (this.browsing && this.inspected?.address !== this.inspection);
  }

  private request(command: PlayCommand) {
    this._clock?.stop();
    this._clock = undefined;
    this.busy = true;
    const depth = this.inspection ? this.drawDepth : 1;
    this._worker!.postMessage({ ...command, depth } satisfies ToWorker);
    this.watch();
  }

  private watch() {
    window.clearTimeout(this._timeout);
    this._timeout = window.setTimeout(
      () => this.fail('The Atlas took too long to respond.'),
      STALL_MS,
    );
  }

  private fail(message: string) {
    this.pause();
    this.cancelSample();
    this.error = message;
    this.busy = false;
    window.clearTimeout(this._timeout);
    this._worker?.terminate();
  }

  private receive({ data }: MessageEvent<FromWorker>) {
    if ('token' in data && data.token !== this._token) return;
    switch (data.type) {
      case 'branches':
        if (data.request === this._expansion) this._onBranches?.(data.replies);
        break;
      case 'ready':
        this.request({ type: 'start', token: ++this._token });
        break;
      case 'scene':
        this.install(data);
        break;
      case 'failed':
        this.fail(
          data.reason === 'data'
            ? 'The board list failed its integrity check.'
            : 'Could not verify this move.',
        );
    }
  }

  /** Expansion shares the validated player and its cache, without advancing the session. */
  expand(root: Vertex, depth: DrawDepth, receive: (replies?: Map<string, Edge[]>) => void) {
    const request = ++this._expansion;
    this._onBranches = receive;
    this._worker?.postMessage({ type: 'expand', request, root, depth } satisfies ToWorker);
    return () => {
      if (request === this._expansion) this._onBranches = undefined;
    };
  }

  private install({ snapshot, current, expansion }: Extract<FromWorker, { type: 'scene' }>) {
    window.clearTimeout(this._timeout);
    if (current.id !== stateId(snapshot.state) || !current.edges.length)
      return this.fail('This position has no reply.');

    // Keep the previous board intact until the worker has validated the new start.
    const position = this._starting?.position;
    if (this._starting) {
      if (position && position.id !== current.id)
        return this.fail('The Atlas returned a different board.');
      this._starting = undefined;
      this.inspected = undefined;
      if (this.inspection) this.inspection = 'current';
      this.previous = [];
    }
    if (this.route?.length === 0) {
      this.route = undefined;
      this.playing = false;
    }
    const next = this.route?.[0] ?? this._preferred;
    // A paused step ends on the settled board. Only playback or a deliberate
    // preview (including undo) should introduce another piece.
    const selected =
      current.edges.find((edge) => edge.piece === next) ??
      (this.playing ? current.edges[randomIndex(current.edges.length)] : undefined);
    this._preferred = undefined;
    this._motion = 0;
    this.scene = { snapshot, current, selected, position, expansion };
    this.busy = this.moving = false;
    this.schedule();
  }

  private cancelSample() {
    this._sampleRequest?.abort();
    this._sampleRequest = undefined;
    this.sampling = false;
    this.sampleError = '';
    this.failedPosition = undefined;
  }

  private start(from?: 'random' | { current: RecordNode; stack: Block[]; selected?: Edge }) {
    this.cancelSample();
    this.route = undefined;
    const indexed = from === 'random' ? undefined : from;
    this._preferred = indexed?.selected?.piece;
    this._starting = { position: indexed?.current };
    this.request({
      type: 'start',
      token: ++this._token,
      at: typeof from === 'object' ? { state: from.current.state, stack: from.stack } : from,
    });
  }

  restart() {
    this.pause();
    this.start();
  }

  async random() {
    if (!this.canChoosePosition) return;
    const archive = this.archive;
    this.pause();
    this.cancelSample();
    if (!archive) return this.start('random');

    // Choose the position before the bag, so every indexed state has the
    // same probability. A newer request always supersedes a slow page read.
    const controller = new AbortController();
    this._sampleRequest = controller;
    this.sampling = true;
    try {
      const node = await archive.atRank(randomIndex(archive.nodes), controller.signal);
      if (!controller.signal.aborted) this.start({ current: node, stack: initialStack(node) });
    } catch {
      if (!controller.signal.aborted) {
        this._sampleRequest = undefined;
        this.sampling = false;
        this.sampleError = 'Couldn’t load a random position. Try again.';
      }
    }
  }

  inspect(address: Address) {
    if ((!this.archive && address !== 'current') || !this.scene) return;
    this.cancelSample();
    this.pause();
    // Save decoded records only. Back restores the original choice and
    // colors immediately, even when the archive page has been evicted.
    const prior = this.inspection === 'current' ? 'current' : this.inspected;
    if (prior && this.inspection !== address && !this.awaitingPosition)
      this.previous = [...this.previous.slice(1 - INSPECTION_HISTORY), prior];
    if (address === 'current') this.inspected = undefined;
    this.inspection = address;
  }

  /** Show only a successfully decoded record for the current request. */
  display(address: Address, node: RecordNode) {
    if (address === 'current' || this.inspection !== address) return;
    const stack = 'stack' in address ? address.stack : initialStack(node);
    // Archive records are in engine order. Match the order of the player's controls.
    const edges = [...node.edges].sort(
      (a, b) => BAG_ORDER.indexOf(a.piece) - BAG_ORDER.indexOf(b.piece),
    );
    this.inspected = { address, current: { ...node, edges }, stack };
  }

  /** A failed fetch must not strand the player on a pending selection. */
  restorePosition(address: Address) {
    if (address === 'current' || this.inspection !== address) return;
    if (this.previous.length) this.previousPosition();
    else this.inspect('current');
    this.failedPosition = address;
  }

  follow(edge: Edge) {
    this.selectPath([edge], true);
  }

  selectPath(path: readonly Edge[], inspectOnly = this.browsing) {
    const first = path[0];
    const last = path.at(-1);
    const root = (this.inspected ?? this.scene)?.current;
    if (
      !first ||
      !last ||
      !root ||
      first.from !== root.id ||
      this.awaitingPosition ||
      this.busy ||
      this.error
    )
      return;
    if (path.some((edge, i) => i > 0 && edge.from !== path[i - 1]!.to)) return;
    if (!inspectOnly) {
      if (this.moving) return;
      if (path.length === 1) return this.step(first.piece);
      this.pause();
      this.route = undefined;
      this.previous = [];
      this.request({ type: 'draw', token: ++this._token, pieces: path.map((edge) => edge.piece) });
      return;
    }
    const stack = this.inspected?.stack ?? this.scene!.snapshot.stack;
    if (this.inspected) this.inspected = { ...this.inspected, selected: first };
    this.inspect({ state: last.after, stack: path.reduce(settle, stack), lastDraw: last.piece });
  }

  previousPosition() {
    const prior = this.previous.at(-1);
    if (!prior || this.busy) return;
    this.cancelSample();
    this.previous = this.previous.slice(0, -1);
    this.inspected = prior === 'current' ? undefined : prior;
    this.inspection = prior === 'current' ? prior : prior.address;
  }

  inspectPartition(to: number) {
    if (!this.scene) return;
    const from = projectPartition(this.scene.snapshot.state);
    if (from === to) return this.inspect('current');
    if (this.index.status === 'standalone') return this.travel(routeTo(from, to));
    if (this.archive?.groups[to]?.count) this.inspect({ group: to, index: 0 });
  }

  closeInspection() {
    this.cancelSample();
    this.inspection = undefined;
    this.inspected = undefined;
    this.previous = [];
  }

  back() {
    if (this.browsing) return this.previousPosition();
    const scene = this.scene;
    if (!scene?.snapshot.canUndo || this.busy || this.error) return;
    this.pause();
    this.previous = [];
    this.route = undefined;
    this.cancelSample();
    this._preferred = scene.snapshot.lastDraw;
    this.request({ type: 'back', token: ++this._token });
  }

  previewBag(piece?: Piece) {
    // The ghost can stay selected after the pointer leaves. The highlight is transient.
    if (piece) this.preview(piece);
    const selected = (this.inspected ?? this.scene)?.selected;
    this.bagPreview = selected?.piece === piece ? selected : undefined;
  }

  preview(piece: Piece) {
    if (this.awaitingPosition || this.busy) return;
    if (this.browsing) {
      const selected = this.inspected?.current.edges.find((edge) => edge.piece === piece);
      if (this.inspected && selected && selected !== this.inspected.selected)
        this.inspected = { ...this.inspected, selected };
      return;
    }
    const scene = this.scene;
    if (this.playing || this.moving || !scene || scene.selected?.piece === piece) return;
    const selected = scene.current.edges.find((edge) => edge.piece === piece);
    if (selected) {
      this._clock = undefined;
      this._motion = 0;
      this.scene = { ...scene, selected };
    }
  }

  step(piece?: Piece) {
    const scene = this.scene;
    if (!scene || this.awaitingPosition || this.moving || this.busy || this.error) return;

    // Each remaining piece has one edge. Hover changes the preview only.
    const { edges } = (this.inspected ?? scene).current;
    const selected =
      piece === undefined
        ? edges[randomIndex(edges.length)]
        : edges.find((edge) => edge.piece === piece);
    if (!selected) return;
    if (this.browsing) return this.follow(selected);

    this.pause();
    this.sampleError = '';
    this.failedPosition = undefined;
    this.previous = [];
    if (selected === scene.selected && this._clock) {
      this.moving = true;
      this._clock.start();
    } else {
      this._motion = 0;
      this.scene = { ...scene, selected };
      this.advance();
    }
  }

  private travel(path: Piece[]) {
    const scene = this.scene;
    if (!scene || this.busy || this.moving || this.error) return;
    this.pause();
    this.closeInspection();
    this.route = undefined;
    if (!path.length) return;
    if (path.length === 1) return this.step(path[0]);
    this.route = path;
    this.toggle();
  }

  toggle() {
    if (this.error || this.sampling) return;
    if (this.playing) return this.pause();
    this.sampleError = '';
    this.failedPosition = undefined;
    if (this.browsing) {
      if (this.awaitingPosition || !this.inspected || this.busy) return;
      // Commit the exact board and available bag only when Play is pressed.
      // Until then closing the inspector restores the paused game.
      this.playing = true;
      this.start(this.inspected);
      return;
    }
    this.previous = [];
    if (this.route?.[0]) this.preview(this.route[0]);
    else if (this.scene && !this.scene.selected && !this.busy) {
      const { edges } = this.scene.current;
      this.preview(edges[randomIndex(edges.length)]!.piece);
    }
    this.playing = true;
    if (this.moving || this.busy) return;
    if (this._clock) {
      this.moving = true;
      this._clock.start();
    } else this.schedule(PLAY_DELAY);
  }

  pause() {
    this.playing = false;
    if (this.busy) return;
    this._clock?.stop();
    // Freeze the marker and falling piece together. A different choice
    // discards the suspended motion. Repeated pauses must be idempotent.
    if (!this.moving && !this._motion) this._clock = undefined;
    this.moving = false;
  }

  changeSpeed(direction: 1 | -1) {
    const index = SPEEDS.findIndex((rate) => rate === this.speed);
    const next = SPEEDS[index + direction];
    if (!next) return;
    this._clock?.stop();
    this.speed = next;
    if (this.playing || this.moving) this._clock?.start();
  }

  private schedule(wait?: number) {
    if (!this.playing || !this.scene?.selected) return;
    const { selected } = this.scene;
    wait ??= this._first ? FIRST_LOOK : turnTiming(selected, this.reduced ? 1 : this.speed).wait;
    this._first = false;
    this._clock = new Clock(wait, () => this.speed, undefined, this.advance);
    this._clock.start();
  }

  private advance() {
    const edge = this.scene?.selected;
    if (!edge) return;
    const commit = () => {
      // A manually chosen alternative leaves the route.
      this.route = this.route?.[0] === edge.piece ? this.route.slice(1) : undefined;
      this.request({ type: 'draw', token: ++this._token, pieces: [edge.piece] });
    };
    if (this.reduced) return commit();
    this.moving = true;
    const { duration, frame } = turnTiming(edge, this.speed);
    this._clock = new Clock(
      duration,
      () => this.speed,
      (time) => this.paint(frame(time)),
      commit,
    );
    this._clock.start();
  }

  private paint(time: number) {
    this._motion = time;
    const fraction = Math.min(1, time / LAND);
    for (const draw of this._draw) draw(time, fraction);
  }

  listen(draw: (time: number, fraction: number) => void) {
    this._draw.add(draw);
    draw(this._motion, Math.min(1, this._motion / LAND));
    return () => {
      this._draw.delete(draw);
    };
  }

  private visibility() {
    if (document.hidden) this._clock?.stop();
    else if (this.playing || this.moving) this._clock?.start();
  }

  private key(event: KeyboardEvent) {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || event.repeat)
      return;
    if (document.querySelector('[role="dialog"], [role="menu"]')) return;
    if (event.key === 'Escape' && this.inspection) {
      this.closeInspection();
      event.preventDefault();
      return;
    }
    if ((event.target as Element)?.closest?.('input,textarea,select,[contenteditable]')) return;
    const piece = event.key.toUpperCase();
    if (event.key === ' ') {
      if ((event.target as Element)?.closest?.('button,[role="button"],a[href]')) return;
      this.toggle();
    } else if (event.key === 'ArrowLeft') this.back();
    else if (event.key === 'ArrowRight') this.step();
    else if (event.key === '[') this.changeSpeed(-1);
    else if (event.key === ']') this.changeSpeed(1);
    else if (event.key === 'Escape') this.pause();
    else if (BAG_ORDER.includes(piece as Piece)) this.step(piece as Piece);
    else return;
    event.preventDefault();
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
      if (request.signal.aborted) return;
      this.index = { status: 'unavailable' };
    }
  }

  protected new() {
    this.get(() => {
      const media = matchMedia('(prefers-reduced-motion: reduce)');
      const updateMotion = () => {
        this.reduced = media.matches;
        if (this.reduced) {
          this.pause();
          this._clock = undefined;
          this.paint(0);
        }
      };
      updateMotion();
      void this.loadIndex();
      const reconnect = () => {
        if (this.index.status === 'unavailable') void this.loadIndex();
      };
      window.addEventListener('online', reconnect);
      const worker = (this._worker = new AtlasWorker());
      worker.onmessage = this.receive;
      worker.onerror = () => this.fail('The Atlas worker stopped.');
      worker.postMessage({ type: 'load' } satisfies ToWorker);
      this.watch();
      media.addEventListener('change', updateMotion);
      document.addEventListener('visibilitychange', this.visibility);
      window.addEventListener('keydown', this.key);
      return () => {
        window.clearTimeout(this._timeout);
        this._clock?.stop();
        this._indexRequest?.abort();
        window.removeEventListener('online', reconnect);
        this._sampleRequest?.abort();
        worker.terminate();
        media.removeEventListener('change', updateMotion);
        document.removeEventListener('visibilitychange', this.visibility);
        window.removeEventListener('keydown', this.key);
      };
    });
  }
}
