import { def, Model } from '@expressive/mvc';
import { stateId } from '../engine/state-id';
import type { RecordNode } from '../engine/archive';
import { projectPartition, routeTo } from '../engine/network';
import { BAG_ORDER, type Piece } from '../engine/pieces';
import type { FromWorker, PlayCommand, ToWorker } from '../engine/protocol';
import { randomIndex } from '../engine/random';
import type { DrawDepth, Edge, Vertex } from '../engine/routes';
import AtlasWorker from '../engine/worker.ts?worker&inline';
import { Clock } from './clock';
import { Navigation, type Traversal, type Visit } from './navigation';
import { LAND, turnTiming } from './timeline';

export const SPEEDS = [0.25, 0.5, 1, 2, 4, 8] as const;
// Four pieces remain. Their 24 three-draw orders converge on four boards.
const OPENING: readonly Piece[] = ['I', 'S', 'J'];
const PLAY_DELAY = 120;
const STALL_MS = 30_000;

/** Playback owns the worker and clock. Navigation owns the board the viewer sees. */
export class Explorer extends Model {
  navigation = new Navigation();
  error = '';
  speed = 1;
  drawDepth: DrawDepth = 3;
  mergePaths = true;
  bagPreview?: Edge;
  playing = false;
  moving = false;
  busy = true;
  reduced = false;
  // Only the standalone viewer travels to a group by playing legal draws.
  route?: readonly Piece[];

  private _worker?: Worker;
  private _token = 0;
  private _expansion = 0;
  private _onBranches?: (replies?: Map<string, Edge[]>) => void;
  private _starting?: { position?: RecordNode; replacing?: Visit; preferred?: Piece };
  private _traversal?: Traversal;
  private _clock?: Clock;
  private _timeout?: number;
  private _motion = 0;
  private _draw = new Set<(time: number, fraction: number) => void>();

  // Commands can run twice before Expressive flushes a render. Read the live
  // flags on every access, just like Navigation.awaitingPosition.
  readonly canDraw = def<boolean>(() => ({
    get(model) {
      const { navigation, busy, moving, error } = model as Explorer;
      return !!navigation.displayed && !navigation.awaitingPosition && !busy && !moving && !error;
    },
    set: false,
  }));

  private request(command: PlayCommand) {
    this.navigation.cancel();
    this._clock?.stop();
    this._clock = undefined;
    this.busy = true;
    const undo = command.type === 'back' && this.navigation.scene?.lastDraw;
    this._traversal =
      command.type === 'draw'
        ? { direction: 'forward', draws: command.pieces }
        : undo
          ? { direction: 'back', draws: [undo] }
          : undefined;
    const depth = this.navigation.interactive ? this.drawDepth : 1;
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
    this.busy = false;
    this.pause();
    this.navigation.cancel();
    this.error = message;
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
        this.request({ type: 'start', token: ++this._token, at: { draws: OPENING } });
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
    const { position, replacing, preferred } = this._starting ?? {};
    if (position && position.id !== current.id)
      return this.fail('The Atlas returned a different board.');
    this._starting = undefined;
    if (this.route?.length === 0) {
      this.route = undefined;
      this.playing = false;
    }
    const arrival = this._traversal;
    this._traversal = undefined;
    const next = this.route?.[0] ?? (arrival?.direction === 'back' ? arrival.draws[0] : preferred);
    // A paused step ends on the settled board. Only playback or a deliberate
    // preview (including undo) should introduce another piece.
    const selected =
      current.edges.find((edge) => edge.piece === next) ??
      (this.playing ? current.edges[randomIndex(current.edges.length)] : undefined);
    this._motion = 0;
    const { stack, canUndo, lastDraw } = snapshot;
    this.navigation.install(
      { source: 'live', current, stack, selected, lastDraw, canUndo, expansion },
      position?.index,
      replacing,
      arrival,
    );
    this.busy = this.moving = false;
    this.schedule();
  }

  private start(from?: 'random' | Visit) {
    this.route = undefined;
    const indexed = from === 'random' ? undefined : from;
    const { displayed } = this.navigation;
    this._starting = {
      position: indexed?.current,
      preferred: indexed?.selected?.piece,
      replacing: displayed?.source === 'index' ? displayed : undefined,
    };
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
    const { navigation } = this;
    if (!navigation.canChoosePosition) return;
    this.pause();
    if (!navigation.archive) return this.start('random');
    const chosen = await navigation.random();
    if (chosen) this.start(chosen);
  }

  inspectCurrent() {
    this.pause();
    this.navigation.showInteractive();
  }

  follow(edge: Edge) {
    this.selectPath([edge], true);
  }

  selectPath(path: readonly Edge[], inspectOnly = this.navigation.browsing) {
    const { navigation } = this;
    if (inspectOnly) {
      // Inspecting a successor may pause an in-flight piece without playing it.
      if (!navigation.archive || navigation.awaitingPosition || this.busy || this.error) return;
      const opening = navigation.follow(path, true);
      if (opening) this.pause();
      return;
    }
    if (!this.canDraw || !navigation.accepts(path)) return;
    if (path.length === 1) return this.step(path[0]!.piece);
    this.pause();
    this.route = undefined;
    this.request({ type: 'draw', token: ++this._token, pieces: path.map((edge) => edge.piece) });
  }

  inspectPartition(to: number) {
    const { displayed, index, archive, inspect } = this.navigation;
    if (!displayed) return;
    const from = projectPartition(displayed.current.state);
    if (from === to) return this.inspectCurrent();
    if (index.status === 'standalone') return this.travel(routeTo(from, to));
    if (archive?.groups[to]?.count) {
      this.pause();
      void inspect({ group: to, index: 0 });
    }
  }

  back() {
    const { navigation } = this;
    if (this.busy || this.error || !navigation.canBack) return;
    if (navigation.browsing) return navigation.back();
    this.pause();
    this.route = undefined;
    this.request({ type: 'back', token: ++this._token });
  }

  previewBag(piece?: Piece) {
    // The ghost can stay selected after the pointer leaves. The highlight is transient.
    if (piece) this.preview(piece);
    const selected = this.navigation.displayed?.selected;
    this.bagPreview = selected?.piece === piece ? selected : undefined;
  }

  preview(piece: Piece) {
    const { displayed, browsing, select } = this.navigation;
    if (!this.canDraw || this.playing) return;
    if (!displayed || displayed.selected?.piece === piece) return;
    const selected = displayed.current.edges.find((edge) => edge.piece === piece);
    if (!selected) return;
    if (!browsing) {
      this._clock = undefined;
      this._motion = 0;
    }
    select(selected);
  }

  step(piece?: Piece) {
    const { displayed, browsing, select } = this.navigation;
    if (!displayed || !this.canDraw) return;

    // Each remaining piece has one edge. Hover changes the preview only.
    const { edges } = displayed.current;
    const selected =
      piece === undefined
        ? edges[randomIndex(edges.length)]
        : edges.find((edge) => edge.piece === piece);
    if (!selected) return;
    if (browsing) return void this.navigation.follow([selected]);

    this.pause();
    this.navigation.cancel();
    if (selected === displayed.selected && this._clock) {
      this.moving = true;
      this._clock.start();
    } else {
      this._motion = 0;
      select(selected);
      this.advance();
    }
  }

  private travel(path: Piece[]) {
    const scene = this.navigation.scene;
    if (!scene || !this.canDraw) return;
    this.pause();
    this.navigation.close();
    this.route = undefined;
    if (!path.length) return;
    if (path.length === 1) return this.step(path[0]);
    this.route = path;
    this.toggle();
  }

  toggle() {
    const { awaitingPosition, displayed, cancel } = this.navigation;
    if (this.error || awaitingPosition) return;
    if (this.playing) return this.pause();
    if (displayed?.source === 'index') {
      if (this.busy) return;
      this.playing = true;
      this.start(displayed);
      return;
    }
    cancel();
    if (this.route?.[0]) this.preview(this.route[0]);
    else if (displayed && !displayed.selected && !this.busy) {
      const { edges } = displayed.current;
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
    if (!this.playing || !this.navigation.scene?.selected) return;
    const { selected } = this.navigation.scene;
    wait ??= turnTiming(selected, this.reduced ? 1 : this.speed).wait;
    this._clock = new Clock(wait, () => this.speed, undefined, this.advance);
    this._clock.start();
  }

  private advance() {
    const edge = this.navigation.scene?.selected;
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
    if (event.key === 'Escape' && (this.navigation.interactive || this.navigation.browsing)) {
      this.navigation.close();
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
      void this.navigation.loadIndex();
      const reconnect = () => {
        if (this.navigation.index.status === 'unavailable') void this.navigation.loadIndex();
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
        window.removeEventListener('online', reconnect);
        worker.terminate();
        media.removeEventListener('change', updateMotion);
        document.removeEventListener('visibilitychange', this.visibility);
        window.removeEventListener('keydown', this.key);
      };
    });
  }
}
