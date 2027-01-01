import { get, Model } from '@expressive/mvc';
import type { Expansion } from '../engine/protocol';
import type { Vertex } from '../engine/routes';
import { Camera } from './camera';
import { drawLayout, type Branch } from './draw-layout';
import { anticipate, Inspection } from './inspection';
import { stateRings, type Destination, type DrawLink } from './state-rings';

const CURSOR_GAP = 16;
const SCREEN_MARGIN = 6;
type Anchor = { x: number; y: number; box: DOMRect };

function placePreview(popup: HTMLDivElement, { x, y, box }: Anchor) {
  const { offsetWidth: width, offsetHeight: height } = popup;
  const overBoard = x >= box.left && x <= box.right && y >= box.top && y <= box.bottom;
  const right = Math.max(x + CURSOR_GAP, overBoard ? box.right + SCREEN_MARGIN : 0);
  const opposite =
    Math.min(x - CURSOR_GAP, overBoard ? box.left - SCREEN_MARGIN : innerWidth) - width;
  const limit = innerWidth - width - SCREEN_MARGIN;
  // Prefer keeping the board clear, then prioritize the cursor on tight screens.
  let left = right <= limit ? right : opposite;
  if (left < SCREEN_MARGIN)
    left = x + CURSOR_GAP <= limit ? x + CURSOR_GAP : x - CURSOR_GAP - width;
  const top = Math.min(y - height / 2, innerHeight - height - SCREEN_MARGIN);
  popup.style.transform = `translate(${Math.max(SCREEN_MARGIN, left)}px,${Math.max(SCREEN_MARGIN, top)}px)`;
}

/** A worker expansion belongs to one board and one depth. The layout stays
 * cached when the user moves between branches or the selection changes. */
export class DrawTree extends Model {
  inspector = get(Inspection);
  camera = get(Camera);
  hover?: Branch;
  private incoming?: DrawLink;
  focusPath = '';
  private pinned?: { target: Destination; anchor: SVGGElement; preferred?: Branch };
  compare?: Branch;
  // Retain just the last two expansions. An immediate Back can reverse the
  // current frame without redrawing a partial diagram or waiting on the worker.
  private results: (Expansion & { root: Vertex })[] = [];
  private _cursor?: Anchor;
  private _popup?: HTMLDivElement;

  get expansion() {
    const {
      visible,
      game: {
        drawDepth,
        navigation: { scene },
      },
    } = this.inspector;
    if (scene?.current === visible && scene.expansion?.depth === drawDepth) return scene.expansion;
    return this.results.find((item) => item.root === visible && item.depth === drawDepth);
  }

  get layout() {
    const {
      visible,
      game: { drawDepth },
    } = this.inspector;
    const { width, height } = this.camera.size;
    return drawLayout(visible, this.expansion?.replies, drawDepth, width, height);
  }

  get rings() {
    const { mergePaths, drawDepth } = this.inspector.game;
    if (mergePaths && drawDepth > 1 && this.camera.size.width && this.camera.size.height)
      return stateRings(this.layout);
  }

  // A picker only belongs to the displayed expansion. Neither a late reply
  // nor a change of board, depth or geometry can reuse an old target.
  get picker() {
    const { pinned, rings } = this;
    if (pinned && rings?.nodes.includes(pinned.target) && this.inspector.game.canDraw)
      return pinned;
  }

  choose(target: Destination, anchor: SVGGElement, preferred?: Branch) {
    const game = this.inspector.game;
    if (!game.canDraw) return;
    if (target.paths.length === 1) return game.selectPath(target.paths[0]!.path);
    game.pause();
    this.trace();
    this.pinned = { target, anchor, preferred };
    this.compare = undefined;
  }

  dismiss() {
    this.pinned = undefined;
    this.compare = undefined;
  }

  /** When depth shrinks, keep the nearest visible draw in the same path. */
  get tabStop() {
    const { branches } = this.layout;
    for (let code = this.focusPath; code; code = code.slice(0, -1)) {
      const match = branches.find((branch) => branch.code === code);
      if (match) return match;
    }
    return branches[0];
  }

  get aimed() {
    if (
      !this.picker &&
      this.inspector.game.canDraw &&
      !this.inspector.next &&
      this.hover &&
      this.layout.branches.includes(this.hover)
    )
      return this.hover;
  }

  get active() {
    if (this.inspector.game.drawDepth > 1) return this.aimed;
  }

  get preview() {
    if (this.picker) return this.compare ?? this.picker.target.paths[0];
    if (this.active) return this.active;
    const {
      next,
      game: {
        bagPreview,
        canDraw,
        navigation: { displayed },
      },
    } = this.inspector;
    if (bagPreview && !next && canDraw && bagPreview === displayed?.selected)
      return this.layout.branches.find((b) => b.edge === bagPreview);
  }

  /** A shared endpoint has no privileged history. A curve narrows the
   * highlight to one incoming move and a picker row to one draw order. */
  get routes() {
    const focus = this.aimed ?? this.preview;
    if (!focus) return [];
    if (this.picker && this.compare) return [this.compare];
    if (this.incoming?.via === focus)
      return this.incoming.target.paths.filter((p) => p.edge === focus.edge);
    return this.rings?.byId.get(focus.edge.to)?.paths ?? [focus];
  }

  // Moving within one landing updates only the floating preview's position.
  trace(branch?: Branch, anchor?: Anchor, incoming?: DrawLink) {
    this.incoming = incoming;
    this._cursor = anchor;
    if (anchor && this._popup) placePreview(this._popup, anchor);
    this.hover = branch;
  }

  // Hovering one incoming move can specify the last landing even when
  // multiple histories share that move. Opening a state always offers all paths.
  traceMove(link: DrawLink, x: number, y: number) {
    const { game } = this.inspector;
    if (!game.canDraw || game.playing) return;
    this.trace(link.via, { x, y, box: new DOMRect(x, y) }, link);
    const piece = link.via.path[0]!.piece;
    if (link.parent.paths.every((p) => p.code[0] === piece)) game.preview(piece);
  }

  attach(popup: HTMLDivElement | null) {
    this._popup = popup ?? undefined;
    if (popup && this._cursor) placePreview(popup, this._cursor);
  }

  protected new() {
    this.get(({ picker }) => {
      if (this.pinned && !picker) this.dismiss();
    });
    this.get(
      ({
        expansion,
        inspector: {
          visible,
          game: {
            drawDepth: depth,
            expand,
            busy,
            error,
            navigation: { awaitingPosition },
          },
        },
      }) => {
        if (depth === 1 || awaitingPosition || busy || error) return;
        if (expansion) {
          // After Back a different child must still be able to return here.
          if (expansion === this.results[1]) this.results = [...this.results].reverse();
          return;
        }
        return expand(visible, depth, (replies) => {
          this.results = [{ root: visible, depth, replies }, ...this.results.slice(0, 1)];
        });
      },
    );
    this.get(({ aimed, preview, inspector: { previews } }) =>
      anticipate(previews, (aimed ?? preview)?.edge.after),
    );
  }
}
