import { get, Model } from '@expressive/mvc';
import type { Expansion } from '../engine/protocol';
import type { Edge, Vertex } from '../engine/routes';
import { Camera } from './camera';
import { drawLayout, type Branch } from './draw-layout';
import { anticipate, Inspection } from './inspection';

const EMPTY = new Map<string, Edge[]>();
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
  focusPath = '';
  private result?: Expansion & { root: Vertex };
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
    if (this.result?.root === visible && this.result.depth === drawDepth) return this.result;
  }

  get layout() {
    const {
      visible,
      game: { drawDepth },
    } = this.inspector;
    const { width, height } = this.camera.size;
    return drawLayout(visible, this.expansion?.replies ?? EMPTY, drawDepth, width, height);
  }

  get disabled() {
    const {
      busy,
      moving,
      navigation: { awaitingPosition },
    } = this.inspector.game;
    return busy || moving || awaitingPosition;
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
      !this.disabled &&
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
    if (this.active) return this.active;
    const {
      next,
      game: {
        bagPreview,
        navigation: { displayed },
      },
    } = this.inspector;
    if (bagPreview && !next && !this.disabled && bagPreview === displayed?.selected)
      return this.layout.branches.find((b) => b.edge === bagPreview);
  }

  // Moving within one landing updates only the floating preview's position.
  trace(branch?: Branch, anchor?: Anchor) {
    this._cursor = anchor;
    if (anchor && this._popup) placePreview(this._popup, anchor);
    this.hover = branch;
  }

  attach(popup: HTMLDivElement | null) {
    this._popup = popup ?? undefined;
    if (popup && this._cursor) placePreview(popup, this._cursor);
  }

  protected new() {
    this.get(
      ({
        expansion,
        inspector: {
          visible,
          game: {
            drawDepth: depth,
            expand,
            busy,
            navigation: { awaitingPosition },
          },
        },
      }) => {
        if (depth === 1 || awaitingPosition || busy || expansion) return;
        return expand(visible, depth, (replies) => {
          this.result = { root: visible, depth, replies };
        });
      },
    );
    this.get(({ aimed, preview, inspector: { previews } }) =>
      anticipate(previews, (aimed ?? preview)?.edge.after),
    );
  }
}
