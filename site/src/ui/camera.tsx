import { pointer, select } from 'd3-selection';
import { zoom, zoomIdentity, zoomTransform, type ZoomTransform } from 'd3-zoom';
import { Maximize, Minus, Plus, ScanSearch } from 'lucide-react';
import { get, Model, ref } from '@expressive/mvc';
import { projectPartition } from '../engine/network';
import { Action } from './action';
import { Explorer } from './explorer';
import { Navigation } from './navigation';
import { diagram, networkFrame } from './network-layout';

const MAX_ZOOM = 8;
const INSPECTOR_MAX_ZOOM = 24;
const CAMERA_MS = 125;
const ZOOM_STEP = 1.5;
const LABEL_SCALE = 1.28;
const BOARD_SCALE = 2;

type Mode = 'network' | 'inspector';
type Command = 'fit' | 'in' | 'out' | ZoomTransform;
type Move = (command: Command, smooth?: boolean) => void;

// Touch browsers sometimes redirect a tap to a larger neighboring SVG target.
// Only correct an actual click, leaving drags, pinches and keyboard activation alone.
function preciseTaps(svg: SVGSVGElement) {
  let exact: Element | null = null;
  const target = (el: Element | null) =>
    el?.closest('[data-node], [role="button"], .marker, [data-move]') ?? null;
  function remember(event: PointerEvent) {
    exact = null;
    if (event.pointerType !== 'touch' || !event.isPrimary) return;
    const { clientX: x, clientY: y } = event;
    // Some touch devices truncate both coordinates. Sample the middle of that pixel.
    const offset = Number.isInteger(x) && Number.isInteger(y) ? 0.5 : 0;
    exact = target(document.elementFromPoint(x + offset, y + offset));
  }
  function correct(event: MouseEvent) {
    const hit = exact;
    exact = null;
    if (!hit || !event.detail || !svg.contains(hit) || hit === target(event.target as Element))
      return;
    event.stopPropagation();
    hit.dispatchEvent(new MouseEvent('click', event));
  }
  const controller = new AbortController();
  const options = { capture: true, signal: controller.signal };
  svg.addEventListener('pointerdown', remember, options);
  svg.addEventListener(
    'pointercancel',
    () => {
      exact = null;
    },
    options,
  );
  svg.addEventListener('click', correct, options);
  return () => controller.abort();
}

/** One pan/zoom behavior across both views. The network uses
 * world units, while the interactive board uses viewport pixels. */
export class Camera extends Model {
  game = get(Explorer);
  mode: Mode = 'network';
  zoomed = false;
  detail: 'overview' | 'labels' | 'boards' = 'overview';
  size = { width: 0, height: 0 };
  world = ref<SVGGElement>();
  svg = ref<SVGSVGElement>((element) => this.mount(element));
  private _move?: Move;

  adjust(command: Command, smooth = true) {
    this._move?.(command, smooth);
  }

  // D3 owns the transform until the SVG detaches. A new game position
  // changes the target of a future zoom without resetting the camera.
  private mount(element: SVGSVGElement) {
    const network = this.mode === 'network';
    const unbindTaps = preciseTaps(element);
    const viewport = select(element);
    const surface = select(this.world.current);
    let frame = 0;
    let fit = 1;
    let max = MAX_ZOOM;
    let labelSize = 0;
    let target: ZoomTransform | undefined;
    const cancel = () => {
      cancelAnimationFrame(frame);
      target = undefined;
    };
    const pan = zoom<SVGSVGElement, unknown>()
      .clickDistance(4)
      .on('start', (event) => {
        if (event.sourceEvent) cancel();
      })
      .on('zoom', (event) => {
        if (network) {
          const scale = event.transform.k;
          const close = scale > fit * 1.35;
          this.zoomed = close;
          this.detail =
            !close || scale < LABEL_SCALE ? 'overview' : scale < BOARD_SCALE ? 'labels' : 'boards';
          element.style.setProperty('--map-text', `${Math.min(labelSize, 17 / scale)}px`);
        } else {
          this.detail = event.transform.k >= BOARD_SCALE ? 'boards' : 'overview';
        }
        surface.attr('transform', event.transform.toString());
      })
      .on('end', ({ sourceEvent, transform }) => {
        if (sourceEvent?.type !== 'wheel' || element.closest('[inert]')) return;
        if (!network) {
          if (sourceEvent.deltaY > 0 && transform.k <= fit / ZOOM_STEP)
            this.game.navigation.showNetwork();
          return;
        }
        if (sourceEvent.deltaY >= 0 || transform.k < max) return;
        const [x, y] = transform.invert(pointer(sourceEvent, element));
        const dot = diagram.dots.find((d) => Math.hypot(d.x - x, d.y - y) <= 10);
        const shown = this.game.navigation.displayed;
        if (!dot || !shown) return;
        const { current } = shown;
        const successor = current.edges.find((edge) => projectPartition(edge.after) === dot.id);
        if (this.game.navigation.archive) {
          if (successor) return this.game.follow(successor);
          this.game.inspectPartition(dot.id);
        } else if (projectPartition(current.state) === dot.id) this.game.inspectCurrent();
      });

    viewport.call(pan).on('dblclick.zoom', null);

    const go = (to: ZoomTransform, smooth: boolean) => {
      cancel();
      const from = zoomTransform(element);
      if (!smooth || this.game.reduced || (to.x === from.x && to.y === from.y && to.k === from.k)) {
        viewport.call(pan.transform, to);
        return;
      }
      target = to;
      const start = performance.now();
      const animate = (now: number) => {
        const t = Math.min(1, Math.max(0, (now - start) / CAMERA_MS));
        const q = 1 - (1 - t) ** 3;
        const x = from.x + (to.x - from.x) * q;
        const y = from.y + (to.y - from.y) * q;
        const next = zoomIdentity.translate(x, y).scale(from.k + (to.k - from.k) * q);
        viewport.call(pan.transform, t === 1 ? to : next);
        if (t < 1) frame = requestAnimationFrame(animate);
        else target = undefined;
      };
      frame = requestAnimationFrame(animate);
    };

    let w = 0,
      h = 0;
    let centerY = 0;
    const position: Move = (command, smooth = true) => {
      if (typeof command !== 'string') return go(command, smooth);
      const old = target ?? zoomTransform(element);
      let k = fit;
      let x = network ? 0 : w / 2;
      let y = network ? 0 : h / 2;
      if (command === 'in' || command === 'out') {
        k = Math.max(
          fit / ZOOM_STEP,
          Math.min(max, old.k * (command === 'in' ? ZOOM_STEP : 1 / ZOOM_STEP)),
        );
        if (Math.abs(k - fit) < 1e-5) k = fit;
        if (k > fit) {
          const shown = this.game.navigation.displayed;
          if (network && old.k <= fit && shown) {
            const current = diagram.dots[projectPartition(shown.current.state)]!;
            x = current.x;
            y = current.y;
          } else [x, y] = old.invert([w / 2, h / 2]);
        }
      }
      const cy = k > fit ? h / 2 : centerY;
      go(zoomIdentity.translate(w / 2 - x * k, cy - y * k).scale(k), smooth);
    };
    this._move = position;
    const size = () => {
      const { clientWidth: width, clientHeight: height } = element;
      if (!width || !height || (w === width && h === height)) return;
      w = width;
      h = height;
      // Measure once before first paint, then share each resize with the diagram.
      this.size = { width, height };
      const frame = network ? networkFrame(w, h) : { scale: 1, centerY: h / 2 };
      fit = frame.scale;
      centerY = frame.centerY;
      if (fit <= 0) return;
      if (network) {
        labelSize = Math.min(90, (w <= 646 ? 11 : 13) / fit);
      }
      // Dense spokes need room for a thumbnail even on narrow screens.
      max = network ? Math.max(fit * MAX_ZOOM, BOARD_SCALE * 1.35) : INSPECTOR_MAX_ZOOM;
      pan.scaleExtent([fit / ZOOM_STEP, max]);
      position('fit', false);
    };
    const observer = new ResizeObserver(size);
    observer.observe(element);
    size();
    return () => {
      observer.disconnect();
      unbindTaps();
      cancel();
      viewport.on('.zoom', null);
      this._move = undefined;
    };
  }
}

export function GraphCamera() {
  const { adjust, mode } = Camera.get();
  const { inspectCurrent } = Explorer.get();
  const { scene, showNetwork } = Navigation.get();
  const detail = mode === 'inspector';
  const action = detail ? 'Return to graph' : 'Inspect current board';
  return (
    <div className="camera" role="group" aria-label="Graph camera">
      <Action
        aria-label={action}
        aria-pressed={detail}
        disabled={!scene}
        onClick={detail ? showNetwork : inspectCurrent}
      >
        <ScanSearch />
      </Action>
      <Action aria-label="Zoom out" onClick={() => adjust('out')}>
        <Minus />
      </Action>
      <Action aria-label="Zoom in" onClick={() => adjust('in')}>
        <Plus />
      </Action>
      <Action aria-label="Fit whole graph" onClick={() => adjust('fit')}>
        <Maximize />
      </Action>
    </div>
  );
}
