import { zoomTransform, type ZoomTransform } from 'd3-zoom';
import { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { Vertex } from '../engine/routes';
import { Camera } from './camera';
import { DrawTree } from './draw-tree';
import {
  fit,
  inView,
  tracks,
  transition,
  type Diagram,
  type Tile,
  type Transition,
  type View,
} from './draw-transition';
import { Explorer } from './explorer';
import { Silhouette } from './graphics';
import { mix, ramp } from './motion';
import { Navigation, type Traversal } from './navigation';
import { StateGlyph } from './state-paths';
import { MIN_THUMBNAIL } from './state-rings';
import { PIECE_COLOR } from './tokens';

const MOVE_MS = 320;
const PER_DRAW_MS = 83;
const PLAY_MS = 225;
export const MAX_PLAY_SPEED = 2;

interface Screen extends Diagram {
  choices: SVGGElement;
}

interface Viewpoint extends View {
  transform: ZoomTransform;
  condensed: boolean;
}

interface Departure {
  before: Screen;
  destination: Vertex;
  arrival: Traversal;
  // The last painted instant, measured in play order, is also the start of an immediate undo.
  clock: { time?: number };
  view: Viewpoint;
  restore?: Viewpoint;
  duration: number;
}

function transform(x: number, y: number, zoom: number) {
  return `translate(${x} ${y}) scale(${zoom})`;
}

function glyph(tile: Tile, condensed: boolean) {
  return tile.target ? (
    <StateGlyph target={tile.target} condensed={condensed} />
  ) : (
    <Silhouette placement={tile.via.edge} phase="landing" size={tile.size} />
  );
}

function symbol(tile: Tile, condensed: boolean) {
  const count = tile.target?.paths.length ?? 1;
  if (tile.target && tile.size < MIN_THUMBNAIL && condensed) return count > 1 ? 'join' : 'dot';
  return count > 1 ? 'total' + count : 'landing';
}

/** A retained board never fades out. Only replace its artwork when its scale
 * or available paths change, for instance a shared dot opening into a landing. */
function Retained({
  from,
  to,
  start,
  end,
}: {
  from: Tile;
  to: Tile;
  start: boolean;
  end: boolean;
}) {
  const change = symbol(from, start) !== symbol(to, end);
  return (
    <g
      className="kept"
      data-state={to.via.edge.to}
      data-from={from.via.code}
      data-path={to.via.code}
    >
      <g data-shared={(from.target && from.target.paths.length > 1) || undefined}>
        {glyph(from, start)}
      </g>
      {change && (
        <g
          data-shared={(to.target && to.target.paths.length > 1) || undefined}
          className="next-symbol"
          transform={`scale(${from.size / to.size})`}
        >
          {glyph(to, end)}
        </g>
      )}
    </g>
  );
}

/** Keep the old SVG group only for this handoff. React has already detached it.
 * Its controls and marker definitions belong exclusively to the live graph. */
function release(choices: SVGGElement, host: SVGGElement) {
  choices.setAttribute('class', 'departed');
  choices.querySelector('defs')?.remove();
  for (const item of choices.querySelectorAll('[tabindex]')) {
    item.removeAttribute('tabindex');
    item.removeAttribute('role');
    item.setAttribute('class', 'former-choice');
  }
  // On large unmerged diagrams, compositing hundreds of translucent arrow
  // and board layers independently can cost several frames. All but one
  // choice have the same playback tint, so paint the group in one pass.
  if (choices.hasAttribute('data-playing') && !choices.hasAttribute('data-merged')) {
    const current = choices.querySelector('[aria-current]');
    const others = document.createElementNS(choices.namespaceURI, 'g');
    others.setAttribute('opacity', '0.54');
    others.append(...choices.children);
    choices.append(others);
    if (current) choices.append(current);
  }
  host.replaceChildren(choices);
  return () => host.replaceChildren();
}

/** Draw both directions on one clock. The old choices recede while the new
 * ones open. Shared landings fly above both sets of arrows, never behind them. */
function animate(
  layer: SVGSVGElement,
  graph: SVGSVGElement,
  exit: Departure,
  trip: Transition,
  done: () => void,
) {
  const { before, view, duration, clock } = exit;
  const { back, steps, pivot } = trip;
  const parentView = back ? (exit.restore ?? fit) : view;
  // The live reverse destination already uses the restored camera. Remove
  // that transform once so the parent and its overlay share screen coordinates.
  const local = exit.restore
    ? transform(
        -parentView.x / parentView.zoom,
        -parentView.y / parentView.zoom,
        1 / parentView.zoom,
      )
    : '';
  const childView = back ? view : fit;
  const choices = graph.querySelector<SVGGElement>('.successors')!;
  const parent = back ? choices : before.choices;
  const child = back ? before.choices : choices;
  const root = layer.querySelector<SVGGElement>('.earlier')!;
  const target = layer.querySelector<SVGGElement>('.arrival')!;
  const trail = layer.querySelectorAll<SVGGElement>('.trace');
  const startPoint = inView(pivot, parentView);
  const endPoint = inView(trip.child.layout.root, childView);
  const moving = tracks(trip, parentView, childView);
  const links = layer.querySelector<SVGGElement>('.travel-links')!;
  const lines = links.querySelectorAll<SVGLineElement>('line');
  const departure = layer.querySelector<SVGGElement>('.departure')!;
  const survivors = layer.querySelector<SVGGElement>('.survivors')!;
  const retained = survivors.querySelectorAll<SVGGElement>('.kept');
  const swaps = [...layer.querySelectorAll<SVGGElement>('.next-symbol')].map((next) => ({
    next,
    prior: next.previousElementSibling as SVGGElement,
  }));
  // Hide each stationary landing while its moving copy owns the artwork.
  // Merged choices are keyed by state, separate choices by their exact prefix.
  const hide = (group: SVGGElement, tiles: Tile[]) => {
    const items = new Map<string, SVGGElement>();
    for (const item of group.querySelectorAll<SVGGElement>('[data-path]'))
      items.set(group.dataset.merged ? item.dataset.target! : item.dataset.path!, item);
    return tiles.map((tile) => {
      const item = items.get(tile.target ? tile.via.edge.to : tile.via.code)!;
      item.setAttribute('data-in-transit', '');
      return item.hasAttribute('aria-current');
    });
  };
  const [selected] = hide(parent, [pivot, ...moving.map((m) => m.from)]);
  const current = hide(
    child,
    moving.map((m) => m.to),
  ).indexOf(true);
  departure.toggleAttribute('data-current', !!selected);
  const oldFade = parent.hasAttribute('data-playing');
  const newFade = child.hasAttribute('data-playing');
  const traceTime = (steps.length - 1) * PER_DRAW_MS;
  const total = duration + traceTime;
  const start = performance.now();
  const initial = clock.time ?? (back ? total : 0);
  let frame = 0;
  const draw = (now: number) => {
    const elapsed = Math.max(0, now - start);
    const time = initial + (back ? -elapsed : elapsed);
    clock.time = time;
    const t = (time - traceTime) / duration;
    const move = ramp(t, 0.055, 0.87);
    const x = mix(startPoint.x, endPoint.x, move);
    const y = mix(startPoint.y, endPoint.y, move);
    const size = mix(startPoint.size, endPoint.size, ramp(t, 0.055, 0.78));
    const zoom = mix(parentView.zoom, childView.zoom, move);
    const parentPose = transform(x - pivot.x * zoom, y - pivot.y * zoom, zoom);
    parent.setAttribute('transform', local + parentPose);
    root.setAttribute('transform', parentPose);
    parent.style.opacity = root.style.opacity = String(
      1 - ramp(t, 0.055, moving.length ? 0.55 : 0.64),
    );
    trail.forEach((mark, i) => {
      const step = time / PER_DRAW_MS - i;
      mark.style.strokeDashoffset = String(-ramp(step));
      mark.style.opacity = String(ramp(step, 0, 0.2) * (1 - ramp(step, 0.8, 1)));
    });
    target.setAttribute('transform', transform(x, y, size / trip.child.layout.root.size));
    child.style.opacity = String(ramp(t, moving.length ? 0.33 : 0.16, 0.94));
    child.setAttribute(
      'transform',
      transform(x, y, childView.zoom * mix(0.75, 1, ramp(t, 0.16, 0.93))),
    );
    // Preserve the dimmed playback palette at either end, then bring the
    // surviving boards up to full contrast as the rest of the ring recedes.
    const lighting = ramp(t, 0.06, 0.32) - ramp(t, 0.66, 0.9);
    if (oldFade || newFade) {
      const dim = t < 0.5 ? oldFade : newFade;
      survivors.style.setProperty('--fade', dim ? `${mix(54, 100, lighting)}%` : '100%');
      if (current >= 0) retained[current]!.toggleAttribute('data-current', t >= 0.5);
    }
    const positions = moving.map((track, i) => {
      const spot = track.at(move);
      retained[i]!.setAttribute(
        'transform',
        transform(spot.x, spot.y, spot.size / track.from.size),
      );
      return spot;
    });
    // Bridge the two sets of arrows while their endpoints are in flight.
    const strength = ramp(t, 0.08, 0.39) * (1 - ramp(t, 0.48, 0.79));
    links.style.opacity = String(strength);
    if (strength)
      trip.links.forEach(({ from, to }, i) => {
        const a = from === undefined ? { x, y } : positions[from]!;
        const b = positions[to]!;
        const line = lines[i]!;
        line.setAttribute('x1', String(a.x));
        line.setAttribute('y1', String(a.y));
        line.setAttribute('x2', String(b.x));
        line.setAttribute('y2', String(b.y));
      });
    // Keep one opaque drawing beneath the other throughout a change in detail.
    // Retire the entire old glyph, including any dot or path count outside the board.
    const appear = String(ramp(t, 0.18, 0.46));
    const retire = String(1 - ramp(t, 0.46, 0.57));
    for (const { prior, next } of swaps) {
      prior.style.opacity = retire;
      next.style.opacity = appear;
    }
    if (back ? time > 0 : time < total) frame = requestAnimationFrame(draw);
    else done();
  };
  draw(start);
  return () => {
    cancelAnimationFrame(frame);
    for (const node of choices.querySelectorAll('[data-in-transit]'))
      node.removeAttribute('data-in-transit');
    choices.style.removeProperty('opacity');
    choices.removeAttribute('transform');
  };
}

function Passage({ exit, trip, done }: { exit: Departure; trip?: Transition; done: () => void }) {
  const {
    svg,
    size: { width, height },
  } = Camera.get();
  const layer = useRef<SVGSVGElement>(null);
  const released = useRef<SVGGElement>(null);
  const { before, view, restore } = exit;
  useLayoutEffect(() => {
    const graph = svg.current!;
    const controller = new AbortController();
    const detach = release(before.choices, released.current!);
    const interrupt = (event: Event) => {
      // Let a confirmed Back take over at the current frame, even if the
      // button is pressed while the forward motion is still running.
      if (event instanceof KeyboardEvent && event.key === 'ArrowLeft') return;
      if (event.target instanceof Element && event.target.closest('[data-undo]')) return;
      done();
    };
    for (const event of ['pointerdown', 'wheel', 'keydown', 'resize', 'visibilitychange'])
      window.addEventListener(event, interrupt, { signal: controller.signal, capture: true });
    graph.dataset.arriving = exit.arrival.draws.join('');
    return () => {
      controller.abort();
      detach();
      delete graph.dataset.arriving;
    };
  }, [exit, before, svg, done]);
  useLayoutEffect(() => {
    const graph = svg.current!;
    if (trip) return animate(layer.current!, graph, exit, trip, done);
    // An indexed return can precede its depth expansion. Do not flash a partial diagram.
    const choices = graph.querySelector<SVGGElement>('.successors')!;
    choices.style.opacity = '0';
    return () => choices.style.removeProperty('opacity');
  }, [exit, trip, svg, done]);
  const parent = trip?.parent ?? before;
  const parentSmall = trip?.back ? (restore?.condensed ?? true) : view.condensed;
  const childSmall = trip?.back ? view.condensed : true;
  return (
    <svg
      className="draw-motion"
      ref={layer}
      aria-hidden="true"
      data-direction={exit.arrival.direction}
      data-order={exit.arrival.draws.join('')}
      data-to={trip && (trip.back ? trip.parent : trip.child).root.id}
    >
      <g transform={`translate(${width / 2} ${height / 2})`}>
        <g
          ref={released}
          className="released"
          transform={trip ? undefined : transform(view.x, view.y, view.zoom)}
        />
        <g className="earlier" transform={trip ? undefined : transform(view.x, view.y, view.zoom)}>
          {trip?.steps.map(({ edge, d }) => (
            <g key={edge.to} data-via={edge.piece} data-target={edge.to}>
              {trip.steps.length > 1 && (
                <g className="trace" fill="none" strokeLinecap="round" strokeDasharray=".001 2">
                  <path d={d} pathLength="1" stroke="var(--paper)" strokeWidth="10" />
                  <path d={d} pathLength="1" stroke="var(--live)" strokeWidth="6" />
                </g>
              )}
            </g>
          ))}
          <Silhouette board={parent.root.state.board} size={parent.layout.root.size} />
        </g>
        <g className="travel-links">
          {trip?.links.map(({ from, to, piece }) => (
            <line
              key={`${from}-${to}`}
              stroke={PIECE_COLOR[piece]}
              strokeWidth={from === undefined ? 2.3 : 1.25}
            />
          ))}
        </g>
        <g className="survivors">
          {trip?.kept.map(({ from, to }) => (
            <Retained
              key={from.via.code}
              from={from}
              to={to}
              start={parentSmall}
              end={childSmall}
            />
          ))}
        </g>
        {trip && (
          <g className="arrival" data-state={trip.child.root.id}>
            <g
              className="departure"
              data-shared={(!!trip.pivot.target && trip.pivot.target.paths.length > 1) || undefined}
              transform={`scale(${trip.child.layout.root.size / trip.pivot.size})`}
            >
              {glyph(trip.pivot, parentSmall)}
            </g>
            <g className="next-symbol">
              <Silhouette board={trip.child.root.state.board} size={trip.child.layout.root.size} />
            </g>
          </g>
        )}
      </g>
    </svg>
  );
}

/** Only a confirmed draw or its undo can start a traversal. No animation
 * commits a move, reads a graph page, or changes the depth of the inspector. */
export function DrawMotion() {
  const { layout, rings, expansion } = DrawTree.get();
  const { playing, speed, reduced, drawDepth, mergePaths, error } = Explorer.get();
  const { displayed, arrival } = Navigation.get();
  const { svg, size, adjust, is: camera } = Camera.get();
  const current = displayed!.current;
  const previous = useRef<Screen | null>(null);
  const [exit, setExit] = useState<Departure>();
  const finish = useCallback(() => setExit(undefined), []);
  useLayoutEffect(() => {
    const graph = svg.current;
    if (!graph) return;
    const before = previous.current;
    const choices = graph.querySelector<SVGGElement>('.successors');
    previous.current = choices ? { layout, rings, root: current, choices } : null;
    if (!before || before.root === current) return;
    setExit(undefined);
    if (!arrival || !choices || choices === before.choices || (playing && speed > MAX_PLAY_SPEED))
      return;
    const from = zoomTransform(graph);
    const view = {
      transform: from,
      condensed: camera.detail !== 'boards',
      x: from.x + ((from.k - 1) * size.width) / 2,
      y: from.y + ((from.k - 1) * size.height) / 2,
      zoom: from.k,
    };
    if (from.k !== 1 || view.x || view.y) {
      if (playing) return;
      adjust('fit', false);
    }
    if (reduced || document.hidden || arrival.draws.length > drawDepth) return;
    const reversing =
      exit?.arrival.direction === 'forward' &&
      arrival.direction === 'back' &&
      exit.before.root.id === current.id &&
      exit.arrival.draws.join('') === arrival.draws.join('');
    const restore = reversing ? exit.view : undefined;
    if (restore && (restore.zoom !== 1 || restore.x || restore.y)) adjust(restore.transform, false);
    // Back before the first frame cancels the pending trip. The user has
    // only seen the parent, so there is no child diagram to animate away.
    if (reversing && exit.clock.time === undefined) return;
    const time = reversing ? exit.clock.time : undefined;
    const duration = reversing ? exit.duration : playing ? PLAY_MS / Math.max(1, speed) : MOVE_MS;
    setExit({ before, destination: current, arrival, view, restore, duration, clock: { time } });
  }, [
    current,
    layout,
    rings,
    arrival,
    reduced,
    size,
    svg,
    adjust,
    playing,
    speed,
    camera,
    drawDepth,
    exit,
  ]);
  useLayoutEffect(() => finish(), [drawDepth, mergePaths, reduced, size, error, finish]);
  const pending = drawDepth > 1 && !expansion;
  const trip = useMemo(() => {
    if (exit?.destination !== current || pending) return;
    const plan = transition(exit.before, { layout, rings, root: current }, exit.arrival);
    if (!plan) return;
    const origin = inView(plan.back ? plan.child.layout.root : plan.pivot, exit.view);
    if (Math.abs(origin.x) <= size.width / 2 && Math.abs(origin.y) <= size.height / 2) return plan;
  }, [current, exit, layout, pending, rings, size]);
  useLayoutEffect(() => {
    if (exit?.destination === current && !pending && !trip) finish();
  }, [current, exit, pending, trip, finish]);
  return exit?.destination === current && (trip || pending) ? (
    <Passage exit={exit} trip={trip} done={finish} />
  ) : null;
}
