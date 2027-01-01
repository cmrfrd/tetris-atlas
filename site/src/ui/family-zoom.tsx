import { useLayoutEffect, useRef } from 'react';
import { arrow } from './arrows';
import { Camera } from './camera';
import { Explorer } from './explorer';
import { mix, ramp } from './motion';
import { Navigation } from './navigation';
import { diagram, TIP_INSET, type Link } from './network-layout';
import { PIECE_COLOR } from './tokens';
import { NetworkFocus } from './network-focus';
import { openFan, straighten } from './zoom-geometry';

const ZOOM_MS = 360;
const MAGNIFICATION = 2.35;
const SVG = 'http://www.w3.org/2000/svg';

interface Frame {
  picture: SVGSVGElement;
  box: DOMRect;
}

function add<K extends keyof SVGElementTagNameMap>(parent: SVGElement, tag: K) {
  const child = document.createElementNS(SVG, tag);
  parent.append(child);
  return child;
}

/** A silhouette is centered at its parent's origin, including its clear bands.
 * Read the original artwork just once, before anything starts moving. */
function board(group: SVGGElement, box: DOMRect) {
  const matrix = group.getScreenCTM()!;
  const picture = group.querySelector('.cutout')!.parentElement!.cloneNode(true);
  return { x: matrix.e - box.x, y: matrix.f - box.y, scale: matrix.a, picture };
}

function spoke(svg: SVGSVGElement, link: Link, box: DOMRect) {
  const choice = svg.querySelector<SVGGElement>(`.choice[data-path="${link.piece}"]`)!;
  const axis = choice.querySelector<SVGPathElement>('.axis')!;
  const matrix = axis.getScreenCTM()!;
  const badge = choice.querySelector<SVGGElement>('.badge')!;
  const target = choice.querySelector<SVGGElement>('.landing')!;
  return {
    link,
    badge: badge.cloneNode(true) as SVGGElement,
    dest: board(target, box),
    start: axis.getPointAtLength(0).x,
    end: axis.getPointAtLength(axis.getTotalLength()).x,
    unit: Math.hypot(matrix.a, matrix.b),
    selected: choice.dataset.selected !== undefined,
  };
}

/** Keep the map's current level of detail. A zoomed-in thumbnail already
 * shows the settled successor. The inspector reveals its pre-clear landing. */
function tile(
  layer: SVGGElement,
  map: SVGSVGElement,
  scale: number,
  target: ReturnType<typeof board>,
  draw?: Link,
) {
  const node = add(layer, 'g');
  node.style.color = draw ? 'var(--silhouette)' : 'var(--live)';
  const symbol = add(node, 'g');
  symbol.setAttribute('transform', `scale(${scale})`);
  if (draw) {
    const choice = map.querySelector(`.outgoing [data-piece="${draw.piece}"] .endpoint`)!;
    const copy = choice.cloneNode(true) as SVGGElement;
    copy.removeAttribute('transform');
    symbol.append(copy);
  } else {
    symbol.setAttribute('class', 'zoom-pin');
    for (const dot of map.querySelectorAll('.marker circle')) symbol.append(dot.cloneNode(true));
  }
  const art = add(node, 'g');
  art.append(target.picture);
  return (x: number, y: number, t: number) => {
    const opacity = ramp(t, 0.24, 0.62);
    node.setAttribute('transform', `translate(${x} ${y})`);
    symbol.style.opacity = String(1 - opacity);
    art.setAttribute('transform', `scale(${target.scale * t})`);
    art.style.opacity = String(opacity);
  };
}

/** Animate the actual root and its immediate draws. The large network and
 * later rings each stay on their own layer. No archive or playback work here. */
function transition(
  layer: SVGSVGElement,
  world: SVGGElement,
  links: NetworkFocus['links'],
  frame: Frame,
  entering: boolean,
  lifetime: AbortController,
) {
  const host = layer.parentElement!;
  const box = host.getBoundingClientRect();
  const map = world.ownerSVGElement!;
  const matrix = world.getScreenCTM()!;
  const from = (id: number) => {
    const p = diagram.dots[id]!;
    return { x: matrix.a * p.x + matrix.e - box.x, y: matrix.d * p.y + matrix.f - box.y };
  };
  const { picture } = frame;
  const group = Number(picture.dataset.group);
  const at = from(group);
  if (at.x < 0 || at.y < 0 || at.x > box.width || at.y > box.height) return;
  if (!entering) {
    // React has already released this diagram, its controls and its reads.
    // Briefly reuse the drawing for the outer rings instead of cloning 259 boards.
    const ghost = add(layer, 'g');
    picture.querySelector('[tabindex="0"]')?.setAttribute('tabindex', '-1');
    ghost.setAttribute('transform', `translate(${frame.box.x - box.x} ${frame.box.y - box.y})`);
    picture.setAttribute('inert', '');
    picture.style.width = frame.box.width + 'px';
    picture.style.height = frame.box.height + 'px';
    ghost.append(picture);
  }
  const origin = board(picture.querySelector('.center-board')!, box);
  const rays = diagram.outgoing[group]!.map((link) => spoke(picture, link, box));
  if (!entering) {
    // The exiting diagram contributes only the outer rings.
    if (picture.dataset.depth === '1') picture.remove();
    else {
      for (const node of picture.querySelectorAll('.center-board, .choice[data-direct]'))
        node.remove();
    }
  }
  const arrows = add(layer, 'g');
  const labels = add(layer, 'g');
  labels.setAttribute('class', 'zoom-labels');
  const boards = add(layer, 'g');
  const draw = openFan(from, origin, rays).map(({ spoke, source, target, turn }) => {
    const { link, unit, start, end, dest, badge, selected } = spoke;
    const path = add(arrows, 'path');
    path.setAttribute('fill', PIECE_COLOR[link.piece]);
    path.setAttribute('class', 'arrow');
    path.dataset.draw = link.piece;
    path.dataset.to = String(link.to);
    labels.append(badge);
    const paint = tile(boards, map, matrix.a, dest, link);
    const { border } = links.get(link.piece)!.arrow(selected);
    const shape = straighten(border, diagram.dots[link.from]!, source.angle);
    return (x: number, y: number, t: number) => {
      // Spread the rays before the boards reach full size.
      const angle = source.angle + turn * (1 - (1 - t) ** 1.65);
      const cos = Math.cos(angle),
        sin = Math.sin(angle);
      const distance = mix(source.radius, target.radius, t);
      paint(x + distance * cos, y + distance * sin, t);
      const s = mix(matrix.a, unit, t);
      const begin = (start * unit * t) / s;
      const tip = mix(source.radius - TIP_INSET * matrix.a, end * unit, t) / s;
      const line = arrow(begin, tip, selected);
      const flatten = ramp(t, 0, 0.48);
      path.setAttribute(
        'transform',
        `translate(${x} ${y}) rotate(${(angle * 180) / Math.PI}) scale(${s})`,
      );
      path.setAttribute('d', shape(line, begin, tip, flatten));
      path.style.strokeWidth = String(mix(2, 1.05, flatten));
      const c = ((line.base + begin) * s) / 2;
      const size = s * ramp(t, 0.14, 0.47);
      badge.setAttribute('transform', `translate(${x + c * cos} ${y + c * sin}) scale(${size})`);
    };
  });
  const paint = tile(boards, map, matrix.a, origin);
  const marker = map.querySelector<SVGGElement>('.marker')!;
  const home = diagram.dots[group]!;
  // The thumbnail under the switch stays visible as the diagrams trade places.
  // Only the inspector or the zoomed network's lower-left fit control fades.
  const panel = host.querySelector<HTMLElement>('.detail, .surface + .overview-map');
  let frameId = 0;
  const start = performance.now();
  const finish = () => lifetime.abort();
  lifetime.signal.addEventListener(
    'abort',
    () => {
      cancelAnimationFrame(frameId);
      // Release the detached branches even while React retains the last cleanup.
      if (!entering) picture.replaceChildren();
      layer.replaceChildren();
      delete host.dataset.flight;
      delete layer.dataset.state;
      delete layer.dataset.group;
      delete layer.dataset.detail;
      panel?.style.removeProperty('opacity');
      for (const key of ['opacity', 'transform', 'transform-origin']) map.style.removeProperty(key);
    },
    { once: true },
  );
  const animate = (now: number) => {
    const elapsed = (now - start) / ZOOM_MS;
    const t = ramp(entering ? elapsed : 1 - elapsed);
    const x = mix(at.x, origin.x, t),
      y = mix(at.y, origin.y, t);
    map.style.opacity = String(1 - ramp(t, 0.1, 0.68));
    map.style.transform = `translate(${x - at.x}px,${y - at.y}px) scale(${mix(1, MAGNIFICATION, t)})`;
    const detail = ramp(t, 0.55, 0.96);
    if (panel) panel.style.opacity = String(entering ? detail : 1 - detail);
    if (!entering) picture.style.opacity = String(detail);
    for (const render of draw) render(x, y, t);
    // A falling piece can be paused partway along an edge. Follow its live
    // translation until the pin joins the board. The arrows stay at the family.
    const { e, f } = marker.transform.baseVal.getItem(0).matrix;
    const offset = matrix.a * (1 - ramp(t, 0, 0.35));
    paint(x + (e - home.x) * offset, y + (f - home.y) * offset, t);
    if (elapsed < 1) frameId = requestAnimationFrame(animate);
    else finish();
  };
  for (const type of ['pointerdown', 'keydown', 'wheel', 'resize'])
    window.addEventListener(type, finish, { capture: true, signal: lifetime.signal });
  host.dataset.flight = entering ? 'in' : 'out';
  layer.dataset.group = String(group);
  layer.dataset.detail = map.dataset.detail;
  layer.dataset.state = picture.dataset.state;
  map.style.transformOrigin = `${at.x}px ${at.y}px`;
  animate(start);
}

/** Camera layout can arrive after the first animation frame. Watch just this
 * mounting SVG until its center and first ring are ready. Keep only the abort
 * handle after completion, so an outgoing draw tree can be collected at once. */
function connect(
  layer: SVGSVGElement,
  world: SVGGElement,
  links: NetworkFocus['links'],
  frame: Frame,
  entering: boolean,
  lifetime: AbortController,
) {
  const { picture } = frame;
  const host = layer.parentElement!;
  if (picture.querySelector('.center-board')) {
    transition(layer, world, links, frame, entering, lifetime);
    return;
  }
  if (!entering) return;
  host.dataset.flight = 'waiting';
  const ready = new MutationObserver(() => {
    if (!picture.querySelector('.center-board')) return;
    clear();
    transition(layer, world, links, frame, entering, lifetime);
  });
  function clear() {
    ready.disconnect();
    delete host.dataset.flight;
    lifetime.signal.removeEventListener('abort', clear);
  }
  lifetime.signal.addEventListener('abort', clear);
  ready.observe(picture, { childList: true, subtree: true });
}

/** The graph stays mounted. Retain only a reference to the current SVG and its
 * last measured bounds so a view change can reverse the same projection. */
export function FamilyZoom() {
  const { interactive, displayed } = Navigation.get();
  const { reduced } = Explorer.get();
  const { world } = Camera.get();
  const { links } = NetworkFocus.get();
  const canvas = useRef<SVGSVGElement>(null);
  const previous = useRef<Frame | null | undefined>(undefined);
  const current = displayed?.current.id;
  const inspector = useRef<Frame | null>(null);
  // Measure on mount and resize only. Playback must not remeasure the graph.
  useLayoutEffect(() => {
    const picture =
      canvas.current!.parentElement!.querySelector<SVGSVGElement>('.detail .neighborhood');
    if (!picture) {
      inspector.current = null;
      return;
    }
    const frame = { picture, box: picture.getBoundingClientRect() };
    inspector.current = frame;
    const observer = new ResizeObserver(() => {
      frame.box = picture.getBoundingClientRect();
    });
    observer.observe(picture);
    return () => observer.disconnect();
  }, [interactive]);

  useLayoutEffect(() => {
    const before = previous.current;
    const frame = inspector.current;
    previous.current = frame;
    if (before === undefined || reduced || !current || !!before === interactive) return;
    const target = frame ?? before;
    // Escape may restore a different game. Never join two unrelated positions.
    if (target?.picture.dataset.state !== current || !world.current) return;
    const lifetime = new AbortController();
    connect(canvas.current!, world.current, links, target, interactive, lifetime);
    return () => lifetime.abort();
  }, [interactive, current, reduced, world, links]);
  return <svg className="family-zoom" ref={canvas} aria-hidden="true" />;
}
