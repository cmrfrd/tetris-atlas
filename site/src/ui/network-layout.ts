import {
  CELL_CLASSES,
  classAfter,
  classOf,
  cycle,
  GROUPS,
  network,
  type Arc,
} from '../engine/network';
import { BAG_ORDER, FULL_BAG, pieceMask } from '../engine/pieces';

interface Point {
  x: number;
  y: number;
}

export interface Dot extends Point {
  id: number;
  refill: boolean;
}
export interface Link extends Arc {
  d: string;
}

export const BAG_SIZE = BAG_ORDER.length;
export const PERIOD = BAG_SIZE * CELL_CLASSES.length;
export const RIM = 1220;
const ROW_STEP = 22;
// Leave space between adjacent tap targets even on a fully populated spoke.
export const HIT_RADIUS = 10.4;
const RADIUS = 670;
const SIZE = 2 * (RIM + 20);

const HEAD_LENGTH = 10;
const HEAD_RADIUS = 5.5;
const DOT_GAP = 3;
const PREVIEW_RADIUS = 10;

/** Leave room for the view switch and camera when the graph fills the corners. */
export function networkFrame(width: number, height: number) {
  const narrow = width <= 646;
  const top = narrow ? 42 : 40;
  const bottom = narrow ? 48 : 40;
  const usable = height - top - bottom;
  return { scale: Math.min(width, usable) / SIZE, centerY: top + usable / 2 };
}

export function polar(draw: number, radius: number): Point {
  const angle = draw * ((2 * Math.PI) / PERIOD);
  return { x: radius * Math.sin(angle), y: -radius * Math.cos(angle) };
}

/** Bag size and cell class determine a unique spoke in the 35-draw cycle. */
const phases = Array.from({ length: PERIOD }, (_, draw) => ({
  draw,
  bag: Math.floor(draw / BAG_SIZE),
  left: BAG_SIZE - (draw % BAG_SIZE),
  residue: classAfter(draw),
}));
const phasesById = cycle.map(({ id, edges }) =>
  phases.find((p) => p.left === edges.length && p.residue === classOf(id))!,
);

export function phase(id: number) {
  return phasesById[id]!;
}

/** Tangents follow the clockwise direction of travel, keeping each link
 * clear of neighboring dots on the same spoke. */
function cyclePath(a: Point, b: Point) {
  const bend = (0.42 * 2 * Math.PI) / PERIOD;
  return `M${a.x},${a.y}C${a.x - a.y * bend},${a.y + a.x * bend} ${b.x + b.y * bend},${b.y - b.x * bend} ${b.x},${b.y}`;
}

function cycleGeometry() {
  // The same remaining pieces line up at the same radius in every bag.
  const radii = new Float64Array(GROUPS);
  const inner: number[] = [];
  const order = (mask: number) =>
    BAG_ORDER.reduce((n, p) => 2 * n + Number(!!(pieceMask(p) & mask)), 0);
  for (let left = 1; left <= BAG_SIZE; left++) {
    const spoke = network
      .filter((g) => g.edges.length === left)
      .sort((a, b) => order(a.remaining) - order(b.remaining));
    const start = RADIUS - (ROW_STEP * (spoke.length - 1)) / 2;
    inner[left] = start;
    spoke.forEach(({ id }, i) => {
      radii[id] = start + ROW_STEP * i;
    });
  }

  // Start each guide at its innermost dot so short spokes leave the hub clear.
  const spokes = phases.map((p) => ({ ...p, start: polar(p.draw, inner[p.left]!) }));
  const dots = cycle.map(({ id, remaining }) => ({
    id,
    refill: remaining === FULL_BAG,
    ...polar(phase(id).draw, radii[id % GROUPS]!),
  }));
  const outgoing = cycle.map(({ edges }) =>
    edges.map((arc) => ({ ...arc, d: cyclePath(dots[arc.from]!, dots[arc.to]!) })),
  );
  return { dots, spokes, outgoing, links: outgoing.flat(), size: SIZE };
}

// The main view, inset and camera share one set of coordinates.
export const diagram = cycleGeometry();

/** Trace only the live choices. The marker and outline share the
 * same centerline, measured once per available move. */
export function liveLink(link: Link) {
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', link.d);
  const length = path.getTotalLength();
  const at = (distance: number) => path.getPointAtLength(distance);
  // The same outline stays visible when a dot becomes a board preview.
  // Allow room for its corners even on a diagonal approach.
  const tip = length - PREVIEW_RADIUS - DOT_GAP;
  const base = tip - HEAD_LENGTH;
  const steps = Math.ceil(base / 8);
  const samples = Array.from({ length: steps + 1 }, (_, i) => {
    const s = (i * base) / steps;
    const p = at(s),
      q = at(s + 1);
    const angle = Math.atan2(q.y - p.y, q.x - p.x);
    return (r: number) =>
      `${(p.x - r * Math.sin(angle)).toFixed(2)},${(p.y + r * Math.cos(angle)).toFixed(2)}`;
  });
  const end = samples[steps]!;
  const head = at(tip);
  const outline = (radius: number) =>
    [
      ...samples.map((f) => f(radius)),
      end(HEAD_RADIUS),
      `${head.x},${head.y}`,
      end(-HEAD_RADIUS),
      ...samples.map((f) => f(-radius)).reverse(),
    ].join('L');
  const normal = outline(3.3);
  const bold = outline(4.5);
  return {
    point: (t: number) => at(t * length),
    arrow: (selected: boolean) => `M${selected ? bold : normal}Z`,
  };
}
