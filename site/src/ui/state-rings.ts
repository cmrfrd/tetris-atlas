import type { Branch, drawLayout } from './draw-layout';

const TURN = 2 * Math.PI;
const TOP = -Math.PI / 2;
const FAN = TURN / 3;
const MAX_BOARD = 64;
const MAX_BADGE = 10;
export const TIP_LENGTH = 3.6; // in stroke widths, matching the SVG marker
export const MIN_THUMBNAIL = 17;
const LABEL_POSITIONS = [0.5, 0.42, 0.58, 0.34, 0.66];

type Layout = ReturnType<typeof drawLayout>;

export interface Destination {
  paths: Branch[];
  hitRadius?: number;
  angle: number;
  x: number;
  y: number;
  size: number;
}

interface Move {
  parent: Destination;
  target: Destination;
  via: Branch;
}

interface Badge {
  x: number;
  y: number;
  r: number;
}

export interface DrawLink extends Move {
  d: string;
  width: number;
  badge?: Badge;
}

export function shortTurn(angle: number) {
  return angle - TURN * Math.floor((angle + Math.PI) / TURN);
}

// A shared state belongs between its parents, even across the top seam.
// Balance each incoming move once, regardless of how many histories use it.
function direction(moves: Move[]) {
  const { parent, via } = moves[0]!;
  if (moves.length === 1) return parent.angle + via.angle - via.parent.angle;
  const angles = moves.map((move) => move.parent.angle);
  let best = TOP;
  let score = Infinity;
  for (const start of angles) {
    const center = start + angles.reduce((sum, a) => sum + shortTurn(a - start), 0) / angles.length;
    const cost = angles.reduce((sum, a) => sum + shortTurn(a - center) ** 2, 0);
    if (cost < score) {
      best = center;
      score = cost;
    }
  }
  return best;
}

/** Follow a spiral through the space between two rings. Radius increases
 * throughout, so even a half-turn cannot cross the board in the center.
 * Cubic segments follow the tangent at each end of the curve. */
function connect(move: Move, layout: Layout, level: number) {
  const { parent, target } = move;
  const { radii, radiusX, radiusY } = layout;
  const inner = radii[level - 1]!;
  const gap = radii[level]! - inner;
  const turn = shortTurn(target.angle - parent.angle);
  const steps = Math.ceil(Math.abs(turn) / (Math.PI / 4)) + 1;
  function point(t: number, handle = 0) {
    const radius = inner + gap * t;
    const angle = parent.angle + turn * t * t * (3 - 2 * t);
    const speed = radius * turn * 6 * t * (1 - t);
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    return {
      x: radiusX * (radius * cos + handle * (gap * cos - speed * sin)),
      y: radiusY * (radius * sin + handle * (gap * sin + speed * cos)),
    };
  }
  // Stop the shaft just outside the destination. The marker follows the
  // curve's tangent and needs room even when several moves meet at one dot.
  let width = Math.min(
    2.6,
    Math.max(1, target.size * 0.065),
    (gap * Math.min(radiusX, radiusY)) / 14,
  );
  function trim(node: Destination, at: 0 | 1, pad: number) {
    const shared = node.paths.length > 1;
    const halfX = node.size * (shared ? 0.7 : 0.62) + pad;
    const halfY = node.size * (node.size < MIN_THUMBNAIL ? 0.62 : shared ? 0.53 : 0.45) + pad;
    let inside: number = at,
      outside = 1 - at;
    for (let i = 0; i < 10; i++) {
      const t = (inside + outside) / 2;
      const { x, y } = point(t);
      if (Math.abs(node.x - x) <= halfX && Math.abs(node.y - y) <= halfY) inside = t;
      else outside = t;
    }
    return outside;
  }
  // Compact screens may have just a few pixels between adjacent boards.
  // Shrink the whole arrow, keeping its shaft long enough to show direction.
  let start = trim(parent, 0, width);
  let end = trim(target, 1, (TIP_LENGTH + 1) * width);
  for (let i = 0; i < 4 && end - start < 0.12; i++) {
    width *= 0.65;
    start = trim(parent, 0, width);
    end = trim(target, 1, (TIP_LENGTH + 1) * width);
  }
  const stride = (end - start) / steps;
  const tangent = stride / 3;
  const first = point(start),
    last = point(end);
  let d = `M${first.x},${first.y}`;
  for (let i = 1; i <= steps; i++) {
    const a = point(start + stride * (i - 1), tangent);
    const b = point(start + stride * i, -tangent);
    const p = point(start + stride * i);
    d += `C${a.x},${a.y} ${b.x},${b.y} ${p.x},${p.y}`;
  }

  // Reserve the head before placing any labels. A label on a later
  // crossing curve must leave this arrow's direction legible.
  const handle = point(end, -tangent);
  const angle = Math.atan2(last.y - handle.y, last.x - handle.x);
  const tip = {
    x: last.x + (width * Math.cos(angle) * TIP_LENGTH) / 2,
    y: last.y + (width * Math.sin(angle) * TIP_LENGTH) / 2,
    r: 2.6 * width,
  };
  const options: Badge[] = [];
  const r = Math.min(MAX_BADGE, 0.22 * target.size);
  if (r >= 3) {
    for (const fraction of LABEL_POSITIONS) {
      const { x, y } = point(start + (end - start) * fraction);
      if (Math.hypot(first.x - x, first.y - y) >= r) options.push({ x, y, r });
    }
  }
  const link: DrawLink = { ...move, d, width };
  return { link, tip, options };
}

/** Group the draw tree by exact post-clear State ID. The worker already
 * shares replies. Retain every ordered path for preview, selection and undo. */
export function stateRings(layout: Layout) {
  const { branches, radiusX, radiusY, gap, radii } = layout;
  const byId = new Map<string, Destination>();
  const rings: Destination[][] = radii.map(() => []);
  for (const branch of branches) {
    const id = branch.edge.to;
    let target = byId.get(id);
    if (!target) {
      const { x, y, size, angle } = branch;
      target = { x, y, size, angle, paths: [] };
      byId.set(id, target);
      rings[branch.code.length - 1]!.push(target);
    }
    target.paths.push(branch);
  }

  const nodes: Destination[] = [];
  const curves: ReturnType<typeof connect>[] = [];
  let sweep = TURN;
  for (let level = 1; level < rings.length; level++) {
    const ring = rings[level]!;
    if (!ring.length) break;
    const parents = rings[level - 1]!;
    if (parents.length === 1) sweep = FAN;
    const outer = radii[level]!;
    const incoming = new Map<Destination, Move[]>();
    for (const target of ring) {
      const moves: Move[] = [];
      for (const via of target.paths) {
        const parent = byId.get(via.edge.from)!;
        if (moves.some((m) => m.parent === parent && m.via.edge.piece === via.edge.piece)) continue;
        moves.push({ parent, target, via });
      }
      const origin = parents.length === 1 ? parents[0]!.angle : TOP;
      target.angle = origin + shortTurn(direction(moves) - origin);
      incoming.set(target, moves);
    }

    // Fit equally spaced slots to the preferred directions with the least rotation.
    ring.sort((a, b) => a.angle - b.angle);
    const step = sweep / ring.length;
    const start = ring.reduce((sum, node, i) => sum + node.angle - i * step, 0) / ring.length;
    ring.forEach((node, i) => {
      node.angle = start + i * step;
      node.x = Math.cos(node.angle) * radiusX * outer;
      node.y = Math.sin(node.angle) * radiusY * outer;
      const pitch = Math.min(radiusX, radiusY) * outer * step;
      node.size = Math.min(MAX_BOARD, gap * 0.54, pitch * 0.61);
      nodes.push(node);
      for (const move of incoming.get(node)!) curves.push(connect(move, layout, level));
    });

    // A tap can be truncated to whole CSS pixels. Give tiny dots a pixel
    // on each side, up to the midpoint between adjacent square hit areas.
    if (ring.length < 2 || ring[0]!.size * 0.65 >= 1) continue;
    ring.forEach((node, i) => {
      const next = ring[(i + 1) % ring.length]!;
      const halfGap = Math.max(Math.abs(next.x - node.x), Math.abs(next.y - node.y)) / 2;
      node.hitRadius = Math.min(node.hitRadius ?? 1, halfGap);
      next.hitRadius = Math.min(next.hitRadius ?? 1, halfGap);
    });
  }
  const reserved = curves.map(({ tip }) => tip);
  const links = curves.map(({ link, options }) => {
    const badge = options.find(
      ({ x, y, r }) => !reserved.some((b) => (b.x - x) ** 2 + (b.y - y) ** 2 < (b.r + r + 1) ** 2),
    );
    if (badge) {
      reserved.push(badge);
      link.badge = badge;
    }
    return link;
  });
  return { nodes, links, byId };
}
