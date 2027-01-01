import type { Vertex } from '../engine/routes';
import type { Branch } from './draw-layout';
import type { DrawTree } from './draw-tree';
import type { Traversal } from './navigation';
import { mix } from './motion';
import { shortTurn, type Destination } from './state-rings';

// The bend is largest halfway through a turn and vanishes at both ends.
const TURN_BEND = 0.6;
const MAX_RADIUS = 1.04;

export type Diagram = Pick<DrawTree, 'layout' | 'rings'> & { root: Vertex };
type Place = Pick<Branch, 'x' | 'y' | 'size'>;
export interface Tile extends Place {
  angle: number;
  via: Branch;
  target?: Destination;
}

/** A merged board has one location even when several prefixes reach it. */
function tile(diagram: Diagram, via: Branch): Tile {
  const target = diagram.rings?.byId.get(via.edge.to);
  const { x, y, size, angle } = target ?? via;
  return { via, target, x, y, size, angle };
}

/** Orient the two diagrams in play order. Undo runs the same geometry in reverse.
 * If the user lowered the depth, a longer inspected route no longer has a tile. */
export function transition(before: Diagram, after: Diagram, traversal: Traversal) {
  const back = traversal.direction === 'back';
  const parent = back ? after : before;
  const child = back ? before : after;
  const code = traversal.draws.join('');
  const byCode = new Map(parent.layout.branches.map((b) => [b.code, b]));
  const branch = byCode.get(code);
  if (!branch || branch.edge.to !== child.root.id || branch.path[0]?.from !== parent.root.id)
    return;
  const steps = branch.path.map((edge, i) => {
    const via = byCode.get(code.slice(0, i + 1))!;
    const place = tile(parent, via);
    const link = parent.rings?.links.find((l) => l.via.edge === edge);
    const d = link?.d ?? `M${via.parent.x},${via.parent.y}L${place.x},${place.y}`;
    return { ...place, edge, d };
  });
  const pivot = steps.at(-1)!;
  const kept: { from: Tile; to: Tile }[] = [];
  const seen = new Map<Destination, number>();
  const byPrefix = new Map<string, number>();
  const links = [];
  // E.g. I → S → O becomes S → O after taking I. Prefix matching picks
  // the correct occurrence in the tree. In the merged graph, deduplicate
  // only after matching so the representative's first path needn't start with I.
  for (const next of child.layout.branches) {
    const prior = byCode.get(code + next.code);
    if (!prior || prior.edge.to !== next.edge.to) continue;
    const from = tile(parent, prior);
    let index = from.target && seen.get(from.target);
    if (index === undefined) {
      index = kept.length;
      if (from.target) seen.set(from.target, index);
      kept.push({ from, to: tile(child, next) });
    }
    // The draw tree visits parents first. Keep all incoming links even
    // for a duplicate destination. The empty prefix is the moving root.
    byPrefix.set(next.code, index);
    const source = byPrefix.get(next.code.slice(0, -1));
    links.push({ from: source, to: index, piece: next.edge.piece });
  }
  return { back, parent, child, steps, pivot, kept, links };
}

export type Transition = NonNullable<ReturnType<typeof transition>>;

// Coordinates in the fitted inspector, relative to the center of the view.
export interface View {
  x: number;
  y: number;
  zoom: number;
}
export const fit: View = { x: 0, y: 0, zoom: 1 };

export function inView(point: Place, view: View) {
  return {
    x: point.x * view.zoom + view.x,
    y: point.y * view.zoom + view.y,
    size: point.size * view.zoom,
  };
}

/** Keep the graph's aspect ratio while boards change rings. Clockwise and
 * counterclockwise turns bow in opposite directions so a fan can open up
 * without sweeping across the center. Back samples these same tracks in reverse. */
export function tracks(path: Transition, parentView: View, childView: View) {
  const { radiusX, radiusY, radii } = path.parent.layout;
  return path.kept.map(({ from, to }) => {
    const outer = radii[from.via.code.length - 1]!;
    const inner = path.child.layout.radii[to.via.code.length - 1]!;
    const sweep = shortTurn(to.angle - from.angle);
    return {
      from,
      to,
      at(s: number) {
        const angle = from.angle + sweep * s;
        const overlap = s * (1 - s);
        const bend = TURN_BEND * inner * sweep * overlap;
        const radius = Math.min(MAX_RADIUS, mix(outer, inner, s) + bend);
        const zoom = mix(parentView.zoom, childView.zoom, s);
        return {
          x: mix(parentView.x, childView.x, s) + radiusX * radius * zoom * Math.cos(angle),
          y: mix(parentView.y, childView.y, s) + radiusY * radius * zoom * Math.sin(angle),
          size: mix(from.size, to.size, s) * zoom * (1 - overlap),
        };
      },
    };
  });
}
