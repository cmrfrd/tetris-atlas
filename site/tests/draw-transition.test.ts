import { expect, test } from 'bun:test';
import { Family } from '../src/engine/family';
import { choices, continuations } from '../src/engine/player';
import type { Piece } from '../src/engine/pieces';
import type { DrawDepth } from '../src/engine/routes';
import { stateFromId } from '../src/engine/state-id';
import { drawLayout } from '../src/ui/draw-layout';
import { fit, inView, tracks, transition, type Diagram } from '../src/ui/draw-transition';
import { stateRings } from '../src/ui/state-rings';
import { readGaps } from './fixture';

const family = Family.decode(readGaps());

function diagram(id: string, depth: DrawDepth, merge: boolean, width = 880, height = 584): Diagram {
  const root = choices(stateFromId(id)!, family);
  const layout = drawLayout(root, continuations(root, depth, family), depth, width, height);
  return { root, layout, rings: merge && depth > 1 ? stateRings(layout) : undefined };
}

function route(before: Diagram, after: Diagram, order: string, back = false) {
  return transition(back ? after : before, back ? before : after, {
    direction: back ? 'back' : 'forward',
    draws: [...order] as Piece[],
  });
}

test('shared boards match across different representative paths, including two incoming links', () => {
  const before = diagram('3Z', 3, true);
  const after = diagram('297X', 3, true);
  const path = route(before, after, 'I')!;
  expect(path.kept).toHaveLength(32);
  expect(path.links).toHaveLength(36);
  const common = path.kept.findIndex(({ to }) => to.via.edge.to === 'KPKFR');
  const incoming = path.links.filter((l) => l.to === common);
  expect(incoming.map(({ from, piece }) => [path.kept[from!]!.to.via.code, piece])).toEqual([
    ['O', 'S'],
    ['S', 'O'],
  ]);
  expect(path.kept[common]!.from.target!.paths.map((b) => b.code)).toEqual(['IOS', 'ISO']);
  // Six orders reach this board. Its first path starts with L, but taking
  // Z must carry the very same tile into the next diagram.
  const joined = diagram('4MKPH5S', 3, true);
  const remaining = diagram('4MKV15H', 3, true);
  const match = route(joined, remaining, 'Z')!.kept.filter(
    (m) => m.from.via.edge.to === '6KNXPKV141',
  );
  expect(match).toHaveLength(1);
  const { from, to } = match[0]!;
  expect(from.target!.paths[0]!.code).toBe('LTZ');
  expect(from.target!.paths.length).toBe(6);
  expect(from.via.code).toBe('ZLT');
  expect(to.target!.paths.map((p) => p.code)).toEqual(['LT', 'TL']);
});

test('expanded paths keep every occurrence and never borrow a sibling’s landing', () => {
  const path = route(diagram('3Z', 3, false), diagram('297X', 3, false), 'I')!;
  expect(path.kept).toHaveLength(36);
  expect(path.kept.filter((m) => m.to.via.edge.to === 'KPKFR').map((m) => m.from.via.code)).toEqual(
    ['IOS', 'ISO'],
  );
  for (const { from, to } of path.kept) {
    expect(from.via.code).toBe('I' + to.via.code);
    expect(from.via.edge).toEqual(to.via.edge);
  }
});

test('matching covers exactly the common states across a clear, a refill and a multi-draw visit', () => {
  for (const [id, order] of [
    ['3Z', 'I'],
    ['4MKPH5S', 'L'],
    ['4MKPH5S', 'LZ'],
    ['D74MKPKCR', 'TZ'],
    ['D74MKPKCR', 'T'],
  ] as const) {
    for (const depth of [2, 3] as const) {
      const parent = diagram(id, depth, true);
      const chosen = parent.layout.branches.find((b) => b.code === order)!;
      const child = diagram(chosen.edge.to, depth, true);
      const path = route(parent, child, order)!;
      const expected = [...child.rings!.byId.keys()]
        .filter((id) => parent.rings!.byId.has(id))
        .sort();
      expect(path.kept.map((m) => m.from.via.edge.to).sort()).toEqual(expected);
      expect(path.kept.map((m) => m.to.via.edge.to).sort()).toEqual(expected);
      expect(path.pivot.via.edge.to).toBe(child.root.id);
      expect(path.steps.map((s) => s.edge.piece).join('')).toBe(order);
      for (const { from, to, piece } of path.links) {
        const source = from === undefined ? child.root.id : path.kept[from]!.to.via.edge.to;
        const dest = path.kept[to]!.to;
        const replies = dest.target?.paths ?? [dest.via];
        expect(replies.some((b) => b.edge.from === source && b.edge.piece === piece)).toBe(true);
      }
    }
  }
});

test('trace markers follow the selected incoming curves and the tree uses straight spokes', () => {
  for (const merged of [false, true]) {
    const parent = diagram('4MKPH5S', 3, merged);
    const child = diagram('6KNXPKPKC8', 3, merged);
    const path = route(parent, child, 'TOL')!;
    const [first, second, last] = path.steps;
    expect(path.steps).toHaveLength(3);
    const line = (a: { x: number; y: number }, b: typeof a) => `M${a.x},${a.y}L${b.x},${b.y}`;
    expect(first!.d).toBe(line(parent.layout.root, first!));
    for (const [from, to] of [
      [first!, second!],
      [second!, last!],
    ] as const) {
      const curve = parent.rings?.links.find(
        (link) => link.via.edge.from === from.edge.to && link.via.edge.piece === to.edge.piece,
      );
      if (merged) expect(curve).toBeDefined();
      expect(to.d).toBe(curve?.d ?? line(from, to));
    }
  }
});

test('an empty route or a stale prefix cannot animate an unrelated destination', () => {
  const parent = diagram('3Z', 2, false);
  const child = diagram('297X', 2, false);
  const first = parent.layout.branches.find((b) => b.code === 'I')!;
  const later = parent.layout.branches.find((b) => b.code === 'IJ')!;
  later.edge = { ...later.edge, to: '99Z' };
  const path = route(parent, child, 'I')!;
  expect(path.kept.map(({ to }) => to.via.code)).toEqual(['L', 'O', 'S', 'T', 'Z']);
  first.path = [];
  expect(route(parent, child, 'I')).toBeUndefined();
});

test('opposite turns take different radii and shrink the landings while passing', () => {
  const parent = diagram('3Z', 3, false);
  const child = diagram('297X', 3, false);
  const moving = tracks(route(parent, child, 'I')!, fit, fit);
  const { radiusX, radiusY, radii } = parent.layout;
  const middle = (radii[0]! + radii[1]!) / 2;
  for (const code of ['IS', 'IT']) {
    const track = moving.find((m) => m.from.via.code === code)!;
    const { x, y, size } = track.at(0.5);
    const radius = Math.hypot(x / radiusX, y / radiusY);
    // S and T leave the same sector through opposite sides. Each must
    // stay between its two rings and leave the other side room to pass.
    expect(radius).toBeGreaterThan(code === 'IS' ? middle : radii[0]!);
    expect(radius).toBeLessThan(code === 'IS' ? radii[1]! : middle);
    const average = (track.from.size + track.to.size) / 2;
    expect(size).toBeGreaterThan(average / 2);
    expect(size).toBeLessThan(average);
  }
});

test('Back retraces the same curves at every frame, including across the angular seam', () => {
  for (const [id, order, width, height] of [
    ['3Z', 'I', 880, 584],
    ['U1', 'O', 1120, 600],
    ['U10', 'L', 714, 826],
    ['4MKPH5S', 'L', 390, 350],
    ['4MKPKDR', 'TZ', 292, 102],
  ] as const) {
    for (const merged of [false, true]) {
      const parent = diagram(id, 3, merged, width, height);
      const chosen = parent.layout.branches.find((b) => b.code === order)!;
      const child = diagram(chosen.edge.to, 3, merged, width, height);
      const forward = route(parent, child, order)!;
      const back = route(parent, child, order, true)!;
      expect(back.back).toBe(true);
      expect(back.links).toEqual(forward.links);
      const actual = tracks(forward, fit, fit);
      const reversed = tracks(back, fit, fit);
      expect(actual.length).toBeGreaterThan(0);
      for (const [i, track] of actual.entries()) {
        for (const t of [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]) {
          const spot = track.at(t);
          expect(spot).toEqual(reversed[i]!.at(t));
          expect(Math.abs(spot.x) + spot.size / 2).toBeLessThan(width / 2);
          expect(Math.abs(spot.y) + spot.size * 0.39).toBeLessThan(height / 2);
          expect(spot.size).toBeGreaterThan(0);
        }
        for (const [t, tile] of [
          [0, track.from],
          [1, track.to],
        ] as const) {
          expect(track.at(t).x).toBeCloseTo(tile.x);
          expect(track.at(t).y).toBeCloseTo(tile.y);
          expect(track.at(t).size).toBeCloseTo(tile.size);
        }
      }
    }
  }
});

test('a manual zoom has exact screen-space endpoints and a changed route never invents a move', () => {
  const parent = diagram('3Z', 3, true);
  const child = diagram('297X', 3, true);
  const zoomed = { zoom: 2.25, x: -48, y: 18 };
  for (const { from, to, at } of tracks(route(parent, child, 'I')!, zoomed, fit)) {
    expect(at(0).x).toBeCloseTo(inView(from, zoomed).x);
    expect(at(0).y).toBeCloseTo(inView(from, zoomed).y);
    expect(at(0).size).toBeCloseTo(inView(from, zoomed).size);
    expect(at(1).x).toBeCloseTo(to.x);
    expect(at(1).y).toBeCloseTo(to.y);
  }
  const short = diagram('3Z', 1, false);
  expect(route(short, diagram('297X', 1, false), 'I')!.kept).toEqual([]);
  expect(route(short, child, 'J')).toBeUndefined();
  expect(route(short, diagram('KPKFR', 1, false), 'ISO', true)).toBeUndefined();
  expect(route(parent, child, '')).toBeUndefined();
  expect(route({ ...parent, root: child.root }, child, 'I')).toBeUndefined();
});
