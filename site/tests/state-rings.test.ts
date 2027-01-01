import { expect, test } from 'bun:test';
import { Family } from '../src/engine/family';
import { choices, continuations } from '../src/engine/player';
import { projectPartition } from '../src/engine/network';
import { stateFromId, stateId } from '../src/engine/state-id';
import { Session } from '../src/engine/session';
import { drawLayout } from '../src/ui/draw-layout';
import { stateRings, type Destination } from '../src/ui/state-rings';
import { loadGame, readGaps } from './fixture';

const family = Family.decode(readGaps());

function expand(id: string, depth: 2 | 3 = 3) {
  const vertex = choices(stateFromId(id)!, family);
  const layout = drawLayout(vertex, continuations(vertex, depth, family), depth, 900, 612);
  return stateRings(layout);
}

function outerCounts(nodes: Destination[], depth = 3) {
  const outer = nodes.filter((node) => node.paths[0]!.code.length === depth);
  return [outer.flatMap((node) => node.paths).length, outer.length];
}

test('one shared endpoint retains both incoming placements on the empty board', () => {
  const { nodes, byId, links } = expand('3Z');
  expect(outerCounts(nodes)).toEqual([210, 195]);
  expect(byId.size).toBe(7 + 42 + 195);
  const shared = byId.get('KPKFR')!;
  expect(shared.paths.map((p) => p.code)).toEqual(['IOS', 'ISO']);
  expect(shared.paths[0]!.edge.before).not.toEqual(shared.paths[1]!.edge.before);
  expect(links.filter((e) => e.target === shared).map((e) => e.via.edge.piece)).toEqual(['S', 'O']);
  const pair = expand('3Z', 2);
  expect(outerCounts(pair.nodes, 2)).toEqual([42, 42]);
  const jo = pair.nodes.find((n) => n.paths[0]!.code === 'JO')!;
  const oj = pair.nodes.find((n) => n.paths[0]!.code === 'OJ')!;
  expect(projectPartition(jo.paths[0]!.edge.after)).toBe(projectPartition(oj.paths[0]!.edge.after));
  expect(jo).not.toBe(oj);
});

test('permutations can merge at the second draw and merge again at the third', () => {
  const { nodes, links } = expand('4MKPH5S');
  expect(outerCounts(nodes)).toEqual([24, 4]);
  expect(nodes.map((n) => n.paths.length)).toEqual([2, 2, 2, 2, 2, 2, 6, 6, 6, 6]);
  expect(links.length).toBe(4 * 3 + 6 * 2);
  const last = expand('4MKPKDR');
  expect(outerCounts(last.nodes)).toEqual([6, 1]);
  expect(last.nodes.at(-1)!.paths.map((b) => b.code)).toEqual([
    'LTZ',
    'LZT',
    'TLZ',
    'TZL',
    'ZLT',
    'ZTL',
  ]);
});

test('merged refills have one shared set of outgoing draws and preserve both histories', () => {
  const { links, nodes, byId } = expand('D74MKPKCR');
  expect(outerCounts(nodes)).toEqual([14, 7]);
  const refill = byId.get('10A88TBZ')!;
  expect(refill.paths.map((p) => [p.code, p.edge.lines])).toEqual([
    ['TZ', 1],
    ['ZT', 1],
  ]);
  const after = links.filter((link) => link.parent === refill);
  expect(after).toHaveLength(7);
  for (const { target, via } of after) {
    const suffix = via.edge.piece;
    expect(target.paths.map((p) => p.code)).toEqual(['TZ' + suffix, 'ZT' + suffix]);
  }
});

test('all paths, states and distinct transitions agree with the expanded tree across two bags', () => {
  const session = new Session(family);
  for (const { piece } of loadGame().slice(0, 14)) {
    const node = session.choices();
    const replies = continuations(node, 3, family);
    for (const depth of [2, 3] as const) {
      const layout = drawLayout(node, replies, depth, 880, 500);
      const { byId, nodes, links } = stateRings(layout);
      const later = layout.branches.filter((b) => b.code.length > 1);
      const outer = later.filter((b) => b.code.length === depth);
      expect(outerCounts(nodes, depth)).toEqual([
        outer.length,
        new Set(outer.map((p) => stateId(p.edge.after))).size,
      ]);
      expect(nodes.flatMap((n) => n.paths.map((b) => b.code)).sort()).toEqual(
        later.map((b) => b.code).sort(),
      );
      for (const branch of layout.branches) {
        const state = byId.get(stateId(branch.edge.after))!;
        expect(state.paths).toContain(branch);
        if (branch.code.length === 1)
          expect([state.x, state.y, state.size]).toEqual([branch.x, branch.y, branch.size]);
      }
      const unique = new Set(later.map(({ edge }) => edge.from + ':' + edge.piece));
      expect(links).toHaveLength(unique.size);
      for (const { parent, target, via } of links) {
        expect(unique.delete(via.edge.from + ':' + via.edge.piece)).toBe(true);
        expect(parent).toBe(byId.get(via.edge.from)!);
        expect(target).toBe(byId.get(via.edge.to)!);
      }
    }
    session.advance(piece);
  }
});

test('tiny outer dots use available tap space without stealing a neighboring tap', () => {
  const root = new Session(family).choices();
  const replies = continuations(root, 3, family);
  const { nodes } = stateRings(drawLayout(root, replies, 3, 304, 102));
  const dots = nodes.filter((n) => n.paths[0]!.code.length === 3);
  const radii = dots.map((dot) => dot.hitRadius ?? dot.size * 0.65);
  expect(Math.max(...radii)).toBe(1);
  expect(Math.min(...radii)).toBeLessThan(1);
  for (const [i, dot] of dots.entries()) {
    const j = (i + 1) % dots.length;
    const next = dots[j]!;
    const gap = Math.max(Math.abs(next.x - dot.x), Math.abs(next.y - dot.y));
    expect(radii[i]!).toBeGreaterThanOrEqual(dot.size * 0.65);
    expect(radii[i]! + radii[j]!).toBeLessThanOrEqual(gap);
  }
});

test('a resize to a tiny area keeps even one or two destinations selectable', () => {
  // A single dot has no adjacent slot to limit it. Two dots each have the
  // other slot as their neighbor in both directions.
  for (const [id, count] of [
    ['4MKPKDR', 1],
    ['GSE8V8K', 2],
  ] as const) {
    const root = choices(stateFromId(id)!, family);
    const replies = continuations(root, 3, family);
    const { nodes } = stateRings(drawLayout(root, replies, 3, 304, 16));
    const dots = nodes.filter((node) => node.paths[0]!.code.length === 3);
    expect(dots).toHaveLength(count);
    for (const dot of dots) {
      const radius = dot.hitRadius ?? dot.size * 0.65;
      expect(radius).toBeGreaterThan(0);
      if (count === 2) expect(radius).toBe(1);
    }
  }
});

test('ring positions, joins and piece badges fit without collisions on short and wide screens', () => {
  const game = new Session(family);
  for (const { piece } of loadGame().slice(0, 7)) {
    const root = game.choices();
    const next = continuations(root, 3, family);
    for (const [w, h] of [
      [286, 96],
      [372, 325],
      [916, 555],
      [1310, 854],
    ] as const) {
      const { nodes, links } = stateRings(drawLayout(root, next, 3, w, h));
      for (const [i, node] of nodes.entries()) {
        const { x, y, size } = node;
        const radius = node.hitRadius ?? size * 0.65;
        expect(radius).toBeGreaterThanOrEqual(size * 0.65);
        expect(Math.abs(x) + radius).toBeLessThan(w / 2);
        expect(Math.abs(y) + radius).toBeLessThan(h / 2);
        expect(
          nodes.slice(i + 1).some((n) => Math.hypot(n.x - x, n.y - y) < 0.65 * (size + n.size)),
        ).toBe(false);
      }
      const labels = links.flatMap((l) => (l.badge ? [l.badge] : []));
      for (const [i, { x, y, r }] of labels.entries())
        expect(labels.slice(i + 1).some((b) => Math.hypot(b.x - x, b.y - y) < b.r + r)).toBe(false);
      for (const { d } of links) expect(d).not.toMatch(/NaN|Infinity|undefined/);
    }
    game.advance(piece);
  }
});
