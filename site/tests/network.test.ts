import { expect, test } from 'bun:test';
import { physicalKey } from '../src/engine/archive';
import { draw, initState } from '../src/engine/board';
import {
  classOf,
  cycle,
  GROUPS,
  network,
  partition,
  PARTITIONS,
  project,
  projectPartition,
  routeTo,
} from '../src/engine/network';
import { available, FULL_BAG, pieceMask, PIECES } from '../src/engine/pieces';
import { stateFromId, stateId } from '../src/engine/state-id';
import { arrow } from '../src/ui/arrows';
import { diagram, networkFrame, phase, RIM } from '../src/ui/network-layout';
import { openFan, straighten } from '../src/ui/zoom-geometry';
import { loadGame } from './fixture';

test('a bent arrow starts at the rotated network outline and straightens around its own axis', () => {
  const origin = { x: 50, y: 30 };
  const local = [
    [0, 2],
    [20, 5],
    [20, 8],
    [30, 0],
    [20, -2],
    [20, 1],
    [0, -2],
  ] as const;
  const border = local.map(([x, y]) => ({ x: origin.x - y, y: origin.y + x }));
  const morph = straighten(border, origin, Math.PI / 2);
  const flat = arrow(3, 42, true);
  const points = (t: number) =>
    morph(flat, 3, 42, t)
      .slice(1, -1)
      .split('L')
      .map((pair) => pair.split(',').map(Number));
  const rotated = points(0);
  expect(rotated).toHaveLength(local.length);
  for (const [i, [x, y]] of local.entries()) {
    expect(rotated[i]![0]!).toBeCloseTo(x);
    expect(rotated[i]![1]!).toBeCloseTo(y);
  }
  expect(points(0.5)[3]).toEqual([36, 0]);
  expect(points(0.5)[0]).toEqual([1.5, 2.3]);
  expect(morph(flat, 3, 42, 1)).toBe(flat.d);
});

test('each spoke starts at its first dot and covers one bag size and class', () => {
  const counts = [1, 7, 21, 35, 35, 21, 7];
  expect(diagram.spokes).toHaveLength(35);
  for (const [draw, spoke] of diagram.spokes.entries()) {
    const { start, left, residue, bag } = spoke;
    expect(spoke.draw).toBe(draw);
    expect(bag).toBe(Math.floor(draw / 7));
    expect(left).toBe(7 - (draw % 7));
    expect(residue).toBe((4 * draw) % 10);
    const dots = diagram.dots.filter((d) => phase(d.id).draw === draw);
    expect(dots).toHaveLength(counts[draw % 7]!);
    const radii = dots.map((d) => Math.hypot(d.x, d.y));
    expect(Math.hypot(start.x, start.y)).toBeCloseTo(Math.min(...radii));
    expect(Math.max(...radii)).toBeLessThan(RIM);
    for (const dot of dots) {
      expect(start.x * dot.y - start.y * dot.x).toBeCloseTo(0);
      expect(start.x * dot.x + start.y * dot.y).toBeGreaterThan(0);
    }
  }
});

test('Cycle partitions the wheel into five clockwise bags sharing the same spoke order', () => {
  expect(cycle).toHaveLength(PARTITIONS);
  expect(diagram.dots).toHaveLength(635);
  expect(diagram.links).toHaveLength(2240);
  const full = diagram.dots
    .filter((d) => d.refill)
    .sort((a, b) => phase(a.id).draw - phase(b.id).draw);
  expect(full.map((d) => classOf(d.id))).toEqual([0, 8, 6, 4, 2]);
  const positions = new Set<string>();
  const bags = Array.from({ length: 5 }, () => new Set<number>());
  const radii = new Map<number, number>();
  for (const dot of diagram.dots) {
    positions.add(`${dot.x}:${dot.y}`);
    const { draw, bag, left, residue } = phase(dot.id);
    const group = network[dot.id % GROUPS]!;
    bags[bag]!.add(group.id);
    expect(bag).toBe(Math.floor(draw / 7));
    expect(left).toBe(7 - (draw % 7));
    expect(group.edges).toHaveLength(left);
    expect(residue).toBe((4 * draw) % 10);
    expect(dot.refill).toBe(group.remaining === FULL_BAG);
    const radius = Math.hypot(dot.x, dot.y);
    expect(radius).toBeCloseTo(radii.get(group.id) ?? radius);
    radii.set(group.id, radius);
    const angle = (2 * Math.PI * draw) / 35;
    expect(dot.x).toBeCloseTo(radius * Math.sin(angle));
    expect(dot.y).toBeCloseTo(-radius * Math.cos(angle));
    expect(diagram.outgoing[dot.id]!.map((e) => e.piece)).toEqual(group.edges.map((e) => e.piece));
    for (const { from, to, piece, d } of diagram.outgoing[dot.id]!) {
      expect(from).toBe(dot.id);
      expect(d).not.toMatch(/NaN|Infinity|undefined/);
      expect(cycle[to]!.remaining).toBe(group.remaining ^ pieceMask(piece) || FULL_BAG);
      expect(phase(to).draw).toBe((draw + 1) % 35);
      expect(phase(to).bag).toBe(left === 1 ? (bag + 1) % 5 : bag);
      expect((residue + 4) % 10).toBe(classOf(to));
    }
  }
  expect(positions.size).toBe(diagram.dots.length);
  expect(bags.map((sets) => sets.size)).toEqual([127, 127, 127, 127, 127]);
});

test('every family opens clockwise without swapping arrows, even across the angle seam', () => {
  const turn = Math.PI * 2;
  const point = (id: number) => diagram.dots[id]!;
  const center = { x: 32, y: 15 };
  for (const links of diagram.outgoing) {
    // Exercise circular, wide and tall arrangements of the first ring.
    for (const stretch of [1, 2.4, 0.55]) {
      const fan = openFan(
        point,
        center,
        links.map((link, i) => {
          const angle = (i / links.length - 0.25) * turn;
          return {
            link,
            dest: { x: center.x + stretch * Math.cos(angle), y: center.y + Math.sin(angle) },
          };
        }),
      );
      const angles = fan.map(({ source, turn }) => source.angle + turn);
      for (const [i, ray] of fan.entries()) {
        const {
          source,
          target,
          spoke: { dest, link },
        } = ray;
        expect(source.radius).toBeGreaterThan(0);
        expect(target.radius).toBeGreaterThan(0);
        expect(Math.cos(angles[i]!) * target.radius).toBeCloseTo(dest.x - center.x);
        expect(Math.sin(angles[i]!) * target.radius).toBeCloseTo(dest.y - center.y);
        expect(Math.cos(source.angle) * source.radius).toBeCloseTo(
          point(link.to).x - point(link.from).x,
        );
        expect(Math.sin(source.angle) * source.radius).toBeCloseTo(
          point(link.to).y - point(link.from).y,
        );
        if (i === 0) continue;
        // Every intermediate angle gap is a convex combination of these two gaps.
        expect(source.angle).toBeGreaterThan(fan[i - 1]!.source.angle);
        expect(angles[i]!).toBeGreaterThan(angles[i - 1]!);
      }
      expect(fan.at(-1)!.source.angle - fan[0]!.source.angle).toBeLessThan(turn);
      expect(angles.at(-1)! - angles[0]!).toBeLessThan(turn);
      const longest = (offset: number) => Math.max(...fan.map((r) => Math.abs(r.turn + offset)));
      expect(longest(0)).toBeLessThanOrEqual(Math.min(longest(turn), longest(-turn)) + 1e-10);
    }
  }
});

test('the network follows native placements through line clears and refills', () => {
  const game = loadGame().slice(0, 70);
  expect(game.length).toBeGreaterThanOrEqual(35);
  let state = initState();
  for (const [i, move] of game.entries()) {
    const next = { board: Uint32Array.from(move.columns), remaining: move.remaining };
    const part = projectPartition(state);
    expect(phase(part).draw).toBe(i % 35);
    expect(phase(part).residue).toBe(classOf(part));
    const link = diagram.outgoing[part]!.find((edge) => edge.piece === move.piece);
    expect(link?.to).toBe(projectPartition(next));
    state = next;
  }
});

test('a standalone route reaches the exact bag and cell class, including another full bag', () => {
  const start = projectPartition(initState());
  expect(routeTo(start, partition(126, 8))).toHaveLength(7);
  expect(routeTo(start, partition(126, 2))).toHaveLength(28);
  for (const { id } of cycle) {
    let at = start;
    const path = routeTo(start, id);
    expect(path).toHaveLength(phase(id).draw);
    for (const piece of path) at = cycle[at]!.edges.find((e) => e.piece === piece)!.to;
    expect(at).toBe(id);
  }
  expect(() => routeTo(start, PARTITIONS)).toThrow(/unreachable/i);
});

test('all seven-bit masks agree on the next draw, graph, archive key and public ID', () => {
  for (let remaining = 0; remaining < 128; remaining++) {
    const state = { ...initState(), remaining };
    const group = cycle[projectPartition(state)]!;
    const mask = remaining || 127;
    expect(group.remaining).toBe(mask);
    expect(physicalKey(state)).toBe(BigInt(mask) << 120n);
    expect(stateFromId(stateId(state))).toEqual({ board: state.board, remaining: mask });
    expect(available(remaining)).toEqual(PIECES.filter((_, i) => mask & (1 << i)).sort());
    for (const [i, piece] of PIECES.entries()) {
      const turn = draw(state, piece);
      const edge = group.edges.find((e) => e.piece === piece);
      if (!(mask & (1 << i))) {
        expect(turn).toBeNull();
        expect(edge).toBeUndefined();
      } else {
        const next = mask ^ (1 << i);
        expect(turn?.remaining).toBe(next);
        expect(cycle[edge!.to]!.remaining).toBe(next || FULL_BAG);
        expect(classOf(edge!.to)).toBe(4);
      }
    }
    expect(state.remaining).toBe(remaining);
  }
});

test('every group has precisely one directed link for each legal draw, including the refill', () => {
  expect(GROUPS).toBe(127);
  expect(new Set(network.map((node) => node.remaining)).size).toBe(GROUPS);
  expect(network.flatMap((v) => v.edges)).toHaveLength(448);
  for (const { id, remaining, edges } of network) {
    for (const residue of [0, 2, 4, 6, 8]) {
      const state = initState();
      state.remaining = remaining;
      state.board[0] = (1 << residue) - 1;
      expect(project(state)).toBe(id);
    }
    const possible = PIECES.filter((p) => remaining & pieceMask(p));
    expect(new Set(edges.map((e) => e.piece))).toEqual(new Set(possible));
    expect(edges.length).toBe(possible.length);
    for (const edge of edges) {
      expect(edge.from).toBe(id);
      expect(network[edge.to]!.remaining).toBe(remaining ^ pieceMask(edge.piece) || FULL_BAG);
    }
  }
  expect(project(initState())).toBe(project({ ...initState(), remaining: 0 }));
});

test('every partition has a route home and every direct link takes one draw', () => {
  const home = projectPartition(initState());
  for (const { id, edges } of cycle) {
    const path = routeTo(id, home);
    expect(path).toHaveLength((35 - phase(id).draw) % 35);
    let at = id;
    for (const piece of path) at = cycle[at]!.edges.find((e) => e.piece === piece)!.to;
    expect(at).toBe(home);
    for (const { to, piece } of edges) expect(routeTo(id, to)).toEqual([piece]);
  }
});

test('adjacent dots leave room for distinct pointer targets on every spoke', () => {
  for (const a of diagram.dots) {
    for (const b of diagram.dots.slice(a.id + 1)) {
      const radii = (a.refill ? 13 : 10.4) + (b.refill ? 13 : 10.4);
      if (Math.hypot(a.x - b.x, a.y - b.y) <= radii)
        throw new Error(`Overlapping targets ${a.id} and ${b.id}`);
    }
  }
});

test('fitting the network keeps every group clear of the view switch and camera', () => {
  for (const [w, h] of [
    [320, 316],
    [360, 362],
    [390, 495],
    [454, 421],
    [540, 309],
    [621, 621],
    [922, 704],
  ] as const) {
    const { scale, centerY } = networkFrame(w, h);
    for (const dot of diagram.dots) {
      const x = w / 2 + dot.x * scale;
      const y = centerY + dot.y * scale;
      const radius = 13 * scale;
      const clearance = Math.min(
        x,
        w - x,
        y,
        h - y,
        Math.max(x - 138, y - 52),
        Math.max(w - 172 - x, h - (h < 380 ? 36 : 54) - y),
      );
      if (clearance < radius) throw new Error(`Obscured group ${dot.id} at ${w} by ${h}`);
    }
  }
});
