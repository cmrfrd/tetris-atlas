// Run with bun run test:indexed. A complete native graph is required for every case.
import { expect, test } from 'bun:test';
import { openNativeGraph } from '../server/graph/native';
import { Archive, physicalKey, type ReadBytes } from '../src/engine/archive';
import { cellCount, initState } from '../src/engine/board';
import { Family } from '../src/engine/family';
import {
  classAfter,
  classOf,
  cycle,
  partition,
  PARTITIONS,
  projectPartition,
} from '../src/engine/network';
import { FULL_BAG, rustDegrees } from '../src/engine/pieces';
import { reply } from '../src/engine/player';
import { stateFromId, stateId } from '../src/engine/state-id';
import { RETURN_TO_EMPTY, loadGame, readGaps } from './fixture';

const { manifest, read } = await openNativeGraph();

// Keep the page cache and failed reads isolated between tests.
function index(reader: ReadBytes = read) {
  return new Archive(manifest, reader);
}

test(
  'class counts cover every indexed move and first ordinals open the right class',
  async () => {
    const archive = index();
    let positions = 0,
      moves = 0;
    for (const { id, edges } of cycle) {
      const { count, runs } = archive.groups[id]!;
      expect(count).toBeGreaterThan(0);
      expect(runs[0]!.offset).toBe(0);
      await expect(archive.at(id, count)).rejects.toThrow('outside graph');
      expect(count).toBe(runs.reduce((sum, run) => sum + run.count, 0));
      expect(projectPartition((await archive.at(id, 0)).state)).toBe(id);
      positions += count;
      moves += count * edges.length;
    }
    expect([positions, moves]).toEqual([manifest.nodes, manifest.edges]);
  },
  30_000,
);

test(
  'every bag and cell class contributes its exact number of global ranks with no gaps',
  async () => {
    const archive = index();
    let offset = 0;
    for (const group of archive.groups) {
      for (const local of [0, Math.floor(group.count / 2), group.count - 1]) {
        const node = await archive.atRank(offset + local);
        expect(node.group).toBe(group.id);
        expect(node.index).toBe(local);
        expect(projectPartition(node.state)).toBe(group.id);
      }
      offset += group.count;
    }
    expect(offset).toBe(archive.nodes);
    await expect(archive.atRank(offset)).rejects.toThrow('outside graph');
  },
  30_000,
);

test('State IDs distinguish the same occupied cells in two bag nodes', async () => {
  const archive = index();
  const a = await archive.at(partition(61, 8), 0);
  const b = await archive.at(partition(90, 8), 0);
  expect(a.id).toBe('V9Y');
  expect(b.state.board).toEqual(a.state.board);
  expect(b.id).toBe('VAV');
  expect(stateId(a.state)).not.toBe(stateId(b.state));
  expect(a.state.remaining).toBe(62);
  expect(b.state.remaining).toBe(91);
  expect((await archive.find(stateFromId(a.id)!))?.group).toBe(partition(61, 8));
  expect((await archive.find(stateFromId(b.id)!))?.group).toBe(partition(90, 8));
});

test(
  'each network dot has its own consecutive ordinals across compatible depths',
  () => {
    const archive = index();
    expect(archive.groups).toHaveLength(PARTITIONS);
    for (const group of archive.groups) {
      let next = 0;
      for (const run of group.runs) {
        expect(run.offset).toBe(next);
        expect(classAfter(run.depth)).toBe(classOf(group.id));
        next += run.count;
      }
      expect(next).toBe(group.count);
    }
    const refills = archive.groups[projectPartition(initState())]!;
    expect(refills.runs.slice(0, 2).map((r) => r.depth)).toEqual([0, 35]);
    expect(refills.count).toBe(210005);
    expect(archive.groups.reduce((sum, g) => sum + g.count, 0)).toBe(archive.nodes);
    expect(archive.groups.reduce((sum, g) => sum + g.count * cycle[g.id]!.edges.length, 0)).toBe(
      archive.edges,
    );
  },
);

test(
  'a lookup skips all incompatible residues before reading pages',
  async () => {
    const target = await index().at(partition(126, 8), 0);
    expect(target.depth).toBe(7);
    const files: string[] = [];
    const archive = index(async (name, offset, size) => {
      files.push(name);
      return read(name, offset, size);
    });
    expect(await archive.find(target.state)).toEqual(target);
    expect(files).toEqual(['pages', 'layer-7']);
  },
);

test(
  'all first-bag vertices have the same policy choices and exact destinations in the index',
  async () => {
    const family = Family.decode(readGaps());
    const archive = index();
    let frontier = new Map([[physicalKey(initState())!, initState()]]);
    let nodes = 0;
    let moves = 0;
    for (let i = 0; i < 7; i++) {
      const next = new Map<bigint, ReturnType<typeof initState>>();
      for (const state of frontier.values()) {
        const node = await archive.find(state);
        if (!node || node.depth !== i) throw new Error('unindexed board');
        expect(node.edges.length).toBe(7 - i);
        nodes++;
        for (const edge of node.edges) {
          const live = reply(state, edge.piece, family);
          if (
            live.to !== edge.to ||
            live.move.column !== edge.move.column ||
            live.move.rotation !== edge.move.rotation
          )
            throw new Error('incorrect arc');
          moves++;
          const key = physicalKey(edge.after);
          if (key === undefined) throw new Error('unrepresentable successor');
          next.set(key, edge.after);
        }
      }
      frontier = next;
    }
    expect([nodes, moves, frontier.size]).toEqual([4069, 7616, 876]);
    for (const state of frontier.values()) {
      const match = await archive.find(state);
      expect(match?.state.remaining).toBe(FULL_BAG);
      expect(match?.depth).toBe(7);
    }
  },
  120_000,
);

test(
  'rank and lookup agree at page and depth boundaries',
  async () => {
    const archive = index();
    for (const group of archive.groups) {
      for (const run of group.runs) {
        for (const k of new Set([0, run.count - 1, 1023, 1024])) {
          if (k >= run.count) continue;
          const position = await archive.at(group.id, run.offset + k);
          const found = await archive.find(position.state);
          if (found?.index !== position.index || found?.id !== position.id)
            throw new Error('lookup mismatch');
          expect(projectPartition(position.state)).toBe(group.id);
          expect(cellCount(position.state.board) % 10).toBe(classOf(group.id));
          expect(archive.cachedBytes).toBeLessThanOrEqual(1 << 20);
        }
      }
    }
  },
  180_000,
);

test(
  'the indexed game agrees with native moves, clears and masks',
  async () => {
    const archive = index();
    let state = initState();
    for (const row of loadGame()) {
      const node = await archive.find(state);
      const edge = node?.edges.find((e) => e.piece === row.piece);
      if (!edge) throw new Error('missing reply');
      expect([
        rustDegrees(edge.piece, edge.move.rotation),
        edge.move.column,
        edge.lines,
        edge.after.remaining,
      ]).toEqual([row.degrees, row.column, row.lines, row.remaining]);
      expect([...edge.after.board]).toEqual(row.columns);
      state = edge.after;
    }
  },
  180_000,
);

test(
  'every indexed group and depth has a sample with the same colored exits as the player',
  async () => {
    const family = Family.decode(readGaps());
    const archive = index();
    for (const group of archive.groups) {
      for (const run of group.runs) {
        const root = await archive.at(group.id, run.offset + Math.floor(run.count / 2));
        const arcs = cycle[group.id]!.edges;
        // The on-disk catalog has Rust enum order, controls use letter order.
        expect(root.edges.map((e) => e.piece).sort()).toEqual(arcs.map((e) => e.piece));
        for (const edge of root.edges) {
          const live = reply(root.state, edge.piece, family);
          expect(live.move).toEqual(edge.move);
          expect(live.to).toBe(edge.to);
          expect(projectPartition(edge.after)).toBe(arcs.find((a) => a.piece === edge.piece)!.to);
          const next = await archive.find(edge.after);
          expect(next?.id).toBe(edge.to);
          expect(next!.depth).toBeLessThanOrEqual(run.depth + 1);
        }
      }
    }
  },
  180_000,
);

test(
  'the last O rejoins the original indexed node after five bags',
  async () => {
    const archive = index();
    const family = Family.decode(readGaps());
    const root = (await archive.find(initState()))!;
    let current = root;
    for (const [depth, piece] of RETURN_TO_EMPTY.entries()) {
      expect(current.depth).toBe(depth);
      const edge = current.edges.find((e) => e.piece === piece)!;
      const live = reply(current.state, edge.piece, family);
      expect(live.move).toEqual(edge.move);
      expect(live.to).toBe(edge.to);
      if (depth + 1 === RETURN_TO_EMPTY.length) expect(edge.lines).toBe(2);
      current = (await archive.find(edge.after))!;
    }
    expect(current).toEqual(root);
  },
);
