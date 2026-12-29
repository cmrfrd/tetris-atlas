import { expect, test } from 'bun:test';
import { recordBytes } from '../src/engine/archive-format';
import { indexManifest } from '../src/engine/archive-index';
import { repeatingManifest, singlePosition } from './graph-fixture';

test('graph rows shrink by one reply per draw and reset at each refill', () => {
  for (const start of [0, 7, 35, 56]) {
    const widths = Array.from({ length: 8 }, (_, draw) => recordBytes(start + draw));
    expect(widths).toEqual([23, 22, 21, 20, 19, 18, 17, 23]);
  }
});

// Two bags in one layer, followed by a new layer. The second bag spans
// a full bundle and one extra row. The page numbers never restart.
function directory() {
  const { manifest } = singlePosition();
  manifest.runs.push([316, 1, 0, 1025, 1], [348, 1, 1025, 40961, 3], [538, 2, 0, 1, 44]);
  manifest.hashes.push('a'.repeat(64), 'b'.repeat(64), 'c'.repeat(64));
  manifest.nodes = 41988;
  manifest.edges = 7 + 41986 * 6 + 5;
  return manifest;
}

test('file order and partition order reference the same validated runs', () => {
  const manifest = directory();
  const { runs, groups } = indexManifest(manifest);
  expect(runs.map((run) => run.partition)).toEqual([126, 316, 348, 538]);
  expect(runs[2]).toMatchObject({
    partition: 348,
    depth: 1,
    firstRow: 1025,
    count: 40961,
    firstPage: 3,
    pageCount: 41,
    stride: 22,
    offset: 0,
    digest: 'b'.repeat(64),
  });
  expect(runs[3]).toMatchObject({ firstRow: 0, firstPage: 44, pageCount: 1, stride: 21 });
  expect(groups).toHaveLength(635);
  for (const run of runs) {
    const group = groups[run.partition]!;
    expect(group.id).toBe(run.partition);
    expect(group.runs[0]).toBe(run);
    expect(group.count).toBe(run.count);
  }
});

test('a repeated partition accumulates a local offset across layers', () => {
  const manifest = repeatingManifest();
  const { runs, groups } = indexManifest(manifest);
  expect(groups[126]!.runs[1]).toBe(runs[635]);
  expect(groups[126]!.count).toBe(37);
  expect(runs[635]).toMatchObject({ offset: 1, firstRow: 0, firstPage: 635, count: 36 });
  expect(groups[316]!.runs[1]).toBe(runs[636]);
  expect(runs[636]!.offset).toBe(2);
  expect(groups[316]!.count).toBe(39);
});

test('the read budget counts directory entries, including a partial final page', () => {
  const { manifest } = singlePosition();
  const rows = Math.floor(2 ** 20 / 48) * 1024;
  manifest.runs.push([316, 1, 0, rows, 1]);
  manifest.hashes.push('f'.repeat(64));
  manifest.nodes += rows;
  manifest.edges += rows * 6;
  expect(indexManifest(manifest).runs[1]!.count).toBe(rows);
  manifest.runs[1]![3]++;
  manifest.nodes++;
  manifest.edges += 6;
  expect(() => indexManifest(manifest)).toThrow('Invalid Atlas range');
});

test('malformed records fail before a partially usable index can escape', () => {
  for (const bad of [
    null,
    {},
    'invalid',
    [348, 1, 1025, 40961],
    [348, 1, 1025, 40961, 3, 0],
    [348, 1, 1025, 40961.5, 3],
    [348, 1, 1025, 0, 3],
    [348, 1, 1025, 40961, 4],
    [348, 1, 1024, 40961, 3],
    [348, 1, 1026, 40961, 3],
    [316, 1, 1025, 40961, 3],
    [538, 2, 1025, 40961, 3],
    [62, 1, 1025, 40961, 3],
    [347, 1, 1025, 40961, 3],
    [-1, 1, 1025, 40961, 3],
    [635, 1, 1025, 40961, 3],
  ]) {
    const manifest = directory();
    Object.assign(manifest.runs, { 2: bad });
    expect(() => indexManifest(manifest)).toThrow(/Atlas range/);
  }
});

test('a layer cannot be skipped, revisited or empty, even with matching totals', () => {
  const { manifest: root } = singlePosition();
  root.runs[0]![1] = -1;
  expect(() => indexManifest(root)).toThrow('Invalid Atlas range');
  const manifest = directory();
  manifest.runs[3] = [538, 37, 0, 1, 44]; // Correct partition, wrong depth.
  expect(() => indexManifest(manifest)).toThrow('Invalid Atlas range');
  manifest.runs[3] = [126, 0, 0, 1, 44];
  manifest.edges += 2;
  expect(() => indexManifest(manifest)).toThrow('Invalid Atlas range');
  manifest.runs[3] = [538, 2, 0, 0, 44];
  manifest.nodes--;
  manifest.edges -= 7;
  expect(() => indexManifest(manifest)).toThrow('Invalid Atlas range');
});

test('the directory header, digest list and totals must agree with the runs', () => {
  const manifest = directory();
  expect(() => indexManifest(JSON.parse('null'))).toThrow('Incorrect Atlas directory');
  for (const bad of [
    { format: 'unknown' },
    { family: '' },
    { pageRows: 1 },
    { complete: 1 },
    { storage: 'raw' },
    { runs: null },
    { hashes: null },
    { hashes: [] },
    { runs: [], hashes: [] },
    { nodes: 1.5 },
    { edges: null },
  ]) {
    expect(() => indexManifest(Object.assign(directory(), bad))).toThrow(
      'Incorrect Atlas directory',
    );
  }
  for (const digest of [null, ['a'.repeat(64)], 'a'.repeat(63), 'a'.repeat(65), 'g'.repeat(64)]) {
    Object.assign(manifest.hashes, { 3: digest });
    expect(() => indexManifest(manifest)).toThrow('Invalid Atlas range');
  }
  for (const bad of [{ complete: true }, { nodes: 1 }, { edges: 7 }]) {
    expect(() => indexManifest({ ...directory(), ...bad })).toThrow('Graph counts differ');
  }
  const { manifest: root } = singlePosition();
  root.runs[0]![3] = root.nodes = 2;
  root.edges = 14;
  expect(() => indexManifest(root)).toThrow('Graph counts differ');
});
