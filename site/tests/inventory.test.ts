import { afterEach, beforeEach, expect, test } from 'bun:test';
import { checkGraphInventory, expectedGraphFiles } from '../server/graph/inventory';
import { ARTIFACTS } from '../server/site';
import { bundleName, GRAPH_READ_BYTES } from '../src/engine/archive-format';
import { indexManifest } from '../src/engine/archive-index';
import { repeatingManifest, singlePosition } from './graph-fixture';

const root = ARTIFACTS + 'inventory-' + crypto.randomUUID();
const graph = root + '/atlas';
const index = graph + '/index.json';
const manifest = repeatingManifest();
const digest = manifest.hashes[0]!;
const directory = bundleName(digest);
const bundle = bundleName(digest, 0);
const budget = 3; // All runs share one directory and one bundle.

beforeEach(async () => {
  await Bun.write(index, JSON.stringify(manifest));
  // Inventory checks only names and file types. Packaging tests check the bytes.
  for (const name of [directory, bundle]) await Bun.write(graph + '/' + name, 'fixture');
});

afterEach(async () => {
  await Bun.$`rm -rf ${root}`;
});

test('shared files count once toward the graph budget', async () => {
  await expect(checkGraphInventory(graph, budget, 'reuse')).resolves.toBeUndefined();
  await expect(checkGraphInventory(graph, budget - 1, 'reuse')).rejects.toThrow('budget');
});

test('a partial final bundle counts as a separate file', () => {
  const { manifest } = singlePosition();
  const other = 'a'.repeat(64);
  // One extra row beyond a full 40-page bundle.
  manifest.runs.push([316, 1, 0, 40961, 1]);
  manifest.hashes.push(other);
  manifest.nodes += 40961;
  manifest.edges += 40961 * 6;
  const { runs } = indexManifest(manifest);
  expect(expectedGraphFiles(runs, 6)).toEqual(
    new Set([
      'index.json',
      directory,
      bundle,
      bundleName(other),
      bundleName(other, 0),
      bundleName(other, 1),
    ]),
  );
  expect(() => expectedGraphFiles(runs, 5)).toThrow('budget');
});

test('only a rebuild can repair missing files, even with a valid manifest', async () => {
  await Bun.file(graph + '/' + directory).delete();
  await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow(directory);
  await Bun.file(graph + '/' + bundle).delete();
  await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow('2 missing');
  await expect(checkGraphInventory(graph, budget, 'replace')).resolves.toBeUndefined();
});

test('a hidden file cannot stand in for a missing bundle', async () => {
  await Bun.file(graph + '/' + bundle).delete();
  await Bun.write(graph + '/.other', 'private');
  for (const mode of ['reuse', 'replace'] as const)
    await expect(checkGraphInventory(graph, budget, mode)).rejects.toThrow('.other');
});

test('reject links and directories even when their names match exactly', async () => {
  const saved = root + '/saved';
  for (const name of ['index.json', directory, bundle]) {
    const path = graph + '/' + name;
    await Bun.$`mv ${path} ${saved} && ln -s ${saved} ${path}`;
    await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow(name);
    await Bun.$`rm ${path} && mkdir ${path}`;
    await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow(name);
    await Bun.$`rmdir ${path} && mv ${saved} ${path}`;
  }
  await Bun.$`ln -s missing ${graph}/dangling`;
  await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow('dangling');
});

test('require a real graph directory and a regular manifest before reading it', async () => {
  const link = root + '/link';
  await expect(checkGraphInventory(link, budget, 'reuse')).rejects.toThrow('build:production');
  await Bun.$`ln -s ${graph} ${link}`;
  await expect(checkGraphInventory(link, budget, 'reuse')).rejects.toThrow('graph directory');
  await Bun.file(index).delete();
  await expect(checkGraphInventory(graph, budget, 'replace')).rejects.toThrow('index.json');
});

test('only complete, compatible packaged manifests within the read limit can be reused', async () => {
  for (const invalid of [{ complete: false }, { storage: undefined }]) {
    await Bun.write(index, JSON.stringify({ ...manifest, ...invalid }));
    await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow('packaged Atlas');
  }
  await Bun.write(index, JSON.stringify({ ...manifest, family: 'obsolete' }));
  await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow(
    'Incorrect Atlas directory',
  );
  await Bun.write(index, JSON.stringify(manifest).padEnd(GRAPH_READ_BYTES));
  await expect(checkGraphInventory(graph, budget, 'reuse')).resolves.toBeUndefined();
  await Bun.write(index, new Uint8Array(GRAPH_READ_BYTES + 1));
  await expect(checkGraphInventory(graph, budget, 'reuse')).rejects.toThrow('Oversized');
});
