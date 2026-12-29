import { cycle } from '../src/engine/network';
import { FAMILY_PIN, sha256Hex } from '../src/engine/family';
import {
  KEY_BYTES,
  PAGE_ENTRY,
  PAGE_ROWS,
  RUN_FORMAT,
  type Manifest,
} from '../src/engine/archive-format';

// Valid empty-board record and directory for isolated archive tests.
export const first = Uint8Array.fromHex('0000000000000000000000000000007f00091a2b4d5e80');

export function singlePosition() {
  const pages = new Uint8Array(PAGE_ENTRY);
  pages.set(first.subarray(0, KEY_BYTES));
  pages.set(Uint8Array.fromHex(sha256Hex(first)), KEY_BYTES);
  const manifest: Manifest = {
    format: RUN_FORMAT,
    pageRows: PAGE_ROWS,
    family: FAMILY_PIN.sha256,
    nodes: 1,
    edges: 7,
    complete: false,
    runs: [[126, 0, 0, 1, 0]],
    hashes: [sha256Hex(pages)],
  };
  return { pages, manifest };
}

// All partitions, with shared directory digests to keep inventory fixtures small.
export function repeatingManifest() {
  const { manifest } = singlePosition();
  manifest.complete = true;
  manifest.storage = 'gzip-bundles';
  // At depth 35 both the cell class and the full bag recur. The first
  // 35 layers cover each partition exactly once, with one page per run.
  for (let depth = 1; depth <= 36; depth++) {
    let firstRow = 0;
    for (const { id, edges } of cycle) {
      if (Math.floor(id / 127) !== (2 * depth) % 5 || edges.length !== 7 - (depth % 7)) continue;
      const count = depth + 1;
      manifest.runs.push([id, depth, firstRow, count, manifest.runs.length]);
      manifest.hashes.push(manifest.hashes[0]!);
      manifest.nodes += count;
      manifest.edges += count * edges.length;
      firstRow += count;
    }
  }
  return manifest;
}
