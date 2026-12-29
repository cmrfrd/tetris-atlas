// File layout shared by the native index reader, Vite and the static packager.
import { PIECES } from './pieces.ts';

export const RUN_FORMAT = 'atlas/1';
export const KEY_BYTES = 16;
export const PAGE_ENTRY = KEY_BYTES + 32;
export const PAGE_ROWS = 1024;
export const GRAPH_READ_BYTES = 2 ** 20;
// Keep a decompressed bundle within the same budget as a directory read.
export const BUNDLE_PAGES = 40;

/** Compact on-disk form. Each run and its directory digest have the same array index. */
export interface Manifest {
  format: string;
  storage?: 'gzip-bundles';
  family: string;
  complete: boolean;
  pageRows: number;
  nodes: number;
  edges: number;
  runs: [partition: number, depth: number, firstRow: number, count: number, firstPage: number][];
  hashes: string[];
}

export function recordBytes(depth: number) {
  return KEY_BYTES + PIECES.length - (depth % PIECES.length);
}

/** Directory digests also identify all of the pages they cover. */
export function bundleName(digest: string, bundle?: number) {
  return bundle === undefined
    ? `pages-${digest}.bin`
    : `layer-${digest}-${BUNDLE_PAGES}-${bundle}.bin`;
}
