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
