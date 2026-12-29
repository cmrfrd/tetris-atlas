import { lstatSync, readdirSync } from 'fs';
import {
  BUNDLE_PAGES,
  GRAPH_READ_BYTES,
  bundleName,
  type Manifest,
} from '../../src/engine/archive-format';
import { indexManifest, type Run } from '../../src/engine/archive-index';

/** Shared directory digests produce the same file names and count only once. */
export function expectedGraphFiles(runs: readonly Run[], budget: number) {
  const files = new Set(['index.json']);
  for (const { digest, pageCount } of runs) {
    files.add(bundleName(digest));
    const bundles = Math.ceil(pageCount / BUNDLE_PAGES);
    for (let part = 0; part < bundles; part++) files.add(bundleName(digest, part));
    if (files.size > budget) throw new Error(`Graph exceeds file budget of ${budget}`);
  }
  return files;
}

/** Reuse requires every file. Replacement can repair missing bundles but must
 * still recognize the manifest and every entry it would remove. */
export async function checkGraphInventory(
  root: string,
  budget: number,
  purpose: 'reuse' | 'replace',
) {
  const directory = lstatSync(root, { throwIfNoEntry: false });
  if (!directory) throw new Error('Missing production graph. Run bun run build:production first.');
  if (!directory.isDirectory()) throw new Error(`Expected a graph directory at ${root}`);
  const entries = readdirSync(root, { withFileTypes: true });
  if (!entries.some((entry) => entry.name === 'index.json' && entry.isFile()))
    throw new Error(`Expected a regular atlas/index.json in ${root}`);

  const file = Bun.file(`${root}/index.json`);
  if (file.size > GRAPH_READ_BYTES) throw new Error('Oversized production directory');
  const index: Manifest = await file.json();
  const { runs } = indexManifest(index);
  if (index.storage !== 'gzip-bundles' || !index.complete)
    throw new Error(`Expected a packaged Atlas at ${root}`);

  const missing = expectedGraphFiles(runs, budget);
  for (const entry of entries) {
    if (!entry.isFile() || !missing.delete(entry.name))
      throw new Error(`Unexpected release entry: atlas/${entry.name}`);
  }
  if (purpose !== 'replace' && missing.size) {
    const first = missing.values().next().value;
    throw new Error(
      `Missing graph asset atlas/${first} (${missing.size} missing). Run bun run build:production.`,
    );
  }
}
