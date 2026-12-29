import type { Run } from '../../src/engine/archive-index';
import {
  BUNDLE_PAGES,
  bundleName,
  KEY_BYTES,
  GRAPH_READ_BYTES,
  PAGE_ENTRY,
  PAGE_ROWS,
} from '../../src/engine/archive-format';
import { initState } from '../../src/engine/board';
import { expectedGraphFiles } from './inventory';
import { openNativeGraph } from './native';

async function writeFile(root: string, name: string, bytes: Uint8Array) {
  if (bytes.length > GRAPH_READ_BYTES) throw new Error(`Oversized graph file ${name}`);
  if ((await Bun.write(`${root}/${name}`, bytes)) !== bytes.length)
    throw new Error(`Short write of ${name}`);
}

/** Keep each directory and its bundles independently readable on a plain static host.
 * A bundle never crosses a run, so its contents are pinned by one directory digest. */
async function writeBundles(source: string, root: string, runs: readonly Run[]) {
  const pages = Bun.file(`${source}/pages`);
  for (const [i, run] of runs.entries()) {
    const { depth, firstRow, count, firstPage, pageCount, stride, digest } = run;
    const table = await pages
      .slice(firstPage * PAGE_ENTRY, (firstPage + pageCount) * PAGE_ENTRY)
      .bytes();
    if (table.length !== pageCount * PAGE_ENTRY || Bun.SHA256.hash(table, 'hex') !== digest)
      throw new Error(`Incorrect pages for run ${i}`);
    await writeFile(root, bundleName(digest), table);

    const layer = Bun.file(`${source}/layer-${depth}`);
    const pageBytes = PAGE_ROWS * stride;
    const limit = (firstRow + count) * stride;
    for (let j = 0; j < pageCount; j += BUNDLE_PAGES) {
      const offset = firstRow * stride + j * pageBytes;
      const stop = Math.min(limit, offset + BUNDLE_PAGES * pageBytes);
      if (stop - offset > GRAPH_READ_BYTES) throw new Error(`Oversized bundle in run ${i}`);
      const bytes = await layer.slice(offset, stop).bytes();
      if (bytes.length !== stop - offset) throw new Error(`Short read of layer-${depth}`);
      for (let pos = 0; pos < bytes.length; pos += pageBytes) {
        const entry = (j + pos / pageBytes) * PAGE_ENTRY;
        const expected = table.subarray(entry + KEY_BYTES, entry + PAGE_ENTRY);
        if (
          !Bun.deepEquals(
            table.subarray(entry, entry + KEY_BYTES),
            bytes.subarray(pos, pos + KEY_BYTES),
          ) ||
          Bun.SHA256.hash(bytes.subarray(pos, pos + pageBytes), 'hex') !== expected.toHex()
        )
          throw new Error(`Incorrect layer-${depth} at byte ${offset + pos}`);
      }
      const name = bundleName(digest, j / BUNDLE_PAGES);
      await writeFile(root, name, Bun.gzipSync(bytes, { level: 1 }));
    }
  }
}

/** Package only the public files named by a complete, compatible index. */
export async function packageGraph(source: string, root: string, maxFiles: number) {
  const { manifest, archive } = await openNativeGraph(source);
  expectedGraphFiles(archive.runs, maxFiles);
  if (!(await archive.find(initState()))) throw new Error('Missing empty starting position');
  await writeBundles(source, root, archive.runs);
  // Keep private build metadata out of the public manifest.
  const { format, family, complete, nodes, edges, pageRows, runs, hashes } = manifest;
  const packed = new TextEncoder().encode(
    JSON.stringify({
      format,
      family,
      complete,
      nodes,
      edges,
      pageRows,
      runs,
      hashes,
      storage: 'gzip-bundles',
    }),
  );
  await writeFile(root, 'index.json', packed);
  return { nodes: archive.nodes, edges: archive.edges };
}
