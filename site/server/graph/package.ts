import { Archive } from '../../src/engine/archive';
import { indexManifest, type Run } from '../../src/engine/archive-index';
import {
  BUNDLE_PAGES,
  bundleName,
  KEY_BYTES,
  GRAPH_READ_BYTES,
  PAGE_ENTRY,
  PAGE_ROWS,
  type Manifest,
} from '../../src/engine/archive-format';
import { initState } from '../../src/engine/board';
import { graphFiles } from './source';

/** Bound the inventory as well as the individual reads. */
function graphAssets(runs: readonly Run[], budget: number) {
  const files = new Set(['index.json']);
  for (const { digest, pageCount } of runs) {
    files.add(bundleName(digest));
    const bundles = Math.ceil(pageCount / BUNDLE_PAGES);
    for (let part = 0; part < bundles; part++) files.add(bundleName(digest, part));
    if (files.size > budget) throw new Error(`Graph exceeds file budget of ${budget}`);
  }
  return files;
}

/** Check an existing release without decompressing its graph again. */
export async function packagedAssets(root: string, budget: number) {
  const file = Bun.file(`${root}/index.json`);
  if (!(await file.exists()))
    throw new Error('Missing production graph. Run bun run build:production first.');
  if (file.size > GRAPH_READ_BYTES) throw new Error('Oversized production directory');
  const index: Manifest = await file.json();
  const { runs } = indexManifest(index);
  if (index.storage !== 'gzip-bundles' || !index.complete)
    throw new Error(`Expected a packaged Atlas at ${root}`);
  return graphAssets(runs, budget);
}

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
  const index = Bun.file(`${source}/index.json`);
  if (!(await index.exists()))
    throw new Error(`No graph index in ${source}. Set ATLAS_GRAPH or build the index first.`);
  const files = new Set(graphFiles(source));
  if (!files.has('index.json')) throw new Error('Expected a regular index.json file');
  if (index.size > GRAPH_READ_BYTES) throw new Error('Oversized Atlas directory');
  const manifest: Manifest = await index.json();
  if (manifest?.storage !== undefined) throw new Error('Expected the original graph directory');
  const archive = new Archive(manifest, (name, offset, size) =>
    Bun.file(`${source}/${name}`)
      .slice(offset, offset + size)
      .bytes(),
  );
  if (!archive.complete) throw new Error('Production requires a complete graph index');

  const sizes = new Map<string, number>();
  for (const { depth, firstRow, count, stride, firstPage, pageCount } of archive.runs) {
    sizes.set(`layer-${depth}`, (firstRow + count) * stride);
    sizes.set('pages', (firstPage + pageCount) * PAGE_ENTRY);
  }
  for (const [name, size] of sizes) {
    if (!files.has(name)) throw new Error(`Missing graph file ${name}`);
    if (Bun.file(`${source}/${name}`).size !== size) throw new Error(`Incorrect size for ${name}`);
  }
  graphAssets(archive.runs, maxFiles);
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
