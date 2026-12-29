import { Archive } from '../../src/engine/archive';
import { GRAPH_READ_BYTES, PAGE_ENTRY, type Manifest } from '../../src/engine/archive-format';
import { graphFiles, graphRoot } from './source';

/**
 * Validate the native index and file sizes without reading the layers.
 * Development previews can be partial. Packaging and indexed tests require every layer.
 */
export async function openNativeGraph(source = graphRoot()) {
  const index = Bun.file(`${source}/index.json`);
  if (!(await index.exists()))
    throw new Error(`No graph index in ${source}. Set ATLAS_GRAPH or build the index first.`);
  const files = new Set(graphFiles(source));
  if (!files.has('index.json')) throw new Error('Expected a regular index.json file');
  if (index.size > GRAPH_READ_BYTES) throw new Error('Oversized Atlas directory');
  const manifest: Manifest = await index.json().catch((cause) => {
    throw new Error(`Cannot read graph index at ${source}/index.json`, { cause });
  });
  if (manifest?.storage !== undefined) throw new Error('Expected the original graph directory');
  const read = (name: string, offset: number, size: number) =>
    Bun.file(`${source}/${name}`)
      .slice(offset, offset + size)
      .bytes();
  const archive = new Archive(manifest, read);
  if (!archive.complete) throw new Error(`Expected a complete graph index at ${source}`);

  const sizes = new Map<string, number>();
  for (const { depth, firstRow, count, stride, firstPage, pageCount } of archive.runs) {
    sizes.set(`layer-${depth}`, (firstRow + count) * stride);
    sizes.set('pages', (firstPage + pageCount) * PAGE_ENTRY);
  }
  for (const [name, size] of sizes) {
    if (!files.has(name)) throw new Error(`Missing graph file ${name}`);
    if (Bun.file(`${source}/${name}`).size !== size) throw new Error(`Incorrect size for ${name}`);
  }
  return { manifest, archive, read };
}
