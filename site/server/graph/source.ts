import { ARTIFACTS } from '../site.ts';

const INDEX_FILES = new Bun.Glob('{index.json,pages,layer-*}');

/** The local server and production packager consume the same native index. */
export function graphRoot() {
  return Bun.env.ATLAS_GRAPH || ARTIFACTS + 'graph';
}

export function graphFiles(root: string) {
  return INDEX_FILES.scanSync({ cwd: root, onlyFiles: true, followSymlinks: false });
}
