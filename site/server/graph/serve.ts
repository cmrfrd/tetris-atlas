import type { Connect, Plugin } from 'vite';
import { GRAPH_READ_BYTES } from '../../src/engine/archive-format.ts';
import { graphFiles, graphRoot } from './source.ts';

/** Only regular files in this directory can be served. A wildcard scan
 * inspects directory entries without following a link to another artifact. */
function graphFile(root: string, name: string) {
  let manifest = false;
  let found = false;
  try {
    for (const entry of graphFiles(root)) {
      if (entry === 'index.json') manifest = true;
      if (entry === name) found = true;
      if (found && manifest) return Bun.file(`${root}/${name}`);
    }
  } catch (error) {
    if ((error as { code?: string }).code !== 'ENOENT') throw error;
  }
}

/** A mandatory, bounded range keeps large layers off the JS heap. */
export async function graphResponse(root: string, name: string, method: string, range?: string) {
  if (method !== 'GET' && method !== 'HEAD') return new Response(null, { status: 405 });
  if (!/^(index\.json|pages|layer-\d+)$/.test(name)) return new Response(null, { status: 404 });
  const manifest = name === 'index.json';
  const file = graphFile(root, name);
  if (!file) return new Response(null, { status: manifest ? 204 : 404 });
  const { size } = await file.stat();
  const headers = new Headers({ 'Cache-Control': 'no-store' });
  if (manifest && size > GRAPH_READ_BYTES) return new Response(null, { status: 413 });
  let start = 0;
  let end = size - 1;
  if (!manifest) {
    const match = /^bytes=(\d+)-(\d+)$/.exec(range ?? '');
    if (!match) return new Response(null, { status: 416 });
    start = Number(match[1]);
    end = Number(match[2]);
    if (end < start || end >= size || end - start >= GRAPH_READ_BYTES)
      return new Response(null, { status: 416 });
    headers.set('Accept-Ranges', 'bytes');
    headers.set('Content-Range', `bytes ${start}-${end}/${size}`);
  }
  headers.set('Content-Type', manifest ? 'application/json' : 'application/octet-stream');
  headers.set('Content-Length', String(end - start + 1));
  // Materialize the bounded slice before building the response. Reading the
  // body of a file-backed Response in the Vite adapter can lose its offset.
  const bytes = method === 'HEAD' ? null : await file.slice(start, end + 1).bytes();
  return new Response(bytes, { status: manifest ? 200 : 206, headers });
}

export function serveGraph(): Plugin {
  const root = graphRoot();
  function configure(server: { middlewares: Connect.Server }) {
    server.middlewares.use('/atlas', async (req, res, next) => {
      try {
        const name = req.url?.slice(1).split('?')[0] ?? '';
        const response = await graphResponse(root, name, req.method ?? '', req.headers.range);
        res.statusCode = response.status;
        response.headers.forEach((value, key) => res.setHeader(key, value));
        res.end(response.body ? await response.bytes() : undefined);
      } catch (error) {
        next(error);
      }
    });
  }
  return { name: 'atlas-graph', configureServer: configure, configurePreviewServer: configure };
}
