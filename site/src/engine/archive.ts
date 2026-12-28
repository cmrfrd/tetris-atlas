// Random access to the breadth-first files produced by site/graph. State
// identity is the complete board plus its normalized pre-draw mask.
import { draw, nodeValid, type State } from './board';
import { stateId } from './state-id';
import { FAMILY_PIN, sha256Hex } from './family';
import { CorruptPage, GraphRequest } from './graph-request';
import { classAfter, classOf, cycle, PARTITIONS, projectPartition } from './network';
import { FULL_BAG, PIECES, actions, pieceMask, rustDegrees } from './pieces';
import { placement, type Edge, type Vertex } from './routes';
import {
  BUNDLE_PAGES,
  GRAPH_READ_BYTES,
  KEY_BYTES,
  PAGE_ENTRY,
  PAGE_ROWS,
  RUN_FORMAT,
  bundleName,
  recordBytes,
  type Manifest,
} from './archive-format';

const CACHE_BYTES = GRAPH_READ_BYTES;
const COLUMN_BITS = 12n;
const COLUMN_MASK = (1n << COLUMN_BITS) - 1n;
const CATALOG = PIECES.flatMap((piece) =>
  [...actions(piece)]
    .sort((a, b) => rustDegrees(piece, a.rotation) - rustDegrees(piece, b.rotation))
    .map((move) => ({ piece, move })),
);

interface Range {
  depth: number;
  start: number;
  count: number;
  page: number;
  digest: string;
  offset: number;
}

export interface Collection {
  id: number;
  count: number;
  runs: Range[];
}

export interface RecordNode extends Vertex {
  group: number;
  index: number;
  depth: number;
}

export type ReadBytes = (
  name: string,
  offset: number,
  size: number,
  request: GraphRequest,
  cache: RequestCache,
) => Promise<Uint8Array>;

function hex(bytes: Uint8Array) {
  return Array.from(bytes, (v) => v.toString(16).padStart(2, '0')).join('');
}

function keyAt(data: Uint8Array, offset: number) {
  const view = new DataView(data.buffer, data.byteOffset + offset, KEY_BYTES);
  return view.getBigUint64(0, true) + (view.getBigUint64(8, true) << 64n);
}

/** The on-disk index packs twelve rows per column, independently of the public State ID. */
export function physicalKey(state: State) {
  if (!nodeValid(state)) return;
  const { board, remaining } = state;
  let key = BigInt(remaining || FULL_BAG);
  for (let i = board.length - 1; i >= 0; i--) {
    if (board[i]! > Number(COLUMN_MASK)) return;
    key = (key << COLUMN_BITS) | BigInt(board[i]!);
  }
  return key;
}

function decode(key: bigint): State {
  const board = new Uint32Array(10);
  for (let i = 0; i < board.length; i++) {
    board[i] = Number(key & COLUMN_MASK);
    key >>= COLUMN_BITS;
  }
  const remaining = Number(key);
  if (!remaining || !nodeValid({ board, remaining })) throw new Error('Invalid board record');
  return { board, remaining };
}

/** Interpret the Rust placement IDs in engine order, then recompute each
 * directed successor with the same drop and clear functions as live play. */
export function vertex(bytes: Uint8Array): Vertex {
  const state = decode(keyAt(bytes, 0));
  const id = stateId(state);
  const edges: Edge[] = [];
  let cursor = KEY_BYTES;
  for (const piece of PIECES) {
    if (!(state.remaining & pieceMask(piece))) continue;
    const choice = CATALOG[bytes[cursor++]!];
    if (choice?.piece !== piece) throw new Error('Incorrect move for draw');
    edges.push(placement(id, draw(state, piece)!, choice.move));
  }
  if (cursor !== bytes.length) throw new Error('Incorrect record length');
  return { id, state, edges };
}

function floorIndex(bytes: Uint8Array, stride: number, key: bigint) {
  let lo = 0;
  let hi = bytes.length / stride;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (keyAt(bytes, mid * stride) <= key) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

/** Validate the directory independently of how the underlying bytes are served. */
export function indexGroups(manifest: Manifest) {
  // A network dot and a browser list share a single family-local address space.
  const groups: Collection[] = cycle.map(({ id }) => ({ id, count: 0, runs: [] }));
  const { format, storage, pageRows, family, runs, hashes, complete, nodes, edges } = manifest;
  if (
    format !== RUN_FORMAT ||
    (storage !== undefined && storage !== 'gzip-bundles') ||
    family !== FAMILY_PIN.sha256 ||
    pageRows !== PAGE_ROWS ||
    typeof complete !== 'boolean' ||
    !Array.isArray(runs) ||
    !Array.isArray(hashes) ||
    runs.length !== hashes.length ||
    !runs.length ||
    !Number.isSafeInteger(nodes) ||
    !Number.isSafeInteger(edges)
  ) {
    throw new Error('Incorrect Atlas directory');
  }
  let total = 0;
  let links = 0;
  let next = 0;
  let layer = -1;
  let row = 0;
  for (const [i, record] of runs.entries()) {
    const [partition, depth, start, count, page] = record;
    const digest = hashes[i]!;
    const residue = classOf(partition);
    const target = cycle[partition];
    if (
      record.length !== 5 ||
      !record.every(Number.isSafeInteger) ||
      partition < 0 ||
      partition >= PARTITIONS ||
      !target ||
      count < 1 ||
      Math.ceil(count / PAGE_ROWS) * PAGE_ENTRY > GRAPH_READ_BYTES ||
      depth < 0 ||
      depth < layer ||
      depth > layer + 1 ||
      page !== next ||
      target.edges.length !== recordBytes(depth) - KEY_BYTES ||
      residue !== classAfter(depth) ||
      typeof digest !== 'string' ||
      !/^[\da-f]{64}$/.test(digest)
    )
      throw new Error('Invalid Atlas range');
    if (depth !== layer) row = 0;
    const group = groups[partition]!;
    if (start !== row || group.runs.at(-1)?.depth === depth)
      throw new Error('Overlapping Atlas ranges');
    group.runs.push({ depth, start, count, page, digest, offset: group.count });
    group.count += count;
    layer = depth;
    row += count;
    total += count;
    links += count * target.edges.length;
    next += Math.ceil(count / PAGE_ROWS);
  }
  if (
    runs[0]![3] !== 1 ||
    total !== nodes ||
    links !== edges ||
    (complete && groups.some((part) => !part.count))
  )
    throw new Error('Graph counts differ');
  return groups;
}

export class Archive {
  readonly groups: Collection[];
  readonly complete: boolean;
  readonly nodes: number;
  readonly edges: number;
  private readonly bundled: boolean;

  private cache = new Map<string, Uint8Array>();
  private readonly damaged = new Set<string>();
  private bytes = 0;

  constructor(
    manifest: Manifest,
    private read: ReadBytes,
  ) {
    this.groups = indexGroups(manifest);
    this.bundled = manifest.storage === 'gzip-bundles';
    this.nodes = manifest.nodes;
    this.edges = manifest.edges;
    this.complete = manifest.complete;
  }

  get cachedBytes() {
    return this.bytes;
  }

  private async load(
    name: string,
    offset: number,
    size: number,
    digest: string,
    request: GraphRequest,
  ) {
    if (size < 1 || size > GRAPH_READ_BYTES) throw new Error('Graph read outside budget');
    request.signal?.throwIfAborted();
    const cached = this.cache.get(digest);
    // A digest authenticates the bytes, but the expected length belongs to the run.
    if (cached) {
      if (cached.length !== size) throw new Error('Incorrect graph page');
      return cached;
    }
    // Immutable HTTP responses can outlive a failed decode. Bypass the browser
    // cache for this file until it supplies verified bytes, even on a later click.
    let data: Uint8Array;
    try {
      const cache = this.damaged.has(name) ? 'reload' : 'default';
      data = await this.read(name, offset, size, request, cache);
      request.signal?.throwIfAborted();
      if (data.length !== size || sha256Hex(data) !== digest)
        throw new CorruptPage('Incorrect graph page');
      this.damaged.delete(name);
    } catch (error) {
      if (error instanceof CorruptPage) this.damaged.add(name);
      throw error;
    }
    if (!this.cache.has(digest)) {
      while (this.bytes + size > CACHE_BYTES) {
        const first = this.cache.keys().next().value!;
        this.bytes -= this.cache.get(first)!.length;
        this.cache.delete(first);
      }
      this.cache.set(digest, data);
      this.bytes += size;
    }
    return data;
  }

  private directory(run: Range, request: GraphRequest) {
    return this.load(
      this.bundled ? bundleName(run.digest) : 'pages',
      this.bundled ? 0 : run.page * PAGE_ENTRY,
      Math.ceil(run.count / PAGE_ROWS) * PAGE_ENTRY,
      run.digest,
      request,
    );
  }

  private async page(run: Range, table: Uint8Array, page: number, request: GraphRequest) {
    const stride = recordBytes(run.depth);
    const start = page * PAGE_ROWS;
    const n = Math.min(PAGE_ROWS, run.count - start);
    const digest = hex(table.subarray(page * PAGE_ENTRY + KEY_BYTES, (page + 1) * PAGE_ENTRY));
    const rows = await this.load(
      this.bundled ? bundleName(run.digest, Math.floor(page / BUNDLE_PAGES)) : `layer-${run.depth}`,
      (this.bundled ? (page % BUNDLE_PAGES) * PAGE_ROWS : run.start + start) * stride,
      n * stride,
      digest,
      request,
    );
    return { rows, stride };
  }

  private record(group: number, run: Range, local: number, bytes: Uint8Array): RecordNode {
    const node = vertex(bytes);
    if (projectPartition(node.state) !== group) throw new Error('Mismatched Atlas position');
    return { ...node, depth: run.depth, group, index: local + run.offset };
  }

  /** One slot per indexed position, in network partition order.
   * Sampling this range gives a large group proportionally more weight. */
  async atRank(rank: number, signal?: AbortSignal): Promise<RecordNode> {
    if (!Number.isSafeInteger(rank) || rank < 0 || rank >= this.nodes)
      throw new RangeError('Position outside graph');
    for (const group of this.groups) {
      if (rank < group.count) return this.at(group.id, rank, signal);
      rank -= group.count;
    }
    throw new Error('Graph counts differ');
  }

  /** Index within a remaining bag and cell class, concatenating ranges in breadth-first order. */
  async at(group: number, index: number, signal?: AbortSignal | GraphRequest): Promise<RecordNode> {
    const run = this.groups[group]?.runs.find(
      (r) => index >= r.offset && index < r.offset + r.count,
    );
    if (!run || !Number.isSafeInteger(index)) throw new Error('Position outside graph');
    const local = index - run.offset;
    const request = signal instanceof GraphRequest ? signal : new GraphRequest(signal);
    const table = await this.directory(run, request);
    const { rows, stride } = await this.page(run, table, Math.floor(local / PAGE_ROWS), request);
    const i = (local % PAGE_ROWS) * stride;
    return this.record(group, run, local, rows.subarray(i, i + stride));
  }

  /** A destination may have been reached much earlier on a different path.
   * Search every compatible depth and insist on exact key equality. */
  async find(state: State, signal?: AbortSignal | GraphRequest): Promise<RecordNode | undefined> {
    const key = physicalKey(state);
    if (key === undefined) return;
    const group = this.groups[projectPartition(state)];
    if (!group) return; // Odd cell counts have no partition.
    const request = signal instanceof GraphRequest ? signal : new GraphRequest(signal);
    for (const run of group.runs) {
      const table = await this.directory(run, request);
      const page = floorIndex(table, PAGE_ENTRY, key);
      if (page < 0) continue;
      const { rows, stride } = await this.page(run, table, page, request);
      const i = floorIndex(rows, stride, key);
      if (i >= 0 && keyAt(rows, i * stride) === key) {
        return this.record(
          group.id,
          run,
          page * PAGE_ROWS + i,
          rows.subarray(i * stride, (i + 1) * stride),
        );
      }
    }
    return undefined;
  }
}

// Bound the decoded size even when a response is compressed or omits Content-Length.
async function readBounded(
  body: ReadableStream<Uint8Array> | null,
  limit: number,
): Promise<Uint8Array<ArrayBuffer>> {
  const reader = body?.getReader();
  if (!reader) throw new Error('Missing graph bytes');
  const bytes = new Uint8Array(limit);
  let used = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) return bytes.subarray(0, used);
    if (used + value.byteLength > limit) {
      await reader.cancel();
      throw new CorruptPage('Oversized graph response');
    }
    bytes.set(value, used);
    used += value.byteLength;
  }
}

export async function openArchive(signal: AbortSignal): Promise<Archive | undefined> {
  if (!/^https?:$/.test(location.protocol)) return;
  const base = new URL('atlas/', location.href);
  const index = await new GraphRequest(signal).fetch(new URL('index.json', base), {
    cache: 'no-cache',
  });
  // Only an explicit no-content response opts an HTTP viewer into standalone play.
  if (index.status === 204) return;
  if (!index.ok || !index.headers.get('content-type')?.includes('application/json')) {
    throw new Error('Atlas directory unavailable');
  }
  if (Number(index.headers.get('content-length')) > GRAPH_READ_BYTES) {
    await index.body?.cancel();
    throw new Error('Oversized Atlas directory');
  }
  const manifest: Manifest = JSON.parse(
    new TextDecoder().decode(await readBounded(index.body, GRAPH_READ_BYTES)),
  );
  if (manifest.storage === 'gzip-bundles') {
    return new Archive(manifest, async (name, offset, size, request, cache) => {
      const response = await request.fetch(new URL(name, base), { cache });
      if (response.status !== 200 || !response.body) {
        await response.body?.cancel();
        throw new Error('Missing static graph file');
      }
      if (name.startsWith('pages-')) return readBounded(response.body, size);
      // Stream into the decoder to avoid a second full bundle and Blob on every miss.
      let received = 0;
      const limit = new TransformStream<Uint8Array<ArrayBuffer>, BufferSource>({
        transform(chunk, controller) {
          received += chunk.byteLength;
          if (received > GRAPH_READ_BYTES) throw new CorruptPage('Oversized graph response');
          controller.enqueue(chunk);
        },
      });
      const stream = response.body.pipeThrough(limit).pipeThrough(new DecompressionStream('gzip'));
      let bytes: Uint8Array;
      try {
        bytes = await readBounded(stream, GRAPH_READ_BYTES);
      } catch (error) {
        request.signal?.throwIfAborted();
        if (error instanceof TypeError)
          throw new CorruptPage('Invalid graph bundle', { cause: error });
        throw error;
      }
      // Retain only the selected page in the cache.
      return bytes.slice(offset, offset + size);
    });
  }
  return new Archive(manifest, async (name, offset, size, request, cache) => {
    const end = offset + size - 1;
    const headers = { Range: `bytes=${offset}-${end}` };
    const result = await request.fetch(new URL(name, base), { headers, cache });
    const length = result.headers.get('content-length');
    if (
      result.status !== 206 ||
      (length !== null && Number(length) !== size) ||
      !result.headers.get('content-range')?.startsWith(`bytes ${offset}-${end}/`)
    ) {
      await result.body?.cancel();
      throw new Error('The Atlas needs byte ranges');
    }
    const bytes = await readBounded(result.body, size);
    if (bytes.length !== size) throw new CorruptPage('Short graph response');
    return bytes;
  });
}
