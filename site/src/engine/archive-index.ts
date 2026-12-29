import {
  GRAPH_READ_BYTES,
  KEY_BYTES,
  PAGE_ENTRY,
  PAGE_ROWS,
  RUN_FORMAT,
  recordBytes,
  type Manifest,
} from './archive-format';
import { FAMILY_PIN } from './family';
import { classAfter, classOf, cycle } from './network';

/** One partition at one depth. Rows are layer-local, pages are global,
 * and the browser's offset counts earlier rows in this partition. */
class Run {
  readonly partition: number;
  readonly depth: number;
  readonly firstRow: number;
  readonly count: number;
  readonly firstPage: number;

  constructor(
    record: Manifest['runs'][number],
    readonly digest: string,
    readonly offset: number,
  ) {
    [this.partition, this.depth, this.firstRow, this.count, this.firstPage] = record;
  }

  get pageCount() {
    return Math.ceil(this.count / PAGE_ROWS);
  }

  get stride() {
    return recordBytes(this.depth);
  }
}

export type { Run };

interface Group {
  readonly id: number;
  readonly count: number;
  readonly runs: readonly Run[];
}

/** File order and browser order share the same runs, even when a partition
 * recurs in a later layer. Only the manifest uses positional fields. */
export function indexManifest(manifest: Manifest): {
  groups: readonly Group[];
  runs: readonly Run[];
} {
  if (!manifest) throw new Error('Incorrect Atlas directory');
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
  )
    throw new Error('Incorrect Atlas directory');

  const groups = cycle.map(({ id }) => ({ id, count: 0, runs: new Array<Run>() }));
  const ordered = new Array<Run>(runs.length);
  let total = 0;
  let links = 0;
  let nextPage = 0;
  let layer = -1;
  let nextRow = 0;
  for (let i = 0; i < runs.length; i++) {
    const record = runs[i]!;
    if (!Array.isArray(record) || record.length !== 5 || !record.every(Number.isSafeInteger))
      throw new Error('Invalid Atlas range');
    const [partition] = record;
    const group = groups[partition];
    if (!group) throw new Error('Invalid Atlas range');
    const run = new Run(record, hashes[i]!, group.count);
    const { depth, firstRow, count, firstPage, pageCount, digest } = run;
    const replies = run.stride - KEY_BYTES;
    if (
      count < 1 ||
      pageCount * PAGE_ENTRY > GRAPH_READ_BYTES ||
      depth < 0 ||
      depth < layer ||
      depth > layer + 1 ||
      firstPage !== nextPage ||
      cycle[partition]!.edges.length !== replies ||
      classOf(partition) !== classAfter(depth) ||
      typeof digest !== 'string' ||
      !/^[\da-f]{64}$/.test(digest)
    )
      throw new Error('Invalid Atlas range');
    if (depth !== layer) nextRow = 0;
    if (firstRow !== nextRow || group.runs.at(-1)?.depth === depth)
      throw new Error('Overlapping Atlas ranges');

    ordered[i] = run;
    group.runs.push(run);
    group.count += count;
    layer = depth;
    nextRow += count;
    nextPage += pageCount;
    total += count;
    links += count * replies;
  }
  if (
    ordered[0]!.count !== 1 ||
    total !== nodes ||
    links !== edges ||
    (complete && groups.some((group) => !group.count))
  )
    throw new Error('Graph counts differ');
  return { groups, runs: ordered };
}
