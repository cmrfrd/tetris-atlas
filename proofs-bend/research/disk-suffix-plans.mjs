// Untrusted discovery storage. Tagged spool references are NOT certificate IDs.
import assert from 'node:assert/strict';
import {openSync, closeSync, readSync, writeSync, statSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {join} from 'node:path';

export const ROW_BYTES = 104, EXTERNAL = 0x80000000;
export class PlanLimit extends Error {
  constructor() { super('POSITIVE_ROW_CAP_UNKNOWN'); }
}
export function fileSha(path) {
  const fd = openSync(path, 'r'), digest = createHash('sha256'), buffer = Buffer.alloc(65536);
  try {
    let count;
    while ((count = readSync(fd, buffer, 0, buffer.length, null)) > 0)
      digest.update(buffer.subarray(0, count));
    return digest.digest('hex');
  } finally { closeSync(fd); }
}
const uint = n => Number.isInteger(n) && n >= 0 && n <= 0xffffffff;
function readRow(fd, id) {
  const bytes = Buffer.alloc(ROW_BYTES);
  assert.equal(readSync(fd, bytes, 0, ROW_BYTES, (id - 1) * ROW_BYTES), ROW_BYTES);
  return Array.from({length: 26}, (_, i) => bytes.readUInt32LE(i * 4));
}
function writeRow(fd, row, id) {
  assert.equal(row.length, 26); assert(row.every(uint));
  const buffer = Buffer.alloc(ROW_BYTES);
  row.forEach((n, i) => buffer.writeUInt32LE(n, i * 4));
  let offset = 0;
  while (offset < ROW_BYTES) {
    const count = writeSync(fd, buffer, offset, ROW_BYTES - offset, (id - 1) * ROW_BYTES + offset);
    assert(count > 0); offset += count;
  }
}
export class DiskPlans {
  constructor(folder, sources, rowCap = 65536) {
    assert(Number.isInteger(rowCap) && rowCap >= 1 && rowCap <= 65536);
    assert(Array.isArray(sources) && sources.length >= 1 && sources.length <= 4096);
    for (const source of sources) assert(Number.isInteger(source.rows) && source.rows >= 1 && source.rows <= 65536);
    this.sources = sources; this.cap = rowCap; this.rows = 0;
    this.file = join(folder, 'generated.bin'); this.fd = openSync(this.file, 'wx+');
  }
  external(source, row) {
    assert(Number.isInteger(source) && source >= 0 && source < this.sources.length);
    assert(Number.isInteger(row) && row >= 1 && row <= this.sources[source].rows);
    return EXTERNAL + source * 65536 + row - 1;
  }
  decodeExternal(ref) {
    assert(uint(ref) && ref >= EXTERNAL);
    const value = ref - EXTERNAL, source = Math.floor(value / 65536), row = value % 65536 + 1;
    assert.equal(this.external(source, row), ref);
    return {source, row};
  }
  append(words, rank, moves, refs) {
    if (this.rows === this.cap) throw new PlanLimit();
    assert(words.length === 11 && words.every(uint));
    assert(Number.isInteger(rank) && rank >= 1 && rank <= 7);
    assert(moves.length === 7 && moves.every(m => Number.isInteger(m) && m >= 0 && m <= 40));
    assert(refs.length === 7 && refs.every(uint));
    const id = this.rows + 1;
    for (const ref of refs) {
      if (ref >= EXTERNAL) this.decodeExternal(ref);
      else assert(ref < id, 'spool reference must be postorder');
    }
    writeRow(this.fd, [...words, rank, ...moves, ...refs], id); this.rows = id;
    return id;
  }
  // Only the root-reachable projection is exported. All provisional generated
  // rows still count toward the combined generated-plus-imported row cap.
  project(root, folder) {
    assert(Number.isInteger(root) && root >= 1 && root <= this.rows);
    const file = join(folder, 'nodes.bin'), fd = openSync(file, 'wx');
    const mapped = new Map(), sourceFds = new Map(), verified = new Set();
    let rows = 0, imported = 0;
    const sourceRow = (source, id) => {
      const info = this.sources[source];
      assert(info && Number.isInteger(id) && id >= 1 && id <= info.rows);
      if (!verified.has(source)) {
        assert.equal(statSync(info.table).size, info.rows * ROW_BYTES);
        assert.equal(fileSha(info.table), info.tableSha256); verified.add(source);
      }
      if (!sourceFds.has(source)) {
        if (sourceFds.size === 8) {
          const old = sourceFds.keys().next().value;
          closeSync(sourceFds.get(old)); sourceFds.delete(old);
        }
        sourceFds.set(source, openSync(info.table, 'r'));
      }
      return readRow(sourceFds.get(source), id);
    };
    const visit = ref => {
      if (ref === 0) return 0;
      const external = ref >= EXTERNAL ? this.decodeExternal(ref) : null;
      assert(external || (Number.isInteger(ref) && ref >= 1 && ref <= this.rows));
      const row = external ? sourceRow(external.source, external.row) : readRow(this.fd, ref);
      const key = row.slice(0, 12).join(',');
      if (mapped.has(key)) return mapped.get(key);
      assert(row[11] >= 1 && row[11] <= 7);
      if (external) {
        if (this.rows + imported === this.cap) throw new PlanLimit();
        imported++;
      }
      const next = row.slice();
      for (let piece = 0; piece < 7; piece++) {
        const child = row[19 + piece];
        if (!child) continue;
        if (external) {
          assert(child < external.row, 'source reference must be postorder');
          const childRow = sourceRow(external.source, child);
          assert.equal(childRow[11], row[11] - 1);
          next[19 + piece] = visit(this.external(external.source, child));
        } else {
          let childRow;
          if (child < EXTERNAL) {
            assert(child < ref); childRow = readRow(this.fd, child);
          } else {
            const origin = this.decodeExternal(child);
            childRow = sourceRow(origin.source, origin.row);
          }
          assert.equal(childRow[11], row[11] - 1, 'spool rank must decrease');
          next[19 + piece] = visit(child);
        }
      }
      assert(rows < this.cap);
      writeRow(fd, next, ++rows); mapped.set(key, rows); return rows;
    };
    try {
      const rootId = visit(root);
      assert(this.rows + imported <= this.cap);
      return {table: file, sha256: fileSha(file), rows, root: rootId,
              importedRows: imported, generatedRows: this.rows,
              combinedPositiveRows: this.rows + imported, sources: [...verified]};
    } finally {
      closeSync(fd); for (const sourceFd of sourceFds.values()) closeSync(sourceFd);
    }
  }
  close() {
    if (this.fd !== null) { closeSync(this.fd); this.fd = null; }
    assert.equal(statSync(this.file).size, this.rows * ROW_BYTES);
    return {format: 'tagged-suffix-spool-u32x26-v1', file: this.file,
            rows: this.rows, bytes: this.rows * ROW_BYTES, sha256: fileSha(this.file)};
  }
}
