// Untrusted bounded-duration discovery storage. Every exported graph needs replay.
import assert from 'node:assert/strict';
import {openSync, closeSync, readSync, writeSync, statSync} from 'node:fs';
import {join} from 'node:path';
import {fileSha, PlanLimit, ROW_BYTES} from './disk-suffix-plans.mjs';

const uint = n => Number.isInteger(n) && n >= 0 && n <= 0xffffffff;
function readRow(fd, id) {
  const bytes = Buffer.alloc(ROW_BYTES);
  assert.equal(readSync(fd, bytes, 0, ROW_BYTES, (id - 1) * ROW_BYTES), ROW_BYTES);
  return Array.from({length: 26}, (_, i) => bytes.readUInt32LE(4 * i));
}
function writeRow(fd, row, id) {
  assert(row.length === 26 && row.every(uint));
  const bytes = Buffer.alloc(ROW_BYTES);
  row.forEach((value, i) => bytes.writeUInt32LE(value, 4 * i));
  let offset = 0;
  while (offset < ROW_BYTES) {
    const n = writeSync(fd, bytes, offset, ROW_BYTES - offset, (id - 1) * ROW_BYTES + offset);
    assert(n > 0); offset += n;
  }
}

export class BoundedPlans {
  constructor(folder, sources, rowCap = 65536) {
    assert(Number.isInteger(rowCap) && rowCap >= 1 && rowCap <= 65536);
    assert(Array.isArray(sources) && sources.length >= 1 && sources.length <= 4096);
    for (const source of sources) assert(Number.isInteger(source.rows) && source.rows >= 1 && source.rows <= 65536);
    this.sources = sources; this.cap = rowCap; this.rows = 0; this.copiedRows = 0;
    this.file = join(folder, 'generated.bin'); this.fd = openSync(this.file, 'wx+');
    this.sourceFds = new Map(); this.verified = new Set(); this.imported = new Map();
    this.peakOpenSources = 0; this.closed = false;
  }
  source(source) {
    assert(Number.isInteger(source) && source >= 0 && source < this.sources.length);
    const item = this.sources[source];
    if (!this.verified.has(source)) {
      assert.equal(statSync(item.table).size, item.rows * ROW_BYTES);
      assert(statSync(item.table).size <= 8388608);
      assert.equal(fileSha(item.table), item.tableSha256, 'SOURCE_IDENTITY');
      this.verified.add(source);
    }
    if (this.sourceFds.has(source)) {
      const fd = this.sourceFds.get(source);
      this.sourceFds.delete(source); this.sourceFds.set(source, fd); return fd;
    }
    if (this.sourceFds.size === 8) {
      const oldest = this.sourceFds.keys().next().value;
      closeSync(this.sourceFds.get(oldest)); this.sourceFds.delete(oldest);
    }
    const fd = openSync(item.table, 'r'); this.sourceFds.set(source, fd);
    this.peakOpenSources = Math.max(this.peakOpenSources, this.sourceFds.size); return fd;
  }
  append(words, rank, moves, refs) {
    assert(!this.closed);
    if (this.rows === this.cap) throw new PlanLimit();
    assert(words.length === 11 && words.every(uint));
    assert(Number.isInteger(rank) && rank >= 1 && rank <= 70);
    assert(moves.length === 7 && moves.every(move => Number.isInteger(move) && move >= 0 && move <= 40));
    assert(refs.length === 7 && refs.every(ref => uint(ref) && ref <= this.rows), 'POSTORDER_REQUIRED');
    const id = this.rows + 1; writeRow(this.fd, [...words, rank, ...moves, ...refs], id);
    this.rows = id; return id;
  }
  import(source, row, extraDepth) {
    assert(!this.closed);
    assert(Number.isInteger(source) && source >= 0 && source < this.sources.length);
    assert(Number.isInteger(row) && row >= 1 && row <= this.sources[source].rows);
    assert(Number.isInteger(extraDepth) && extraDepth >= 0 && extraDepth <= 69);
    const key = `${source}:${row}:${extraDepth}`;
    if (this.imported.has(key)) return this.imported.get(key);
    const words = readRow(this.source(source), row), rank = words[11];
    assert(rank >= 1 && rank <= 7 && rank + extraDepth <= 70);
    const refs = words.slice(19).map(ref => {
      assert(ref < row, 'SOURCE_POSTORDER_REQUIRED');
      if (!ref) return 0;
      const child = readRow(this.source(source), ref);
      assert.equal(child[11], rank - 1, 'SOURCE_CHILD_RANK');
      return this.import(source, ref, extraDepth);
    });
    const id = this.append(words.slice(0, 11), rank + extraDepth, words.slice(12, 19), refs);
    this.copiedRows++; this.imported.set(key, id); return id;
  }
  project(root, folder) {
    assert(!this.closed && Number.isInteger(root) && root >= 1 && root <= this.rows);
    const marks = new Uint8Array(this.rows + 1), relocated = new Uint32Array(this.rows + 1);
    marks[root] = 1;
    for (let id = this.rows; id >= 1; id--) if (marks[id]) {
      for (const ref of readRow(this.fd, id).slice(19)) {
        assert(ref < id, 'POSTORDER_REQUIRED'); if (ref) marks[ref] = 1;
      }
    }
    const file = join(folder, 'nodes.bin'), fd = openSync(file, 'wx'); let rows = 0;
    try {
      for (let id = 1; id <= this.rows; id++) if (marks[id]) {
        const row = readRow(this.fd, id);
        for (let at = 19; at < 26; at++) if (row[at]) {
          assert(relocated[row[at]] > 0); row[at] = relocated[row[at]];
        }
        relocated[id] = ++rows; writeRow(fd, row, rows);
      }
    } finally { closeSync(fd); }
    return {table: file, sha256: fileSha(file), rows, root: relocated[root],
      provisionalRows: this.rows, copiedRows: this.copiedRows};
  }
  close() {
    assert(!this.closed); this.closed = true;
    closeSync(this.fd); for (const fd of this.sourceFds.values()) closeSync(fd);
    this.sourceFds.clear();
    for (const source of this.verified) assert.equal(fileSha(this.sources[source].table), this.sources[source].tableSha256, 'SOURCE_CHANGED');
    return {file: this.file, rows: this.rows, copiedRows: this.copiedRows,
      sha256: fileSha(this.file), peakOpenSources: this.peakOpenSources};
  }
}
