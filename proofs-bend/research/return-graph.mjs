// Inductive postorder verifier: every referenced node has already passed.
// The fixed-width disk table replaces an in-memory graph or expanded tree.
import {readSync, writeSync} from "node:fs";
import {stateFromWords, pieces, play, inTarget} from "./return-search.mjs";
export const rowBytes = 104;
const fields = [..."abcdefghij"];
export const wordsOf = state => fields.map(f => state.board[f]).concat(state.remaining);
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

export function decodeRow(record, id) {
  const values = Array.from({length: 26}, (_, i) => record.readUInt32LE(i * 4));
  return [id, values[11], values.slice(0, 11), values.slice(12, 19).map(n => n === 40 ? -1 : n), values.slice(19, 26)];
}

export class GraphVerifier {
  constructor(G, fd, {start, depth, height, target = "boundary", termination = "exact"}, writing = true) {
    if (!Number.isInteger(depth) || depth < 0 || depth > 70 || !Number.isInteger(height) || height < 0 || height > 20 ||
        !["boundary", "solid"].includes(target) || !["exact", "bounded"].includes(termination) || (termination === "bounded" && depth === 0))
      throw Error("invalid graph objective");
    this.G = G; this.fd = fd; this.start = wordsOf(stateFromWords(G, start));
    this.depth = depth; this.height = height; this.target = target; this.termination = termination; this.writing = writing;
    this.rows = 0; this.edges = 0; this.terminals = 0;
  }

  atTarget(state) {
    return inTarget(state, this.height) && (this.target === "boundary" || fields.every(f => {
      const x = state.board[f], height = x ? 32 - Math.clz32(x) : 0;
      return x === 2 ** height - 1;
    }));
  }

  read(id) {
    if (!Number.isInteger(id) || id < 1 || id > this.rows) throw Error("unverified or forward graph reference");
    const buffer = Buffer.alloc(rowBytes);
    if (readSync(this.fd, buffer, 0, rowBytes, (id - 1) * rowBytes) !== rowBytes) throw Error("missing graph node");
    return decodeRow(buffer, id);
  }

  row(row) {
    if (!Array.isArray(row) || row.length !== 5) throw Error("invalid graph row shape");
    const [id, depth, words, moves, refs] = row;
    if (id !== this.rows + 1 || id > 0xffffffff || !Number.isInteger(depth) || depth < 1 || depth > this.depth ||
        !Array.isArray(moves) || moves.length !== 7 || !Array.isArray(refs) || refs.length !== 7)
      throw Error("invalid graph index/rank/choices");
    const state = stateFromWords(this.G, words);
    for (let i = 0; i < 7; i++) {
      const ref = refs[i], move = moves[i], drawn = this.G.draw(state, {$: pieces[i]});
      if (!Number.isInteger(ref) || ref < 0 || ref >= id) throw Error("nondecreasing graph reference");
      if (drawn.$ === "None") {
        if (move !== -1 || ref !== 0) throw Error("invalid unavailable graph edge");
        continue;
      }
      if (!Number.isInteger(move) || move < 0 || move >= 40) throw Error("invalid graph move");
      const result = play(this.G, drawn.value, move);
      if (result.$ !== "Played") throw Error("graph edge does not play");
      this.edges++;
      if (depth === 1 || (this.termination === "bounded" && ref === 0)) {
        if (ref !== 0 || !this.atTarget(result.state)) throw Error("graph terminal misses target");
        stateFromWords(this.G, wordsOf(result.state)); this.terminals++;
      } else {
        if (ref === 0) throw Error("early graph terminal");
        const child = this.read(ref);
        if (child[1] !== depth - 1 || !same(child[2], wordsOf(result.state))) throw Error("graph successor/rank mismatch");
      }
    }
    if (this.writing) {
      const buffer = Buffer.alloc(rowBytes), values = [...words, depth, ...moves.map(m => m === -1 ? 40 : m), ...refs];
      values.forEach((v, i) => buffer.writeUInt32LE(v, i * 4));
      let offset = 0;
      while (offset < rowBytes) {
        const written = writeSync(this.fd, buffer, offset, rowBytes - offset);
        if (!written) throw Error("short graph write");
        offset += written;
      }
    }
    this.rows++;
  }

  finish(root) {
    if (!this.depth) {
      if (root !== 0 || !this.atTarget(stateFromWords(this.G, this.start))) throw Error("invalid empty graph root");
    } else {
      const row = this.read(root);
      if (row[1] !== this.depth || !same(row[2], this.start)) throw Error("graph root mismatch");
    }
    let left = this.start[10] ? this.start[10].toString(2).replaceAll("0", "").length : 7, paths = 1n;
    for (let i = 0; i < this.depth; i++) { paths *= BigInt(left); if (!--left) left = 7; }
    return {rows: this.rows, edges: this.edges, terminalEdges: this.terminals, logicalPaths: this.termination === "exact" ? paths.toString() : null, root, target: this.target, termination: this.termination};
  }
}
