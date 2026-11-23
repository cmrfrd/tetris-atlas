// Internal range checker. Complete bank acceptance requires the Python wrapper.
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, openSync, closeSync, readSync, writeSync, statSync} from 'node:fs';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {Database} from 'bun:sqlite';
import {fileSha} from './disk-suffix-plans.mjs';
import {decodeRow} from './return-graph.mjs';
import {stateFromWords, pieces, play} from './return-search.mjs';
import {typedNode} from './check-dag-bend.mjs';

const [reportArg, engineArg, checkerArg, outArg, firstArg, lastArg] = process.argv.slice(2);
const read = path => { assert(statSync(path).size <= 1048576); return JSON.parse(readFileSync(path)); };
const report = read(reportArg), out = resolve(outArg), first = Number(firstArg), last = Number(lastArg);
assert.equal(process.versions.bun, '1.3.9');
assert.equal(report.format, 'tetris-exact-suffix-root-bank-v1');
assert(['none', 'any'].includes(report.rowClearMode));
const table = report.table;
assert(Number.isInteger(table.rows) && table.rows >= 1 && table.rows <= 65536);
assert.equal(table.bytes, table.rows * 104); assert.equal(statSync(table.file).size, table.bytes);
assert(table.bytes <= 8388608 && fileSha(table.file) === table.sha256);
assert(Number.isInteger(first) && Number.isInteger(last) && first >= 1 && first <= last && last <= table.rows);
assert.equal(fileSha(new URL('../Tetris/Game.bend', import.meta.url)), 'ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec');
assert.equal(fileSha(engineArg), 'b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07');
assert.equal(fileSha(engineArg), report.engineSha256);
assert.equal(fileSha(checkerArg), 'a94f81c1a4bc8cd246ab4edbffdd66cd370696e879c5ca696ca011df607169ad', 'EXACT_CHECKER_IDENTITY');
assert.equal(fileSha(report.targetDescriptor), report.targetDescriptorSha256);
const target = read(report.targetDescriptor);
assert.equal(target.format, 'exact-exhausted-height8-sqlite-v1'); assert.equal(target.keyBytes, 10);
assert(Number.isInteger(target.states) && target.states >= 0 && target.states <= 2000000);
assert(statSync(target.file).size <= 268435456 && fileSha(target.file) === target.sha256);
assert.equal(report.targetDatabaseSha256, target.sha256);
const {default: G} = await import(pathToFileURL(resolve(engineArg)));
const {default: D} = await import(pathToFileURL(resolve(checkerArg)));
assert.equal(D.continuation(2, 0, {$:'State', board:G.empty(), remaining:0}, {$:'Nil'}, {$:'Boundary', height:0}), false);
const fields = [...'abcdefghij'], words = s => fields.map(f => s.board[f]).concat(s.remaining);
const count = mask => (mask || 127).toString(2).replaceAll('0', '').length;
const list = xs => xs.reduceRight((tail, head) => ({$:'Con', head, tail}), {$:'Nil'});
mkdirSync(out);
const fd = openSync(table.file, 'r'), leafFile = join(out, 'leaves.bin'), leavesFd = openSync(leafFile, 'wx');
const db = new Database(join(out, 'facts.sqlite')), sql = new Database(target.file, {readonly:true});
for (const connection of [db, sql]) connection.exec('PRAGMA cache_size=-8192;PRAGMA mmap_size=0;PRAGMA temp_store=FILE');
sql.exec('PRAGMA query_only=ON');
assert.equal(sql.query('SELECT count(*) AS n FROM states').get().n, target.states);
db.exec('CREATE TABLE facts(state BLOB PRIMARY KEY,source INTEGER,row INTEGER) WITHOUT ROWID;BEGIN');
const insert = db.query('INSERT OR IGNORE INTO facts VALUES(?,0,?)'), member = sql.query('SELECT 1 FROM states WHERE key=?');
let rawCalls = 0, canonicalCallBound = 0, terminalEdges = 0, projectedRows = 0, maxProjection = 0;
const cache = new Map(), ranks = {}, lineCounts = {};
function charge(n, canonical = false) {
  assert(rawCalls + canonicalCallBound + n <= 16000000, 'CHECK_WORK_LIMIT_UNKNOWN');
  if (canonical) canonicalCallBound += n; else rawCalls += n;
}
function row(id) {
  assert(Number.isInteger(id) && id >= 1 && id <= table.rows, 'BAD_REFERENCE');
  if (cache.has(id)) return cache.get(id);
  const bytes = Buffer.alloc(104); assert.equal(readSync(fd, bytes, 0, 104, (id - 1) * 104), 104);
  const value = decodeRow(bytes, id), [,rank,ws,moves,refs] = value;
  assert(rank >= 1 && rank <= 7 && rank === count(ws[10]), 'RANK_MASK');
  const state = stateFromWords(G, ws);
  for (let p = 0; p < 7; p++) {
    assert(refs[p] < id, 'POSTORDER');
    if (G.draw(state, {$:pieces[p]}).$ === 'None') assert(moves[p] === -1 && refs[p] === 0, 'UNAVAILABLE_EDGE');
    else {
      assert(moves[p] >= 0 && moves[p] < 40, 'AVAILABLE_EDGE');
      assert(rank === 1 ? refs[p] === 0 : refs[p] > 0, 'EXACT_CHILD_REQUIRED');
    }
  }
  if (cache.size === 4096) cache.delete(cache.keys().next().value);
  cache.set(id, value); return value;
}
function projection(root) {
  const mapped = new Map(), nodes = [], leaves = new Map(); let edges = 0;
  function visit(id) {
    if (mapped.has(id)) return mapped.get(id);
    assert(nodes.length < 65536, 'PROJECTED_ROW_CAP');
    const source = row(id), refs = source[4].map(ref => {
      if (!ref) return 0;
      assert.equal(row(ref)[1], source[1] - 1, 'CHILD_RANK'); return visit(ref);
    });
    const local = nodes.length + 1, value = [local,source[1],source[2],source[3],refs];
    nodes.push(value); mapped.set(id, local); edges += count(source[2][10]);
    if (source[1] === 1) {
      const state = stateFromWords(G, source[2]);
      for (let p = 0; p < 7; p++) if (source[3][p] >= 0) {
        charge(1); const played = play(G, G.draw(state, {$:pieces[p]}).value, source[3][p]);
        assert.equal(played.$, 'Played'); leaves.set(words(played.state).join(','), played.state);
      }
    }
    return local;
  }
  const localRoot = visit(root); assert(leaves.size > 0);
  return {nodes, leaves:[...leaves.values()], root:localRoot, edges};
}
try {
  for (let id = first; id <= last; id++) {
    const value = row(id), [,rank,ws,moves,refs] = value, state = stateFromWords(G, ws);
    ranks[rank] = (ranks[rank] || 0) + 1;
    for (let p = 0; p < 7; p++) {
      const draw = G.draw(state, {$:pieces[p]}); if (draw.$ === 'None') continue;
      charge(1); const actual = play(G, draw.value, moves[p]); assert.equal(actual.$, 'Played', 'FAILED_MOVE');
      lineCounts[actual.lines] = (lineCounts[actual.lines] || 0) + 1;
      if (report.rowClearMode === 'none') assert.equal(actual.lines, 0, 'UNEXPECTED_CLEAR');
      const successor = words(actual.state);
      if (rank === 1) {
        assert(successor[10] === 0 && successor.slice(0,10).every(w => w <= 255), 'FULL_WORD_TARGET_GUARD');
        assert(member.get(Buffer.from(successor.slice(0,10))), 'TERMINAL_OUTSIDE_TARGET');
        const bytes = Buffer.alloc(44); successor.forEach((w,i) => bytes.writeUInt32LE(w,4*i));
        assert.equal(writeSync(leavesFd, bytes), 44); terminalEdges++;
      } else {
        const child = row(refs[p]); assert.equal(child[1], rank - 1, 'CHILD_RANK');
        assert.deepEqual(child[2], successor, 'CHILD_STATE');
      }
    }
    const graph = projection(id); charge(3 * graph.edges, true);
    const nodes = graph.nodes.reduce((tail, item) => ({$:'Con',head:typedNode(G,item),tail}), {$:'Nil'});
    const accepts = leaves => D.accepts(nodes, {$:'Atlas',nodes:list(leaves)}, graph.root, state, rank);
    assert.equal(accepts(graph.leaves), true, 'CANONICAL_REJECTED');
    assert.equal(accepts(graph.leaves.slice(1)), false, 'REMOVED_LEAF_ACCEPTED');
    assert.equal(accepts(graph.leaves.map(s => ({...s,remaining:127}))), false, 'WRONG_BAG_ACCEPTED');
    const bytes = Buffer.alloc(44); ws.forEach((w,i) => bytes.writeUInt32LE(w,4*i)); insert.run(bytes,id);
    projectedRows += graph.nodes.length; maxProjection = Math.max(maxProjection, graph.nodes.length);
    if (id % 32 === 0) Bun.gc(true);
  }
  db.exec('COMMIT');
} finally { closeSync(fd); closeSync(leavesFd); db.close(); sql.close(); }
assert.equal(fileSha(table.file), table.sha256); assert.equal(fileSha(target.file), target.sha256);
const result = {status:'PASS_SUFFIX_ROOT_RANGE_ONLY', first,last,rows:last-first+1,
  reportSha256:fileSha(reportArg), tableSha256:table.sha256, engineSha256:fileSha(engineArg),
  checkerSha256:fileSha(checkerArg), sourceSha256:fileSha(new URL(import.meta.url)),
  targetDescriptorSha256:report.targetDescriptorSha256,targetDatabaseSha256:target.sha256,
  rawGameCalls:rawCalls,canonicalGameCallsUpperBound:canonicalCallBound,
  terminalEdges,projectedRows,maxProjection,rankCounts:ranks,lineCounts,
  leaves:{file:leafFile,sha256:fileSha(leafFile),rows:terminalEdges},
  facts:{file:join(out,'facts.sqlite'),sha256:fileSha(join(out,'facts.sqlite'))},
  scope:'Range-only complete actual replay and per-root canonical acceptance with both full controls. No init reachability, inverse completeness, safe closure or kernel/backend theorem.'};
writeFileSync(join(out,'report.json'),JSON.stringify(result,null,2)+'\n'); console.log(JSON.stringify(result));
