// Internal composition stage. A successful run alone does not verify components.
// check-return-obstruction-forest.py must first replay every component afresh.
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, statSync, openSync, closeSync, readSync} from 'node:fs';
import {resolve, join} from 'node:path';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';

const [manifestArg, engineArg, receiptsArg, outArg] = process.argv.slice(2);
function sha(path) {
  const fd = openSync(path, 'r'), digest = createHash('sha256'), buffer = Buffer.alloc(65536);
  try { let n; while ((n = readSync(fd, buffer, 0, buffer.length, null)) > 0) digest.update(buffer.subarray(0, n)); }
  finally { closeSync(fd); }
  return digest.digest('hex');
}
function read(path) {
  assert(statSync(path).size <= 1048576, 'JSON_SIZE_LIMIT');
  return JSON.parse(readFileSync(path));
}
assert.equal(process.versions.bun, '1.3.9');
const forest = read(manifestArg), index = read(receiptsArg), engine = resolve(engineArg);
assert.equal(forest.format, 'tetris-current-bag-obstruction-forest-v1');
assert.equal(forest.horizon, 'current-bag-exact', 'EXACT_CURRENT_BAG_ONLY');
assert.equal(index.format, 'fresh-obstruction-component-receipts-v1');
assert.equal(index.manifestSha256, sha(manifestArg));
assert.equal(sha(engine), forest.engineSha256);
assert.equal(sha(engine), 'b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07');
assert.equal(sha(new URL('../Tetris/Game.bend', import.meta.url)), 'ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec');
assert(Array.isArray(forest.nodes) && forest.nodes.length >= 1);
assert(Array.isArray(forest.components) && forest.nodes.length + forest.components.length <= 4096);
assert(Array.isArray(index.receipts) && index.receipts.length === forest.components.length);
const {default: G} = await import(pathToFileURL(engine));
const fields = [...'abcdefghij'], pieces = [...'OISZTLJ'], rotations = ['R0', 'R90', 'R180', 'R270'];
const words = state => fields.map(f => state.board[f]).concat(state.remaining);
const rank = mask => mask.toString(2).replaceAll('0', '').length;
let calls = 0, played = 0, failed = 0;
function play(turn, rotation, column) {
  assert(calls < 16000000, 'CHECK_WORK_LIMIT_UNKNOWN'); calls++;
  return G.play(turn, {$: rotation}, column);
}
function origin(item) {
  assert(Array.isArray(item.start) && item.start.length === 11);
  assert(item.start.every(x => Number.isInteger(x) && x >= 0 && x <= 0xffffffff));
  assert(item.start[10] >= 1 && item.start[10] <= 127);
  assert(Array.isArray(item.prefix) && item.prefix.length === 7 - rank(item.start[10]));
  let actual = G.init();
  for (const action of item.prefix) {
    assert(Number.isInteger(action.piece) && action.piece >= 0 && action.piece < 7);
    assert(Number.isInteger(action.move) && action.move >= 0 && action.move < 40);
    const draw = G.draw(actual, {$: pieces[action.piece]});
    assert.equal(draw.$, 'Some', 'PREFIX_UNAVAILABLE_PIECE');
    const result = play(draw.value, rotations[Math.floor(action.move / 10)], action.move % 10);
    assert.equal(result.$, 'Played', 'PREFIX_FAILED_PLACEMENT'); actual = result.state;
  }
  assert.deepEqual(words(actual), item.start, 'ACTUAL_PREFIX_MISMATCH');
  assert.equal(G.is_lost(actual.board), false); assert.equal(G.full_rows(actual.board), 0);
  return actual;
}
const all = new Map(), receipts = new Map();
for (const receipt of index.receipts) {
  assert(!receipts.has(receipt.id), 'DUPLICATE_COMPONENT_RECEIPT'); receipts.set(receipt.id, receipt);
}
for (const item of [...forest.nodes, ...forest.components]) {
  assert(typeof item.id === 'string' && /^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(item.id));
  assert(!all.has(item.id), 'DUPLICATE_FOREST_ID'); all.set(item.id, item);
  origin(item);
}
const verifierSha = sha(new URL('./verify-return-obstruction.mjs', import.meta.url));
for (const component of forest.components) {
  const record = receipts.get(component.id); assert(record, 'MISSING_COMPONENT_RECEIPT');
  const receipt = read(record.receipt), request = read(component.request), report = read(component.report);
  assert.equal(sha(record.receipt), record.receiptSha256);
  assert.equal(receipt.status, 'PASS_COMPLETE_CURRENT_BAG_C_RETURN_OBSTRUCTION');
  assert.equal(receipt.sourceSha256, verifierSha);
  assert.equal(sha(component.request), component.requestSha256); assert.equal(receipt.requestSha256, component.requestSha256);
  assert.equal(sha(component.report), component.reportSha256); assert.equal(receipt.producerReportSha256, component.reportSha256);
  assert.equal(sha(report.certificate.file), receipt.certificateSha256);
  assert.deepEqual(request.start, component.start); assert.deepEqual(request.prefix, component.prefix);
  assert.equal(receipt.targetDescriptorSha256, forest.targetDescriptorSha256);
  assert.equal(receipt.engineSha256, forest.engineSha256);
  assert.equal(receipt.depth, rank(component.start[10]));
}
const nodeIds = new Set(forest.nodes.map(node => node.id));
assert(nodeIds.has(forest.root), 'BRANCH_ROOT_REQUIRED');
for (const node of forest.nodes) {
  assert(rank(node.start[10]) >= 2, 'BRANCH_NEEDS_NONTERMINAL_RANK');
  assert(Number.isInteger(node.piece) && node.piece >= 0 && node.piece < 7);
  assert(Array.isArray(node.children) && node.children.length === 40, 'ALL_FORTY_RESPONSES_REQUIRED');
  const state = origin(node), draw = G.draw(state, {$: pieces[node.piece]});
  assert.equal(draw.$, 'Some', 'UNAVAILABLE_WITNESS_PIECE');
  for (let rotation = 0; rotation < 4; rotation++) for (let column = 0; column < 10; column++) {
    const reference = node.children[10 * rotation + column];
    const actual = play(draw.value, rotations[rotation], column);
    if (actual.$ !== 'Played') {
      assert(['Invalid', 'TopOut'].includes(actual.$));
      assert.equal(reference, null, 'REF_FOR_FAILED_MOVE'); failed++; continue;
    }
    played++; assert(typeof reference === 'string' && all.has(reference), 'MISSING_CHILD');
    const child = all.get(reference);
    assert.equal(rank(child.start[10]), rank(node.start[10]) - 1, 'CHILD_RANK');
    assert.deepEqual(child.start, words(actual.state), 'CHILD_STATE');
  }
}
const reachable = new Set(), todo = [forest.root];
while (todo.length) {
  const id = todo.pop(); if (reachable.has(id)) continue;
  reachable.add(id);
  if (nodeIds.has(id)) for (const child of all.get(id).children) if (child !== null) todo.push(child);
}
assert.equal(reachable.size, all.size, 'UNREACHABLE_FOREST_ITEM');
const report = {
  status: 'PASS_OBSTRUCTION_FOREST_BRANCH_EDGES_ONLY', manifestSha256: sha(manifestArg),
  sourceSha256: sha(new URL(import.meta.url)), componentReceiptsSha256: sha(receiptsArg),
  engineSha256: sha(engine), targetDescriptorSha256: forest.targetDescriptorSha256,
  nodes: forest.nodes.length, components: forest.components.length,
  depth: rank(all.get(forest.root).start[10]), rootStart: all.get(forest.root).start,
  gameCalls: calls, playedResponses: played, failedResponses: failed,
  scope: 'Branch composition only. Complete obstruction acceptance requires the wrapper to independently replay all components afresh.'
};
mkdirSync(outArg); writeFileSync(join(outArg, 'report.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report));
