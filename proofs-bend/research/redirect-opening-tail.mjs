// Propose last-three-move replacements for an already checked opening.
import assert from 'node:assert/strict';
import {readFileSync, statSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {fileSha as sha} from './disk-suffix-plans.mjs';
import {stateFromWords, stateWords, PIECES, ROTATIONS} from './inverse-carrier.mjs';

const args = process.argv.slice(2);
assert.equal(args.length, 6,
  'usage: redirect-opening-tail.mjs engine input first offset limit output');
const [engine, input, firstText, offsetText, limitText, output] = args;
const pin = readFileSync(new URL('../toolchain.env', import.meta.url), 'utf8');
assert.equal(process.versions.bun, pin.match(/^BUN_VERSION=(.+)$/m)[1]);
const first = Number(firstText);
assert(/^\d+$/.test(firstText) && first >= 0 && first < 7);

function read(path) {
  assert(statSync(path).size <= 1_048_576, 'oversized JSON input');
  return JSON.parse(readFileSync(path));
}

const plan = read(input);
assert(Array.isArray(plan.targets) && plan.targets.length >= 1 && plan.targets.length <= 4096);
assert(plan.targets.every(key => typeof key === 'string' && /^[a-f0-9]{20}$/.test(key)));
const targets = new Set(plan.targets);
assert.equal(targets.size, plan.targets.length);
assert.equal(sha(plan.report), plan.reportSHA256);
const source = read(plan.report);
assert(source.depth === 7 && source.start.length === 11 && source.engineSha256 === sha(engine));
const {default: Game} = await import(pathToFileURL(resolve(engine)));
assert.deepEqual(source.start, stateWords(Game.init()));
assert(source.checked.rows > 0 && source.checked.root > 0 && source.checked.root <= source.checked.rows);
const bytes = statSync(source.table.file).size;
assert(bytes <= 8_388_608 && bytes === 104 * source.checked.rows);
assert.equal(sha(source.table.file), source.table.sha256);
const raw = readFileSync(source.table.file);

function row(id) {
  assert(id > 0 && id <= source.checked.rows);
  return Array.from({length: 26}, (_, column) => raw.readUInt32LE(104 * (id - 1) + 4 * column));
}

const pieces = mask => PIECES.map((_, index) => index).filter(piece => mask & (1 << piece));
const identity = words => words.join(',');
const begin = performance.now();
let calls = 0;

function play(turn, move) {
  if (calls === 16_000_000 || ((calls & 8191) === 0 && performance.now() - begin > 40_000)) {
    throw Error('CAP_UNKNOWN');
  }
  calls++;
  return Game.play(turn, {$: ROTATIONS[Math.floor(move / 10)]}, move % 10);
}

function draw(words, piece) {
  const result = Game.draw(stateFromWords(words), {$: PIECES[piece]});
  assert.equal(result.$, 'Some');
  return result.value;
}

function terminalKey(state) {
  const words = stateWords(state);
  assert.equal(words[10], 0);
  const columns = words.slice(0, 10);
  return columns.every(word => word <= 255) ? Buffer.from(columns).toString('hex') : null;
}

function originalDestinations(id) {
  const base = row(id);
  const words = base.slice(0, 11);
  assert.equal(base[11], 2);
  return pieces(base[10]).map(piece => {
    const played = play(draw(words, piece), base[12 + piece]);
    assert.equal(played.$, 'Played');
    const child = row(base[19 + piece]);
    const next = child.slice(0, 11);
    assert.deepEqual(stateWords(played.state), next);
    const last = pieces(next[10]);
    assert.equal(last.length, 1);
    const finished = play(draw(next, last[0]), child[12 + last[0]]);
    assert.equal(finished.$, 'Played');
    const end = terminalKey(finished.state);
    assert(end);
    return {piece, end, good: targets.has(end)};
  });
}

const finalCache = new Map();
function finalMove(words, fallback) {
  const key = identity(words) + '/' + fallback;
  if (finalCache.has(key)) return finalCache.get(key);
  const last = pieces(words[10]);
  assert.equal(last.length, 1);
  const turn = draw(words, last[0]);
  let result = null;
  for (let move = 0; move < 40; move++) {
    const placed = play(turn, move);
    if (placed.$ !== 'Played') continue;
    const end = terminalKey(placed.state);
    if (targets.has(end)) {
      result = {last: move, end, good: true};
      break;
    }
    if (end === fallback && result === null) result = {last: move, end, good: false};
  }
  if (finalCache.size === 2048) finalCache.delete(finalCache.keys().next().value);
  finalCache.set(key, result);
  return result;
}

function secondMove(words, original) {
  const turn = draw(words, original.piece);
  const seen = new Set();
  let result = null;
  for (let move = 0; move < 40; move++) {
    const placed = play(turn, move);
    if (placed.$ !== 'Played') continue;
    const child = stateWords(placed.state);
    const key = identity(child);
    if (seen.has(key)) continue;
    seen.add(key);
    const tail = finalMove(child, original.end);
    if (!tail || (original.good && !tail.good)) continue;
    const choice = {p: original.piece, m: move, child, ...tail};
    if (tail.good) return choice;
    if (result === null) result = choice;
  }
  return result;
}

function optimize(id, piece) {
  const base = row(id);
  const old = originalDestinations(base[19 + piece]);
  const before = old.reduce((count, reply) => count + reply.good, 0);
  if (before === 2) return null;
  const turn = draw(base.slice(0, 11), piece);
  const seen = new Set();
  const original = base[12 + piece];
  const alternatives = Array.from({length: 40}, (_, move) => move).filter(move => move !== original);
  let best = null;
  let bestScore = before;
  for (const move of [original, ...alternatives]) {
    const placed = play(turn, move);
    if (placed.$ !== 'Played') continue;
    const child = stateWords(placed.state);
    const key = identity(child);
    if (seen.has(key)) continue;
    seen.add(key);
    // Choose this placement before inspecting the next draw at runtime.
    // Both possible responses must preserve the old destination or hit a target.
    const replies = old.map(previous => secondMove(child, previous));
    if (replies.some(reply => reply === null)) continue;
    const score = replies.reduce((count, reply) => count + reply.good, 0);
    if (score > bestScore) {
      bestScore = score;
      best = {id, p: piece, m: move, child, replies, before, score};
    }
    if (score === 2) break;
  }
  return best;
}

const pending = new Set([row(source.checked.root)[19 + first]]);
const visited = new Set();
const rankThree = [];
while (pending.size) {
  const id = pending.values().next().value;
  pending.delete(id);
  if (visited.has(id)) continue;
  visited.add(id);
  const current = row(id);
  if (current[11] === 3) {
    rankThree.push(id);
    continue;
  }
  assert(current[11] > 3);
  for (const child of current.slice(19)) {
    assert(child < id, 'forward or cyclic graph reference');
    if (child) pending.add(child);
  }
}

const offset = Number(offsetText);
assert(/^\d+$/.test(offsetText) && offset <= rankThree.length);
const limit = Number(limitText);
assert(/^\d+$/.test(limitText) && limit > 0 && limit <= 16);
const changed = [];
let complete = 0;
let status = 'EXACT';
try {
  for (const id of rankThree.sort((a, b) => a - b).slice(offset, offset + limit)) {
    const fixes = pieces(row(id)[10]).map(piece => optimize(id, piece)).filter(Boolean);
    changed.push(...fixes);
    complete++;
  }
} catch (error) {
  if (error.message !== 'CAP_UNKNOWN') throw error;
  status = 'CAPPED';
}
const result = {status, first, offset, limit, complete, roots: rankThree.length, calls, changed,
  inputSHA256: sha(input)};
writeFileSync(output, JSON.stringify(result) + '\n', {flag: 'wx'});
console.log(JSON.stringify({...result, changed: changed.length}));
