// Empirical checks only. This oracle drops individual cells, not column masks.
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const { default: Game } = await import(pathToFileURL(process.argv[2]).href);
const pieces = ["O", "I", "S", "Z", "T", "L", "J"];
const rotations = ["R0", "R90", "R180", "R270"];
const fields = [..."abcdefghij"];
const tag = ($) => ({ $ });
const board = (cols) => Object.fromEntries([["$", "Board"], ...fields.map((f, i) => [f, cols[i]])]);
const columns = (b) => fields.map((f) => b[f]);
const state = (cols, remaining = 127) => ({ $: "State", board: board(cols), remaining });
let checked = 0;

// Spawn diagrams, top row first, read independently from the Rust diagrams.
const diagrams = [ ["11", "11"], ["1111"], ["011", "110"],
  ["110", "011"], ["111", "010"], ["001", "111"], ["100", "111"] ];
function cells(piece, rotation) {
  let p = diagrams[piece].flatMap((row, y, rows) => [...row].flatMap((v, x) =>
    v === "1" ? [[x, rows.length - 1 - y]] : []));
  // Rust's J catalog labels R90/R270 opposite to geometric clockwise rotation.
  // Preserve those exact labels; the other pieces use clockwise quarter turns.
  const turns = piece === 6 ? (4 - rotation) % 4 : rotation;
  for (let r = 0; r < turns; r++) {
    p = p.map(([x, y]) => [y, -x]);
    const loX = Math.min(...p.map(([x]) => x));
    const loY = Math.min(...p.map(([, y]) => y));
    p = p.map(([x, y]) => [x - loX, y - loY]);
  }
  return p;
}
function oracle(cols, piece, rotation, column) {
  const p = cells(piece, rotation);
  if (column + Math.max(...p.map(([x]) => x)) >= 10) return { $: "Invalid" };
  let y = 24;
  const fits = (dy) => p.every(([px, py]) => py + dy >= 0 && !(cols[column + px] & (1 << (py + dy))));
  while (fits(y - 1)) y--;
  const occupied = Array.from({ length: 24 }, (_, ry) =>
    cols.map((c) => Boolean(c & (1 << ry))));
  for (const [px, py] of p) occupied[y + py][column + px] = true;
  const survivors = occupied.filter((row) => !row.every(Boolean));
  const lines = 24 - survivors.length;
  if (survivors.slice(20).some((row) => row.some(Boolean))) return { $: "TopOut" };
  return { $: "Played", lines, cols: fields.map((_, x) =>
    survivors.reduce((acc, row, ry) => acc | (Number(row[x]) << ry), 0) >>> 0) };
}
function compare(cols, piece, rotation, column) {
  const s = state(cols);
  const turn = Game.draw(s, tag(pieces[piece]));
  assert.equal(turn.$, "Some");
  const got = Game.play(turn.value, tag(rotations[rotation]), column);
  const expected = oracle(cols, piece, rotation, column);
  assert.equal(got.$, expected.$, JSON.stringify({ cols, piece, rotation, column }));
  if (got.$ === "Played") {
    assert.equal(got.lines, expected.lines);
    assert.deepEqual(columns(got.state.board), expected.cols, JSON.stringify({ cols, piece, rotation, column }));
    assert.equal(got.state.remaining, 127 & ~(1 << piece));
  }
  checked++;
  return got;
}

// All 128 membership masks, all pieces, including exhausted-bag refill.
for (let mask = 0; mask < 128; mask++) {
  for (let p = 0; p < 7; p++) {
    const allowed = Boolean((mask || 127) & (1 << p));
    assert.equal(Game.available(mask, tag(pieces[p])), allowed);
    const got = Game.draw(state(Array(10).fill(0), mask), tag(pieces[p]));
    assert.equal(got.$, allowed ? "Some" : "None");
    if (allowed) {
      assert.equal(got.value.remaining, (mask || 127) & ~(1 << p));
      assert.equal(got.value.current.$, pieces[p]);
    }
  }
}

// Every piece, alias rotation and valid/invalid column on empty and varied boards.
let seed = 0x735a17;
function random() {
  seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
  return seed >>> 0;
}
const boards = [Array(10).fill(0)];
for (let n = 0; n < 96; n++) {
  const cols = fields.map(() => random() & ((1 << (random() % 21)) - 1));
  // Admit normalized, live boards, retaining both holes and jagged surfaces.
  for (let y = 0; y < 20; y++) {
    if (cols.every((c) => c & (1 << y))) cols[random() % 10] &= ~(1 << y);
  }
  boards.push(cols);
}
for (const b of boards) {
  for (let p = 0; p < 7; p++) for (let r = 0; r < 4; r++) {
    for (let x = 0; x <= 10; x++) compare(b, p, r, x);
    compare(b, p, r, 1_000_000);
  }
}

// Clear 1..4 lines, then check that clearing can rescue overflow cells.
for (const h of [1, 2, 3, 4, 20]) {
  const cols = Array(10).fill((1 << h) - 1); cols[9] = 0;
  const got = compare(cols, 1, 1, 9);
  assert.equal(got.$, "Played");
  assert.equal(got.lines, Math.min(h, 4));
}
const rescue = Array(10).fill((1 << 20) - 1);
rescue[9] = 1 << 17;
rescue[8] &= ~(1 << 17);
const rescued = compare(rescue, 1, 1, 9);
assert.equal(rescued.$, "Played");
assert.equal(rescued.lines, 2);
const high = Array(10).fill(0); high[0] = 1 << 19;
assert.equal(compare(high, 1, 1, 0).$, "TopOut");

// Online traces consume current pieces and refill only after seven draws.
let s = Game.init();
let bag = 127;
let traces = 0, losses = 0;
for (let i = 0; i < 10_000; i++) {
  const choices = pieces.flatMap((_, p) => ((bag || 127) & (1 << p)) ? [p] : []);
  const p = choices[random() % choices.length], r = random() % 4;
  const width = Math.max(...cells(p, r).map(([x]) => x)) + 1;
  const x = random() % (11 - width);
  const expected = oracle(columns(s.board), p, r, x);
  const turn = Game.draw(s, tag(pieces[p]));
  assert.equal(turn.$, "Some");
  bag = (bag || 127) & ~(1 << p);
  const got = Game.play(turn.value, tag(rotations[r]), x);
  assert.equal(got.$, expected.$);
  if (got.$ === "TopOut") { s = Game.init(); bag = 127; losses++; }
  else {
    assert.equal(got.lines, expected.lines);
    assert.deepEqual(columns(got.state.board), expected.cols);
    assert.equal(got.state.remaining, bag);
    s = got.state;
  }
  traces++;
}
console.log(`Passed: 896 bag cases, ${checked} placements, ${traces} trace steps (${losses} top-outs/reset).`);
