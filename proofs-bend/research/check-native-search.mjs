import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";
import {ReturnSearch, stateFromWords} from "./return-search.mjs";
const {default: G} = await import(pathToFileURL(process.argv[2]).href);
const {default: N} = await import(pathToFileURL(process.argv[3]).href);
const cases = [[1,1,0,"LOSE"], [1,1,1,"LOSE"], [1,1,2,"WIN"], [2,1,1,"WIN"], [2,1,0,"LOSE"], [3,2,4,"WIN"], [3,2,1,"LOSE"], [7,3,3,"WIN"]];
const names = {SearchWon: "WIN", SearchLost: "LOSE", SearchUnknown: "UNKNOWN", SearchBad: "ERROR"};
for (const [bag, depth, height, expected] of cases) {
  const state = {...G.init(), remaining: bag};
  const js = new ReturnSearch(G, {height, cacheEntries: 0, maxWork: 2_000_000}).solve(state, depth);
  const native = N.solve(2_000_000, state, depth, height);
  assert.equal(js.status, expected); assert.equal(names[native.verdict.$], expected);
  assert.equal(native.left + native.work, 2_000_000);
}
assert.equal(N.solve(1, G.init(), 7, 4).verdict.$, "SearchUnknown");
let seed = 0x7f381bc1;
for (let sample = 0; sample < 256; sample++) {
  const state = {...G.init(), board: {...G.init().board}};
  for (const f of [..."abcdefghij"]) { seed = (Math.imul(seed,1664525)+1013904223)>>>0; state.board[f] = seed; }
  state.remaining = seed;
  assert.equal(N.same(state, state), true);
  for (const f of [..."abcdefghij"]) {
    const changed = {...state, board: {...state.board, [f]: (state.board[f] ^ 0x80000001) >>> 0}};
    assert.equal(N.same(state, changed), false);
  }
  assert.equal(N.same(state, {...state, remaining: (state.remaining ^ 0x80000001) >>> 0}), false);
}
assert.throws(() => stateFromWords(G, Array(11).fill(0).map((n,i)=>i===10?128:n)), /invalid state/);
assert.throws(() => stateFromWords(G, [1,1,1,1,1,1,1,1,1,1,0]), /not admitted/);
console.log("Passed native-producer model controls: eight exact small games, UNKNOWN, 256 full-word equality cases with every-field defects, raw-state rejection.");

// The producer's reduced catalog has exactly the same non-invalid outcomes as
// all forty decoded actions, including on tall/clearing fixtures.
for (let sample = 0; sample < 64; sample++) {
  const board = {...G.init().board};
  for (const key of "abcdefghi") { seed = (Math.imul(seed,1664525)+1013904223)>>>0; board[key] = seed & ((1 << (sample % 20)) - 1); }
  for (const [index,piece] of ["O","I","S","Z","T","L","J"].entries()) {
    const turn = {$:"Turn",board,remaining:0,current:{$:piece}};
    const codes = []; let list = N.actions(turn);
    while (list.$ === "Con") { codes.push(N.code(list.head)); list = list.tail; }
    assert.equal(codes.length,[9,17,17,17,34,34,34][index]);
    assert.equal(new Set(codes).size,codes.length);
    const reference = new Set(), reduced = new Set();
    for (let code=0;code<40;code++) { const result=N.play(turn,code); if(result.$!=="Invalid")reference.add(JSON.stringify(result)); }
    for (const code of codes) { const result=N.play(turn,code); assert.notEqual(result.$,"Invalid"); reduced.add(JSON.stringify(result)); }
    assert.deepEqual(reduced,reference);
  }
}
console.log("Passed reduced-action coverage: 64 boards × seven pieces, exact successor equality against all forty codes.");
