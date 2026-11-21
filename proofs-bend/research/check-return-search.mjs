import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";
import {ReturnSearch, StrategyReplay, emitStrategy, pieces, WIN, LOSE, UNKNOWN} from "./return-search.mjs";
const {default: G} = await import(pathToFileURL(process.argv[2]).href);
const config = {height: 20, cacheEntries: 64, maxWork: 100000};
const small = {...G.init(), remaining: 3};
const bounded = new ReturnSearch(G, config), uncached = new ReturnSearch(G, {...config, cacheEntries: 0});
assert.equal(bounded.solve(small, 2).status, WIN);
assert.equal(uncached.solve(small, 2).status, WIN);
assert.equal(new ReturnSearch(G, {...config, height: 0}).solve({...small, remaining: 1}, 1).status, LOSE);
assert.equal(new ReturnSearch(G, {...config, maxWork: 1}).solve(small, 2).status, UNKNOWN);
assert(bounded.stats.peakEntries <= config.cacheEntries);
assert.equal(uncached.stats.peakEntries, 0);

// Choice-order trap: after O, choose a or b before learning whether I or S is next.
// Separate full-order plans exist, but no O move handles both orders.
const trap = {
  draw(state, piece) {
    const i = pieces.indexOf(piece.$);
    return state.remaining & 1 << i ? {$: "Some", value: {state, piece: i}} : {$: "None"};
  },
  play(turn, rotation, column) {
    const {state, piece} = turn, previous = state.board.a;
    let a = previous;
    if (piece === 0) a = column % 2 + 1;
    else if (state.remaining === 6 && (piece === 1 ? previous !== 1 : previous !== 2)) return {$: "Invalid"};
    return {$: "Played", state: {...state, board: {...state.board, a}, remaining: state.remaining & ~(1 << piece)}, lines: 0};
  }
};
assert.equal(new ReturnSearch(trap, config).draw({...G.init(), remaining: 7}, 3, "O").status, LOSE);

// A two-piece new-game prefix is not a complete bag: replay must reject its leaves.
const bad = new StrategyReplay(G, {depth: 1, height: 20, firstPiece: "O", firstMove: 0});
assert.throws(() => bad.finish(), /misses target/);

// Construct a complete one-bag certificate only when explicitly requested.
if (process.argv.includes("--full-bag")) {
  let leaves = 0;
  for (const firstPiece of pieces) {
    const search = new ReturnSearch(G, {...config, cacheEntries: 0, maxWork: 5_000_000});
    const root = search.draw(G.init(), 7, firstPiece);
    assert.equal(root.status, WIN);
    const replay = new StrategyReplay(G, {depth: 7, height: 20, firstPiece, firstMove: root.move});
    const turn = G.draw(G.init(), {$: firstPiece});
    const outcome = G.play(turn.value, {$: ["R0", "R90", "R180", "R270"][Math.floor(root.move / 10)]}, root.move % 10);
    const rows = [];
    assert(emitStrategy(search, outcome.state, 6, line => rows.push(JSON.parse(line))));
    for (const row of rows) replay.row(row);
    const result = replay.finish();
    assert.equal(result.leaves, 720);
    assert(result.peakPending <= 37);
    leaves += result.leaves;
    const truncated = new StrategyReplay(G, {depth: 7, height: 20, firstPiece, firstMove: root.move});
    for (const row of rows.slice(0, -1)) truncated.row(row);
    assert.throws(() => truncated.finish(), /truncated/);
    const missing = new StrategyReplay(G, {depth: 7, height: 20, firstPiece, firstMove: root.move});
    assert.throws(() => missing.row(rows[0].slice(1)), /missing piece/);
    const invalid = new StrategyReplay(G, {depth: 7, height: 20, firstPiece, firstMove: root.move});
    const changed = [...rows[0]], available = changed.findIndex(m => m !== -1);
    changed[available] = 40;
    assert.throws(() => invalid.row(changed), /invalid move/);
    assert.throws(() => replay.row(rows[0]), /extra/);
  }
  assert.equal(leaves, 5040);
  console.log("Passed complete-bag replay: 5040 orders, no memo; truncation/missing-piece/invalid/extra controls.");
}
console.log("Passed exact-search controls: bounded/no memo, LOSE, UNKNOWN, no-lookahead trap, false target.");
