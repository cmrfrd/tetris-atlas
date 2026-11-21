// Optional cross-check with the compiled pure Bend checker whose soundness is
// proved in Proofs/Return.bend. This materializes one finite shard at a time;
// the default streamed verifier uses less memory. This is computational
// acceptance evidence, not a literal certificate theorem in PROOF.bend.
import {readFileSync, statSync, writeFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {pieces, rotations, play} from "./return-search.mjs";
const [engine, checker, reportFile, output] = process.argv.slice(2);
const {default: G} = await import(pathToFileURL(engine).href);
const {default: B} = await import(pathToFileURL(checker).href);
const hash = file => createHash("sha256").update(readFileSync(file)).digest("hex");
if (statSync(reportFile).size > 32 * 1024 * 1024) throw Error("oversized report");
const report = JSON.parse(readFileSync(reportFile, "utf8"));
if (report.status !== "WIN" || report.engineSha256 !== hash(engine) ||
    !Number.isInteger(report.depth) || report.depth < 7 || report.depth > 70 || report.depth % 7 ||
    !Number.isInteger(report.height) || report.height < 0 || report.height > 20 ||
    report.results.length !== 7 || new Set(report.results.map(r => r.firstPiece)).size !== 7 ||
    !pieces.every(p => report.results.some(r => r.firstPiece === p && r.status === "WIN"))) throw Error("incomplete report");
const result = {checkerSha256: hash(checker), reportSha256: hash(reportFile), depth: report.depth, height: report.height, shards: []};
const leafBoards = new Map();
for (const shard of report.results) {
  if (statSync(shard.certificate.file).size > 64 * 1024 * 1024 || hash(shard.certificate.file) !== shard.certificate.sha256)
    throw Error("invalid certificate bytes");
  const lines = readFileSync(shard.certificate.file, "utf8").trimEnd().split("\n");
  const header = JSON.parse(lines.shift());
  if (header.firstPiece !== shard.firstPiece || header.firstMove !== shard.firstMove ||
      !Number.isInteger(header.firstMove) || header.firstMove < 0 || header.firstMove >= 40 ||
      header.depth !== report.depth || header.height !== report.height || header.engineSha256 !== report.engineSha256 || Object.hasOwn(header, "start"))
    throw Error("header mismatch");
  let cursor = 0, nodes = 0;
  function tree(state, depth) {
    nodes++;
    if (!depth) {
      const columns = [..."abcdefghij"].map(f => state.board[f] >>> 0);
      leafBoards.set(columns.join(","), columns);
      return {$: "Finish"};
    }
    if (cursor >= lines.length) throw Error("truncated certificate");
    const moves = JSON.parse(lines[cursor++]);
    if (!Array.isArray(moves) || moves.length !== 7) throw Error("missing obligations");
    const node = {$: "Respond"};
    for (let i = 0; i < 7; i++) {
      const drawn = G.draw(state, {$: pieces[i]}), move = moves[i];
      const key = ["o", "i", "s", "z", "t", "l", "j"][i];
      if (drawn.$ === "None") {
        if (move !== -1) throw Error("invalid absent move");
        node[key] = {$: "ReturnEdge", move: {$: "AtlasMove", rotation: {$: "R0"}, column: 10}, next: G.init(), child: {$: "Finish"}};
      } else {
        if (!Number.isInteger(move) || move < 0 || move >= 40) throw Error("invalid move code");
        const outcome = play(G, drawn.value, move);
        if (outcome.$ !== "Played") throw Error("illegal transition");
        node[key] = {$: "ReturnEdge", move: {$: "AtlasMove", rotation: {$: rotations[Math.floor(move / 10)]}, column: move % 10},
          next: outcome.state, child: tree(outcome.state, depth - 1)};
      }
    }
    return node;
  }
  const drawn = G.draw(G.init(), {$: shard.firstPiece});
  const outcome = play(G, drawn.value, shard.firstMove);
  if (outcome.$ !== "Played") throw Error("invalid root");
  const plan = tree(outcome.state, report.depth - 1);
  if (cursor !== lines.length || B.check(plan, {$: "Boundary", height: report.height}, outcome.state) !== true)
    throw Error("Bend return checker rejected");
  result.shards.push({firstPiece: shard.firstPiece, accepted: true, materializedNodes: nodes});
}
result.distinctBoundaryBoards = leafBoards.size;
result.boundaryBoards = [...leafBoards.values()];
if (output) writeFileSync(output, JSON.stringify(result, null, 2) + "\n");
console.log(JSON.stringify({accepted: result.shards.length, distinctBoundaryBoards: result.distinctBoundaryBoards,
  checkerSha256: result.checkerSha256, scope: "Compiled Bend acceptance only; no target closure or literal certificate theorem."}));
