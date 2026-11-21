// Optional compiled-Bend cross-check of native whole-root certificates.
// This materializes one tree at a time, unlike the default streamed replay.
import {readFileSync, writeFileSync, statSync} from "node:fs";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {pieces, rotations, play, stateFromWords} from "./return-search.mjs";
const [engine, checker, reportFile, output] = process.argv.slice(2);
const {default: G} = await import(pathToFileURL(engine).href), {default: B} = await import(pathToFileURL(checker).href);
const hash = file => createHash("sha256").update(readFileSync(file)).digest("hex");
if (statSync(reportFile).size > 32 * 1024 * 1024) throw Error("oversized report");
const report = JSON.parse(readFileSync(reportFile, "utf8"));
if (report.format !== "tetris-native-batch-v1" || report.engineSha256 !== hash(engine) ||
    !Number.isInteger(report.depth) || report.depth < 7 || report.depth > 70 || report.depth % 7 ||
    !Number.isInteger(report.height) || report.height < 0 || report.height > 20 ||
    !Array.isArray(report.results) || report.results.length > 65536) throw Error("incompatible report");
const accepted = [];
for (const result of report.results) {
  if (result.status !== "WIN") continue;
  if (!result.certificate || statSync(result.certificate.file).size > 64 * 1024 * 1024 || hash(result.certificate.file) !== result.certificate.sha256)
    throw Error("certificate digest mismatch");
  const lines = readFileSync(result.certificate.file, "utf8").trimEnd().split("\n");
  const header = JSON.parse(lines.shift()), footer = JSON.parse(lines.pop());
  if (header.format !== "tetris-native-return-v1" || footer.status !== "WIN" ||
      header.depth !== report.depth || header.height !== report.height || JSON.stringify(header.start) !== JSON.stringify(result.start))
    throw Error("native header/footer mismatch");
  let cursor = 0, leaves = 0;
  function build(state, depth) {
    if (!depth) { leaves++; return {$: "Finish"}; }
    if (cursor >= lines.length) throw Error("truncated tree");
    const row = JSON.parse(lines[cursor++]);
    if (!Array.isArray(row) || row.length !== 7) throw Error("missing piece obligation");
    const node = {$: "Respond"};
    for (let i = 0; i < 7; i++) {
      const turn = G.draw(state, {$: pieces[i]}), move = row[i], key = ["o", "i", "s", "z", "t", "l", "j"][i];
      if (turn.$ === "None") {
        if (move !== -1) throw Error("invalid absent move");
        node[key] = {$: "ReturnEdge", move: {$: "AtlasMove", rotation: {$: "R0"}, column: 10}, next: G.init(), child: {$: "Finish"}};
      } else {
        if (!Number.isInteger(move) || move < 0 || move >= 40) throw Error("invalid move code");
        const outcome = play(G, turn.value, move);
        if (outcome.$ !== "Played") throw Error("invalid transition");
        node[key] = {$: "ReturnEdge", move: {$: "AtlasMove", rotation: {$: rotations[Math.floor(move / 10)]}, column: move % 10},
          next: outcome.state, child: build(outcome.state, depth - 1)};
      }
    }
    return node;
  }
  const state = stateFromWords(G, result.start), tree = build(state, report.depth);
  if (cursor !== lines.length || cursor !== footer.rows || leaves !== footer.leaves ||
      B.check(tree, {$: "Boundary", height: report.height}, state) !== true) throw Error("pure Bend checker rejected");
  accepted.push(result.index);
}
const evidence = {format: "native-bend-acceptance-v1", reportSha256: hash(reportFile), checkerSha256: hash(checker),
  acceptedIndices: accepted, requestedStarts: report.count, scope: "Compiled Bend finite-return acceptance; no formal decoder or closed-family result."};
if (output) writeFileSync(output, JSON.stringify(evidence, null, 2) + "\n");
console.log(JSON.stringify({accepted: accepted.length, requestedStarts: report.count, scope: evidence.scope}));
