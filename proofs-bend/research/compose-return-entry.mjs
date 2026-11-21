// Audit finite entry composition. The continuation is selected by the actual
// boundary state before the next bag is drawn, never by its future ordering.
import {readFileSync, writeFileSync, statSync, createReadStream} from "node:fs";
import {createHash} from "node:crypto";
import {spawnSync} from "node:child_process";
import {pathToFileURL, fileURLToPath} from "node:url";
import {pieces, StrategyReplay} from "./return-search.mjs";
const [engine, entryFile, output, ...continuationFiles] = process.argv.slice(2);
if (!engine || !entryFile || !output || !continuationFiles.length || continuationFiles.length > 16) throw Error("expected ENGINE ENTRY OUTPUT NATIVE_REPORT...");
const {default: G} = await import(pathToFileURL(engine).href), fields = [..."abcdefghij"];
const hash = file => createHash("sha256").update(readFileSync(file)).digest("hex");
const json = file => {
  if (statSync(file).size > 32 * 1024 * 1024) throw Error("oversized report");
  return JSON.parse(readFileSync(file, "utf8"));
};
async function* lines(file) {
  if (statSync(file).size > 64 * 1024 * 1024) throw Error("oversized certificate");
  let pending = "";
  for await (const chunk of createReadStream(file, {highWaterMark: 4096})) {
    if (chunk.some(b => b > 127)) throw Error("non-ASCII certificate");
    pending += chunk.toString("ascii");
    let end;
    while ((end = pending.indexOf("\n")) >= 0) {
      if (end > 1024) throw Error("oversized row");
      yield pending.slice(0, end); pending = pending.slice(end + 1);
    }
    if (pending.length > 1024) throw Error("oversized row");
  }
  if (pending.length) throw Error("unterminated row");
}
const entry = json(entryFile), engineSha256 = hash(engine);
if (entry.format !== "tetris-online-return-report-v1" || entry.status !== "WIN" || entry.depth !== 7 ||
    !Number.isInteger(entry.height) || entry.height < 0 || entry.height > 20 || entry.engineSha256 !== engineSha256 ||
    entry.results.length !== 7 || new Set(entry.results.map(r => r.firstPiece)).size !== 7 ||
    !pieces.every(p => entry.results.some(r => r.firstPiece === p && r.status === "WIN"))) throw Error("invalid first-bag entry report");
const states = new Map(); let leaves = 0;
for (const result of entry.results) {
  let replay = null;
  const digest = createHash("sha256");
  for await (const line of lines(result.certificate.file)) {
    digest.update(line + "\n");
    const row = JSON.parse(line);
    if (!replay) {
      if (row.format !== "tetris-online-return-v1" || row.engineSha256 !== engineSha256 || row.firstPiece !== result.firstPiece ||
          row.firstMove !== result.firstMove || row.depth !== entry.depth || row.height !== entry.height || Object.hasOwn(row, "start")) throw Error("entry header mismatch");
      replay = new StrategyReplay(G, {depth: entry.depth, height: entry.height, firstPiece: result.firstPiece, firstMove: result.firstMove, onLeaf: state => {
        const words = fields.map(f => state.board[f]).concat(state.remaining), key = words.join(",");
        if (!states.has(key)) {
          if (states.size === 65536) throw Error("entry family exceeds audit bound");
          states.set(key, {start: words, firstBagOrders: 0, continuation: null});
        }
        states.get(key).firstBagOrders++;
      }});
    } else replay.row(row);
  }
  if (!replay || digest.digest("hex") !== result.certificate.sha256) throw Error("empty or changed entry certificate");
  leaves += replay.finish().leaves;
}
if (leaves !== 5040) throw Error("incomplete first-bag coverage");
const checks = [];
for (const file of continuationFiles) {
  const report = json(file);
  if (report.format !== "tetris-native-batch-v1" || report.depth !== 7 || report.height > 20 || report.engineSha256 !== engineSha256)
    throw Error("incompatible continuation report");
  const checked = spawnSync("bun", ["--no-env-file", `--config=${fileURLToPath(new URL("../scripts/bunfig.toml", import.meta.url))}`, "--no-install",
    fileURLToPath(new URL("./native-return.mjs", import.meta.url)), "--engine", engine, "--verify", file], {encoding: "utf8", maxBuffer: 1024 * 1024});
  if (checked.status !== 0) throw Error(`continuation recheck failed: ${checked.stdout}${checked.stderr}`);
  const verification = JSON.parse(checked.stdout.trim());
  if (verification.verifiedReturns !== report.results.filter(r => r.status === "WIN").length) throw Error("continuation count mismatch");
  const reportSha256 = hash(file);
  checks.push({file, sha256: reportSha256, verifiedReturns: verification.verifiedReturns});
  for (const result of report.results) {
    const target = states.get(result.start.join(","));
    if (!target) throw Error("continuation start outside exact entry family");
    if (result.status !== "WIN") continue;
    if (!target.continuation || report.height < target.continuation.height) {
      target.continuation = {report: file, reportSha256, index: result.index, height: report.height, maxWork: report.maxWork,
        certificate: result.certificate, leafFile: result.leafFile};
    }
  }
}
const selected = [...states.values()], missing = selected.filter(s => !s.continuation);
const covered = selected.filter(s => s.continuation).reduce((n, s) => n + s.firstBagOrders, 0);
const result = {format: "tetris-two-bag-entry-v1", status: missing.length ? "INCOMPLETE" : "ACCEPTED_FINITE_ENTRY",
  entryFile, entrySha256: hash(entryFile), engineSha256, checks, startStates: states.size, missingStates: missing.length,
  coveredFirstBagOrders: covered, coveredTwoBagOrders: (BigInt(covered) * 5040n).toString(),
  targetHeight: Math.max(...selected.filter(s => s.continuation).map(s => s.continuation.height), 0), selected,
  scope: "Finite two-bag entry only. No target-family closure, infinite survival, proved decoder or literal certificate theorem."};
writeFileSync(output, JSON.stringify(result, null, 2) + "\n");
console.log(JSON.stringify({status: result.status, starts: states.size, missing: missing.length,
  coveredTwoBagOrders: result.coveredTwoBagOrders, targetHeight: result.targetHeight}));
