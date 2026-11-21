// Bounded native producers, one shared JS replay engine, and streamed witnesses.
// Only independently replayed WIN jobs have accepted certificate/leaf files.
import {spawn} from "node:child_process";
import {readFileSync, writeFileSync, statSync, mkdirSync, readdirSync, openSync, readSync, writeSync, closeSync, renameSync, createReadStream} from "node:fs";
import {createHash} from "node:crypto";
import {resolve, join} from "node:path";
import {pathToFileURL} from "node:url";
import {StrategyReplay, stateFromWords} from "./return-search.mjs";

const hash = file => createHash("sha256").update(readFileSync(file)).digest("hex");
const fields = [..."abcdefghij"], args = process.argv.slice(2), options = {};
for (let i = 0; i < args.length; i += 2) {
  if (!args[i].startsWith("--") || args[i + 1] === undefined || options[args[i]] !== undefined) throw Error("use --name value pairs");
  options[args[i]] = args[i + 1];
}
const allowed = ["--native", "--engine", "--out", "--starts", "--offset", "--count", "--workers", "--depth", "--height", "--work", "--bytes", "--leaves", "--verify"];
if (Object.keys(options).some(k => !allowed.includes(k)) || !options["--engine"]) throw Error("--engine is required");
const integer = (name, fallback, min, max) => {
  const n = Number(options[name] ?? fallback);
  if (!Number.isSafeInteger(n) || n < min || n > max) throw Error(`invalid ${name}`);
  return n;
};
const toolchain = readFileSync(new URL("../toolchain.env", import.meta.url), "utf8");
if (process.versions.bun !== toolchain.match(/^BUN_VERSION=(.+)$/m)[1]) throw Error("use the pinned Bun runtime");
const engine = resolve(options["--engine"]), {default: G} = await import(pathToFileURL(engine).href);

class NativeReplay {
  constructor(expected, onLeaf) { this.expected = expected; this.onLeaf = onLeaf; this.pending = ""; this.footer = null; this.replay = null; }
  chunk(bytes) {
    if (bytes.some(b => b > 127)) throw Error("non-ASCII certificate");
    this.pending += bytes.toString("ascii");
    let end;
    while ((end = this.pending.indexOf("\n")) >= 0) {
      if (end > 1024) throw Error("oversized certificate row");
      this.line(JSON.parse(this.pending.slice(0, end))); this.pending = this.pending.slice(end + 1);
    }
    if (this.pending.length > 1024) throw Error("oversized certificate row");
  }
  line(row) {
    const e = this.expected;
    if (!this.replay) {
      if (row.format !== "tetris-native-return-v1" || row.depth !== e.depth || row.height !== e.height || row.maxWork !== e.maxWork ||
          JSON.stringify(row.start) !== JSON.stringify(e.start)) throw Error("native header mismatch");
      this.replay = new StrategyReplay(G, {depth: e.depth, height: e.height, start: stateFromWords(G, e.start), onLeaf: this.onLeaf});
    } else if (this.footer) throw Error("extra data after footer");
    else if (Array.isArray(row)) this.replay.row(row);
    else {
      if (!["WIN", "LOSE", "UNKNOWN", "ERROR"].includes(row.status) ||
          ![row.left, row.work, row.transitions, row.rows, row.leaves].every(n => Number.isSafeInteger(n) && n >= 0) ||
          row.left + row.work !== e.maxWork || row.transitions > row.work) throw Error("invalid native footer");
      this.footer = row;
    }
  }
  finish() {
    if (this.pending.length || !this.replay || !this.footer) throw Error("truncated native certificate");
    if (this.footer.status !== "WIN") return {status: this.footer.status, ...this.footer};
    const checked = this.replay.finish();
    if (checked.rows !== this.footer.rows || checked.leaves !== this.footer.leaves) throw Error("native/replay count mismatch");
    if (BigInt(checked.leaves) !== 5040n ** BigInt(this.expected.depth / 7)) throw Error("incomplete bag-order coverage");
    return {...this.footer, peakPending: checked.peakPending};
  }
}

if (options["--verify"]) {
  if (Object.keys(options).some(k => !["--engine", "--verify"].includes(k))) throw Error("verification accepts only --engine and --verify");
  if (statSync(options["--verify"]).size > 32 * 1024 * 1024) throw Error("oversized report");
  const report = JSON.parse(readFileSync(options["--verify"], "utf8"));
  if (report.format !== "tetris-native-batch-v1" || report.engineSha256 !== hash(engine) ||
      !Number.isInteger(report.depth) || report.depth < 7 || report.depth > 70 || report.depth % 7 ||
      !Number.isInteger(report.height) || report.height < 0 || report.height > 20 ||
      !Number.isSafeInteger(report.maxWork) || report.maxWork < 1 || report.maxWork > 0xffffffff ||
      !Number.isSafeInteger(report.maxBytes) || report.maxBytes < 1024 || report.maxBytes > 64 * 1024 * 1024 ||
      !Number.isSafeInteger(report.count) || report.count < 1 || report.count > 65536 || report.results?.length !== report.count ||
      !Number.isSafeInteger(report.inputCount) || report.inputCount < 1 || report.inputCount > 65536 || report.offset + report.count > report.inputCount ||
      !Number.isSafeInteger(report.offset) || report.offset < 0 || new Set(report.results.map(r => r.index)).size !== report.count ||
      report.results.some(r => !Number.isSafeInteger(r.index) || r.index < report.offset || r.index >= report.offset + report.count))
    throw Error("incomplete or incompatible native batch");
  let inputs = [Array(10).fill(0).concat(127)];
  if (report.startsFile) {
    if (statSync(report.startsFile).size > 8 * 1024 * 1024 || hash(report.startsFile) !== report.startsSha256) throw Error("input family digest mismatch");
    inputs = JSON.parse(readFileSync(report.startsFile, "utf8"));
  }
  if (!Array.isArray(inputs) || inputs.length !== report.inputCount || new Set(inputs.map(s => JSON.stringify(s))).size !== inputs.length)
    throw Error("input family count mismatch");
  let wins = 0;
  for (const result of report.results) {
    if (result.status !== "WIN") continue;
    if (JSON.stringify(result.start) !== JSON.stringify(inputs[result.index])) throw Error("input state mismatch");
    if (!result.certificate || statSync(result.certificate.file).size > report.maxBytes) throw Error("invalid certificate size");
    let leafFd = null, records = 0;
    const leafHash = createHash("sha256"), record = Buffer.alloc(44);
    if (result.leafFile) {
      if (!Number.isSafeInteger(result.leafFile.records) || result.leafFile.records < 0 ||
          statSync(result.leafFile.file).size !== result.leafFile.records * 44 || statSync(result.leafFile.file).size > report.maxBytes)
        throw Error("invalid leaf file size");
      leafFd = openSync(result.leafFile.file, "r");
    }
    const replay = new NativeReplay({...report, start: result.start}, leafFd !== null ? state => {
      if (readSync(leafFd, record, 0, 44, null) !== 44) throw Error("truncated leaf file");
      const words = fields.map(f => state.board[f]).concat(state.remaining);
      if (words.some((x, i) => record.readUInt32LE(i * 4) !== x)) throw Error("leaf state mismatch");
      records++; leafHash.update(record);
    } : undefined), h = createHash("sha256");
    try {
      for await (const chunk of createReadStream(result.certificate.file, {highWaterMark: 4096})) { h.update(chunk); replay.chunk(chunk); }
      const checked = replay.finish();
      if (h.digest("hex") !== result.certificate.sha256 || checked.status !== "WIN" ||
          (result.leafFile && (records !== checked.leaves || records !== result.leafFile.records || leafHash.digest("hex") !== result.leafFile.sha256)))
        throw Error("native certificate rejected");
    } finally { if (leafFd !== null) closeSync(leafFd); }
    wins++;
  }
  console.log(JSON.stringify({verifiedReturns: wins, requestedStarts: report.count, scope: "Per-start bounded returns; boundary-family closure is not asserted."}));
} else {
  if (!options["--native"] || !options["--out"]) throw Error("search requires --native and --out");
  const native = resolve(options["--native"]), out = resolve(options["--out"]);
  const depth = integer("--depth", 7, 7, 70), height = integer("--height", 4, 0, 20);
  if (depth % 7) throw Error("boundary search requires whole bags");
  const maxWork = integer("--work", 8_000_000, 1, 0xffffffff), maxBytes = integer("--bytes", 64 * 1024 * 1024, 1024, 64 * 1024 * 1024);
  const workers = integer("--workers", 4, 1, 64), leaves = integer("--leaves", 0, 0, 1);
  let starts = [Array(10).fill(0).concat(127)], startsSha256 = null;
  if (options["--starts"]) {
    if (statSync(options["--starts"]).size > 8 * 1024 * 1024) throw Error("oversized input family");
    starts = JSON.parse(readFileSync(options["--starts"], "utf8")); startsSha256 = hash(options["--starts"]);
    if (!Array.isArray(starts) || !starts.length || starts.length > 65536 || new Set(starts.map(s => JSON.stringify(s))).size !== starts.length)
      throw Error("invalid or duplicate input family");
    for (const start of starts) {
      stateFromWords(G, start);
      if (![0, 127].includes(start[10])) throw Error("input must be at a bag boundary");
    }
  }
  const offset = integer("--offset", 0, 0, starts.length - 1), count = integer("--count", starts.length - offset, 1, starts.length - offset);
  mkdirSync(out, {recursive: true}); if (readdirSync(out).length) throw Error("use a fresh output directory");
  const results = [], begin = performance.now(); let cursor = offset;
  async function job(index) {
    const start = starts[index], name = join(out, String(index).padStart(6, "0")), file = name + ".jsonl.partial";
    const fd = openSync(file, "w"), leafFile = name + ".leaves.partial", leafFd = leaves ? openSync(leafFile, "w") : null;
    let leafBytes = 0, bytes = 0, fault = null, stderr = "";
    const h = createHash("sha256"), leafHash = createHash("sha256"), began = performance.now();
    const replay = new NativeReplay({start, depth, height, maxWork}, leaves ? state => {
      const words = fields.map(f => state.board[f]).concat(state.remaining), record = Buffer.allocUnsafe(44);
      words.forEach((x, i) => record.writeUInt32LE(x, i * 4));
      leafBytes += 44;
      if (leafBytes > maxBytes) throw Error("leaf byte budget");
      writeSync(leafFd, record); leafHash.update(record);
    } : undefined);
    return await new Promise(done => {
      const child = spawn(native, ["emit", depth, height, maxWork, start[10], ...start.slice(0, 10), "+RTS", "--threads", "1", "--gpu", "off"].map(String),
        {stdio: ["ignore", "pipe", "pipe"]});
      child.stdout.on("data", chunk => {
        if (fault) return;
        try {
          bytes += chunk.length;
          if (bytes > maxBytes) throw Error("certificate byte budget");
          writeSync(fd, chunk); h.update(chunk); replay.chunk(chunk);
        } catch (error) { fault = error.message; child.kill(); }
      });
      child.stderr.on("data", chunk => { stderr = (stderr + chunk.toString()).slice(-4096); });
      child.on("error", error => { fault = error.message; });
      child.on("close", (code, signal) => {
        let checked = {status: fault?.includes("byte budget") ? "UNKNOWN" : "ERROR"};
        try { if (!fault && code === 0) checked = replay.finish(); } catch (error) { fault = error.message; }
        finally { closeSync(fd); if (leafFd !== null) closeSync(leafFd); }
        const result = {index, start, ...checked, bytes, leafBytes, seconds: (performance.now() - began) / 1000, exitCode: code, signal,
          fault, stderr, certificate: null, leafFile: null};
        if (checked.status === "WIN" && !fault && code === 0) {
          renameSync(file, name + ".jsonl"); result.certificate = {file: name + ".jsonl", sha256: h.digest("hex")};
          if (leaves) { renameSync(leafFile, name + ".leaves"); result.leafFile = {file: name + ".leaves", sha256: leafHash.digest("hex"), records: checked.leaves}; }
        } else if (fault) result.status = fault.includes("byte budget") ? "UNKNOWN" : "ERROR";
        done(result);
      });
    });
  }
  async function consume() {
    while (cursor < offset + count) {
      const result = await job(cursor++); results.push(result);
      console.log(JSON.stringify({index: result.index, status: result.status, work: result.work, seconds: result.seconds, completed: results.length, total: count}));
    }
  }
  await Promise.all(Array.from({length: Math.min(workers, count)}, consume)); results.sort((a, b) => a.index - b.index);
  const nativeSources = Object.fromEntries(["NativeSearch", "NativeIO", "NativeEmit", "NativeMain"].map(n => [n, hash(new URL(n + ".bend", import.meta.url))]));
  const report = {format: "tetris-native-batch-v1", nativeSha256: hash(native), engineSha256: hash(engine), startsSha256,
    startsFile: options["--starts"] ? resolve(options["--starts"]) : null, nativeSources,
    sourceSha256: hash(new URL("../Tetris/Game.bend", import.meta.url)), driverSha256: hash(new URL(import.meta.url)), replaySha256: hash(new URL("./return-search.mjs", import.meta.url)),
    runtime: process.versions.bun, toolchain, depth, height, maxWork, maxBytes, workers, offset, count, inputCount: starts.length,
    seconds: (performance.now() - begin) / 1000, results, accepted: results.filter(r => r.status === "WIN").length,
    scope: "Independently replayed finite returns only. A shared height bound is not a closed safe family."};
  writeFileSync(join(out, "report.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify({accepted: report.accepted, requested: count, seconds: report.seconds}));
}
