// Coarse CPU parallelism across the seven initial environment choices.
// Discovery and streamed replay are computational evidence, not Bend proof terms.
import {Worker, isMainThread, workerData, parentPort} from "node:worker_threads";
import {readFileSync, writeFileSync, mkdirSync, readdirSync, openSync, writeSync, closeSync, renameSync, createReadStream, statSync} from "node:fs";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {resolve, join} from "node:path";
import {ReturnSearch, StrategyReplay, emitStrategy, pieces, play, WIN, UNKNOWN} from "./return-search.mjs";

const hash = file => createHash("sha256").update(readFileSync(file)).digest("hex");
const toolchain = readFileSync(new URL("../toolchain.env", import.meta.url), "utf8");
if (process.versions.bun !== toolchain.match(/^BUN_VERSION=(.+)$/m)[1]) throw Error("use the pinned Bun runtime");
class CertificateBudget extends Error {}

async function streamHash(file) {
  const h = createHash("sha256");
  for await (const chunk of createReadStream(file, {highWaterMark: 65536})) h.update(chunk);
  return h.digest("hex");
}

async function* boundedLines(file) {
  let pending = "";
  for await (const chunk of createReadStream(file, {highWaterMark: 4096})) {
    if (chunk.some(b => b > 127)) throw Error("certificate must be ASCII JSON lines");
    pending += chunk.toString("ascii");
    let end;
    while ((end = pending.indexOf("\n")) >= 0) {
      if (end > 1024) throw Error("certificate row exceeds bound");
      yield pending.slice(0, end);
      pending = pending.slice(end + 1);
    }
    if (pending.length > 1024) throw Error("certificate row exceeds bound");
  }
  if (pending.length) throw Error("unterminated certificate row");
}

async function verify(G, file, expected, maxBytes) {
  if (statSync(file).size > maxBytes) throw Error("certificate exceeds byte bound");
  let replay = null;
  for await (const line of boundedLines(file)) {
    const row = JSON.parse(line);
    if (!replay) {
      if (row.format !== "tetris-online-return-v1" || row.depth !== expected.depth || row.height !== expected.height ||
          row.firstPiece !== expected.firstPiece || row.firstMove !== expected.firstMove || row.engineSha256 !== expected.engineSha256 ||
          Object.hasOwn(row, "start"))
        throw Error("certificate header mismatch");
      replay = new StrategyReplay(G, {depth: expected.depth, height: expected.height, firstPiece: expected.firstPiece, firstMove: expected.firstMove});
    } else replay.row(row);
  }
  if (!replay) throw Error("empty certificate");
  return replay.finish();
}

if (!isMainThread) {
  const {engine, out, firstPiece, depth, height, cacheEntries, maxWork, maxBytes, engineSha256} = workerData;
  const {default: G} = await import(pathToFileURL(engine).href);
  const start = performance.now(), search = new ReturnSearch(G, {height, cacheEntries, maxWork});
  const root = search.draw(G.init(), depth, firstPiece);
  let status = root.status, certificate = null, replay = null, bytes = 0;
  if (status === WIN) {
    const file = join(out, `${firstPiece}.jsonl`), temporary = file + ".partial";
    const fd = openSync(temporary, "w");
    const header = {format: "tetris-online-return-v1", depth, height, firstPiece, firstMove: root.move, engineSha256};
    const write = line => {
      bytes += Buffer.byteLength(line);
      if (bytes > maxBytes) throw new CertificateBudget("certificate exceeds byte bound");
      writeSync(fd, line);
    };
    try {
      write(JSON.stringify(header) + "\n");
      const turn = G.draw(G.init(), {$: firstPiece}), outcome = play(G, turn.value, root.move);
      if (!emitStrategy(search, outcome.state, depth - 1, write)) status = UNKNOWN;
    } catch (error) {
      if (!(error instanceof CertificateBudget)) throw error;
      status = UNKNOWN;
    } finally { closeSync(fd); }
    if (status === WIN) {
      replay = await verify(G, temporary, header, maxBytes);
      renameSync(temporary, file); certificate = {file, sha256: await streamHash(file), bytes};
    }
  }
  parentPort.postMessage({firstPiece, status, firstMove: root.move, ...search.stats, certificate, replay,
    seconds: (performance.now() - start) / 1000, reportedHeapBytes: process.memoryUsage().heapUsed});
} else {
  const args = process.argv.slice(2), options = {};
  for (let i = 0; i < args.length; i += 2) {
    if (!args[i].startsWith("--") || args[i + 1] === undefined || options[args[i]] !== undefined) throw Error("use --name value pairs");
    options[args[i]] = args[i + 1];
  }
  const allowed = ["--engine", "--out", "--workers", "--depth", "--height", "--cache", "--work", "--bytes", "--verify"];
  if (Object.keys(options).some(k => !allowed.includes(k)) || !options["--engine"]) throw Error("--engine is required");
  if (options["--verify"]) {
    if (Object.keys(options).some(k => !["--engine", "--verify"].includes(k))) throw Error("verification accepts only --engine and --verify");
    const engine = resolve(options["--engine"]), report = JSON.parse(readFileSync(options["--verify"], "utf8"));
    if (report.format !== "tetris-online-return-report-v1" || report.status !== WIN || report.engineSha256 !== hash(engine) ||
        !Number.isSafeInteger(report.depth) || report.depth < 7 || report.depth > 70 || report.depth % 7 ||
        !Number.isInteger(report.height) || report.height < 0 || report.height > 20 ||
        !Number.isSafeInteger(report.maxBytes) || report.maxBytes < 1024 || report.maxBytes > 64 * 1024 * 1024 ||
        report.results?.length !== 7 || new Set(report.results.map(r => r.firstPiece)).size !== 7 ||
        !pieces.every(p => report.results.some(r => r.firstPiece === p && r.status === WIN))) throw Error("incomplete or incompatible report");
    const {default: G} = await import(pathToFileURL(engine).href);
    let leaves = 0n, rows = 0;
    for (const result of report.results) {
      if (!result.certificate || statSync(result.certificate.file).size > report.maxBytes || await streamHash(result.certificate.file) !== result.certificate.sha256)
        throw Error("certificate digest mismatch");
      const replay = await verify(G, result.certificate.file, {...report, ...result}, report.maxBytes);
      leaves += BigInt(replay.leaves); rows += replay.rows;
    }
    console.log(JSON.stringify({status: WIN, depth: report.depth, height: report.height, checkedLeafPaths: leaves.toString(), rows,
      scope: "Bounded online return only; target closure remains unproved."}));
  } else {
  if (!options["--out"]) throw Error("--out is required for search");
  const integer = (name, fallback, min, max) => {
    const n = Number(options[name] ?? fallback);
    if (!Number.isSafeInteger(n) || n < min || n > max) throw Error(`invalid ${name}`);
    return n;
  };
  const workers = integer("--workers", 4, 1, 7), depth = integer("--depth", 7, 7, 70);
  if (depth % 7) throw Error("new-game depth must cover whole bags");
  const common = {engine: resolve(options["--engine"]), out: resolve(options["--out"]), depth,
    height: integer("--height", 2, 0, 20), cacheEntries: integer("--cache", 8192, 0, 1_000_000),
    maxWork: integer("--work", 2_000_000, 1, Number.MAX_SAFE_INTEGER), maxBytes: integer("--bytes", 64 * 1024 * 1024, 1024, 64 * 1024 * 1024)};
  mkdirSync(common.out, {recursive: true});
  if (readdirSync(common.out).length) throw Error("use an empty output directory to preserve previous evidence");
  common.engineSha256 = hash(common.engine);
  const start = performance.now(), results = [], todo = [...pieces];
  async function consume() {
    while (todo.length) {
      const firstPiece = todo.shift();
      const result = await new Promise((done, fail) => {
        const worker = new Worker(new URL(import.meta.url), {workerData: {...common, firstPiece}});
        let value;
        worker.once("message", message => { value = message; });
        worker.once("error", fail);
        // A result is final only after the actual worker has exited successfully.
        worker.once("exit", code => code === 0 && value ? done(value) : fail(Error(`worker ${firstPiece} exited ${code} without a result`)));
      });
      results.push(result);
      console.log(JSON.stringify(result));
    }
  }
  await Promise.all(Array.from({length: workers}, consume));
  results.sort((a, b) => pieces.indexOf(a.firstPiece) - pieces.indexOf(b.firstPiece));
  if (results.length !== 7 || new Set(results.map(r => r.firstPiece)).size !== 7) throw Error("incomplete initial-piece coverage");
  const status = results.every(r => r.status === WIN) ? WIN : results.some(r => r.status === "LOSE") ? "LOSE" : UNKNOWN;
  const report = {format: "tetris-online-return-report-v1", status, ...common, workers, toolchain,
    runtime: process.versions.bun, sourceSha256: hash(new URL("../Tetris/Game.bend", import.meta.url)),
    searchSha256: hash(new URL("./return-search.mjs", import.meta.url)), driverSha256: hash(new URL(import.meta.url)),
    seconds: (performance.now() - start) / 1000, results,
    checkedLeafPaths: results.reduce((n, r) => n + BigInt(r.replay?.leaves ?? 0), 0n).toString(),
    scope: "All legal next draws at every prefix; fixed-horizon target only. Target closure and infinite survival are NOT established."};
  writeFileSync(join(common.out, "report.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify({status, checkedLeafPaths: report.checkedLeafPaths, seconds: report.seconds}));
  }
}
