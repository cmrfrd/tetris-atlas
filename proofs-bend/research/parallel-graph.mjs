// Unproved host verification orchestration. Every row range must pass before
// the coordinator claims finite acceptance; no range is a standalone witness.
import {Worker, isMainThread, parentPort, workerData} from "node:worker_threads";
import {openSync, closeSync, readSync} from "node:fs";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {GraphVerifier, decodeRow, rowBytes} from "./return-graph.mjs";

function checkRange(G, fd, report, first, end) {
  const v = new GraphVerifier(G, fd, report, false);
  // Earlier rows need not be verified by this worker. Their local obligations
  // are mandatory in other assigned ranges; the coordinator checks coverage.
  v.rows = first;
  const buffer = Buffer.alloc(rowBytes * 512), digest = createHash("sha256");
  for (let index = first; index < end;) {
    const count = Math.min(512, end - index), size = count * rowBytes;
    let offset = 0;
    while (offset < size) {
      const n = readSync(fd, buffer, offset, size - offset, index * rowBytes + offset);
      if (!n) throw Error("truncated graph range");
      offset += n;
    }
    const chunk = buffer.subarray(0, size);
    digest.update(chunk);
    for (let i = 0; i < count; i++) v.row(decodeRow(chunk.subarray(i * rowBytes, (i + 1) * rowBytes), index + i + 1));
    index += count;
  }
  return {first, end, rows: end - first, edges: v.edges, terminalEdges: v.terminals, sha256: digest.digest("hex")};
}

if (!isMainThread) {
  const {engine, report, first, end} = workerData;
  let fd;
  try {
    const {default: G} = await import(pathToFileURL(engine).href);
    fd = openSync(report.table.file, "r");
    parentPort.postMessage(checkRange(G, fd, report, first, end));
  } catch (error) {
    // Report invalid certificates without an uncaught worker exception during
    // teardown (which can crash the pinned Bun runtime).
    parentPort.postMessage({first, end, error: String(error.message ?? error)});
  } finally { if (fd !== undefined) closeSync(fd); parentPort.close(); }
}

// The caller validates the report, engine identity and table size.
// Worker table ranges are positional, bounded and disjoint. Rank/ref checks
// still require every reference to point backwards and decrease depth by one.
export async function checkParallel(G, fd, report, total, count, engine) {
  if (!Number.isInteger(total) || total < 1 || !Number.isInteger(count) || count < 1 || count > 16)
    throw Error("invalid graph partition");
  count = Math.min(count, total);
  const live = new Set(), ranges = [];
  try {
    const results = await Promise.all(Array.from({length: count}, (_, i) => {
      const first = Math.floor(total * i / count), end = Math.floor(total * (i + 1) / count);
      ranges.push({first, end});
      return new Promise((resolve, reject) => {
        const worker = new Worker(new URL(import.meta.url), {smol: true, workerData: {engine, report, first, end}});
        live.add(worker);
        let message = null;
        worker.on("message", value => { if (message) reject(Error("duplicate graph worker response")); message = value; });
        worker.on("error", reject);
        worker.on("exit", code => {
          live.delete(worker);
          if (code === 0 && message?.first === first && message?.end === end && typeof message?.error === "string") {
            reject(Error(message.error));
            return;
          }
          if (code !== 0 || !message || message.first !== first || message.end !== end || message.rows !== end - first ||
              ![message.edges, message.terminalEdges].every(n => Number.isSafeInteger(n) && n >= 0) ||
              message.edges > message.rows * 7 || message.terminalEdges > message.edges ||
              !/^[a-f0-9]{64}$/.test(message.sha256)) reject(Error("incomplete graph range"));
          else resolve(message);
        });
      });
    }));
    // Compare each worker's range digest with the coordinator's reread, and
    // bind the concatenation to the supplied table digest. Concurrent writes
    // to a certificate are unsupported, as in the serial verifier.
    const buffer = Buffer.alloc(rowBytes * 512), full = createHash("sha256");
    for (let i = 0; i < results.length; i++) {
      const {first, end} = ranges[i], digest = createHash("sha256");
      if ((i ? ranges[i - 1].end : 0) !== first || end <= first) throw Error("missing graph range");
      for (let offset = first * rowBytes; offset < end * rowBytes;) {
        const size = Math.min(buffer.length, end * rowBytes - offset);
        const n = readSync(fd, buffer, 0, size, offset);
        if (!n) throw Error("truncated graph range");
        digest.update(buffer.subarray(0, n)); full.update(buffer.subarray(0, n)); offset += n;
      }
      if (digest.digest("hex") !== results[i].sha256) throw Error("graph changed during parallel verification");
    }
    if (ranges.at(-1).end !== total) throw Error("missing graph tail");
    if (full.digest("hex") !== report.table.sha256) throw Error("graph digest mismatch");
    const root = new GraphVerifier(G, fd, report, false);
    root.rows = total; // All disjoint ranges have now passed.
    root.edges = results.reduce((n, r) => n + r.edges, 0);
    root.terminals = results.reduce((n, r) => n + r.terminalEdges, 0);
    return {...root.finish(report.checked.root), workers: count};
  } finally { await Promise.allSettled([...live].map(worker => worker.terminate())); }
}
