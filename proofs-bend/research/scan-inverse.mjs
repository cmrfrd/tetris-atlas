// Stream admitted one-step predecessor occurrences; no policy or LOSS verdict.
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, statSync, openSync, closeSync, writeSync} from 'node:fs';
import {resolve, relative, dirname, join, sep} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {fileSha} from './disk-suffix-plans.mjs';
import {InverseBudget, scanPredecessors, stateFromWords, checkRange, SLOT_COUNT} from './inverse-carrier.mjs';

export const EDGE_BYTES = 60; // query, slot, ordinal, eleven parent words, actual lines
const project = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const apiSource = join(project,'research/InverseApi.bend');
export function sourceIdentities() {
  const pending = [apiSource], files = {};
  while (pending.length) {
    const path = pending.pop(), name = relative(project,path);
    assert(!name.startsWith('..'+sep) && !name.startsWith(sep),'SOURCE_OUTSIDE_PROJECT');
    if (name in files) continue;
    const data = readFileSync(path);
    files[name] = {bytes:data.length,sha256:fileSha(path)};
    for (const line of data.toString().split('\n')) {
      const match = /^import\s+(\S+)/.exec(line);
      if (match && match[1] !== 'Base') pending.push(resolve(dirname(path),match[1]));
    }
  }
  return files;
}
function readJson(path) {
  assert(statSync(path).size <= 8388608,'JSON_INPUT_BOUND');
  return JSON.parse(readFileSync(path,'utf8'));
}
export function loadBuild(path) {
  const build = readJson(path);
  assert.equal(build.format,'tetris-inverse-api-build-v1');
  assert.equal(build.compilerRevision,'0e2f38f759cc830849e489307f3d256a7d148288');
  assert.equal(build.bunVersion,'1.3.9'); assert.equal(process.versions.bun,build.bunVersion);
  assert.deepEqual(sourceIdentities(),build.sources,'BEND_SOURCE_IDENTITY');
  for (const name of ['api','game','base']) {
    assert.equal(statSync(build[name].file).size,build[name].bytes,'BUILD_FILE_SIZE');
    assert.equal(fileSha(build[name].file),build[name].sha256,'BUILD_FILE_IDENTITY');
  }
  assert.equal(build.sources['Tetris/Game.bend'].sha256,'ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec');
  assert.equal(build.game.sha256,'b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07');
  assert.equal(build.check.exit,0); assert.equal(fileSha(build.check.log),build.check.sha256);
  assert(readFileSync(build.check.log,'utf8').split('\n').includes('ALL PROOFS CHECK'),'API_CHECK_VERDICT');
  return build;
}
export function validateQueries(input) {
  assert(input?.format === 'tetris-inverse-queries-v1' &&
    Object.keys(input).sort().join(',') === 'format,limits,queries' && Array.isArray(input.queries) &&
    input.queries.length >= 1 && input.queries.length <= 64,'QUERY_INPUT');
  for (const query of input.queries) {
    assert(query && Object.keys(query).every(k => ['child','piece','first','count'].includes(k)),'QUERY_FIELDS');
    stateFromWords(query.child);
    assert(Number.isInteger(query.piece) && query.piece >= 0 && query.piece < 7,'QUERY_PIECE');
    checkRange(query.first === undefined ? 0 : query.first,query.count === undefined ? SLOT_COUNT : query.count);
  }
  // A single budget is shared by all queries in this command.
  assert(input.limits && Object.keys(input.limits).sort().join(',') === 'milliseconds,rows,work','RESOURCE_CONFIG');
  new InverseBudget(input.limits);
}
export async function run(buildPath,inputPath,outPath) {
  const build = loadBuild(buildPath), input = readJson(inputPath);
  validateQueries(input);
  const identities = {build:fileSha(buildPath),input:fileSha(inputPath),
    scanner:fileSha(fileURLToPath(import.meta.url)),traversal:fileSha(new URL('./inverse-carrier.mjs',import.meta.url)),
    hashHelper:fileSha(new URL('./disk-suffix-plans.mjs',import.meta.url))};
  const {default: api} = await import(pathToFileURL(build.api.file));
  mkdirSync(outPath); // Never overwrite earlier evidence.
  const edgeFile = join(outPath,'edges.bin'), fd = openSync(edgeFile,'wx'), rows = [], buffer = Buffer.alloc(EDGE_BYTES);
  const budget = new InverseBudget(input.limits);
  let report;
  try {
    for (let query = 0; query < input.queries.length; query++) {
      const item = input.queries[query];
      const row = scanPredecessors(api,item.child,item.piece,
        {first:item.first === undefined ? 0 : item.first,count:item.count === undefined ? SLOT_COUNT : item.count},budget,edge => {
          [query,edge.slot,edge.ordinal,...edge.parent,edge.lines].forEach((word,i) => buffer.writeUInt32LE(word,4*i));
          let at = 0;
          while (at < EDGE_BYTES) { const n = writeSync(fd,buffer,at,EDGE_BYTES-at); assert(n>0,'OUTPUT_WRITE'); at+=n; }
        });
      rows.push(row);
      if (row.status === 'UNKNOWN') break;
    }
    report = {format:'tetris-inverse-range-report-v1',status:rows.length === input.queries.length &&
      rows.every(r => r.status === 'COMPLETE_RANGE') ? 'COMPLETE_RANGES' : 'UNKNOWN',
      build:resolve(buildPath),input:resolve(inputPath),identities,queries:rows,
      resources:budget.stats(),limits:budget.limits,
      edges:{file:resolve(edgeFile),rowBytes:EDGE_BYTES,rows:budget.rows,bytes:statSync(edgeFile).size},
      scope:'Computational traversal of the requested one-step carrier ranges. Untrusted edge occurrences, not Program facts, closure, reachability, or a game-loss verdict.'};
    assert.equal(report.edges.bytes,report.edges.rows*EDGE_BYTES);
  } finally { closeSync(fd); }
  // A changed dependency invalidates the whole command, including partial output.
  assert.equal(fileSha(buildPath),identities.build); assert.equal(fileSha(inputPath),identities.input);
  assert.equal(fileSha(fileURLToPath(import.meta.url)),identities.scanner);
  assert.equal(fileSha(new URL('./inverse-carrier.mjs',import.meta.url)),identities.traversal);
  assert.equal(fileSha(new URL('./disk-suffix-plans.mjs',import.meta.url)),identities.hashHelper);
  loadBuild(buildPath);
  report.edges.sha256 = fileSha(edgeFile);
  const path = join(outPath,'report.json'); writeFileSync(path,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify({status:report.status,queries:report.queries.length,rows:report.edges.rows,
    work:report.resources.work,milliseconds:report.resources.milliseconds,report:resolve(path)}));
  return report;
}
if (import.meta.main) {
  assert.equal(process.argv.length,5,'usage: scan-inverse.mjs BUILD_JSON QUERIES_JSON FRESH_OUTPUT_DIR');
  await run(...process.argv.slice(2).map(p => resolve(p)));
}
