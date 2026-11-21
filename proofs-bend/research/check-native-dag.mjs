// Computational integration/rejection controls; this supplies no Bend proof terms.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {readFileSync, writeFileSync, mkdirSync, openSync, closeSync} from "node:fs";
import {createHash} from "node:crypto";
import {join, resolve} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {GraphVerifier, decodeRow, rowBytes} from "./return-graph.mjs";
import {checkParallel} from "./parallel-graph.mjs";
import {ReturnSearch, pieces, rotations, play, stateFromWords} from "./return-search.mjs";

const [native, engine, checker, destination] = process.argv.slice(2).map(path => resolve(path));
const scratch = destination;
mkdirSync(scratch, {recursive: true});
const {default: G} = await import(pathToFileURL(engine).href);
const {default: B} = await import(pathToFileURL(checker).href);
const driver = fileURLToPath(new URL("./dag-return.mjs", import.meta.url));
const config = fileURLToPath(new URL("../scripts/bunfig.toml", import.meta.url));
const hash = raw => createHash("sha256").update(raw).digest("hex");
function command(args, name, rejection) {
  const result = spawnSync(args[0], args.slice(1).map(String), {encoding: "utf8", maxBuffer: 16 * 1024 * 1024, timeout: 30000});
  const log = (result.stdout ?? "") + (result.stderr ?? "");
  writeFileSync(join(scratch, name + ".log"), log);
  if (rejection) assert.ok(result.status !== 0 && log.includes(rejection), `${name}: ${log}`);
  else assert.equal(result.status, 0, `${name}: ${log}`);
  return result.stdout;
}
const bun = [process.execPath, "--no-env-file", "--config=" + config, "--no-install", driver];
const cases = [[1,1,0], [1,1,2], [2,1,1], [3,2,1], [3,2,4], [7,3,3], [64,1,3]];
let decisions = 0;
for (const cache of [0,1,13]) {
  for (const [bag,depth,height] of cases) {
    const state = {...G.init(), remaining: bag};
    const expected = new ReturnSearch(G, {height, cacheEntries: 0, maxWork: 2000000}).solve(state, depth);
    const result = JSON.parse(command([native, cache, "solve", depth, height, 2000000, bag, ...Array(10).fill(0),
      "+RTS", "--threads", 1, "--gpu", "off"], `decision-${cache}-${decisions++}`));
    assert.equal(result.status, expected.status);
    assert.equal(result.work + result.left, 2000000);
  }
}
for (const power of [-1,17]) command([native,power,"solve",1,2,100,1,...Array(10).fill(0),
  "+RTS","--threads",1,"--gpu","off"], `invalid-cache-${power}`, power < 0 ? "expected POWER" : "cache power");

function produce(name, extra) {
  const dir = join(scratch,name);
  command([...bun,"--native",native,"--engine",engine,"--out",dir,...extra],name);
  return JSON.parse(readFileSync(join(dir,"report.json"),"utf8"));
}
const good = produce("full-bag",["--depth",7,"--height",4,"--work",2000000,"--cache",13]);
assert.equal(good.status,"WIN");
assert.equal(good.checked.logicalPaths,"5040");
assert.ok(good.producer.hits > 0);
assert.equal(good.table.bytes,good.checked.rows*rowBytes);
command([...bun,"--engine",engine,"--verify",join(scratch,"full-bag/report.json")],"verify-good");
const parallel=JSON.parse(command([...bun,"--engine",engine,"--verify",join(scratch,"full-bag/report.json"),"--workers",4],"verify-parallel"));
assert.equal(parallel.workers,4);
for(const name of ["rows","edges","terminalEdges","logicalPaths","root"])assert.equal(parallel[name],good.checked[name]);
const small = produce("two-pieces",["--start",JSON.stringify([...Array(10).fill(0),3]),"--depth",2,"--height",4,"--work",2000000,"--cache",1]);
assert.equal(small.status,"WIN");
const capped=JSON.parse(command([...bun,"--engine",engine,"--verify",join(scratch,"two-pieces/report.json"),"--workers",16],"verify-capped"));
assert.equal(capped.workers,small.checked.rows);

// Bounded integration only: expand this small one-bag witness and use the existing
// compiled pure Bend checker. The default graph verifier does not expand trees.
const raw = readFileSync(good.table.file);
const nodes = Array.from({length:raw.length/rowBytes},(_,i)=>decodeRow(raw.subarray(i*rowBytes,(i+1)*rowBytes),i+1));
const keys = [..."oisztlj"];
function build(id) {
  const [,depth,words,moves,refs] = nodes[id-1], state=stateFromWords(G,words), node={$:"Respond"};
  for(let i=0;i<7;i++) {
    const turn=G.draw(state,{$:pieces[i]}), move=moves[i];
    if(turn.$==="None") node[keys[i]]={$:"ReturnEdge",move:{$:"AtlasMove",rotation:{$:"R0"},column:10},next:G.init(),child:{$:"Finish"}};
    else node[keys[i]]={$:"ReturnEdge",move:{$:"AtlasMove",rotation:{$:rotations[Math.floor(move/10)]},column:move%10},
      next:play(G,turn.value,move).state,child:depth===1?{$:"Finish"}:build(refs[i])};
  }
  return node;
}
assert.equal(B.check(build(good.checked.root),{$:"Boundary",height:good.height},stateFromWords(G,good.start)),true);
let rejected=0;
function reject(name, source, mutate, message) {
  const report=structuredClone(source), bytes=Buffer.from(readFileSync(source.table.file));
  const result=mutate(bytes,report) ?? bytes, file=join(scratch,name+".bin"), manifest=join(scratch,name+".json");
  writeFileSync(file,result);report.table={file,bytes:result.length,sha256:hash(result)};
  writeFileSync(manifest,JSON.stringify(report));
  command([...bun,"--engine",engine,"--verify",manifest],name,message);
  command([...bun,"--engine",engine,"--verify",manifest,"--workers",4],name+"-parallel",message);rejected++;
}
const rootOffset=(small.checked.root-1)*rowBytes;
const rootRow=decodeRow(readFileSync(small.table.file).subarray(rootOffset,rootOffset+rowBytes),small.checked.root);
const edge=rootRow[4].findIndex(ref=>ref>0), ref=rootRow[4][edge], refOffset=rootOffset+(19+edge)*4;
reject("self-reference",small,b=>{b.writeUInt32LE(small.checked.root,refOffset);},"nondecreasing graph reference");
reject("forward-reference",small,b=>{b.writeUInt32LE(small.checked.root+1,refOffset);},"nondecreasing graph reference");
reject("early-terminal",small,b=>{b.writeUInt32LE(0,refOffset);},"early graph terminal");
reject("wrong-rank",small,b=>{b.writeUInt32LE(2,(ref-1)*rowBytes+11*4);},"early graph terminal");
reject("wrong-successor",small,b=>{const p=(ref-1)*rowBytes;b.writeUInt32LE(b.readUInt32LE(p)^1,p);},"graph successor/rank mismatch");
reject("bad-bag",small,b=>{b.writeUInt32LE(128,10*4);},"invalid state words");
reject("omitted-piece",good,b=>{b.writeUInt32LE(40,(good.checked.root-1)*rowBytes+(12+6)*4);},"invalid graph move");
reject("terminal-reference",good,b=>{b.writeUInt32LE(1,(19+6)*4);},"nondecreasing graph reference");
reject("wrong-root",good,(b,r)=>{r.checked.root=1;},"graph root mismatch");
reject("truncated",good,b=>b.subarray(0,b.length-1),"invalid graph report/table");
reject("wrong-target",good,(b,r)=>{r.height=0;},"graph terminal misses target");

// Fractional/raw ABI values are rejected before calling typed Bend game code.
const fd=openSync(join(scratch,"abi.bin"),"w+"), v=new GraphVerifier(G,fd,small);
try {
  const row=decodeRow(readFileSync(small.table.file).subarray(0,rowBytes),1);
  for(const [index,value] of [[0,1.5],[1,1.5]]) {const altered=structuredClone(row);altered[index]=value;assert.throws(()=>v.row(altered));rejected++;}
  const altered=structuredClone(row);altered[3][altered[3].findIndex(m=>m>=0)]=0.5;assert.throws(()=>v.row(altered),/invalid graph move/);rejected++;
} finally {closeSync(fd);}
for(const workers of [0,17,1.5])command([...bun,"--engine",engine,"--verify",join(scratch,"full-bag/report.json"),"--workers",workers],"invalid-workers-"+workers,"invalid --workers");
const partialFd=openSync(good.table.file,"r");
try {
  await assert.rejects(checkParallel(G,partialFd,good,good.checked.rows-1,4,engine),/graph digest mismatch/);
} finally {closeSync(partialFd);}
for(const [name,extra] of [["work-limit",["--work",1]],["byte-limit",["--work",2000000,"--bytes",1024]]]) {
  const result=produce(name,extra);assert.equal(result.status,"UNKNOWN");assert.equal(result.table,null);
}
console.log(JSON.stringify({decisions,rejected,parallelWorkers:parallel.workers,cappedWorkers:capped.workers,partialCoverageRejected:true,compiledBend:true,checked:good.checked,
  scope:"Finite graph integration and adversarial controls; graph soundness/decoder theorem and safe-family closure remain open."}));
