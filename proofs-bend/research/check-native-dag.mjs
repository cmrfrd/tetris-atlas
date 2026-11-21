// Computational integration/rejection controls; this supplies no Bend proof terms.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {readFileSync, writeFileSync, mkdirSync, openSync, closeSync, chmodSync} from "node:fs";
import {createHash} from "node:crypto";
import {join, resolve} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {GraphVerifier, decodeRow, rowBytes} from "./return-graph.mjs";
import {checkParallel} from "./parallel-graph.mjs";
import {typedNode} from "./check-dag-bend.mjs";
import {ReturnSearch, pieces, rotations, play, stateFromWords} from "./return-search.mjs";

if(process.argv.length!==7)throw Error("expected native engine tree-checker scratch graph-checker paths");
const [native, engine, checker, destination, dagChecker] = process.argv.slice(2).map(path => resolve(path));
const scratch = destination;
mkdirSync(scratch, {recursive: true});
const {default: G} = await import(pathToFileURL(engine).href);
const {default: B} = await import(pathToFileURL(checker).href);
const {default: D} = await import(pathToFileURL(dagChecker).href);
const driver = fileURLToPath(new URL("./dag-return.mjs", import.meta.url));
const config = fileURLToPath(new URL("../scripts/bunfig.toml", import.meta.url));
const hash = raw => createHash("sha256").update(raw).digest("hex");
function command(args, name, rejection) {
  const result = spawnSync(args[0], args.slice(1).map(String), {encoding: "utf8", maxBuffer: 16 * 1024 * 1024, timeout: 30000});
  const log = (result.stdout ?? "") + (result.stderr ?? "");
  writeFileSync(join(scratch, name + ".log"), log);
  if (rejection) {
    const messages=Array.isArray(rejection)?rejection:[rejection];
    assert.ok(!result.error && result.status !== null && result.status !== 0 && messages.some(m=>log.includes(m)), `${name}: ${log}`);
  }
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
for(const [bag,depth,height,expected] of [[1,1,2,"WIN"],[4,1,3,"LOSE"],[8,1,3,"LOSE"],[3,2,4,"WIN"]]) {
  const result=JSON.parse(command([native,13,"solve-solid",depth,height,2000000,bag,...Array(10).fill(0),
    "+RTS","--threads",1,"--gpu","off"],"solid-decision-"+bag));
  assert.equal(result.status,expected);decisions++;
}
// A valid opening S needs at least two placements to become solid. The cutoff
// applies only to solid targets; the tight legal I example must remain admitted.
for(const cache of [0,1,16]) {
  for(const [name,mode,words,budget,status] of [
    ["potential-cut","solve-solid",[1,3,2,0,0,0,0,0,0,0,1],2000000,"LOSE"],
    ["potential-cap","solve-solid",[1,3,2,0,0,0,0,0,0,0,1],1,"UNKNOWN"],
    ["potential-boundary","solve",[1,3,2,0,0,0,0,0,0,0,1],2000000,"WIN"],
    ["potential-equality","solve-solid",[2,7,3,3,3,3,1,1,1,1,2],2000000,"WIN"],
  ]) {
    const result=JSON.parse(command([native,cache,mode,1,3,budget,words[10],...words.slice(0,10),
      "+RTS","--threads",1,"--gpu","off"],name+"-"+cache));
    assert.equal(result.status,status);assert.equal(result.work+result.left,budget);
    if(name==="potential-cut")assert.equal(result.transitions,0);
    decisions++;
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

const solid=produce("solid-o",["--target","solid","--start",JSON.stringify([...Array(10).fill(0),1]),"--depth",1,"--height",2]);
assert.equal(solid.status,"WIN");assert.equal(solid.target,"solid");assert.equal(solid.checked.target,"solid");
const solidFull=produce("solid-full-bag",["--target","solid","--depth",7,"--height",4,"--work",64000000,"--cache",16]);
assert.equal(solidFull.status,"WIN");assert.equal(solidFull.checked.logicalPaths,"5040");
const solidReplay=JSON.parse(command([...bun,"--engine",engine,"--verify",join(scratch,"solid-full-bag/report.json"),"--workers",4],"solid-parallel"));
assert.equal(solidReplay.target,"solid");
command([...bun,"--native",native,"--engine",engine,"--out",join(scratch,"invalid-target"),"--target","holes"],"invalid-target","invalid --target");
for(const [name,declared,requested] of [["wrong-target","boundary","solid"],["null-target",null,"boundary"],["unknown-target","holes","boundary"],["legacy-target","absent","boundary"]]) {
  const stub=join(scratch,name+".py");
  const assignment=declared==="absent"?"header.pop('target',None)":"header['target']="+(declared===null?"None":JSON.stringify(declared));
  writeFileSync(stub,"#!/usr/bin/env python3\nimport json\nfrom pathlib import Path\nlines=Path("+JSON.stringify(join(scratch,"solid-o/producer.jsonl"))+").read_text().splitlines()\nheader=json.loads(lines[0]);"+assignment+";lines[0]=json.dumps(header)\nprint('\\n'.join(lines))\n");
  chmodSync(stub,0o700);
  command([...bun,"--native",stub,"--engine",engine,"--out",join(scratch,name+"-header"),"--target",requested,"--start",JSON.stringify([...Array(10).fill(0),1]),"--depth",1,"--height",2],name+"-header");
  const result=JSON.parse(readFileSync(join(scratch,name+"-header/report.json"),"utf8"));
  if(declared==="absent")assert.equal(result.status,"WIN");
  else {assert.equal(result.status,"ERROR");assert.equal(result.fault,"graph header mismatch");assert.equal(result.table,null);}
}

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

const graphBun=[process.execPath,"--no-env-file","--config="+config,"--no-install",fileURLToPath(new URL("./check-dag-bend.mjs",import.meta.url))];
command([...graphBun,engine,dagChecker,join(scratch,"full-bag/report.json"),join(scratch,"graph-bend-acceptance.json")],"compiled-graph-bend");
for(const [name,mutate,message] of [
  ["fractional-graph-height",r=>{r.height=0.5;},"invalid typed graph report"],
  ["fractional-graph-root",r=>{r.checked.root=0.5;},"typed graph size/root limit"],
]) {
  const report=structuredClone(good),file=join(scratch,name+".json");mutate(report);writeFileSync(file,JSON.stringify(report));
  command([...graphBun,engine,dagChecker,file],name,message);
}
command([...graphBun,engine,dagChecker,join(scratch,"solid-full-bag/report.json"),join(scratch,"solid-graph-bend-acceptance.json")],"compiled-solid-graph");
const smallRaw=readFileSync(small.table.file), literalRows=[];
for(let i=0;i<smallRaw.length/rowBytes;i++)literalRows.push(decodeRow(smallRaw.subarray(i*rowBytes,(i+1)*rowBytes),i+1));
function accepts(rows,root=small.checked.root,depth=small.depth,height=small.height) {
  let list={$:"Nil"};for(const row of rows)list={$:"Con",head:typedNode(G,row),tail:list};
  return D.accepts(list,{$:"Boundary",height},root,stateFromWords(G,small.start),depth);
}
assert.equal(accepts(literalRows),true);
for(const mutate of [
  rows=>{rows.at(-1)[1]=1;},
  rows=>{rows[0][1]=2;},
  rows=>{rows[0][2][0]^=1;},
  rows=>{rows.at(-1)[4][0]=0;},
  rows=>{rows.at(-1)[3][0]=-1;},
  rows=>{rows.pop();},
]) {const rows=structuredClone(literalRows);mutate(rows);assert.equal(accepts(rows),false);}
assert.equal(accepts(literalRows,1),false);assert.equal(accepts(literalRows,small.checked.root,1),false);assert.equal(accepts(literalRows,small.checked.root,small.depth,0),false);
for(const value of [0.5,41,0x100000000]) {const rows=structuredClone(literalRows);rows[0][3][1]=value;assert.throws(()=>typedNode(G,rows[0]),/invalid typed graph metadata/);}
const oneResponse={$:"Respond"};for(const key of keys)oneResponse[key]={$:"ReturnEdge",move:{$:"AtlasMove",rotation:{$:"R0"},column:0},next:G.init(),child:{$:"Finish"}};
assert.equal(D.bounded({$:"Finish"},0),true);assert.equal(D.bounded(oneResponse,0),false);assert.equal(D.bounded(oneResponse,1),true);

let rejected=0;
function reject(name, source, mutate, message) {
  const report=structuredClone(source), bytes=Buffer.from(readFileSync(source.table.file));
  const result=mutate(bytes,report) ?? bytes, file=join(scratch,name+".bin"), manifest=join(scratch,name+".json");
  writeFileSync(file,result);report.table={file,bytes:result.length,sha256:hash(result)};
  writeFileSync(manifest,JSON.stringify(report));
  command([...bun,"--engine",engine,"--verify",manifest],name,message);
  // Either the damaged row or an incoming edge can fail first in parallel.
  // Require an actual rejecting exit and only the guards caused by this defect.
  const parallelMessages=["bad-bag","wrong-rank"].includes(name)?[message,"graph successor/rank mismatch"]:message;
  const repeats=Array.isArray(parallelMessages)?3:1;
  for(let run=0;run<repeats;run++)command([...bun,"--engine",engine,"--verify",manifest,"--workers",4],name+"-parallel-"+run,parallelMessages);
  rejected++;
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
console.log(JSON.stringify({decisions,rejected,parallelWorkers:parallel.workers,cappedWorkers:capped.workers,partialCoverageRejected:true,compiledBend:true,compiledGraphBend:true,solidTarget:true,goalHeaderBound:true,typedDefects:12,typedReportDefects:2,checked:good.checked,
  scope:"Finite graph integration and compiled Bend acceptance; file-decoder/backend proofs and safe-family closure remain open."}));
