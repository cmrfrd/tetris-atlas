// Finite native/host/compiled-Bend controls. This is not a producer or decoder theorem.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {readFileSync,writeFileSync,mkdirSync,openSync,closeSync,chmodSync} from "node:fs";
import {createHash} from "node:crypto";
import {join,resolve} from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import {GraphVerifier,decodeRow,rowBytes,wordsOf} from "./return-graph.mjs";
import {stateFromWords,pieces,play} from "./return-search.mjs";
const [native,engine,checker,exactChecker,destination,exactReport]=process.argv.slice(2).map(path=>resolve(path));
const scratch=destination;mkdirSync(scratch,{recursive:true});
const {default:G}=await import(pathToFileURL(engine).href);
const hash=bytes=>createHash("sha256").update(bytes).digest("hex");
const runtime=[process.execPath,"--no-env-file","--config="+fileURLToPath(new URL("../scripts/bunfig.toml",import.meta.url)),"--no-install"];
const driver=[...runtime,fileURLToPath(new URL("./dag-return.mjs",import.meta.url))];
const typed=[...runtime,fileURLToPath(new URL("./check-dag-bend.mjs",import.meta.url))];
let commands=0,rejections=0;
function command(args,name,rejection) {
 const result=spawnSync(args[0],args.slice(1).map(String),{encoding:"utf8",maxBuffer:16*1024*1024,timeout:30000});
 const log=(result.stdout??"")+(result.stderr??"");writeFileSync(join(scratch,name+".log"),log);commands++;
 if(rejection){assert.ok(!result.error&&result.status!==null&&result.status!==0&&log.includes(rejection),`${name}: ${log}`);rejections++;}
 else assert.equal(result.status,0,`${name}: ${log}`);
 return result.stdout;
}
function produce(name,options=[]) {
 command([...driver,"--native",native,"--engine",engine,"--out",join(scratch,name),"--termination","bounded",...options],name);
 return JSON.parse(readFileSync(join(scratch,name,"report.json"),"utf8"));
}
function verify(name,file) {
 const serial=JSON.parse(command([...driver,"--engine",engine,"--verify",file],name+"-serial"));
 const parallel=JSON.parse(command([...driver,"--engine",engine,"--verify",file,"--workers",4],name+"-parallel"));
 for(const key of ["rows","edges","terminalEdges","root","target","termination","logicalPaths"])assert.equal(serial[key],parallel[key]);
 assert.equal(serial.termination,"bounded");assert.equal(serial.logicalPaths,null);
 command([...typed,engine,checker,file,join(scratch,name+"-bend.json")],name+"-bend");
 return serial;
}
// Root already in target must still respond: an exhausted empty board cannot
// succeed within one placement, despite being an admitted Boundary{0} target.
let decisions=0;
for(const cache of [0,1,16])for(const [name,bag,depth,height,status] of [
 ["one",1,2,2,"WIN"],["two",3,3,2,"WIN"],["already-target",0,1,0,"LOSE"],["wrong-target",1,2,0,"LOSE"],
]) {
 const result=JSON.parse(command([native,cache,"solve",depth,height,2000000,bag,...Array(10).fill(0),"+RTS","--threads",1,"--gpu","off"],name+"-"+cache));
 assert.equal(result.status,status);assert.equal(result.work+result.left,2000000);
 if(status==="WIN")assert.ok(result.root>0&&result.rows>0);decisions++;
}
command([native,0,"solve",0,0,100,0,...Array(10).fill(0),"+RTS","--threads",1,"--gpu","off"],"zero-depth","bounded depth must be positive");
const one=produce("one",["--start",JSON.stringify([...Array(10).fill(0),1]),"--depth",2,"--height",2]);
assert.equal(one.status,"WIN");assert.equal(one.checked.rows,1);verify("one",join(scratch,"one/report.json"));
const two=produce("two",["--start",JSON.stringify([...Array(10).fill(0),3]),"--depth",3,"--height",2]);
assert.equal(two.status,"WIN");verify("two",join(scratch,"two/report.json"));
const full=produce("full",["--depth",14,"--height",20,"--work",32000000,"--cache",16]);
assert.equal(full.status,"WIN");verify("full",join(scratch,"full/report.json"));
const solid=produce("solid",["--target","solid","--start",JSON.stringify([...Array(10).fill(0),1]),"--depth",8,"--height",2]);
assert.equal(solid.status,"WIN");assert.equal(solid.checked.rows,1);verify("solid",join(scratch,"solid/report.json"));
// Legacy exact manifests without duration metadata retain exact acceptance.
const legacy=JSON.parse(readFileSync(exactReport,"utf8"));delete legacy.termination;
const legacyFile=join(scratch,"legacy-exact.json");writeFileSync(legacyFile,JSON.stringify(legacy));
for(const workers of [1,4])assert.equal(JSON.parse(command([...driver,"--engine",engine,"--verify",legacyFile,"--workers",workers],"legacy-exact-"+workers)).termination,"exact");
command([...typed,engine,exactChecker,legacyFile,join(scratch,"legacy-exact-bend.json")],"legacy-exact-bend");
assert.throws(()=>new GraphVerifier(G,0,{...one,depth:0}),/invalid graph objective/);
// Report/header modes cannot silently change the acceptance contract.
command([...typed,engine,exactChecker,join(scratch,"one/report.json"),join(scratch,"wrong-checker.json")],"wrong-checker","graph checker duration mismatch");
command([...typed,engine,checker,exactReport,join(scratch,"wrong-checker-exact.json")],"wrong-checker-exact","graph checker duration mismatch");
command([...driver,"--native",native,"--engine",engine,"--out",join(scratch,"bad-mode"),"--termination","later"],"bad-mode","invalid --termination");
for(const mode of [null,"later",0]) {
 const report=structuredClone(one);report.termination=mode;const file=join(scratch,"bad-mode-"+String(mode)+".json");writeFileSync(file,JSON.stringify(report));
 command([...driver,"--engine",engine,"--verify",file],"mode-host-"+String(mode),"invalid graph objective");
 command([...typed,engine,checker,file],"mode-typed-"+String(mode),"invalid typed graph report");
}
for(const [name,mode,requested] of [["absent",undefined,"exact"],["null",null,"bounded"],["unknown","later","bounded"],["exact","exact","bounded"],["bounded","bounded","exact"]]) {
 const lines=readFileSync(join(scratch,"one/producer.jsonl"),"utf8").trim().split("\n"),header=JSON.parse(lines[0]);
 if(mode===undefined)delete header.termination;else header.termination=mode;lines[0]=JSON.stringify(header);
 const trace=join(scratch,"header-"+name+".jsonl"),stub=join(scratch,"header-"+name+".py");writeFileSync(trace,lines.join("\n")+"\n");
 writeFileSync(stub,"#!/usr/bin/env python3\nfrom pathlib import Path\nprint(Path("+JSON.stringify(trace)+").read_text(),end='')\n");chmodSync(stub,0o700);
 command([...driver,"--native",stub,"--engine",engine,"--out",join(scratch,"header-"+name),"--termination",requested,"--start",JSON.stringify(one.start),"--depth",2,"--height",2],"header-"+name);
 const report=JSON.parse(readFileSync(join(scratch,"header-"+name,"report.json"),"utf8"));
 assert.equal(report.status,"ERROR");assert.equal(report.table,null);
 assert.equal(report.fault,mode===undefined?"early graph terminal":"graph header mismatch");
}
// Alter fields while updating the table digest; integrity alone must not accept.
for(const [name,source,mutate,message] of [
 ["early-not-target",two,(b,r)=>{const o=(r.checked.root-1)*rowBytes;const row=decodeRow(b.subarray(o,o+rowBytes),r.checked.root);const i=row[4].findIndex(n=>n>0);assert.ok(i>=0);b.writeUInt32LE(0,o+(19+i)*4);},"graph terminal misses target"],
 ["wrong-rank",two,(b,r)=>{const o=(r.checked.root-1)*rowBytes;const row=decodeRow(b.subarray(o,o+rowBytes),r.checked.root);const ref=row[4].find(n=>n>0);b.writeUInt32LE(1,(ref-1)*rowBytes+44);},"graph successor/rank mismatch"],
 ["missing-root",one,(b,r)=>{r.checked.root=0;},"unverified or forward graph reference"],
 ["zero-rank",one,b=>b.writeUInt32LE(0,44),"invalid graph index/rank/choices"],
 ["omit-draw",one,b=>b.writeUInt32LE(40,48),"invalid graph move"],
 ["duration-substitution",one,(b,r)=>{r.termination="exact";},"early graph terminal"],
]) {
 const report=structuredClone(source),bytes=Buffer.from(readFileSync(source.table.file));mutate(bytes,report);
 const file=join(scratch,name+".bin"),manifest=join(scratch,name+".json");writeFileSync(file,bytes);report.table={file,bytes:bytes.length,sha256:hash(bytes)};writeFileSync(manifest,JSON.stringify(report));
 for(const workers of [1,4])command([...driver,"--engine",engine,"--verify",manifest,"--workers",workers],name+"-"+workers,message);
}
for(const [name,options] of [["work-limit",["--work",1]],["byte-limit",["--bytes",1024,"--work",32000000]]]) {
 const result=produce(name,options);assert.equal(result.status,"UNKNOWN");assert.equal(result.table,null);
}
// A composed test forces one first-bag endpoint through another full bag while
// retaining early first-bag leaves elsewhere. Rank descent and actual states
// are checked on disk before the compiled checker sees this mixed-duration DAG.
const original=JSON.parse(readFileSync(exactReport,"utf8")),raw=readFileSync(original.table.file),rows=[];
for(let i=0;i<raw.length/rowBytes;i++)rows.push(decodeRow(raw.subarray(i*rowBytes,(i+1)*rowBytes),i+1));
let selected=rows[original.checked.root-1];
while(selected[1]>1)selected=rows[selected[4].find(ref=>ref>0)-1];
const slot=selected[3].findIndex(m=>m>=0),start=stateFromWords(G,selected[2]);
const endpoint=play(G,G.draw(start,{$:pieces[slot]}).value,selected[3][slot]).state;
const continuation=produce("continuation",["--start",JSON.stringify(wordsOf(endpoint)),"--depth",7,"--height",20,"--work",32000000,"--cache",16]);
assert.equal(continuation.status,"WIN");verify("continuation",join(scratch,"continuation/report.json"));
const after=readFileSync(continuation.table.file),count=after.length/rowBytes,combined=[];
for(let i=0;i<count;i++)combined.push(decodeRow(after.subarray(i*rowBytes,(i+1)*rowBytes),i+1));
for(const row of rows){const copy=structuredClone(row);copy[0]+=count;copy[1]+=7;copy[4]=copy[4].map(ref=>ref?ref+count:0);if(row[0]===selected[0])copy[4][slot]=continuation.checked.root;combined.push(copy);}
const mixed={...original,termination:"bounded",target:"boundary",depth:14,height:20,start:original.start,checked:null};
const mixedTable=join(scratch,"mixed.bin"),fd=openSync(mixedTable,"w+");
try{const v=new GraphVerifier(G,fd,mixed);combined.forEach(row=>v.row(row));mixed.checked=v.finish(original.checked.root+count);}finally{closeSync(fd);}
mixed.table={file:mixedTable,bytes:combined.length*rowBytes,sha256:hash(readFileSync(mixedTable))};
const mixedFile=join(scratch,"mixed.json");writeFileSync(mixedFile,JSON.stringify(mixed));verify("mixed",mixedFile);
// Explore only this checked root, tracking exact bag durations of terminal paths.
const durations=new Set(),pending=[[mixed.checked.root,0]],seen=new Set();
while(pending.length){const [id,duration]=pending.pop(),key=id+":"+duration;if(seen.has(key))continue;seen.add(key);const row=combined[id-1];row[3].forEach((move,i)=>{if(move<0)return;if(row[4][i])pending.push([row[4][i],duration+1]);else durations.add(duration+1);});}
assert.deepEqual([...durations].sort((a,b)=>a-b),[7,14]);
console.log(JSON.stringify({decisions,commands,rejections,positivePrograms:6,mixedDurations:[...durations].sort((a,b)=>a-b),serialParallelAndCompiledBend:true,rootProgress:true,unknownPreserved:true,scope:"Finite native bounded-return integration; no search/decoder/backend theorem or safe-family closure."}));
