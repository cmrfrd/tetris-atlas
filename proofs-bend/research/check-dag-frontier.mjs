// Small finite extraction controls use an independent in-memory DFS oracle.
// Production extraction uses disk marks and never retains these sets/arrays.
import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {readFileSync,writeFileSync,mkdirSync,openSync,closeSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve,join} from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import {GraphVerifier,decodeRow,rowBytes,wordsOf} from "./return-graph.mjs";
import {stateFromWords,pieces,play} from "./return-search.mjs";
if(process.argv.length!==8)throw Error("expected engine exact-checker bounded-checker exact-fixtures bounded-fixtures fresh-output");
const [engine,exactChecker,boundedChecker,exactFixture,boundedFixture,out]=process.argv.slice(2).map(p=>resolve(p));
mkdirSync(out,{recursive:true});
const {default:G}=await import(pathToFileURL(engine).href);
const runtime=[process.execPath,"--smol","--no-env-file","--config="+fileURLToPath(new URL("../scripts/bunfig.toml",import.meta.url)),"--no-install"];
const extractor=fileURLToPath(new URL("./dag-frontier.mjs",import.meta.url)),census=fileURLToPath(new URL("./dag-frontier.py",import.meta.url)),typed=fileURLToPath(new URL("./check-dag-bend.mjs",import.meta.url));
const hash=raw=>createHash("sha256").update(raw).digest("hex");
let commands=0,rejected=0;
function command(args,name,message){const r=spawnSync(args[0],args.slice(1),{encoding:"utf8",maxBuffer:16*1024*1024,timeout:30000}),log=(r.stdout??"")+(r.stderr??"");writeFileSync(join(out,name+".log"),log);commands++;if(message){assert.ok(!r.error&&r.status!==null&&r.status!==0&&log.includes(message),name+": "+log);rejected++;}else assert.equal(r.status,0,name+": "+log);return r.stdout;}
function collect(name,report,receipt,checker){const dir=join(out,name),db=join(out,name+".sqlite");command([...runtime,extractor,engine,checker,report,receipt,dir],name+"-extract");command(["python3",census,join(dir,"report.json"),db],name+"-census");return {dir,db,evidence:JSON.parse(readFileSync(join(dir,"report.json"),"utf8")),count:JSON.parse(readFileSync(db+".json","utf8"))};}
const oracle=(file)=>{
 const report=JSON.parse(readFileSync(file,"utf8")),raw=readFileSync(report.table.file),rows=Array.from({length:raw.length/rowBytes},(_,i)=>decodeRow(raw.subarray(i*rowBytes,(i+1)*rowBytes),i+1));
 const seen=new Map(),pending=[[report.checked.root,0]],pairs=new Set(),hist={};let edges=0;
 while(pending.length){const [id,elapsed]=pending.pop();if(seen.has(id)){assert.equal(seen.get(id),elapsed);continue;}seen.set(id,elapsed);const row=rows[id-1],state=stateFromWords(G,row[2]);for(let i=0;i<7;i++){const turn=G.draw(state,{$:pieces[i]});if(turn.$==="None")continue;const actual=play(G,turn.value,row[3][i]);assert.equal(actual.$,"Played");if(row[4][i])pending.push([row[4][i],elapsed+1]);else{const words=wordsOf(actual.state),bytes=Buffer.alloc(44);words.forEach((w,j)=>bytes.writeUInt32LE(w,j*4));pairs.add(bytes.toString("hex")+":"+(elapsed+1));hist[elapsed+1]=(hist[elapsed+1]??0)+1;edges++;}}}
 return {pairs:[...pairs].sort(),hist,edges,reachable:seen.size};
};
function compare(file,result){const expected=oracle(file),e=result.evidence;assert.equal(e.reachableRows,expected.reachable);assert.equal(e.terminalEdges,expected.edges);assert.deepEqual(e.durations,expected.hist);assert.equal(result.count.uniqueStateDurations,expected.pairs.length);const dump=command(["python3","-c","import sqlite3,json,sys; d=sqlite3.connect(sys.argv[1]); print(json.dumps(sorted(k.hex()+':'+str(n) for k,n in d.execute('SELECT state,placements FROM endpoints'))))",result.db],"dump-"+commands);assert.deepEqual(JSON.parse(dump),expected.pairs);}
const cases=[
 ["one",join(boundedFixture,"one/report.json"),join(boundedFixture,"one-bend.json"),boundedChecker],
 ["two",join(boundedFixture,"two/report.json"),join(boundedFixture,"two-bend.json"),boundedChecker],
 ["solid",join(boundedFixture,"solid/report.json"),join(boundedFixture,"solid-bend.json"),boundedChecker],
 ["full",join(boundedFixture,"full/report.json"),join(boundedFixture,"full-bend.json"),boundedChecker],
 ["exact",join(exactFixture,"full-bag/report.json"),join(exactFixture,"graph-bend-acceptance.json"),exactChecker],
 ["mixed",join(boundedFixture,"mixed.json"),join(boundedFixture,"mixed-bend.json"),boundedChecker],
];
const collected={};for(const [name,file,receipt,checker]of cases){collected[name]=collect(name,file,receipt,checker);compare(file,collected[name]);}
assert.deepEqual(Object.keys(collected.mixed.evidence.durations).map(Number),[7,14]);
// Append a valid but unreachable response. It is globally checked, but must not
// appear among the selected root's reachable endpoints.
const one=JSON.parse(readFileSync(cases[0][1],"utf8")),duplicate=Buffer.concat([readFileSync(one.table.file),readFileSync(one.table.file)]),orphanFile=join(out,"orphan.bin");writeFileSync(orphanFile,duplicate);
const orphan={...one,table:{file:orphanFile,bytes:duplicate.length,sha256:hash(duplicate)}};const fd=openSync(orphanFile,"r");try{const v=new GraphVerifier(G,fd,orphan,false);for(let i=0;i<2;i++)v.row(decodeRow(duplicate.subarray(i*rowBytes,(i+1)*rowBytes),i+1));orphan.checked=v.finish(1);}finally{closeSync(fd);}
const orphanReport=join(out,"orphan.json"),orphanReceipt=join(out,"orphan-bend.json");writeFileSync(orphanReport,JSON.stringify(orphan));command([...runtime,typed,engine,boundedChecker,orphanReport,orphanReceipt],"orphan-bend");
const o=collect("orphan",orphanReport,orphanReceipt,boundedChecker);compare(orphanReport,o);assert.equal(o.evidence.checked.rows,2);assert.equal(o.evidence.reachableRows,1);assert.equal(o.evidence.terminalEdges,1);
// Renew table/report hashes to ensure the full-graph replay rejects an invalid
// unreachable row, rather than merely detecting a stale digest.
const broken=Buffer.from(duplicate);broken.writeUInt32LE(0,rowBytes+(12+6)*4);const brokenTable=join(out,"broken-orphan.bin");writeFileSync(brokenTable,broken);const r={...orphan,table:{file:brokenTable,bytes:broken.length,sha256:hash(broken)}};const reportFile=join(out,"broken-orphan.json"),receiptFile=join(out,"broken-orphan-receipt.json");writeFileSync(reportFile,JSON.stringify(r));const rec=JSON.parse(readFileSync(orphanReceipt,"utf8"));rec.reportSha256=hash(readFileSync(reportFile));writeFileSync(receiptFile,JSON.stringify(rec));command([...runtime,extractor,engine,boundedChecker,reportFile,receiptFile,join(out,"broken-orphan")],"broken-orphan","invalid unavailable graph edge");
command([...runtime,extractor,engine,boundedChecker,cases[0][1],cases[1][2],join(out,"stale")],"stale","stale or incompatible Bend receipt");
command([...runtime,extractor,engine,exactChecker,cases[0][1],cases[0][2],join(out,"wrong-checker")],"wrong-checker","stale or incompatible Bend receipt");
command([...runtime,extractor,engine,boundedChecker,cases[0][1],cases[0][2],collected.one.dir],"reuse","use a fresh frontier directory");
// Census rejects wrong phase, bag/overflow and truncation even when supplied
// the altered stream's updated digest. Hash integrity alone is insufficient.
for(const [name,source,mutate,message]of [
 ["phase",collected.mixed,b=>b.writeUInt32LE(b.readUInt32LE(44)===7?14:7,44),"endpoint phase mismatch"],
 ["bag",collected.one,b=>b.writeUInt32LE(127,40),"duration/bag mismatch"],
 ["overflow",collected.one,b=>b.writeUInt32LE(1<<20,0),"endpoint height/overflow"],
 ["truncated",collected.one,b=>b.subarray(0,b.length-1),"invalid frontier record count"],
]){
 const receipt=JSON.parse(readFileSync(join(source.dir,"report.json"),"utf8")),raw=Buffer.from(readFileSync(receipt.leafFile)),got=mutate(raw),changed=Buffer.isBuffer(got)?got:raw,file=join(out,name+".bin");writeFileSync(file,changed);receipt.leafFile=file;receipt.leafSha256=hash(changed);const manifest=join(out,name+".json");writeFileSync(manifest,JSON.stringify(receipt));command(["python3",census,manifest,join(out,name+".sqlite")],name,message);
}
command(["python3",census,join(collected.one.dir,"report.json"),collected.one.db],"reuse-census","use a fresh census path");
console.log(JSON.stringify({programs:7,commands,rejected,mixedUniqueStates:collected.mixed.count.uniqueStates,mixedEdges:collected.mixed.evidence.terminalEdges,mixedDurations:[7,14],independentDfsAgreement:true,unreachableRowsExcluded:true,invalidUnreachableRowsRejected:true,scope:"Finite disk-extraction/census controls; no decoder theorem, endpoint safety or closed family."}));
