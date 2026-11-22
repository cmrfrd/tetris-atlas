// Experimental bounded-duration filtered native SQL target producer. A WIN still needs independent SQL /
// actual replay / canonical compiled Bend leaf-Atlas acceptance and controls.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {readFileSync, writeFileSync, mkdirSync, openSync, closeSync, writeSync, statSync, createReadStream, renameSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve, join, relative} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {GraphVerifier, rowBytes} from "./return-graph.mjs";
import {stateFromWords} from "./return-search.mjs";

const options={};for(let i=2;i<process.argv.length;i+=2){const key=process.argv[i];assert(key.startsWith("--")&&process.argv[i+1]!==undefined&&options[key]===undefined);options[key]=process.argv[i+1];}
const allowed=["--native","--engine","--database","--out","--start","--depth","--work","--cache","--bytes","--wall","--filter"];
assert(Object.keys(options).every(k=>allowed.includes(k)));for(const key of ["--native","--engine","--database","--out"])assert(options[key],key+" is required");
const toolchain=readFileSync(new URL("../toolchain.env",import.meta.url),"utf8");assert.equal(process.versions.bun,toolchain.match(/^BUN_VERSION=(.+)$/m)[1]);
function integer(key,fallback,min,max){const n=Number(options[key]??fallback);assert(Number.isSafeInteger(n)&&n>=min&&n<=max,"invalid "+key);return n;}
const engine=resolve(options["--engine"]),native=resolve(options["--native"]),database=resolve(options["--database"]),out=resolve(options["--out"]);
const {default:G}=await import(pathToFileURL(engine));
const start=JSON.parse(options["--start"]??JSON.stringify(Array(10).fill(0).concat(127)));stateFromWords(G,start);
const depth=integer("--depth",7,1,70),maxWork=integer("--work",2000000,1,0xffffffff),cachePower=integer("--cache",13,0,16),maxBytes=integer("--bytes",8388608,1024,8388608),wall=integer("--wall",60,1,60);
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
async function streamHash(p){const h=createHash("sha256");for await(const c of createReadStream(p,{highWaterMark:65536}))h.update(c);return h.digest("hex");}
function sources(entry,result={}){const key=relative(fileURLToPath(new URL("../",import.meta.url)),fileURLToPath(entry));if(result[key])return result;const text=readFileSync(entry,"utf8");result[key]=hash(entry);
 for(const [,path]of text.matchAll(/^\s*import\s+["']?(\.{1,2}\/[^\s"']+\.(?:bend|c|js))["']?(?:\s|$)/gm))sources(new URL(path,entry),result);return result;}
const identities={engineSha256:await streamHash(engine),nativeSha256:await streamHash(native),sources:sources(new URL("./SqliteBoundedDagMain.bend",import.meta.url)),driverSha256:hash(new URL(import.meta.url)),verifierSha256:hash(new URL("./return-graph.mjs",import.meta.url)),gameAdapterSha256:hash(new URL("./return-search.mjs",import.meta.url))};
const externalTarget={file:database,bytes:statSync(database).size,sha256:await streamHash(database),kind:"exact-sqlite-boundary-key-v1",scope:"Read-only full-word guarded point membership; family safety is unproved."};
let prefilter=null,filterPath="-";
if(options["--filter"]&&options["--filter"]!=="none"){
 const descriptor=resolve(options["--filter"]),f=JSON.parse(readFileSync(descriptor));assert.equal(f.format,"exact-target-prefilter-u32le-v1");assert.equal(f.bytes,2097152);assert.equal(f.hashes,4);assert.equal(f.targetDatabaseSha256,externalTarget.sha256);assert.equal(statSync(f.file).size,f.bytes);assert.equal(await streamHash(f.file),f.sha256);
 filterPath=resolve(f.file);prefilter={descriptor,descriptorSha256:hash(descriptor),file:filterPath,sha256:f.sha256,bytes:f.bytes,members:f.members};
}
mkdirSync(out);const tableFile=join(out,"nodes.partial"),traceFile=join(out,"producer.jsonl"),fd=openSync(tableFile,"wx+"),trace=openSync(traceFile,"wx");
const expected={start,depth,height:8,maxWork,cachePower,target:"boundary",termination:"bounded"},verifier=new GraphVerifier(G,fd,expected),begin=performance.now();
let pending="",bytes=0,header=false,footer=null,fault=null,stderr="",checked=null,exit=null;
await new Promise(done=>{
 const child=spawn(native,[database,filterPath,cachePower,"emit",depth,8,maxWork,start[10],...start.slice(0,10),"+RTS","--threads",1,"--gpu","off"].map(String),{stdio:["ignore","pipe","pipe"],detached:true});
 function stop(reason){if(!fault)fault=reason;try{process.kill(-child.pid,"SIGKILL");}catch{}}
 const timer=setTimeout(()=>stop("WALL_CAP"),wall*1000);
 child.stdout.on("data",chunk=>{if(fault)return;try{
  bytes+=chunk.length;if(bytes>maxBytes)throw Error("OUTPUT_BYTE_CAP");
  let offset=0;while(offset<chunk.length){const n=writeSync(trace,chunk,offset,chunk.length-offset);assert(n>0);offset+=n;}
  assert(!chunk.some(b=>b>127),"non-ASCII graph");pending+=chunk.toString("ascii");let end;
  while((end=pending.indexOf("\n"))>=0){assert(end<=2048,"oversized graph row");const row=JSON.parse(pending.slice(0,end));pending=pending.slice(end+1);
   if(!header){assert.equal(row.format,"tetris-return-dag-v1");for(const key of ["start","depth","height","maxWork","cachePower","target"])assert.deepEqual(row[key],expected[key],"header "+key);assert.equal(row.termination??"exact","bounded");header=true;}
   else if(footer)throw Error("extra graph data");
   else if(Array.isArray(row)){assert(verifier.rows<65536,"POSITIVE_ROW_CAP");verifier.row(row);}
   else {assert(["WIN","LOSE","UNKNOWN","ERROR"].includes(row.status));assert([row.root,row.left,row.work,row.transitions,row.rows,row.hits].every(n=>Number.isSafeInteger(n)&&n>=0));assert.equal(row.work+row.left,maxWork);assert(row.transitions<=row.work&&row.rows===verifier.rows&&row.rows<=row.work);for(const key of ["membershipLookups","domainRejected","filterRejected","sqliteQueries"])assert(Number.isSafeInteger(row[key])&&row[key]>=0&&row[key]<=0xffffffff,"invalid membership stats");assert.equal(row.membershipLookups,row.domainRejected+row.filterRejected+row.sqliteQueries);assert(row.membershipLookups<=row.work);if(!prefilter)assert.equal(row.filterRejected,0);footer=row;}
  }assert(pending.length<=2048,"oversized graph row");
 }catch(error){stop(error.message);}});
 child.stderr.on("data",chunk=>{stderr=(stderr+chunk.toString()).slice(-4096);});
 child.on("error",error=>stop(error.message));
 child.on("close",code=>{exit=code;clearTimeout(timer);try{if(!fault){assert(code===0&&header&&footer&&!pending.length,"incomplete native graph");if(footer.status==="WIN")checked=verifier.finish(footer.root);}}catch(error){fault=error.message;}finally{closeSync(fd);closeSync(trace);done();}});
});
assert.equal(await streamHash(database),externalTarget.sha256,"target changed during query");assert.equal(await streamHash(native),identities.nativeSha256,"native binary changed during query");assert.deepEqual(sources(new URL("./SqliteBoundedDagMain.bend",import.meta.url)),identities.sources,"sources changed during query");
if(prefilter){assert.equal(await streamHash(prefilter.file),prefilter.sha256,"filter changed during query");assert.equal(hash(prefilter.descriptor),prefilter.descriptorSha256,"filter descriptor changed during query");}
const report={format:"tetris-dag-report-v1",status:checked&&!fault?"WIN":"UNKNOWN",...expected,maxBytes,...identities,externalTarget,prefilter,toolchain,runtime:process.versions.bun,checked,producer:footer,producerExit:exit,bytes,fault,stderr,wallSeconds:wall,seconds:(performance.now()-begin)/1000,table:null,scope:"Untrusted native SQL discovery with complete streaming Boundary Game replay. Positive full external-target leaf-Atlas acceptance remains required. Producer negatives, resource caps and IO faults remain UNKNOWN; no closure or backend theorem."};
if(checked&&!fault){const final=join(out,"nodes.bin");renameSync(tableFile,final);report.table={file:final,bytes:statSync(final).size,sha256:await streamHash(final)};}
writeFileSync(join(out,"report.json"),JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report));
