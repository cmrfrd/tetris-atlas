// Disk-backed reachability extraction after a recorded compiled-Bend acceptance.
// No expanded tree, graph array, endpoint set or order weights are held in RAM.
import {readFileSync,writeFileSync,openSync,closeSync,readSync,writeSync,ftruncateSync,statSync,mkdirSync,readdirSync,renameSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve,join} from "node:path";
import {pathToFileURL} from "node:url";
import {GraphVerifier,decodeRow,rowBytes,wordsOf} from "./return-graph.mjs";
import {stateFromWords,pieces,play} from "./return-search.mjs";
if(process.argv.length!==7)throw Error("expected engine checker report acceptance fresh-output paths");
const [engine,checker,reportFile,acceptance,out]=process.argv.slice(2).map(p=>resolve(p));
const pin=readFileSync(new URL("../toolchain.env",import.meta.url),"utf8");
if(process.versions.bun!==pin.match(/^BUN_VERSION=(.+)$/m)[1])throw Error("use the pinned Bun runtime");
const hash=file=>createHash("sha256").update(readFileSync(file)).digest("hex");
for(const file of [reportFile,acceptance])if(statSync(file).size>1024*1024)throw Error("oversized graph metadata");
const report=JSON.parse(readFileSync(reportFile,"utf8")),receipt=JSON.parse(readFileSync(acceptance,"utf8"));
const mode=report.termination===undefined?"exact":report.termination;
if(report.format!=="tetris-dag-report-v1"||report.status!=="WIN"||report.engineSha256!==hash(engine)||
 !Number.isInteger(report.depth)||report.depth<1||report.depth>70||!["exact","bounded"].includes(mode)||
 !["boundary","solid"].includes(report.target===undefined?"boundary":report.target))throw Error("invalid frontier objective");
if(receipt.format!=="tetris-dag-bend-acceptance-v1"||receipt.reportSha256!==hash(reportFile)||
 receipt.engineSha256!==hash(engine)||receipt.checkerSha256!==hash(checker)||
 (receipt.termination===undefined?"exact":receipt.termination)!==mode||receipt.target!==(report.target??"boundary"))throw Error("stale or incompatible Bend receipt");
const bytes=statSync(report.table.file).size;
if(!bytes||bytes>64*1024*1024||bytes%rowBytes||!Number.isInteger(report.checked.root)||report.checked.root<1||report.checked.root>bytes/rowBytes)throw Error("invalid frontier graph size/root");
const {default:G}=await import(pathToFileURL(engine).href),{default:D}=await import(pathToFileURL(checker).href);
if(D.continuation(2,0,{$:"State",board:G.empty(),remaining:0},{$:"Nil"},{$:"Boundary",height:0})!==(mode==="bounded"))throw Error("frontier checker duration mismatch");
mkdirSync(out,{recursive:true});if(readdirSync(out).length)throw Error("use a fresh frontier directory");
const table=openSync(report.table.file,"r"),marks=openSync(join(out,"reachability.partial"),"w+"),leaves=openSync(join(out,"endpoints.partial"),"w");
const buffer=Buffer.alloc(rowBytes*512),one=Buffer.alloc(1),record=Buffer.alloc(48),durations={};
let reachable=0,terminalEdges=0,checked,markSha256,leafDigest=createHash("sha256");
function readAt(fd,b,size,position){let offset=0;while(offset<size){const n=readSync(fd,b,offset,size-offset,position+offset);if(!n)throw Error("truncated frontier input");offset+=n;}}
function writeAll(fd,b,position=null){let offset=0;while(offset<b.length){const n=writeSync(fd,b,offset,b.length-offset,position===null?null:position+offset);if(!n)throw Error("short frontier write");offset+=n;}}
function tableHash(){const h=createHash("sha256");for(let pos=0;pos<bytes;pos+=buffer.length){const n=Math.min(buffer.length,bytes-pos);readAt(table,buffer,n,pos);h.update(buffer.subarray(0,n));}return h.digest("hex");}
try {
 const verifier=new GraphVerifier(G,table,report,false),digest=createHash("sha256");
 for(let pos=0;pos<bytes;pos+=buffer.length){const n=Math.min(buffer.length,bytes-pos);readAt(table,buffer,n,pos);digest.update(buffer.subarray(0,n));for(let offset=0;offset<n;offset+=rowBytes)verifier.row(decodeRow(buffer.subarray(offset,offset+rowBytes),(pos+offset)/rowBytes+1));}
 if(digest.digest("hex")!==report.table.sha256)throw Error("frontier graph digest mismatch");
 checked=verifier.finish(report.checked.root);
 for(const key of ["rows","edges","terminalEdges","root","logicalPaths"])if(checked[key]!==receipt.checked[key]||checked[key]!==report.checked[key])throw Error("frontier acceptance mismatch");
 ftruncateSync(marks,bytes/rowBytes+1);one[0]=1;writeAll(marks,one,report.checked.root);
 const start=stateFromWords(G,report.start),phase=wordsOf(start).slice(0,10).reduce((n,w)=>n+popcount(w),0)%10;
 const first=start.remaining?popcount(start.remaining):7;
 for(let id=report.checked.root;id>0;id--){
  readAt(marks,one,1,id);if(one[0]===0)continue;if(one[0]!==1)throw Error("invalid reachability mark");
  readAt(table,buffer,rowBytes,(id-1)*rowBytes);const row=decodeRow(buffer.subarray(0,rowBytes),id),[,rank,words,moves,refs]=row,state=stateFromWords(G,words);reachable++;
  for(let i=0;i<7;i++){
   const turn=G.draw(state,{$:pieces[i]});if(turn.$==="None")continue;
   const actual=play(G,turn.value,moves[i]);if(actual.$!=="Played")throw Error("frontier edge does not play");
   const ref=refs[i];
   if(ref){
    if(ref>=id)throw Error("nondecreasing frontier reference");
    const child=verifier.read(ref);if(child[1]!==rank-1||JSON.stringify(child[2])!==JSON.stringify(wordsOf(actual.state)))throw Error("frontier successor/rank mismatch");
    one[0]=1;writeAll(marks,one,ref);
   }else{
    const duration=report.depth-rank+1,next=wordsOf(actual.state);
    if(duration<1||duration>report.depth||!verifier.atTarget(actual.state))throw Error("invalid frontier terminal");
    stateFromWords(G,next);
    if(next[10]!==0||duration<first||(duration-first)%7!==0||next.slice(0,10).reduce((n,w)=>n+popcount(w),0)%10!==(phase+4*duration)%10)throw Error("frontier duration/bag/phase mismatch");
    next.forEach((w,j)=>record.writeUInt32LE(w,j*4));record.writeUInt32LE(duration,44);writeAll(leaves,record);leafDigest.update(record);
    terminalEdges++;durations[duration]=(durations[duration]??0)+1;
   }
  }
  one[0]=2;writeAll(marks,one,id);
 }
 // Every scheduled older row must have been visited; no unresolved mark survives.
 const markDigest=createHash("sha256");
 for(let pos=0;pos<bytes/rowBytes+1;pos+=buffer.length){const n=Math.min(buffer.length,bytes/rowBytes+1-pos);readAt(marks,buffer,n,pos);markDigest.update(buffer.subarray(0,n));for(const mark of buffer.subarray(0,n))if(mark!==0&&mark!==2)throw Error("unvisited frontier reference");}
 markSha256=markDigest.digest("hex");
 if(!terminalEdges||tableHash()!==report.table.sha256)throw Error("incomplete or changed frontier graph");
}finally{closeSync(table);closeSync(marks);closeSync(leaves);}
renameSync(join(out,"reachability.partial"),join(out,"reachability.bin"));renameSync(join(out,"endpoints.partial"),join(out,"endpoints.bin"));
const evidence={format:"tetris-dag-frontier-edges-v1",status:"ACCEPTED_FINITE_ENDPOINT_EDGES",report:reportFile,reportSha256:hash(reportFile),acceptance,acceptanceSha256:hash(acceptance),tableSha256:report.table.sha256,engineSha256:hash(engine),checkerSha256:hash(checker),extractorSha256:hash(new URL(import.meta.url)),verifierSha256:hash(new URL("./return-graph.mjs",import.meta.url)),gameAdapterSha256:hash(new URL("./return-search.mjs",import.meta.url)),start:report.start,depth:report.depth,height:report.height,target:report.target??"boundary",termination:mode,checked,reachableRows:reachable,terminalEdges,durations,recordBytes:48,leafFile:join(out,"endpoints.bin"),leafSha256:leafDigest.digest("hex"),markFile:join(out,"reachability.bin"),markSha256,markBytes:bytes/rowBytes+1,bufferBytes:buffer.length,runtime:process.versions.bun,pin,scope:"Reachable physical terminal edges after full actual replay and a bound compiled-Bend receipt; no order weights, decoder/backend theorem, endpoint safety or closure."};
writeFileSync(join(out,"report.json"),JSON.stringify(evidence,null,2)+"\n");console.log(JSON.stringify(evidence));
function popcount(word){let n=0;for(let w=word>>>0;w;w=(w&(w-1))>>>0)n++;return n;}
