// Finite all-row replay and complete canonical leaf-Atlas controls, without
// expanding all ordered bag pairs. SQL inclusion is checked independently.
import assert from "node:assert/strict";
import {readFileSync,writeFileSync,openSync,closeSync,statSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve,join} from "node:path";
import {pathToFileURL} from "node:url";
import {GraphVerifier,decodeRow,rowBytes,wordsOf} from "./return-graph.mjs";
import {stateFromWords,pieces,play} from "./return-search.mjs";
import {typedNode} from "./check-dag-bend.mjs";

const [mode,engineArg,checkerArg,pathArg]=process.argv.slice(2);
assert(["replay","accept"].includes(mode));
const engine=resolve(engineArg),checker=resolve(checkerArg),path=resolve(pathArg),out=resolve(path,"..");
const sha=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
const pin=readFileSync(new URL("../toolchain.env",import.meta.url),"utf8");
assert.equal(process.versions.bun,pin.match(/^BUN_VERSION=(.+)$/m)[1]);
assert(statSync(path).size<=1048576);
const r=JSON.parse(readFileSync(path));
assert.equal(r.status,"WIN");assert.equal(r.termination,"bounded");assert.equal(r.target,"boundary");
assert.equal(r.engineSha256,sha(engine));assert.equal(sha(r.table.file),r.table.sha256);
const raw=readFileSync(r.table.file);assert(raw.length>0&&raw.length<=8388608&&raw.length%rowBytes===0);
const {default:G}=await import(pathToFileURL(engine));
const rows=[],histograms=[],leaves=new Map(),fd=openSync(r.table.file,"r");let checked;
try {
  const v=new GraphVerifier(G,fd,r,false);
  for(let i=0;i<raw.length/rowBytes;i++) {
    const row=decodeRow(raw.subarray(i*rowBytes,(i+1)*rowBytes),i+1);v.row(row);rows.push(row);
    const state=stateFromWords(G,row[2]),hist=new Map();
    for(let p=0;p<7;p++) {
      const draw=G.draw(state,{$:pieces[p]});if(draw.$==="None")continue;
      const child=row[4][p];
      if(child)for(const [length,count]of histograms[child-1])hist.set(length+1,(hist.get(length+1)??0n)+count);
      else {
        const next=play(G,draw.value,row[3][p]);assert.equal(next.$,"Played");const ws=wordsOf(next.state);
        assert.equal(ws[10],0);assert(ws.slice(0,10).every(w=>w<=255));leaves.set(ws.join(","),ws);
        hist.set(1,(hist.get(1)??0n)+1n);
      }
    }
    histograms.push(hist);
  }
  checked=v.finish(r.checked.root);assert.deepEqual(checked,r.checked);
} finally {closeSync(fd);}
const reached=new Set(),pending=[r.checked.root];
while(pending.length){const id=pending.pop();if(reached.has(id))continue;reached.add(id);for(const child of rows[id-1][4])if(child)pending.push(child);}
// A terminal prefix accounts for every legal extension up to the declared
// horizon. Multiplicities are arbitrary precision and follow the bag mask.
let choices=r.start[10]?r.start[10].toString(2).replaceAll("0","").length:7;
const prefixes=[1n];for(let n=1;n<=r.depth;n++){prefixes.push(prefixes[n-1]*BigInt(choices));if(!--choices)choices=7;}
const histogram=[...histograms[r.checked.root-1]].sort((a,b)=>a[0]-b[0]);let coverage=0n;
for(const [length,count]of histogram){assert(length>=1&&length<=r.depth);assert.equal(prefixes[r.depth]%prefixes[length],0n);coverage+=count*(prefixes[r.depth]/prefixes[length]);}
assert.equal(coverage,prefixes[r.depth]);
const durations=histogram.map(([length,count])=>({length,paths:count.toString()}));
const atlas=[...leaves.values()].map(start=>({start})),atlasFile=join(out,"leaf-atlas.json");
const summary={rows:rows.length,rootReachableRows:reached.size,allStoredRowsRootReachable:reached.size===rows.length,
  durations,fullHorizonOrders:coverage.toString(),leaves:atlas.length};
if(mode==="replay") {
  writeFileSync(atlasFile,JSON.stringify(atlas)+"\n");
  writeFileSync(join(out,"replay.json"),JSON.stringify({status:"PASS",sourceSha256:sha(new URL(import.meta.url)),reportSha256:sha(path),engineSha256:sha(engine),...summary,leafAtlasSha256:sha(atlasFile)})+"\n");
} else {
  const member=JSON.parse(readFileSync(join(out,"membership.json"))),replay=JSON.parse(readFileSync(join(out,"replay.json")));
  for(const evidence of [member,replay]){assert.equal(evidence.status,"PASS");assert.equal(evidence.reportSha256,sha(path));assert.equal(evidence.leafAtlasSha256,sha(atlasFile));}
  assert.equal(replay.sourceSha256,sha(new URL(import.meta.url)));assert.equal(member.targetDatabaseSha256,r.externalTarget.sha256);
  assert.deepEqual(JSON.parse(readFileSync(atlasFile)),atlas);
  const {default:D}=await import(pathToFileURL(checker));
  assert.equal(D.continuation(2,0,{$:"State",board:G.empty(),remaining:0},{$:"Nil"},{$:"Boundary",height:0}),true,"requires bounded checker");
  const list=xs=>xs.reduceRight((tail,head)=>({$:"Con",head,tail}),{$:"Nil"});let nodes={$:"Nil"};
  for(const row of rows)nodes={$:"Con",head:typedNode(G,row),tail:nodes};
  const accepts=states=>D.accepts(nodes,{$:"Atlas",nodes:list(states.map(ws=>stateFromWords(G,ws)))},r.checked.root,stateFromWords(G,r.start),r.depth);
  assert.equal(accepts(atlas.map(x=>x.start)),true);
  // Remove a root-reachable terminal, even when discovery retained unused rows.
  let terminal;for(const id of reached){const row=rows[id-1],s=stateFromWords(G,row[2]);for(let p=0;p<7;p++)if(row[3][p]>=0&&!row[4][p]){terminal=wordsOf(play(G,G.draw(s,{$:pieces[p]}).value,row[3][p]).state);break;}if(terminal)break;}
  assert(terminal);assert.equal(accepts(atlas.map(x=>x.start).filter(ws=>ws.join(",")!==terminal.join(","))),false);
  assert.equal(accepts(atlas.map(x=>x.start.slice(0,10).concat(127))),false);
  writeFileSync(join(out,"acceptance.json"),JSON.stringify({status:"PASS",sourceSha256:sha(new URL(import.meta.url)),reportSha256:sha(path),membershipSha256:sha(join(out,"membership.json")),checkerSha256:sha(checker),...summary,positive:true,removedLeafRejected:true,wrongBagRejected:true,scope:"Complete finite actual/SQL/canonical compiled bounded leaf-Atlas acceptance. No literal/kernel, host/backend or safe-family theorem."})+"\n");
}
console.log(JSON.stringify({status:"PASS",mode,...summary}));
