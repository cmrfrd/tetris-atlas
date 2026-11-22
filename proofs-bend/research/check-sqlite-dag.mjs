// Separate actual graph replay and complete compiled leaf-Atlas controls.
import assert from "node:assert/strict";
import {readFileSync,writeFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {resolve,join} from "node:path";
import {pathToFileURL} from "node:url";
import {stateFromWords,pieces,rotations} from "./return-search.mjs";
import {typedNode} from "./check-dag-bend.mjs";
const [mode,engineArg,checkerArg,pathArg]=process.argv.slice(2),engine=resolve(engineArg),checker=resolve(checkerArg),path=resolve(pathArg);
const {default:G}=await import(pathToFileURL(engine)),sha=p=>createHash("sha256").update(readFileSync(p)).digest("hex"),fields=[..."abcdefghij"],words=s=>fields.map(f=>s.board[f]).concat(s.remaining);
function step(state,p,move){const draw=G.draw(state,{$:pieces[p]});assert.equal(draw.$,"Some");assert(Number.isInteger(move)&&move>=0&&move<40);const o=G.play(draw.value,{$:rotations[Math.floor(move/10)]},move%10);assert.equal(o.$,"Played");return o.state;}
if(mode==="fixtures"){
 const leaves=new Set();for(let p=0;p<2;p++)for(let m=0;m<40;m++){
  const draw=G.draw({...G.init(),remaining:3},{$:pieces[p]}),o=G.play(draw.value,{$:rotations[Math.floor(m/10)]},m%10);if(o.$!=="Played")continue;
  for(let n=0;n<40;n++){const nextDraw=G.draw(o.state,{$:pieces[1-p]}),next=G.play(nextDraw.value,{$:rotations[Math.floor(n/10)]},n%10);if(next.$!=="Played")continue;const ws=words(next.state);assert.equal(ws[10],0);assert(ws.slice(0,10).every(w=>w<=255));leaves.add(Buffer.from(ws.slice(0,10)).toString("hex"));}
 }writeFileSync(path,JSON.stringify({twoPieceKeys:[...leaves].sort(),engineSha256:sha(engine),sourceSha256:sha(new URL(import.meta.url))})+"\n");
}else{
 assert(mode==="replay"||mode==="accept");const r=JSON.parse(readFileSync(path)),out=resolve(path,"..");assert.equal(r.status,"WIN");assert.equal(r.engineSha256,sha(engine));assert.equal(sha(r.table.file),r.table.sha256);
 const raw=readFileSync(r.table.file);assert(raw.length>0&&raw.length<=8388608&&raw.length%104===0);const rows=Array.from({length:raw.length/104},(_,i)=>Array.from({length:26},(_,j)=>raw.readUInt32LE(i*104+j*4)));
 const leaves=new Map();let edges=0;
 for(let i=0;i<rows.length;i++){const row=rows[i],s=stateFromWords(G,row.slice(0,11));assert.equal(s.remaining?s.remaining.toString(2).replaceAll("0","").length:7,row[11]);
  for(let p=0;p<7;p++){if(G.draw(s,{$:pieces[p]}).$==="None"){assert.equal(row[12+p],40);assert.equal(row[19+p],0);continue;}
   const next=step(s,p,row[12+p]),ws=words(next),child=row[19+p];edges++;if(child){assert(child<i+1);assert.equal(rows[child-1][11],row[11]-1);assert.deepEqual(rows[child-1].slice(0,11),ws);}else{assert.equal(row[11],1);assert.equal(ws[10],0);assert(ws.slice(0,10).every(w=>w<=255));leaves.set(ws.join(","),ws);}
  }
 }
 let paths=0;const reached=new Set();function walk(id,s,rank){assert.deepEqual(rows[id-1].slice(0,11),words(s));assert.equal(rows[id-1][11],rank);reached.add(id);for(let p=0;p<7;p++){if(G.draw(s,{$:pieces[p]}).$==="None")continue;const next=step(s,p,rows[id-1][12+p]),child=rows[id-1][19+p];if(child)walk(child,next,rank-1);else{assert.equal(rank,1);paths++;}}}
 walk(r.checked.root,stateFromWords(G,r.start),r.depth);let expected=1;for(let n=2;n<=r.depth;n++)expected*=n;assert.equal(paths,expected);assert.equal(reached.size,rows.length);
 const atlas=[...leaves.values()].map(start=>({start})),atlasFile=join(out,"leaf-atlas.json");
 if(mode==="replay"){writeFileSync(atlasFile,JSON.stringify(atlas)+"\n");writeFileSync(join(out,"replay.json"),JSON.stringify({status:"PASS",reportSha256:sha(path),sourceSha256:sha(new URL(import.meta.url)),engineSha256:sha(engine),rows:rows.length,edges,paths,leafAtlas:atlasFile,leafAtlasSha256:sha(atlasFile),allStoredRowsRootReachable:true})+"\n");}
 else {const member=JSON.parse(readFileSync(join(out,"membership.json")));assert.equal(member.status,"PASS");assert.equal(member.reportSha256,sha(path));assert.equal(member.leafAtlasSha256,sha(atlasFile));assert.deepEqual(JSON.parse(readFileSync(atlasFile)),atlas);
  const {default:D}=await import(pathToFileURL(checker)),list=xs=>xs.reduceRight((tail,head)=>({$:"Con",head,tail}),{$:"Nil"});let nodes={$:"Nil"};
  for(let i=0;i<rows.length;i++){const w=rows[i];nodes={$:"Con",head:typedNode(G,[i+1,w[11],w.slice(0,11),w.slice(12,19).map(m=>m===40?-1:m),w.slice(19)]),tail:nodes};}
  const accepts=states=>D.accepts(nodes,{$:"Atlas",nodes:list(states.map(ws=>stateFromWords(G,ws)))},r.checked.root,stateFromWords(G,r.start),r.depth);
  assert.equal(accepts(atlas.map(x=>x.start)),true);assert.equal(accepts(atlas.slice(1).map(x=>x.start)),false);assert.equal(accepts(atlas.map(x=>x.start.slice(0,10).concat(127))),false);
  writeFileSync(join(out,"acceptance.json"),JSON.stringify({status:"PASS",sourceSha256:sha(new URL(import.meta.url)),reportSha256:sha(path),membershipSha256:sha(join(out,"membership.json")),engineSha256:sha(engine),checkerSha256:sha(checker),paths,rows:rows.length,leaves:atlas.length,positive:true,removedLeafRejected:true,wrongBagRejected:true,scope:"Complete finite actual/SQL/canonical compiled leaf-Atlas acceptance and full controls. No literal/kernel, host/backend or safe-family theorem."})+"\n");
 }
}
