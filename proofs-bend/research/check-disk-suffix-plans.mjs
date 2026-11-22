// Storage/encoding controls on abstract rows, not Tetris transitions.
import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync,readFileSync,statSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {DiskPlans,PlanLimit,fileSha,ROW_BYTES,EXTERNAL} from './disk-suffix-plans.mjs';
const out=resolve(process.argv[2]);mkdirSync(out,{recursive:false});
function folder(name){const p=join(out,name);mkdirSync(p);return p;}
function row(rank,word,refs){return [word,...Array(9).fill(0),1,rank,...Array(7).fill(40),...refs];}
const raw=Buffer.alloc(ROW_BYTES*2),rows=[row(1,3,Array(7).fill(0)),row(2,2,[1,1,0,0,0,0,0])];
rows.forEach((r,i)=>r.forEach((w,j)=>raw.writeUInt32LE(w,i*ROW_BYTES+j*4)));
const source=join(out,'source.bin');writeFileSync(source,raw,{flag:'wx'});
const sources=[{rows:2,table:source,tableSha256:fileSha(source)}],words=[0,...Array(9).fill(0),7],moves=Array(7).fill(40);
const p=new DiskPlans(folder('positive'),sources,3),ref=p.external(0,2);
assert.equal(ref,EXTERNAL+1);assert.deepEqual(p.decodeExternal(ref),{source:0,row:2});
const root=p.append(words,3,moves,[ref,ref,0,0,0,0,0]),projected=p.project(root,join(out,'positive'));
assert.equal(projected.rows,3);assert.equal(projected.root,3);assert.equal(projected.importedRows,2);assert.equal(projected.combinedPositiveRows,3);
const result=readFileSync(projected.table);assert.equal(result.length,3*ROW_BYTES);assert(result.subarray(0,2*ROW_BYTES).equals(raw));assert.equal(result.readUInt32LE(2*ROW_BYTES+76),2);assert.equal(result.readUInt32LE(2*ROW_BYTES+80),2);
p.close();const before=fileSha(p.file);assert.throws(()=>new DiskPlans(join(out,'positive'),sources));assert.equal(fileSha(p.file),before);
const cap=new DiskPlans(folder('combined-cap'),sources,2),caproot=cap.append(words,3,moves,[cap.external(0,2),0,0,0,0,0,0]);
assert.throws(()=>cap.project(caproot,join(out,'combined-cap')),PlanLimit);cap.close();
const unused=new DiskPlans(folder('unused-counts'),sources,3);unused.append(words,1,moves,Array(7).fill(0));const used=unused.append(words,3,moves,[unused.external(0,2),0,0,0,0,0,0]);
assert.throws(()=>unused.project(used,join(out,'unused-counts')),PlanLimit);unused.close();
const bounded=new DiskPlans(folder('append-cap'),sources,1);bounded.append(words,1,moves,Array(7).fill(0));assert.throws(()=>bounded.append(words,1,moves,Array(7).fill(0)),PlanLimit);bounded.close();assert.equal(statSync(bounded.file).size,ROW_BYTES);
const malformed=new DiskPlans(folder('invalid-ref'),sources,3);assert.throws(()=>malformed.append(words,2,moves,[1,0,0,0,0,0,0]));assert.throws(()=>malformed.decodeExternal(0xffffffff));assert.throws(()=>malformed.external(0,3));malformed.close();
const rank=new DiskPlans(folder('wrong-rank'),sources,3);rank.append(words,1,moves,Array(7).fill(0));const invalidRoot=rank.append(words.map((w,i)=>i===0?1:w),1,moves,[1,0,0,0,0,0,0]);assert.throws(()=>rank.project(invalidRoot,join(out,'wrong-rank')));rank.close();
const bad=new DiskPlans(folder('wrong-source'),[{...sources[0],tableSha256:'0'.repeat(64)}],3);const badroot=bad.append(words,3,moves,[bad.external(0,2),0,0,0,0,0,0]);assert.throws(()=>bad.project(badroot,join(out,'wrong-source')));bad.close();
const report={status:'PASS_ABSTRACT_DISK_PLAN_CONTROLS',sourceSha256:fileSha(new URL(import.meta.url)),storeSha256:fileSha(new URL('./disk-suffix-plans.mjs',import.meta.url)),projectedRows:3,combinedCapIncludesUnusedRows:true,controls:['postorder projection','shared suffix deduplication','combined cap','unused provisional rows charged','generated append cap','source digest','invalid references','decreasing ranks','completed output preservation'],scope:'Abstract storage/reference/cap controls only. Does not establish legal Game edges, target membership, search soundness or a hard process-memory bound.'};writeFileSync(join(out,'report.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});console.log(JSON.stringify(report));
