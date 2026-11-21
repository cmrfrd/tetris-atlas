// Independent finite predicate checks; the generic facts are laws in Bend.
import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";
import {GraphVerifier} from "./return-graph.mjs";
const [solidFile,returnFile,gameFile] = process.argv.slice(2);
const {default:S}=await import(pathToFileURL(solidFile).href), {default:R}=await import(pathToFileURL(returnFile).href);
const {default:G}=await import(pathToFileURL(gameFile).href);
const expected=x=>{const h=x?32-Math.clz32(x):0;return x===2**h-1;};
let checked=0;
function column(x) {assert.equal(S.column(x),expected(x));assert.equal(S.column_prefix(x),expected(x));checked++;}
for(let x=0;x<65536;x++)column(x);
for(let h=0;h<=32;h++)column(2**h-1);
let seed=0x73a43b1d;
for(let i=0;i<512;i++){seed=(Math.imul(seed,1664525)+1013904223)>>>0;column(seed);}
for(let bit=1;bit<32;bit++)column((1<<bit)>>>0);
const fields=[..."abcdefghij"];
for(const field of fields) {
  const board={...G.init().board,[field]:2};
  assert.equal(S.columns(board),false);assert.equal(S.prefixes(board),false);
  const state={...G.init(),board,remaining:0};
  assert.equal(R.target({$:"Boundary",height:2},state),true);
  assert.equal(R.target({$:"SolidBoundary",height:2},state),false);
}
const solid={...G.init(),board:{...G.init().board,a:15},remaining:0};
for(const remaining of [1,127,128,0xffffffff])assert.equal(R.target({$:"SolidBoundary",height:4},{...solid,remaining}),false);
assert.equal(R.target({$:"SolidBoundary",height:3},solid),false);
assert.equal(R.target({$:"SolidBoundary",height:4},solid),true);
const full={...G.init(),board:Object.fromEntries(fields.map(f=>[f,3])),remaining:0};
assert.equal(R.target({$:"SolidBoundary",height:2},full),true);
assert.equal(R.check({$:"Finish"},{$:"SolidBoundary",height:2},full),false);
const over={...G.init(),board:{...G.init().board,j:0xffffffff},remaining:0};
assert.equal(R.target({$:"SolidBoundary",height:32},over),true);
assert.equal(R.check({$:"Finish"},{$:"SolidBoundary",height:32},over),false);
for(const target of [null,"holes","",true])assert.throws(()=>new GraphVerifier(G,-1,{start:[...Array(10).fill(0),0],depth:1,height:4,target}),/invalid graph objective/);
const oneS=[1,1,[...Array(10).fill(0),4],[-1,-1,0,-1,-1,-1,-1],Array(7).fill(0)];
new GraphVerifier(G,-1,{start:oneS[2],depth:1,height:3},false).row(oneS);
assert.throws(()=>new GraphVerifier(G,-1,{start:oneS[2],depth:1,height:3,target:"solid"},false).row(oneS),/graph terminal misses target/);
const turn=G.draw({...G.init(),remaining:4},{$:"S"}).value;
for(const rotation of ["R0","R90","R180","R270"])for(let column=0;column<10;column++) {
  const result=G.play(turn,{$:rotation},column);
  if(result.$==="Played")assert.equal(R.target({$:"SolidBoundary",height:20},result.state),false);
}
console.log(JSON.stringify({rawColumns:checked,boardFields:10,targetControls:true,scope:"Finite controls; generic column/target equivalences are checked separately in Bend."}));
