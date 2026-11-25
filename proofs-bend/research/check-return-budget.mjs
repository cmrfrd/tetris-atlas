// Finite controls for the separately proved endpoint-cap budget.
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const [engine,checker]=process.argv.slice(2).map(p=>resolve(p));
const {default:G}=await import(pathToFileURL(engine).href),{default:B}=await import(pathToFileURL(checker).href);
const board=w=>({$:'Board',...Object.fromEntries([...'abcdefghij'].map((k,i)=>[k,w[i]]))});
const values=b=>[...'abcdefghij'].map(k=>b[k]);
function physical(b){const ws=values(b);let marked=0;for(const c of ws){let n=0;while(n<32&&((c>>>n)&1))n++;for(let j=n;j<32;j++)if((c>>>j)&1)marked=(marked|2**j)>>>0;}let missing=0;for(let row=0;row<32;row++)if((marked>>>row)&1)for(const c of ws)missing+=1-((c>>>row)&1);return missing;}
let seed=1729,checks=0;const next=()=>seed=(Math.imul(seed,1664525)+1013904223)>>>0;
const boards=[board(Array(10).fill(0)),board(Array(10).fill(2)),board(Array(10).fill(0xffffffff))];
for(const x of [1,2,3,7,15,1<<19,1<<20,0x80000000,0xffffffff])for(let i=0;i<10;i++){const w=Array(10).fill(0);w[i]=x;boards.push(board(w));}
for(let n=0;n<256;n++)boards.push(board(Array.from({length:10},()=>next())));
for(const b of boards){const cost=physical(b);for(let depth=0;depth<=8;depth++)for(const cap of [0,1,2,3,4,7,16,32,80,320]){assert.equal(B.prunable_to(b,depth,cap),cap+4*depth<cost);checks++;}}
const pieces=[...'OISZTLJ'],rotations=['R0','R90','R180','R270'];let played=0,positiveEndings=0;
for(let run=0;run<12;run++){let state=G.init();for(let turn=0;turn<32;turn++){const options=pieces.map(p=>G.draw(state,{$:p})).filter(v=>v.$==='Some'),draw=options[next()%options.length].value;let chosen=null;for(let code=0;code<40;code++){const actual=G.play(draw,{$:rotations[Math.floor(code/10)]},code%10);if(actual.$!=='Played')continue;const cap=physical(actual.state.board);played++;positiveEndings+=cap>0;for(const depth of [1,2,7])for(const extra of [0,1,5]){assert.equal(B.prunable_to(state.board,depth,cap+extra),false);checks++;}chosen??=actual.state;}state=chosen??G.init();}}
const start={$:'State',board:board([2,7,3,3,1,1,1,1,0,0]),remaining:2},actual=G.play(G.draw(start,{$:'I'}).value,{$:'R0'},4),end={$:'State',board:board([2,7,3,3,3,3,3,3,0,0]),remaining:0};assert.equal(actual.$,'Played');assert.deepEqual(actual.state,end);assert.equal(actual.lines,0);assert.equal(physical(start.board),6);assert.equal(physical(end.board),2);assert.equal(B.prunable_to(start.board,1,2),false);assert.equal(B.prunable_to(start.board,1,1),true);checks+=7;
const result={status:'NO_COUNTEREXAMPLE_IN_FINITE_CONTROLS',rawBoards:boards.length,actualSuccessfulSteps:played,positiveTerminalPotentialCases:positiveEndings,checks,tightActualI:true,scope:'Finite falsification of the endpoint-budget draft; not universal or kernel verification.'};console.log(JSON.stringify(result));
