// Offline bounded search only; the Bend game module supplies every transition.
// Selection uses a supplied fixed future order. This is not an all-order online
// survival policy. A result is only a witness candidate until checked in Bend.
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {writeFileSync, readFileSync} from "node:fs";
const {default:G}=await import(pathToFileURL(process.argv[2]).href);
const toolchain=readFileSync(new URL("../toolchain.env",import.meta.url),"utf8");
const pinnedBun=toolchain.match(/^BUN_VERSION=(.+)$/m)?.[1];
if(process.versions.bun!==pinnedBun)throw Error(`Bun ${pinnedBun} required`);
const width=Number(process.argv[3]||5000);
if(!Number.isSafeInteger(width)||width<1)throw Error("width must be a positive integer");
const output=process.argv[4];
const order=(process.argv[5]||"O,I,S,Z,T,L,J").split(",");
const allowed=["O","I","S","Z","T","L","J"];
if(order.length!==7||new Set(order).size!==7||!order.every(p=>allowed.includes(p)))throw Error("order must list each tetromino once");
const sequence=Array.from({length:5},()=>order).flat();
const fields=[..."abcdefghij"];
function popcount(x){x-=x>>>1&0x55555555;x=(x&0x33333333)+(x>>>2&0x33333333);return ((x+(x>>>4)&0x0f0f0f0f)*0x01010101)>>>24;}
function metrics(board){let height=0,holes=0,bump=0,max=0,prev=0,cells=0;for(let i=0;i<10;i++){const x=board[fields[i]]>>>0,h=x===0?0:32-Math.clz32(x),n=popcount(x);height+=h;holes+=h-n;cells+=n;max=Math.max(max,h);if(i)bump+=Math.abs(h-prev);prev=h;}return {score:height*10+holes*120+bump*3+max*7,cells,height,holes,max};}
function key(state){return fields.map(f=>state.board[f]>>>0).join(",")+":"+state.remaining;}
let beam=[{state:G.init(),parent:null,...metrics(G.init().board)}];let transitions=0;const rounds=[];const start=performance.now();
for(let step=0;step<sequence.length;step++){
 const piece=sequence[step],rotations=piece==="O"?["R0"]:["I","S","Z"].includes(piece)?["R0","R90"]:["R0","R90","R180","R270"];
 const shapes=rotations.map(rotation=>({rotation,width:G.shape({$:piece},{$:rotation}).width}));
 const states=new Map();
 for(const parent of beam){const turn=G.draw(parent.state,{$:piece});if(turn.$!=="Some")throw Error("illegal search order");
  for(const shape of shapes)for(let column=0;column<=10-shape.width;column++){
   transitions++;const result=G.play(turn.value,{$:shape.rotation},column);if(result.$!=="Played")continue;
   const identity=key(result.state);if(states.has(identity))continue;
   states.set(identity,{state:result.state,parent,piece,rotation:shape.rotation,column,lines:result.lines,...metrics(result.state.board)});
  }
 }
 beam=[...states.values()].sort((a,b)=>a.score-b.score).slice(0,width);
 if(!beam.length)throw Error("beam lost all candidates");
 const row={step:step+1,piece,candidates:states.size,bestCells:beam[0].cells,bestScore:beam[0].score};rounds.push(row);console.log(JSON.stringify(row));
}
const best=beam[0];const moves=[];for(let node=best;node.parent;node=node.parent)moves.push({piece:node.piece,rotation:node.rotation,column:node.column,lines:node.lines,columns:fields.map(f=>node.state.board[f]),remaining:node.state.remaining});moves.reverse();
const report={
 searchSha256:createHash("sha256").update(readFileSync(new URL(import.meta.url))).digest("hex"),
 scoreWeights:{height:10,holes:120,bump:3,max:7},
 bags:5,
 sourceSha256:createHash("sha256").update(readFileSync(new URL("../Tetris/Game.bend",import.meta.url))).digest("hex"),
 engineSha256:createHash("sha256").update(readFileSync(process.argv[2])).digest("hex"),
 toolchain,
 runtime:process.versions.bun||process.version,
 width,order,pieces:sequence.length,transitions,seconds:(performance.now()-start)/1000,perfectClear:best.cells===0,bestCells:best.cells,bestScore:best.score,rounds,moves};
if(output)writeFileSync(output,JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify({width,transitions,seconds:report.seconds,perfectClear:report.perfectClear,bestCells:report.bestCells}));
