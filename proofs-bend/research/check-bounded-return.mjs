// Finite controls for the bounded lane; these do not establish completeness,
// engine/backend correspondence, target closure or infinite play.
import assert from "node:assert/strict";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";
const [game,exact,bounded]=await Promise.all(process.argv.slice(2).map(async file=>(await import(pathToFileURL(resolve(file)).href)).default));
const keys=[..."oisztlj"];
const list=xs=>xs.reduceRight((tail,head)=>({$:"Con",head,tail}),{$:"Nil"});
const state=(columns,remaining)=>({$:"State",board:{$:"Board",...Object.fromEntries([..."abcdefghij"].map((k,i)=>[k,columns[i]]))},remaining});
const empty=remaining=>state(Array(10).fill(0),remaining);
const edge=(move=40,child=0)=>({$:"DagEdge",move,child});
const node=(id,depth,start,choices)=>({$:"DagNode",id,depth,state:start,...Object.fromEntries(keys.map(k=>[k,choices[k]??edge()]))});
const boundary=height=>({$:"Boundary",height});
const solid=height=>({$:"SolidBoundary",height});
let checks=0;
const eq=(a,b)=>{assert.deepEqual(a,b);checks++;};
const valid=s=>s.remaining<=127 && !game.is_lost(s.board) && game.full_rows(s.board)===0;
const target=(goal,s)=>goal.$==="Atlas" ? goal.nodes.some(v=>JSON.stringify(v)===JSON.stringify(s)) :
 s.remaining===0 && Math.max(...[..."abcdefghij"].map(k=>game.height(s.board[k])))<=goal.height && (goal.$!=="SolidBoundary" || [..."abcdefghij"].every(k=>((s.board[k] & ((s.board[k]+1)>>>0))>>>0)===0));
// Targets cross a typed List boundary, so retain a host membership list too.
const targets=[...Array.from({length:5},(_,i)=>boundary(i)),solid(2),{$:"Atlas",nodes:[empty(0)]}];
const typedGoal=goal=>goal.$==="Atlas"?{...goal,nodes:list(goal.nodes)}:goal;
const states=[empty(0),empty(127),empty(128),empty(1),empty(3),
 state([2,0,0,0,0,0,0,0,0,0],0),state(Array(10).fill(1),0),
 state([1<<20,0,0,0,0,0,0,0,0,0],0),state([3,3,0,0,0,0,0,0,0,0],0)];
for(const s of states)for(const goal of targets)for(let rank=0;rank<10;rank++) {
 const expected=valid(s)&&target(goal,s), g=typedGoal(goal);
 eq(bounded.continuation(rank,0,s,list([]),g),rank>0 && expected);
 eq(bounded.continuation(rank,0,s,list([]),g),rank>0 && exact.continuation(1,0,s,list([]),g));
 eq(bounded.accepts(list([]),g,0,s,rank),false);
 eq(bounded.accepts(list([]),g,1,s,rank),false);
}
// Exhaustively vary O rotations/columns, budget and target on this partial bag.
// Expected acceptance is computed from the actual transition and independent
// admission/target observations, without consulting either graph checker.
for(let code=0;code<=40;code++)for(let rank=0;rank<=8;rank++)for(const goal of targets) {
 const s=empty(1),g=typedGoal(goal);
 const nodes=list([node(1,rank,s,{o:edge(code)})]);
 const actual=code<40 ? game.play(game.draw(s,{$:"O"}).value,[{$:"R0"},{$:"R90"},{$:"R180"},{$:"R270"}][Math.floor(code/10)],code%10):{$:"Invalid"};
 const succeeds=code<40 && actual.$==="Played" && valid(actual.state) && target(goal,actual.state);
 eq(bounded.accepts(nodes,g,1,s,rank),rank>0 && succeeds);
 eq(exact.accepts(nodes,g,1,s,rank),rank===1 && succeeds);
}
const two=slack=>list([
 node(3,2+slack,empty(3),{o:edge(8,1),i:edge(6,2)}),
 node(2,1+slack,state([0,0,0,0,0,0,1,1,1,1],1),{o:edge(4)}),
 node(1,1+slack,state([0,0,0,0,0,0,0,0,3,3],2),{i:edge(4)})]);
for(let slack=0;slack<9;slack++) {
 eq(bounded.accepts(two(slack),boundary(2),3,empty(3),2+slack),true);
 eq(exact.accepts(two(slack),boundary(2),3,empty(3),2+slack),slack===0);
}
// A fresh-bag one-response Atlas contains exactly the seven actual openings.
// This is a finite target, not a closed family. Every piece must remain covered.
for(const mask of [0,127]) {
 const start=empty(mask),pieces=[..."OISZTLJ"];
 const leaves=pieces.map(piece=>game.play(game.draw(start,{$:piece}).value,{$:"R0"},0).state);
 const goal={$:"Atlas",nodes:list(leaves)};
 for(let rank=1;rank<=8;rank++) {
  const choices=Object.fromEntries(keys.map(k=>[k,edge(0)]));
  eq(bounded.accepts(list([node(1,rank,start,choices)]),goal,1,start,rank),true);
  eq(exact.accepts(list([node(1,rank,start,choices)]),goal,1,start,rank),rank===1);
 }
 for(const missing of keys) {
  const choices=Object.fromEntries(keys.filter(k=>k!==missing).map(k=>[k,edge(0)]));
  eq(bounded.accepts(list([node(1,2,start,choices)]),goal,1,start,2),false);
 }
 eq(bounded.accepts(list([node(1,2,start,Object.fromEntries(keys.map(k=>[k,edge(0)])))]),{$:"Atlas",nodes:list(leaves.slice(1))},1,start,2),false);
}
// Every mutation retains otherwise well-formed data and tests the actual rule.
const mutate=(change)=>{const nodes=two(1);change(nodes.head,nodes.tail.head,nodes.tail.tail.head);eq(bounded.accepts(nodes,boundary(2),3,empty(3),3),false);};
mutate(n=>n.i=edge()); // omit an available current-piece response
mutate(n=>n.j=edge(0)); // noncanonical absent edge
mutate(n=>n.o=edge(9,1)); // O crosses the right wall
mutate(n=>n.o=edge(8,2)); // wrong successor
mutate(n=>n.o=edge(8,3)); // forward/self reference
mutate(n=>n.o=edge(8,0)); // exhausted-bag target not reached
mutate((n,older)=>older.depth=1); // rank skips one
mutate((n,older)=>older.state.remaining=2); // wrong full successor
mutate((n,older,oldest)=>oldest.id=0); // unordered IDs
mutate((n,older,oldest)=>oldest.depth=0); // zero-rank stored node
mutate(n=>n.state.remaining=128); // raw invalid input
for(const actual of [{$:"Invalid"},{$:"TopOut"}])for(let rank=0;rank<9;rank++)
 eq(bounded.outcome(rank,0,list([]),boundary(20),actual),false);
const top=state([1048575,0,0,0,0,0,0,0,0,0],2);
eq(game.play(game.draw(top,{$:"I"}).value,{$:"R90"},0).$,"TopOut");
eq(bounded.accepts(list([node(1,2,top,{i:edge(10)})]),boundary(20),1,top,2),false);
eq(bounded.accepts(two(1),boundary(2),2,empty(3),3),false);
eq(bounded.accepts(two(1),boundary(2),3,empty(1),3),false);
eq(bounded.accepts(two(1),boundary(2),3,empty(3),2),false);
console.log(JSON.stringify({checks,scope:"Finite bounded-return positive, terminal, admission, rank, successor, draw coverage, root and top-out controls; no closure claim."}));
