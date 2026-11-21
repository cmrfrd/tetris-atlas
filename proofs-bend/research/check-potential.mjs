import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";
const [potential,engine]=process.argv.slice(2);
const {default:P}=await import(pathToFileURL(potential).href);
const {default:G}=await import(pathToFileURL(engine).href);
const fields=[..."abcdefghij"];
let seed=0x06b2de17,columns=0,commutations=0,clears=0,placements=0;
const next=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return seed>>>=0;};
function overhang(word) {
  let first=0,mask=0;
  while(first<32&&((word>>>first)&1))first++;
  for(let row=first+1;row<32;row++)if((word>>>row)&1)mask=(mask+2**row)>>>0;
  return mask;
}
function value(board) {
  let mask=0,total=0;
  for(const f of fields)mask|=overhang(board[f]);
  for(let row=0;row<32;row++)if((mask>>>row)&1)
    for(const f of fields)total+=1-((board[f]>>>row)&1);
  return total;
}
function column(word) {
  assert.equal(P.overhang(word),overhang(word));
  assert.equal(P.overhang_spec(word),overhang(word));
  columns++;
}
for(let word=0;word<65536;word++)column(word);
for(let i=0;i<1024;i++)column(next());
for(let height=0;height<=32;height++)column(height===32?0xffffffff:2**height-1);
for(let row=0;row<32;row++)for(let i=0;i<256;i++) {
  const word=(next()|2**row)>>>0,keep=(2**row-1)>>>0;
  assert.equal(P.overhang(G.collapse_col(word,keep)),G.collapse_col(P.overhang(word),keep));
  commutations++;
}
for(let row=0;row<32;row++)for(let i=0;i<16;i++) {
  const board=G.init().board;
  for(const f of fields)board[f]=(next()|2**row)>>>0;
  const before=value(board),mask=G.full_rows(board);
  assert.equal(P.value(board),before);
  assert.equal(P.value_spec(board),before);
  assert.equal(P.value(G.collapse(board,(2**row-1)>>>0)),before);
  for(const fuel of [0,1,4,32]) {
    assert.equal(P.cleared_value(G.clear(fuel,mask,board,7,mask===0)),before);
    clears++;
  }
}
for(const f of fields) {
  const board={...G.init().board,[f]:2};
  assert.equal(P.value(board),9);
  assert.equal(P.value_spec(board),9);
}
for(let i=0;i<256;i++) {
  const board=G.init().board;
  for(const f of fields){const height=next()%33;board[f]=height===32?0xffffffff:2**height-1;}
  assert.equal(P.value(board),0);
}
const opening=G.play(G.draw(G.init(),{$:"S"}).value,{$:"R0"},0);
assert.equal(opening.$,"Played");
assert.equal(P.value(opening.state.board),8);
assert.equal(P.prunable(opening.state.board,1),true);
assert.equal(P.prunable(opening.state.board,2),false);
assert.equal(P.cleared_value(G.clear(1,2,opening.state.board,0,false)),0);
assert.equal(P.value(G.collapse(opening.state.board,1)),0);
assert.equal(G.full_rows(opening.state.board),0);
const rawFull=Object.fromEntries(fields.map(f=>[f,2]));
assert.equal(P.value(rawFull),0);
assert.notEqual(G.full_rows(rawFull),0);
assert.ok(fields.every(f=>P.overhang(rawFull[f])!==0));
for(let i=0;i<256;i++) {
  const state=G.init();
  for(const f of fields)state.board[f]=next()&255;
  if(G.full_rows(state.board)!==0){i--;continue;}
  const before=P.value(state.board);
  for(const depth of [0,1,2,6,7,20,70])assert.equal(P.prunable(state.board,depth),4*depth<value(state.board));
  for(const piece of ["O","I","S","Z","T","L","J"]) {
    const turn=G.draw(state,{$:piece}).value;
    for(const rotation of ["R0","R90","R180","R270"])for(let column=0;column<10;column++) {
      const result=G.play(turn,{$:rotation},column);
      if(result.$!=="Played")continue;
      assert.ok(before<=P.value(result.state.board)+4);
      placements++;
    }
  }
}
const tight={...G.init(),board:{...G.init().board,...Object.fromEntries(fields.map((f,i)=>[f,[2,7,3,3,3,3,1,1,1,1][i]]))}};
const tightDrop=G.play(G.draw(tight,{$:"I"}).value,{$:"R0"},6);
assert.equal(tightDrop.$,"Played");
assert.equal(tightDrop.lines,1);
assert.equal(tightDrop.state.remaining,125);
assert.equal(P.value(tight.board),4);
assert.equal(P.value(tightDrop.state.board),0);
assert.equal(P.prunable(tight.board,1),false);
console.log(JSON.stringify({rawColumns:columns,occupiedRowCommutations:commutations,
  actualClearCases:clears,allTenFields:true,solidProfiles:256,
  nonfullRowAndWrongMaskControls:true,zeroDoesNotImplyRawSolidity:true,
  successfulPlacementCases:placements,tightFourCellDrop:true,strictCutoff:true,
  scope:"Finite controls for proved interpretation/clear/placement/pruning laws; no general survival or target-closure claim."}));
