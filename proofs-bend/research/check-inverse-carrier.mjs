// Finite host/backend controls, not a host-correspondence or survival theorem.
import assert from 'node:assert/strict';
import {writeFileSync, readFileSync, openSync, closeSync, readSync, statSync} from 'node:fs';
import {dirname,join} from 'node:path';
import {fileSha} from './disk-suffix-plans.mjs';
import {EDGE_BYTES,loadBuild,validateQueries} from './scan-inverse.mjs';
import {pathToFileURL} from 'node:url';
import {InverseBudget, scanPredecessors, listValues, stateFromWords,
  PIECES, ROTATIONS, SLOT_COUNT, slotCoordinates} from './inverse-carrier.mjs';
const [apiPath, gamePath, reportPath, deliveriesPath, mode] = process.argv.slice(2);
assert(mode === undefined || mode === '--exports-only');
const {default: originalApi} = await import(pathToFileURL(apiPath));
const {default: game} = await import(pathToFileURL(gamePath));
const budget = new InverseBudget();
let commandWork = 0, realApiCalls = 0, gameCalls = 0;
function commandCharge(n) { budget.check(); commandWork += n; assert(commandWork <= 16000000,'COMMAND_WORK_LIMIT_UNKNOWN'); }
const api = Object.fromEntries(Object.entries(originalApi).map(([name,fn]) => [name,(...args) => {
  commandCharge(name === 'accept' || name === 'replay' ? 2 : 1); realApiCalls++; return fn(...args);
}]));
const call = (name, ...args) => { budget.charge(1); commandCharge(1); gameCalls++; return game[name](...args); };
const tag = $ => ({$});
// Deliberately do not reuse the producer's word/constructor conversion here.
const oracleState = w => ({$: 'State',board:{$:'Board',a:w[0],b:w[1],c:w[2],d:w[3],e:w[4],f:w[5],g:w[6],h:w[7],i:w[8],j:w[9]},remaining:w[10]});
const oracleWords = s => [s.board.a,s.board.b,s.board.c,s.board.d,s.board.e,s.board.f,s.board.g,s.board.h,s.board.i,s.board.j,s.remaining];
const full = words => words.slice(0, 10).reduce((a, b) => a & b, 0xffffffff) >>> 0;
const admitted = w => w[10] < 128 && w.slice(0, 10).every(v => v < 1048576) && full(w) === 0;
const diagrams = [['11','11'],['1111'],['011','110'],['110','011'],['111','010'],['001','111'],['100','111']];
function cells(piece, rotation) {
  let result = diagrams[piece].flatMap((row, y, rows) => [...row].flatMap((v, x) =>
    v === '1' ? [[x, rows.length - 1 - y]] : []));
  const turns = piece === 6 ? (4 - rotation) % 4 : rotation;
  for (let turn = 0; turn < turns; turn++) {
    result = result.map(([x, y]) => [y, -x]);
    const dx = Math.min(...result.map(([x]) => x)), dy = Math.min(...result.map(([,y]) => y));
    result = result.map(([x,y]) => [x-dx,y-dy]);
  }
  return result;
}
function restore(child, mask, sprite, before) {
  return child.slice(0, 10).map((word, x) => {
    let restored = 0, from = 0;
    for (let row = 0; row < 32; row++) {
      if ((mask >>> row) & 1) restored = (restored | 2 ** row) >>> 0;
      else { if ((word >>> from) & 1) restored = (restored | 2 ** row) >>> 0; from++; }
    }
    return (restored & ~sprite[x]) >>> 0;
  }).concat(before);
}
function replay(parent, piece, rotation, column) {
  const drawn = call('draw', oracleState(parent), tag(PIECES[piece]));
  return drawn.$ === 'None' ? {$: 'Invalid'} : call('play', drawn.value, tag(ROTATIONS[rotation]), column);
}
const edgeKey = edge => [edge.slot, edge.ordinal, ...edge.parent, edge.lines].join(',');
function checkEdges(actual, wanted) { assert.deepEqual(actual.map(edgeKey),wanted.map(edgeKey),'COMPLETE_EDGE_ENUMERATION'); }
let referenceBuckets = 0, referenceCandidates = 0, replayedEdges = 0;
function expected(child, piece, first = 0, count = SLOT_COUNT) {
  const edges = [], prior = [0, (child[10] | (1 << piece)) >>> 0];
  for (let rotation = 0; rotation < 4; rotation++) for (let column = 0; column < 10; column++) {
    const shape = cells(piece, rotation), height = 1 + Math.max(...shape.map(([, y]) => y));
    for (let shift = 8; shift <= 31; shift++) {
      const sprite = Array(10).fill(0);
      for (const [x, y] of shape) {
        const row = 32 - height + y - shift;
        if (column + x < 10 && row >= 0) sprite[column+x] = (sprite[column+x] | 2 ** row) >>> 0;
      }
      const support = ((0xf0000000 >>> shift) & sprite.reduce((a,b) => a|b, 0)) >>> 0;
      const masks = []; let mask = support;
      for (;;) { masks.push(mask); if (!mask) break; mask = ((mask-1) & support) >>> 0; }
      masks.sort((a,b) => a-b);
      for (let bag = 0; bag < 2; bag++) {
        const slot = (rotation*10+column)*48+(shift-8)*2+bag;
        if (slot < first || slot >= first+count) continue;
        referenceBuckets++;
        for (let ordinal = 0; ordinal < masks.length; ordinal++) {
          referenceCandidates++;
          const parent = restore(child, masks[ordinal], sprite, prior[bag]);
          if (!admitted(parent)) continue;
          const played = replay(parent, piece, rotation, column);
          if (played.$ === 'Played' && oracleWords(played.state).every((n,i) => n === child[i])) {
            edges.push({slot: (rotation*10+column)*48+(shift-8)*2+bag, ordinal, parent, lines: played.lines});
          }
        }
      }
    }
  }
  return edges;
}
// Visitor returns must be synchronous booleans or undefined.
function actual(child, piece, range = {}, chosenApi = api, chosenBudget = budget) {
  const edges = [];
  const result = scanPredecessors(chosenApi, child, piece, range, chosenBudget, edge => { edges.push(edge); });
  return {result, edges};
}
function fixtures() {
const empty = Array(10).fill(0), oChild = [3,3,0,0,0,0,0,0,0,0,126];
const queries = Array.from({length:7},(_,piece) => ({child:empty.concat(0),piece}));
queries.push({child:oChild,piece:0},{child:[3,3,0,0,0,0,0,0,0,0,0],piece:0},
  {child:[15,15,15,15,0,0,0,0,0,0,0],piece:1},
  {child:[2147483648,0,0,0,0,0,0,0,0,0,128],piece:6},
  {child:[2,0,0,0,0,0,0,0,0,0,0],piece:4},
  {child:Array(10).fill(0xffffffff).concat(0xffffffff),piece:5});
let emitted = 0, maximumBucket = 0;
for (const query of queries) {
  const want = expected(query.child, query.piece), got = actual(query.child, query.piece);
  assert.equal(got.result.status, 'COMPLETE_RANGE'); assert.equal(got.result.completedSlots, SLOT_COUNT);
  checkEdges(got.edges, want);
  assert.equal(got.result.emitted, got.edges.length);
  emitted += got.edges.length; maximumBucket = Math.max(maximumBucket, got.result.maximumBucket);
  for (const edge of got.edges) {
    const at = slotCoordinates(edge.slot), played = replay(edge.parent, query.piece, Math.floor(at.action/10), at.action%10);
    assert.equal(played.$, 'Played'); assert.deepEqual(oracleWords(played.state), query.child);
    assert.equal(played.lines, edge.lines); replayedEdges++;
  }
}
const whole = actual(oChild,0), partitioned = [];
for (let i=0;i<4;i++) {
  const part = actual(oChild,0,{first:480*i,count:480});
  assert.equal(part.result.status,'COMPLETE_RANGE'); assert.equal(part.result.completedSlots,480);
  partitioned.push(...part.edges);
}
assert.deepEqual(partitioned.map(edgeKey),whole.edges.map(edgeKey));
assert(whole.edges.some(e => e.parent.every(v => v === 0)));
assert(whole.edges.some(e => e.parent.slice(0,10).every(v => v === 0) && e.parent[10] === 127));
assert(maximumBucket === 16);
const controls = [];
function reject(label, action, message) { assert.throws(action,message); controls.push(label); }
for (const words of [[],Array(11).fill(-1),Array(11).fill(4294967296),Array(11).fill(1.5)])
  reject('invalid full-word state',() => actual(words,0),/STATE_WORDS/);
for (const range of [{first:-1,count:1},{first:1920,count:1},{first:0,count:0},{first:1919,count:2}])
  reject('invalid range',() => actual(oChild,0,range),/SLOT_RANGE/);
reject('invalid piece',() => actual(oChild,7),/QUERY/);
for (const options of [{work:16000001},{milliseconds:40001},{rows:65537},{work:-1}])
  reject('invalid resource bound',() => new InverseBudget(options),/RESOURCE_BOUNDS/);
const zeroWork = actual(oChild,0,{},api,new InverseBudget({work:0}));
assert.equal(zeroWork.result.status,'UNKNOWN'); assert.equal(zeroWork.result.reason,'WORK_LIMIT');
assert.equal(zeroWork.result.completedSlots,0); controls.push('zero work stays UNKNOWN');
let time = 0;
const clockBudget = new InverseBudget({milliseconds:1},() => time++);
assert.equal(actual(oChild,0,{},api,clockBudget).result.reason,'WALL_LIMIT'); controls.push('wall cap stays UNKNOWN');
const rowCap = actual(oChild,0,{},api,new InverseBudget({rows:1}));
assert.equal(rowCap.result.status,'UNKNOWN'); assert.equal(rowCap.result.reason,'ROW_LIMIT');
assert.equal(rowCap.edges.length,1); controls.push('row cap retains partial edge and UNKNOWN');
const stopped = scanPredecessors(api,oChild,0,{},budget,() => false);
assert.equal(stopped.status,'UNKNOWN'); assert.equal(stopped.reason,'CONSUMER_STOP'); controls.push('consumer stop stays UNKNOWN');
reject('async visitor rejected',() => scanPredecessors(api,oChild,0,{},budget,() => Promise.resolve()),/SYNCHRONOUS_VISITOR/);
reject('nonlinear list rejected',() => [...listValues({$: 'Other'},16)],/BEND_LIST_CONSTRUCTOR/);
const tooLong = Array(17).fill({}).reduceRight((tail,head)=>({$:'Con',head,tail}),{$:'Nil'});
reject('oversized list rejected',() => [...listValues(tooLong,16)],/BEND_LIST_BOUND/);
reject('truncated actions rejected',() => actual(oChild,0,{}, {...api, actions:()=>({$:'Nil'})}),/ACTION_CATALOG/);
reject('wrong shifts rejected',() => actual(oChild,0,{}, {...api, shifts:()=>({$:'Nil'})}),/SHIFT_CATALOG/);
reject('lost refill parent rejected',() => actual(oChild,0,{}, {...api, bags:()=>({$:'Con',head:127,tail:{$:'Nil'}})}),/BAG_CATALOG/);
reject('gate bypass caught by admission/replay',() => actual(oChild,0,{}, {...api, accept:()=>true}),/PARENT_ADMISSION|REPLAY_OUTCOME|EXACT_CHILD/);
reject('wrong child bag caught by exact replay',() => actual(oChild,0,{}, {...api, replay:(...args)=>{
  const out=api.replay(...args); return {...out,state:{...out.state,remaining:125}};
}}),/EXACT_CHILD/);
reject('wrong bucket bag rejected',() => actual(oChild,0,{}, {...api, bucket:()=>({$:'Con',head:stateFromWords(empty.concat(2)),tail:{$:'Nil'}})}),/BUCKET_BAG/);
// Coverage is independent of producer output: omission, duplication and wrong-line data fail.
reject('omitted accepted edge detected',() => checkEdges(whole.edges.slice(1),whole.edges),assert.AssertionError);
reject('duplicate output detected',() => checkEdges([...whole.edges,whole.edges[0]],whole.edges),assert.AssertionError);
reject('wrong line output detected',() => checkEdges(whole.edges.map((e,i)=>i?e:{...e,lines:e.lines^1}),whole.edges),assert.AssertionError);
return {queries:queries.length,emitted,replayedEdges,maximumBucket,partitionSlots:480,controls};
}

function verifyExport(item) {
  const config = JSON.parse(readFileSync(item.config,'utf8')); validateQueries(config);
  const report = JSON.parse(readFileSync(item.report,'utf8')), build = loadBuild(report.build);
  assert.equal(report.format,'tetris-inverse-range-report-v1');
  assert.equal(report.identities.build,fileSha(report.build)); assert.equal(report.identities.input,fileSha(item.config));
  assert.equal(report.input,item.config);
  assert.equal(build.api.sha256,fileSha(apiPath)); assert.equal(build.game.sha256,fileSha(gamePath));
  assert.equal(report.identities.scanner,fileSha(new URL('./scan-inverse.mjs',import.meta.url)));
  assert.equal(report.identities.traversal,fileSha(new URL('./inverse-carrier.mjs',import.meta.url)));
  assert.equal(report.identities.hashHelper,fileSha(new URL('./disk-suffix-plans.mjs',import.meta.url)));
  assert.deepEqual(report.limits,config.limits);
  assert(report.queries.length >= 1 && report.queries.length <= config.queries.length);
  assert(['COMPLETE_RANGES','UNKNOWN'].includes(report.status));
  assert.equal(report.status === 'COMPLETE_RANGES',report.queries.length === config.queries.length &&
    report.queries.every(q => q.status === 'COMPLETE_RANGE'));
  const edges = report.edges;
  assert.equal(edges.file,join(dirname(item.report),'edges.bin'));
  assert.equal(edges.rowBytes,EDGE_BYTES);
  assert(Number.isInteger(edges.rows) && edges.rows >= 0 && edges.rows <= config.limits.rows);
  assert.equal(edges.bytes,edges.rows*EDGE_BYTES); assert.equal(statSync(edges.file).size,edges.bytes);
  assert.equal(fileSha(edges.file),edges.sha256);
  assert.equal(report.resources.rows,edges.rows);
  assert(report.resources.work >= 0 && report.resources.work <= config.limits.work);
  assert(report.resources.apiCalls >= 0 && report.resources.apiCalls <= report.resources.work);
  const fd = openSync(edges.file,'r'), buffer = Buffer.alloc(EDGE_BYTES);
  let at = 0, count = 0;
  function next() {
    if (at === edges.bytes) return null;
    assert.equal(readSync(fd,buffer,0,EDGE_BYTES,at),EDGE_BYTES); at+=EDGE_BYTES;
    return Array.from({length:15},(_,i)=>buffer.readUInt32LE(4*i));
  }
  let record = next();
  try {
    for (let i=0;i<report.queries.length;i++) {
      const query = config.queries[i], result = report.queries[i];
      const first = query.first === undefined ? 0 : query.first, slots = query.count === undefined ? SLOT_COUNT : query.count;
      assert.equal(result.first,first); assert.equal(result.count,slots);
      assert(Number.isInteger(result.completedSlots) && result.completedSlots >= 0 && result.completedSlots <= slots);
      assert.equal(result.nextSlot,first+result.completedSlots);
      assert(result.maximumBucket >= 0 && result.maximumBucket <= 16);
      const got = [];
      for (;record && record[0] === i;record = next()) {
        const edge = {slot:record[1],ordinal:record[2],parent:record.slice(3,14),lines:record[14]};
        assert(edge.slot >= first && edge.slot < first+slots && edge.ordinal < 16 && edge.lines <= 4);
        assert(admitted(edge.parent),'EXPORTED_PARENT_ADMISSION');
        const coordinate = slotCoordinates(edge.slot);
        const played = replay(edge.parent,query.piece,Math.floor(coordinate.action/10),coordinate.action%10);
        assert.equal(played.$,'Played'); assert.deepEqual(oracleWords(played.state),query.child);
        assert.equal(played.lines,edge.lines,'EXPORTED_LINE_COUNT');
        got.push(edge); count++;
      }
      assert.equal(result.emitted,got.length);
      const previousCandidates=referenceCandidates;
      const want = expected(query.child,query.piece,first,slots);
      if (result.status === 'COMPLETE_RANGE') {
        assert.equal(result.completedSlots,slots); assert.equal(result.reason,null);
        assert.equal(result.candidates,referenceCandidates-previousCandidates);
        checkEdges(got,want);
      } else {
        assert.equal(result.status,'UNKNOWN'); assert.equal(i,report.queries.length-1);
        assert(['WORK_LIMIT','WALL_LIMIT','ROW_LIMIT','CONSUMER_STOP'].includes(result.reason));
        checkEdges(got,want.slice(0,got.length));
      }
    }
    assert.equal(record,null); assert.equal(count,edges.rows);
    assert.equal(report.queries.reduce((n,q)=>n+q.emitted,0),count);
  } finally { closeSync(fd); }
  return {status:report.status,rows:count,queries:report.queries.length,report:item.report};
}

const metrics = mode === '--exports-only' ? {controls:[]} : fixtures();
const exportsChecked = deliveriesPath ? JSON.parse(readFileSync(deliveriesPath,'utf8')).map(verifyExport) : [];
budget.check();
const report = {status:'PASS_FINITE_INVERSE_CARRIER_CONTROLS',...metrics,
  referenceBuckets,referenceCandidates,exportsChecked,resources:budget.stats(),
  commandWork,realApiCalls,gameCalls,limits:budget.limits,
  scope:'Finite scalar restoration/catalog/all-range and separate canonical-Game replay controls; no universal host/backend correspondence or survival theorem.'};
writeFileSync(reportPath,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({...report,controls:report.controls.length,exportsChecked:exportsChecked.length}));
