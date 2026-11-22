// Independent small-domain oracle: constructor loops differ from producer's move loop.
import assert from'node:assert/strict';import{Database}from'bun:sqlite';import{readFileSync,statSync,openSync,closeSync,readSync}from'node:fs';import{createHash}from'node:crypto';import{resolve}from'node:path';import{pathToFileURL}from'node:url';
const [universeArg,engineArg,receiptArg]=process.argv.slice(2);
function sha(path){const fd=openSync(path,'r'),h=createHash('sha256'),buffer=Buffer.alloc(65536);try{let n;while((n=readSync(fd,buffer,0,buffer.length,null))>0)h.update(buffer.subarray(0,n));return h.digest('hex');}finally{closeSync(fd);}}
assert(statSync(universeArg).size<=1048576&&statSync(receiptArg).size<=1048576);
const pin=readFileSync(new URL('../toolchain.env',import.meta.url),'utf8');assert.equal(process.versions.bun,pin.match(/^BUN_VERSION=(.+)$/m)[1]);
const engineSha256=sha(engineArg);assert.equal(engineSha256,'b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07');
const u=JSON.parse(readFileSync(universeArg)),r=JSON.parse(readFileSync(receiptArg)),{default:G}=await import(pathToFileURL(resolve(engineArg))),keys=[...'abcdefghij'],pieces=['O','I','S','Z','T','L','J'],rots=['R0','R90','R180','R270'],hash=b=>createHash('sha256').update(b).digest('hex'),expected=new Map();let calls=0,draws=0;
assert.equal(u.status,'FROZEN_UNCERTIFIED_STATE_UNIVERSE');assert(Number.isInteger(u.nodes)&&u.nodes>=1&&u.nodes<=2000000);
assert.equal(sha(u.database),u.databaseSha256);assert.equal(r.databaseSha256,u.databaseSha256);const db=new Database(u.database,{readonly:true});db.exec('PRAGMA query_only=ON;PRAGMA cache_size=-8192;PRAGMA mmap_size=0;PRAGMA temp_store=FILE');const lookup=db.query('SELECT id FROM nodes WHERE state=?');
assert(Number.isInteger(r.low)&&Number.isInteger(r.high)&&r.low>=1&&r.high<=u.nodes&&r.high-r.low+1===r.nodes&&r.nodes>=1&&r.nodes<=2048);
assert.equal(r.recordBytes,12);assert(statSync(r.file).size<=8388608);const raw=readFileSync(r.file);assert.equal(raw.length,r.bytes);assert.equal(hash(raw),r.sha256);assert.equal(raw.length,r.edges*12);assert(r.edges<=r.nodes*280);let nodes=0;
for(const row of db.query('SELECT id,state FROM nodes WHERE id BETWEEN ? AND ? ORDER BY id').iterate(r.low,r.high)){
 assert.equal(row.id,r.low+nodes);nodes++;assert(nodes<=r.nodes);assert.equal(row.state.length,44);const b=Buffer.from(row.state),ws=Array.from({length:11},(_,i)=>b.readUInt32LE(i*4)),state={$:'State',board:{$:'Board',...Object.fromEntries(keys.map((key,i)=>[key,ws[i]]))},remaining:ws[10]};assert(ws[10]<=127);assert.equal(G.full_rows(state.board),0);assert.equal(G.is_lost(state.board),false);
 for(let p=0;p<7;p++){
  const draw=G.draw(state,{$:pieces[p]});if(draw.$==='None')continue;draws++;
  for(let rot=0;rot<4;rot++)for(let col=0;col<10;col++){
   calls++;const actual=G.play(draw.value,{$:rots[rot]},col);if(actual.$!=='Played')continue;const next=Buffer.alloc(44);keys.forEach((key,i)=>next.writeUInt32LE(actual.state.board[key],4*i));next.writeUInt32LE(actual.state.remaining,40);const child=lookup.get(next);if(!child)continue;assert(Number.isInteger(child.id)&&child.id>=1&&child.id<=u.nodes);const k=row.id+':'+p+':'+child.id,move=rot*10+col;expected.set(k,Math.min(expected.get(k)??40,move));
  }
 }
}
const found=new Map();for(let off=0;off<raw.length;off+=12){const parent=raw.readUInt32LE(off),child=raw.readUInt32LE(off+4),code=raw.readUInt32LE(off+8),p=Math.floor(code/40),move=code%40;assert(p<7&&move<40);const k=parent+':'+p+':'+child;assert(!found.has(k));found.set(k,move);}
assert.equal(nodes,r.nodes);assert.deepEqual([...found].sort(),[...expected].sort());assert.equal(calls,r.gameCalls);assert.equal(draws,r.draws);db.close();assert.equal(sha(engineArg),engineSha256);const result={status:'PASS',sourceSha256:hash(readFileSync(new URL(import.meta.url))),receiptSha256:hash(readFileSync(receiptArg)),engineSha256,databaseSha256:u.databaseSha256,nodes:r.nodes,calls,edges:found.size,allAlternativeCoverage:true,scope:'Independent finite small-domain or shard coverage oracle using actual Game. No universal backend, empty-universe or safe-set theorem.'};console.log(JSON.stringify(result));
