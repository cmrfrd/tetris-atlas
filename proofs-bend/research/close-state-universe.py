"""Disk-backed greatest policy-closed subset of a frozen finite action graph."""
from pathlib import Path
import argparse,hashlib,json,sqlite3,struct,time
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--base',type=Path,default=Path('artifacts/pooled-closure'));parser.add_argument('--seconds',type=int,default=45);args=parser.parse_args();assert 1<=args.seconds<=50;base=args.base.resolve();begin=time.monotonic();
def read(path):
    path=Path(path)
    assert path.stat().st_size<=1048576,'oversized action-graph metadata'
    return json.loads(path.read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  while b:=f.read(65536):h.update(b)
 return h.hexdigest()
def time_left():return time.monotonic()-begin<args.seconds
closure_source_sha=sha(__file__);u=read(base/'universe.json');assert u['status']=='FROZEN_UNCERTIFIED_STATE_UNIVERSE';assert type(u['nodes'])is int and 1<=u['nodes']<=2000000;assert sha(u['database'])==u['databaseSha256'];g=read(base/'expansion/summary.json');assert g['status']=='ENUMERATED_UNTRUSTED_COMPLETE_ACTION_GRAPH';assert g['nodes']==u['nodes'];assert type(g['edges'])is int and 0<=g['edges']<=20000000;records=sorted(g['receipts'],key=lambda r:r['chunk']);assert[r['chunk']for r in records]==list(range((u['nodes']+2047)//2048));out=base/'closure';out.mkdir(exist_ok=True);file=out/'work.sqlite';db=sqlite3.connect(file);db.executescript('PRAGMA cache_size=-8192;PRAGMA temp_store=FILE;PRAGMA mmap_size=0;PRAGMA journal_mode=OFF;PRAGMA synchronous=OFF;CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT)WITHOUT ROWID;');db.execute('ATTACH DATABASE ? AS universe',(Path(u['database']).as_uri()+'?mode=ro',))
def put(k,v):db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(k,str(v)))
def get(k,fallback=None):
 row=db.execute('SELECT value FROM meta WHERE key=?',(k,)).fetchone();return row[0]if row else fallback
binding=sha(base/'expansion/summary.json')
if get('binding')is None:
 db.executescript('CREATE TABLE edges(parent INTEGER,piece INTEGER,child INTEGER,move INTEGER,PRIMARY KEY(parent,piece,child))WITHOUT ROWID;CREATE TABLE choices(parent INTEGER,piece INTEGER,remaining INTEGER,PRIMARY KEY(parent,piece))WITHOUT ROWID;CREATE TABLE active(id INTEGER PRIMARY KEY)WITHOUT ROWID;CREATE TABLE removed(id INTEGER PRIMARY KEY,rank INTEGER UNIQUE,piece INTEGER,processed INTEGER)WITHOUT ROWID;CREATE INDEX removal_queue ON removed(processed,id);CREATE TABLE imported(chunk INTEGER PRIMARY KEY,receipt_sha TEXT)WITHOUT ROWID;');put('binding',binding);put('closure_source_sha',closure_source_sha);put('universe_sha',sha(base/'universe.json'));put('phase','IMPORT');put('initHigh',0);put('rank',0);put('processed',0);db.commit()
assert get('closure_source_sha')==closure_source_sha and get('binding')==binding and get('universe_sha')==sha(base/'universe.json');phase=get('phase')
if phase=='IMPORT':
 for item in records:
  if not time_left():break
  old=db.execute('SELECT receipt_sha FROM imported WHERE chunk=?',(item['chunk'],)).fetchone()
  if old:assert old[0]==item['receiptSha256'];continue
  assert sha(item['receipt'])==item['receiptSha256'];r=read(item['receipt']);assert r['databaseSha256']==u['databaseSha256'];assert r['low']==r['chunk']*2048+1 and r['high']==min(u['nodes'],(r['chunk']+1)*2048);assert Path(r['file']).stat().st_size==r['edges']*12<=8388608;assert sha(r['file'])==r['sha256'];last_parent=0;bag=0;count=0
  with Path(r['file']).open('rb')as f:
   while chunk:=f.read(12*512):
    assert len(chunk)%12==0;batch=[]
    for parent,child,code in struct.iter_unpack('<3I',chunk):
     piece,move=divmod(code,40);assert r['low']<=parent<=r['high']and 1<=child<=u['nodes']and 0<=piece<7 and parent>=last_parent
     if parent!=last_parent:
      state=db.execute('SELECT state FROM universe.nodes WHERE id=?',(parent,)).fetchone()[0];bag=struct.unpack_from('<I',state,40)[0]or 127;last_parent=parent
     assert bag&(1<<piece);batch.append((parent,piece,child,move))
    db.executemany('INSERT INTO edges VALUES(?,?,?,?)',batch);count+=len(batch)
  assert count==r['edges'];db.execute('INSERT INTO imported VALUES(?,?)',(item['chunk'],item['receiptSha256']));db.commit()
 if db.execute('SELECT count(*)FROM imported').fetchone()[0]==len(records):
  assert db.execute('SELECT count(*)FROM edges').fetchone()[0]==g['edges'];put('phase','INDEX');db.commit();phase='INDEX'
if phase=='INDEX'and time_left():
 db.execute('CREATE INDEX IF NOT EXISTS child_edges ON edges(child,parent,piece)');db.execute('CREATE UNIQUE INDEX IF NOT EXISTS move_edges ON edges(parent,piece,move)');db.execute('INSERT INTO choices SELECT parent,piece,count(*)FROM edges GROUP BY parent,piece');put('phase','INIT');db.commit();phase='INIT'
if phase=='INIT':
 high=int(get('initHigh'))
 while high<u['nodes']and time_left():
  batch=db.execute('SELECT id,state FROM universe.nodes WHERE id>? ORDER BY id LIMIT 4096',(high,)).fetchall();assert batch
  obligations=[];active=[]
  for id,state in batch:
   bag=struct.unpack_from('<I',state,40)[0]or 127;assert 0<bag<=127;active.append((id,));obligations +=[(id,piece,0)for piece in range(7)if bag&(1<<piece)]
  db.executemany('INSERT INTO active VALUES(?)',active);db.executemany('INSERT OR IGNORE INTO choices VALUES(?,?,?)',obligations);high=batch[-1][0];put('initHigh',high);db.commit()
 if high==u['nodes']:
  rank=0
  for parent,piece in db.execute('SELECT parent,min(piece)FROM choices WHERE remaining=0 GROUP BY parent ORDER BY parent'):
   rank+=1;db.execute('INSERT INTO removed VALUES(?,?,?,0)',(parent,rank,piece))
  db.execute('DELETE FROM active WHERE id IN(SELECT id FROM removed)');put('rank',rank);put('phase','PROPAGATE');db.commit();phase='PROPAGATE'
if phase=='PROPAGATE':
 rank=int(get('rank'));processed=int(get('processed'))
 while time_left():
  todo=db.execute('SELECT id FROM removed WHERE processed=0 ORDER BY id LIMIT 256').fetchall()
  if not todo:put('phase','DONE');db.commit();phase='DONE';break
  for child,in todo:
   parents=db.execute('SELECT e.parent,e.piece FROM edges e JOIN active a ON a.id=e.parent WHERE e.child=? ORDER BY e.parent,e.piece',(child,)).fetchall()
   for parent,piece in parents:
    if db.execute('SELECT 1 FROM active WHERE id=?',(parent,)).fetchone()is None:continue
    db.execute('UPDATE choices SET remaining=remaining-1 WHERE parent=?AND piece=?',(parent,piece));remaining=db.execute('SELECT remaining FROM choices WHERE parent=?AND piece=?',(parent,piece)).fetchone()[0];assert remaining>=0
    if remaining==0:
     rank+=1;db.execute('DELETE FROM active WHERE id=?',(parent,));db.execute('INSERT INTO removed VALUES(?,?,?,0)',(parent,rank,piece))
   db.execute('UPDATE removed SET processed=1 WHERE id=?',(child,));processed+=1
  put('rank',rank);put('processed',processed);db.commit()
if phase=='DONE':
 assert db.execute('SELECT count(*)FROM active').fetchone()[0]+db.execute('SELECT count(*)FROM removed').fetchone()[0]==u['nodes']
 assert db.execute('SELECT 1 FROM choices c JOIN active a ON a.id=c.parent WHERE c.remaining<=0 LIMIT 1').fetchone()is None
 # An exact earlier-rank witness for each exclusion in this retained graph.
 assert db.execute('SELECT 1 FROM removed r JOIN edges e ON e.parent=r.id AND e.piece=r.piece LEFT JOIN removed c ON c.id=e.child WHERE c.rank IS NULL OR c.rank>=r.rank LIMIT 1').fetchone()is None
 assert db.execute('SELECT 1 FROM removed WHERE processed=0 LIMIT 1').fetchone()is None
 db.executescript('CREATE TABLE IF NOT EXISTS policy(parent INTEGER,piece INTEGER,child INTEGER,move INTEGER,PRIMARY KEY(parent,piece))WITHOUT ROWID;DELETE FROM policy;INSERT INTO policy SELECT e.parent,e.piece,e.child,e.move FROM edges e JOIN active a ON a.id=e.parent JOIN active b ON b.id=e.child WHERE e.move=(SELECT min(x.move)FROM edges x JOIN active y ON y.id=x.child WHERE x.parent=e.parent AND x.piece=e.piece);');db.commit()
active=db.execute('SELECT count(*)FROM active').fetchone()[0];removed=db.execute('SELECT count(*)FROM removed').fetchone()[0];init=db.execute('SELECT id FROM universe.nodes WHERE state=?',(struct.pack('<11I',*([0]*10+[127])),)).fetchone()[0];init_active=db.execute('SELECT 1 FROM active WHERE id=?',(init,)).fetchone()is not None
result={'status':('UNTRUSTED_NONEMPTY_POLICY_CANDIDATE'if active else'EMPTY_RETAINED_ACTION_GRAPH')if phase=='DONE'else'PARTIAL_UNKNOWN','phase':phase,'sourceSha256':sha(__file__),'universeSha256':sha(base/'universe.json'),'actionSummarySha256':binding,'sourcesImported':db.execute('SELECT count(*)FROM imported').fetchone()[0],'sourceChunks':len(records),'initializedNodes':int(get('initHigh')),'nodes':u['nodes'],'active':active,'removed':removed,'processedRemovals':int(get('processed')),'actualInitRetained':init_active,'seconds':time.monotonic()-begin,'scope':'Greatest closed subset of the retained finite action graph only. Nonempty output requires independent actual Game/visible-turn/closure acceptance. Empty output does not classify standard Tetris states as losing.'};db.close();assert sha(__file__)==closure_source_sha;result['database']=str(file);result['databaseBytes']=file.stat().st_size;result['databaseSha256']=sha(file);(out/'progress.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
