#!/usr/bin/env python3
"""Deduplicate replayed variable-duration endpoint records with bounded SQLite cache."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import struct

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('receipt',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
if args.receipt.stat().st_size>1024*1024: parser.error('oversized frontier receipt')
partial=args.output.with_suffix(args.output.suffix+'.partial')
if args.output.exists() or partial.exists() or args.output.with_suffix(args.output.suffix+'.json').exists(): parser.error('use a fresh census path')
def sha(path):
 digest=hashlib.sha256()
 with Path(path).open('rb') as stream:
  while chunk:=stream.read(65536): digest.update(chunk)
 return digest.hexdigest()
receipt=json.loads(args.receipt.read_text())
if receipt.get('format')!='tetris-dag-frontier-edges-v1' or receipt.get('status')!='ACCEPTED_FINITE_ENDPOINT_EDGES' or receipt.get('recordBytes')!=48: parser.error('invalid frontier receipt')
report=json.loads(Path(receipt['report']).read_text())
if sha(receipt['report'])!=receipt['reportSha256'] or sha(receipt['acceptance'])!=receipt['acceptanceSha256'] or report['table']['sha256']!=receipt['tableSha256']: parser.error('stale frontier receipt')
if receipt['start']!=report['start'] or receipt['depth']!=report['depth'] or receipt['height']!=report['height'] or receipt['target']!=report.get('target','boundary') or receipt['termination']!=report.get('termination','exact'): parser.error('frontier objective mismatch')
source=Path(receipt['leafFile']);expected=receipt['terminalEdges']
if type(expected) is not int or expected<1 or source.stat().st_size!=expected*48: parser.error('invalid frontier record count')
start=receipt['start'];phase=sum(w.bit_count() for w in start[:10])%10;first=start[10].bit_count() if start[10] else 7
args.output.parent.mkdir(parents=True,exist_ok=True)
db=sqlite3.connect(partial)
db.execute('PRAGMA cache_size=-8192');db.execute('PRAGMA temp_store=FILE');db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
db.execute('CREATE TABLE endpoints(state BLOB NOT NULL CHECK(length(state)=44),placements INTEGER NOT NULL,PRIMARY KEY(state,placements)) WITHOUT ROWID')
records=0;digest=hashlib.sha256();durations=Counter()
with source.open('rb') as stream:
 while chunk:=stream.read(48*4096):
  assert len(chunk)%48==0,'truncated frontier records';digest.update(chunk);batch=[]
  for offset in range(0,len(chunk),48):
   record=chunk[offset:offset+48];words=struct.unpack('<12I',record);columns=words[:10];bag=words[10];duration=words[11]
   assert bag==0 and 1<=duration<=receipt['depth'] and duration>=first and (duration-first)%7==0,'duration/bag mismatch'
   assert all(c<1<<20 and c.bit_length()<=receipt['height'] for c in columns),'endpoint height/overflow'
   full=0xffffffff
   for c in columns: full&=c
   assert full==0,'full row in endpoint'
   assert sum(c.bit_count() for c in columns)%10==(phase+4*duration)%10,'endpoint phase mismatch'
   if receipt['target']=='solid': assert all(c&(c+1)==0 for c in columns),'non-solid endpoint'
   assert receipt['termination'] in ['exact','bounded'] and (receipt['termination']=='bounded' or duration==receipt['depth']),'early exact endpoint'
   batch.append((record[:44],duration));durations[duration]+=1
  db.executemany('INSERT OR IGNORE INTO endpoints VALUES (?,?)',batch);records+=len(batch);db.commit()
assert records==expected and digest.hexdigest()==receipt['leafSha256'],'frontier digest/count mismatch'
assert {str(k):v for k,v in sorted(durations.items())}==receipt['durations'],'frontier duration histogram mismatch'
unique_pairs=db.execute('SELECT COUNT(*) FROM endpoints').fetchone()[0]
unique_states=db.execute('SELECT COUNT(*) FROM (SELECT state FROM endpoints GROUP BY state)').fetchone()[0]
pairs_by_duration=dict(db.execute('SELECT placements,COUNT(*) FROM endpoints GROUP BY placements').fetchall())
cells=Counter()
for (state,) in db.execute('SELECT state FROM endpoints GROUP BY state'):
 cells[sum(c.bit_count() for c in struct.unpack('<11I',state)[:10])]+=1
db.commit();db.close();partial.rename(args.output)
evidence={'format':'tetris-variable-frontier-census-v1','status':'ACCEPTED_FINITE_CANDIDATE_CENSUS','receipt':str(args.receipt.resolve()),'receiptSha256':sha(args.receipt),'recordCount':records,'uniqueStates':unique_states,'uniqueStateDurations':unique_pairs,'physicalEdgesByDuration':dict(sorted(durations.items())),'uniquePairsByDuration':pairs_by_duration,'uniqueStatesByCells':dict(sorted(cells.items())),'sqliteCacheMiB':8,'chunkRecords':4096,'databaseBytes':args.output.stat().st_size,'databaseSha256':sha(args.output),'sourceSha256':sha(__file__),'scope':'Exact complete-state/duration deduplication from replayed finite terminal edges. No logical order counts, continuation or safe-family closure.'}
args.output.with_suffix(args.output.suffix+'.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(evidence),flush=True)
