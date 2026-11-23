#!/usr/bin/env python3
"""Finite producer controls; real Program admission uses the separate full wrapper."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sqlite3
import struct
import sys
import tempfile

sys.dont_write_bytecode = True
project = Path(__file__).resolve().parents[1]
out = Path(tempfile.mkdtemp(prefix='bend-inverse-programs-',dir=project.parent/'artifacts'))
spec = importlib.util.spec_from_file_location('inverse_programs_controls',project/'research/inverse-programs.py')
producer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(producer)
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks = []


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')
    return path


def refuse(label,action,message=None):
    try:
        action()
    except AssertionError as error:
        if message:
            assert message in str(error),(label,str(error))
        checks.append(label)
    else:
        raise AssertionError('accepted '+label)


target = out/'target.sqlite'
with sqlite3.connect(target) as db:
    db.execute('CREATE TABLE states(key BLOB PRIMARY KEY) WITHOUT ROWID')
    db.execute('INSERT INTO states VALUES(?)',(bytes(10),))
descriptor = write(out/'target.json',dict(format='exact-exhausted-height8-sqlite-v1',file=str(target),states=1,keyBytes=10,sha256=sha(target)))


def fixture(name,values):
    folder=out/name;folder.mkdir();raw=folder/'raw';raw.mkdir()
    input_path=write(folder/'queries.json',{'queries':[{'child':[0]*11,'piece':p} for p in range(7)]})
    data=b''.join(struct.pack('<15I',*words) for words in values)
    (raw/'edges.bin').write_bytes(data)
    write(raw/'report.json',dict(status='COMPLETE_RANGES',queries=[{}]*7,identities={'input':sha(input_path)},edges=dict(rowBytes=60,rows=len(values),bytes=len(data),file=str(raw/'edges.bin'),sha256=sha(raw/'edges.bin')),
                               fixture='Synthetic schema/producer input only; no traversal coverage receipt.'))
    plan=write(folder/'plan.json',dict(status='FROZEN_FULL_R_ONE_STEP_REQUESTS',queries=7,jobs=[dict(first=0,count=7,input=str(input_path),inputSHA256=sha(input_path),out=str(raw))],fixture=True))
    return folder,plan


def catalog(folder,plan,report):
    path=folder/'routed/report.json'
    return write(folder/'routes.json',dict(format='tetris-inverse-routes-v1',buckets=32,queries=7,scanPlan=str(plan),scanPlanSha256=sha(plan),routes=[dict(file=str(path),sha256=sha(path))],
         targetDescriptor=str(descriptor),targetDescriptorSha256=sha(descriptor),targetDatabaseSha256=sha(target),engineSha256='b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07'))


o=[0,0]+[3]*8+[1]
t=[262144,0,262144]+[786432]*7+[16]
records=[[0,45,3,*o,2],[0,525,3,*o,2],[4,9,3,*t,2]]
folder,plan=fixture('positive',records)
routed=producer.route(plan,0,folder/'routed')
assert routed['rows']==3 and routed['peakOutputHandles']<=6
assert sum(part['rows'] for part in routed['parts'])==3
for record in records:
    state=struct.pack('<11I',*record[3:14]);bucket=hashlib.sha256(state).digest()[0]%32
    assert producer.part_of(state)==bucket
    assert struct.pack('<15I',*record) in Path(routed['parts'][bucket]['file']).read_bytes()
checks.append('complete record routing preserves all full words')
cat=catalog(folder,plan,routed);outputs=[]
for bucket in range(32):
    result=producer.source(cat,bucket,folder/f'source-{bucket:02}')
    if result['status']=='EMPTY_BUCKET':
        assert result['rows']==0 and not (folder/f'source-{bucket:02}'/'nodes.bin').exists()
    else:
        assert result['status']=='UNTRUSTED_INVERSE_PROGRAM_SOURCE'
        outputs.append(result)
assert sum(r['table']['rows'] for r in outputs)==2
assert sum(r['packedRows'] for r in outputs)==1 and sum(r['globallyGappedRows'] for r in outputs)==1
seen={}
for result in outputs:
    data=Path(result['table']['file']).read_bytes()
    for at in range(0,len(data),104):
        words=struct.unpack_from('<26I',data,at);seen[words[:11]]=words
assert seen[tuple(o)][11:]==(1,0,40,40,40,40,40,40,0,0,0,0,0,0,0)
assert seen[tuple(t)][11:]==(1,40,40,40,40,0,40,40,0,0,0,0,0,0,0)
checks.extend(['exact parent grouping chooses first move rather than an alias','complete unavailable-choice sentinel and zero-reference fields','gapped live high words remain intact and marked separately','empty buckets emit no Program table'])
# Repeated output is refused, preserving prior bytes.
original=sha(Path(outputs[0]['table']['file']))
try:producer.route(plan,0,folder/'routed')
except FileExistsError:checks.append('fresh path required')
else:raise AssertionError('overwrote route')
assert sha(Path(outputs[0]['table']['file']))==original
bad=records.copy();bad[0]=bad[0].copy();bad[0][13]=129
f,p=fixture('bad-bag',bad)
refuse('parent bag high bits rejected',lambda:producer.route(p,0,f/'routed'),'SINGLE_PIECE_PARENT')
f,p=fixture('duplicate-occurrence',[records[0],records[0]])
refuse('duplicate occurrence positions rejected',lambda:producer.route(p,0,f/'routed'),'OCCURRENCE_ORDER')
f,p=fixture('stale-digest',[records[0]])
with (f/'raw/edges.bin').open('ab') as stream:stream.write(b'x')
refuse('wrong physical input length rejected',lambda:producer.route(p,0,f/'routed'))
f,p=fixture('wrong-digest',[records[0]])
data=bytearray((f/'raw/edges.bin').read_bytes());data[12]^=1;(f/'raw/edges.bin').write_bytes(data)
refuse('rebound raw bytes require matching digest',lambda:producer.route(p,0,f/'routed'),'EDGE_IDENTITY')
# Missing routes cannot form a full declared route catalog.
bad= json.loads(cat.read_text());bad['routes']=bad['routes']*2
badcat=write(folder/'bad-catalog.json',bad)
refuse('wrong route coverage rejected',lambda:producer.source(badcat,0,folder/'bad-source'),'ROUTE_COVERAGE')
# The source input cap is checked before reading a purported huge part.
part_bucket=next(i for i,p in enumerate(routed['parts']) if p['rows'])
changed=json.loads((folder/'routed/report.json').read_text());changed['parts'][part_bucket]['rows']=262145
changed_path=write(folder/'too-many-route.json',changed);bad=json.loads(cat.read_text());bad['routes']=[dict(file=str(changed_path),sha256=sha(changed_path))]
badcat=write(folder/'too-many-catalog.json',bad)
refuse('bucket input cap rejects oversized claim',lambda:producer.source(badcat,part_bucket,folder/'too-many-source'),'BUCKET_INPUT_CAP_UNKNOWN')
# High columns are never silently narrowed to the ten-byte target encoding.
high=records[0].copy();high[3]=1<<31
f,p=fixture('high-word',[high]);r=producer.route(p,0,f/'routed');c=catalog(f,p,r)
bucket=producer.part_of(struct.pack('<11I',*high[3:14]));raw=Path(r['parts'][bucket]['file']).read_bytes();assert struct.unpack_from('<I',raw,12)[0]==1<<31
refuse('non-live parent is rejected rather than narrowed',lambda:producer.source(c,bucket,f/'high-source'))
# Exercise all32 output buckets and LRU handle eviction with independent hashes.
spread=[]
for wanted in range(32):
    nonce=0
    while True:
        words=[nonce]+[0]*9+[1]
        if hashlib.sha256(struct.pack('<11I',*words)).digest()[0]%32==wanted:break
        nonce+=1
    spread.append([0,wanted,0,*words,0])
f,p=fixture('all-buckets',spread);r=producer.route(p,0,f/'routed')
assert r['peakOutputHandles']==6 and all(part['rows']==1 for part in r['parts'])
for b,part in enumerate(r['parts']):assert Path(part['file']).read_bytes()==struct.pack('<15I',*spread[b])
checks.append('all buckets and six-handle eviction preserve exact records')
# A nonzero job origin changes every local query ordinal, without truncation.
f,p=fixture('offset',records);v=json.loads(p.read_text());v['queries']=14;v['jobs'].append(dict(v['jobs'][0],first=7));write(p,v)
r=producer.route(p,1,f/'routed')
for record in records:
    expected=record.copy();expected[0]+=7
    bucket=hashlib.sha256(struct.pack('<11I',*record[3:14])).digest()[0]%32
    assert struct.pack('<15I',*expected) in Path(r['parts'][bucket]['file']).read_bytes()
checks.append('nonzero global query offsets preserved')
# Hit the actual65,536-row boundary without weakening the production cap.
# These are synthetic untrusted offers; none claim Game or traversal acceptance.
f=out/'row-cap';f.mkdir();empty=f/'empty.bin';empty.write_bytes(b'')
p=write(f/'plan.json',dict(queries=3,jobs=[dict(first=0,count=2),dict(first=2,count=1)]))
files=[f/'a.bin',f/'b.bin'];handles=[x.open('xb') for x in files];found=0;nonce=0
try:
    while found<65537:
        q=found//30720;words=[nonce&0xfffff,nonce>>20]+[0]*8+[1<<q];nonce+=1
        state=struct.pack('<11I',*words)
        if hashlib.sha256(state).digest()[0]%32:continue
        position=found%30720
        handles[0 if q<2 else 1].write(struct.pack('<15I',q,position//16,position%16,*words,0));found+=1
finally:
    for handle in handles:handle.close()
route_entries=[]
for i,(file,first,count) in enumerate(zip(files,[0,2],[61440,4097],strict=True)):
    parts=[dict(bucket=b,file=str(empty),rows=0,bytes=0,sha256=sha(empty)) for b in range(32)]
    parts[0]=dict(bucket=0,file=str(file),rows=count,bytes=count*60,sha256=sha(file))
    r=write(f/('route-'+str(i)+'.json'),dict(status='ROUTED_UNTRUSTED_INVERSE_OCCURRENCES',buckets=32,job=i,first=first,identities={'plan':sha(p)},parts=parts))
    route_entries.append(dict(file=str(r),sha256=sha(r)))
c=write(f/'catalog.json',dict(format='tetris-inverse-routes-v1',buckets=32,queries=3,scanPlan=str(p),scanPlanSha256=sha(p),routes=route_entries))
r=producer.source(c,0,f/'source')
assert r==dict(status='UNKNOWN',reason='SOURCE_ROW_CAP',candidates=65537,inputRows=65537)
assert not (f/'source/nodes.bin').exists()
checks.append('65,537 unique raw parents stay UNKNOWN with no partial Program table')
# Every test fixture remains explicitly synthetic and untrusted. Semantic
# acceptance of the real complete source family is checked independently.
report=dict(status='PASS_INVERSE_PROGRAM_PRODUCER_CONTROLS',checks=checks,producerSha256=sha(project/'research/inverse-programs.py'),testSha256=sha(__file__),
            scope='Finite routing/grouping/choice/identity/cap controls. Synthetic inputs do not claim traversal coverage; generated tables still need full canonical Program admission.')
write(out/'report.json',report)
print(json.dumps(dict(status=report['status'],controls=len(checks),report=str(out/'report.json'))))
