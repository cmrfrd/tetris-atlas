#!/usr/bin/env python3
"""Build the pure inverse API and check finite streaming/range/cap controls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, copy, hashlib, json, re, resource, struct, subprocess, tempfile, time

project = Path(__file__).resolve().parents[1]
root = project.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,help='fresh output directory (default: fresh artifacts subdirectory)')
args = parser.parse_args()
if args.out:
    out=args.out.resolve();out.mkdir()
else:
    out=Path(tempfile.mkdtemp(prefix='bend-inverse-carrier-',dir=root/'artifacts'))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def identity(path):return {'file':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def run(command,log,timeout=50,accepted=True,expected=None):
    start=time.monotonic()
    with log.open('w') as stream:
        r=subprocess.run(list(map(str,command)),cwd=root,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    if accepted:
        assert r.returncode==0,(command,log.read_text())
    else:
        assert r.returncode!=0,(command,log.read_text())
        assert expected and expected in log.read_text(),(expected,log.read_text())
    return {'exit':r.returncode,'seconds':time.monotonic()-start,'log':str(log),'sha256':sha(log)}

tooling_names=['research/check-inverse-carrier.py','research/check-inverse-carrier.mjs',
               'research/scan-inverse.mjs','research/inverse-carrier.mjs','research/disk-suffix-plans.mjs',
               'scripts/check.py','scripts/bend','scripts/common.sh','toolchain.env']
tooling={name:{'bytes':(project/name).stat().st_size,'sha256':sha(project/name)} for name in tooling_names}
sources={}
pending=[project/'research/InverseApi.bend']
while pending:
    path=pending.pop().resolve();name=str(path.relative_to(project))
    if name in sources:continue
    sources[name]={'bytes':path.stat().st_size,'sha256':sha(path)}
    for target in re.findall(r'^import\s+(\S+)',path.read_text(),re.M):
        if target!='Base':pending.append(path.parent/target)
check=run(['python3',project/'scripts/check.py',project/'research/InverseApi.bend','--check-only'],out/'api-check.log',timeout=65)
assert 'ALL PROOFS CHECK' in Path(check['log']).read_text().splitlines()
api=out/'api.mjs';game=out/'game.mjs'
compiles=[run([project/'scripts/bend',project/'research/InverseApi.bend','-o',api],out/'compile-api.log'),
          run([project/'scripts/bend',project/'Tetris/Game.bend','-o',game],out/'compile-game.log')]
assert sha(game)=='b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07'
base=root/'artifacts/toolchains/bend2/bend2/base.bend'
build={'format':'tetris-inverse-api-build-v1','compilerRevision':'0e2f38f759cc830849e489307f3d256a7d148288',
       'bunVersion':'1.3.9','api':identity(api),'game':identity(game),'base':identity(base),
       'sources':sources,'check':check,'compiles':compiles}
build_path=out/'build.json';write(build_path,build)
bun=['bun','--smol','--no-env-file','--config='+str(project/'scripts/bunfig.toml'),'--no-install']
limits={'work':16000000,'milliseconds':40000,'rows':65536}
o_child=[3,3,0,0,0,0,0,0,0,0,126]
jobs=[]
def job(name,queries,bounds=limits):
    config=out/(name+'.json');write(config,{'format':'tetris-inverse-queries-v1','limits':bounds,'queries':queries})
    folder=out/name
    return {'name':name,'config':str(config),'folder':str(folder),'report':str(folder/'report.json')}
jobs.append(job('whole',[{'child':o_child,'piece':0}]))
for i in range(4):jobs.append(job('part-'+str(i),[{'child':o_child,'piece':0,'first':480*i,'count':480}]))
jobs.append(job('shared-row-cap',[{'child':o_child,'piece':0},{'child':o_child,'piece':0}],dict(limits,rows=97)))
jobs.append(job('zero-work',[{'child':o_child,'piece':0}],dict(limits,work=0)))
jobs.append(job('zero-time',[{'child':o_child,'piece':0}],dict(limits,milliseconds=0)))
def execute(item):
    return run(bun+[project/'research/scan-inverse.mjs',build_path,item['config'],item['folder']],out/(item['name']+'.log'))
# The four disjoint ranges really execute as four Game processes, without a fifth.
parallel_start=time.monotonic()
with ThreadPoolExecutor(max_workers=4) as pool:
    parallel=list(pool.map(execute,jobs[1:5]))
parallel_seconds=time.monotonic()-parallel_start
serial=[execute(item) for item in [jobs[0],*jobs[5:]]]
# Feed every byte of the real streamed exports to the independent scalar/Game controls.
deliveries=out/'deliveries.json';write(deliveries,jobs)
fixture_path=out/'fixtures.json'
fixture=run(bun+[project/'research/check-inverse-carrier.mjs',api,game,fixture_path,deliveries],out/'fixtures.log')
controls=json.loads(fixture_path.read_text());assert controls['status']=='PASS_FINITE_INVERSE_CARRIER_CONTROLS'
# CLI boundaries fail closed, including reusing an existing output and a rebound build.
negative=[]
negative.append(run(bun+[project/'research/scan-inverse.mjs',build_path,jobs[0]['config'],jobs[0]['folder']],out/'refuse-overwrite.log',accepted=False,expected='EEXIST'))
bad=json.loads(build_path.read_text());bad['api']['sha256']='0'*64;badbuild=out/'bad-build.json';write(badbuild,bad)
negative.append(run(bun+[project/'research/scan-inverse.mjs',badbuild,jobs[0]['config'],out/'bad-build'],out/'bad-build.log',accepted=False,expected='BUILD_FILE_IDENTITY'))
badinput=out/'bad-state.json';write(badinput,{'format':'tetris-inverse-queries-v1','limits':limits,'queries':[{'child':[-1]*11,'piece':0}]})
negative.append(run(bun+[project/'research/scan-inverse.mjs',build_path,badinput,out/'bad-state'],out/'bad-state.log',accepted=False,expected='STATE_WORDS'))
# Four actual worker outputs cover the full slot interval exactly once.
parts=[json.loads(Path(item['report']).read_text()) for item in jobs[1:5]]
whole=json.loads(Path(jobs[0]['report']).read_text())
assert [p['queries'][0]['first'] for p in parts]==[0,480,960,1440]
assert all(p['status']=='COMPLETE_RANGES' and p['queries'][0]['count']==480 for p in parts)
assert b''.join(Path(p['edges']['file']).read_bytes() for p in parts)==Path(whole['edges']['file']).read_bytes()
# Corrupt real exported bytes and rebind their digests/counters. The independent
# semantic checker must reject, rather than merely noticing an obsolete hash.
whole_bytes=Path(whole['edges']['file']).read_bytes()
for name,message in [('missing-edge','COMPLETE_EDGE_ENUMERATION'),('duplicate-edge','COMPLETE_EDGE_ENUMERATION'),
                     ('wrong-lines','EXPORTED_LINE_COUNT'),('wrong-bag','EXPORTED_PARENT_ADMISSION')]:
    folder=out/name;folder.mkdir(); changed=copy.deepcopy(whole);data=bytearray(whole_bytes)
    if name=='missing-edge':del data[-60:]
    elif name=='duplicate-edge':data.extend(data[:60])
    elif name=='wrong-lines':struct.pack_into('<I',data,56,struct.unpack_from('<I',data,56)[0]^1)
    else:struct.pack_into('<I',data,52,struct.unpack_from('<I',data,52)[0]^128)
    file=folder/'edges.bin';file.write_bytes(data)
    rows=len(data)//60
    changed['edges']={'file':str(file),'rowBytes':60,'rows':rows,'bytes':len(data),'sha256':sha(file)}
    changed['queries'][0]['emitted']=rows;changed['resources']['rows']=rows
    changed_report=folder/'report.json';write(changed_report,changed)
    cases=out/(name+'-deliveries.json');write(cases,[dict(jobs[0],report=str(changed_report))])
    negative.append(run(bun+[project/'research/check-inverse-carrier.mjs',api,game,out/(name+'-accepted.json'),cases,'--exports-only'],out/(name+'.log'),accepted=False,expected=message))
# Prefix output cannot be promoted to a complete range by editing the receipt.
partial=copy.deepcopy(json.loads(Path(jobs[5]['report']).read_text()))
partial['status']='COMPLETE_RANGES'
partial['queries'][1]=dict(whole['queries'][0],emitted=1)
folder=out/'false-complete';folder.mkdir();file=folder/'edges.bin';file.write_bytes(Path(partial['edges']['file']).read_bytes())
partial['edges']['file']=str(file);changed_report=folder/'report.json';write(changed_report,partial)
cases=out/'false-complete-deliveries.json';write(cases,[dict(jobs[5],report=str(changed_report))])
negative.append(run(bun+[project/'research/check-inverse-carrier.mjs',api,game,out/'false-complete-accepted.json',cases,'--exports-only'],out/'false-complete.log',accepted=False,expected='COMPLETE_EDGE_ENUMERATION'))
for name,change,message in [('null-range',{'first':None},'SLOT_RANGE'),('silent-height-cut',{'height':8},'QUERY_FIELDS')]:
    config=out/(name+'.json');write(config,{'format':'tetris-inverse-queries-v1','limits':limits,'queries':[dict(child=o_child,piece=0,**change)]})
    negative.append(run(bun+[project/'research/scan-inverse.mjs',build_path,config,out/name],out/(name+'.log'),accepted=False,expected=message))
for name,item in {**sources,**tooling}.items():assert sha(project/name)==item['sha256'],name
for item in [build['api'],build['game'],build['base']]:assert sha(item['file'])==item['sha256']
report={'status':'PASS_INVERSE_CARRIER_TOOLING','build':str(build_path),'buildSHA256':sha(build_path),
        'tooling':tooling,'fixtures':controls,'fixtureCommand':fixture,'parallelCommands':parallel,'parallelSeconds':parallel_seconds,
        'serialCommands':serial,'negativeCommands':negative,'deliveries':jobs,'maximumGameWorkers':4,
        'childMaxRSS':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        'scope':'Finite complete range/export/scalar/replay/cap controls; no universal host/backend correspondence, Program admission, safe closure or initial-entry theorem.'}
write(out/'report.json',report)
print(json.dumps({'status':report['status'],'controls':len(controls['controls']),
                  'report':str(out/'report.json'),'parallelSeconds':parallel_seconds}))
