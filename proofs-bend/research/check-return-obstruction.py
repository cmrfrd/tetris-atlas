#!/usr/bin/env python3
"""Self-contained actual-Game obstruction acceptance and semantic rejection controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import struct
import subprocess

project = Path(__file__).resolve().parents[1]
repo = project.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('out', type=Path, help='fresh artifact directory')
out = parser.parse_args().out.resolve()
out.mkdir(parents=True, exist_ok=False)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())
bun = ['bun', '--smol', '--no-env-file', '--config=' + str(project / 'scripts/bunfig.toml'), '--no-install']
producer = project / 'research/produce-return-obstruction.mjs'
verifier = project / 'research/verify-return-obstruction.mjs'
engine = out / 'game.mjs'
commands = []

def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')
    return path

def run(args, name, error=None):
    log = out / (name + '.log')
    with log.open('x') as stream:
        child = subprocess.Popen(['/usr/bin/time', '-l', *map(str, args)], cwd=repo,
                                 stdout=stream, stderr=stream, start_new_session=True)
        try:
            code = child.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(name + ' exceeded fifty wall seconds')
    assert (code == 0) == (error is None), (name, code, str(log))
    if error:
        assert error in log.read_text(), (name, str(log))
    commands.append(dict(name=name, exit=code, logSha256=sha(log)))

run([project / 'scripts/bend', project / 'Tetris/Game.bend', '-o', engine], 'compile-game')
fixtures = out / 'fixtures.mjs'
fixtures.write_text('''import assert from 'node:assert/strict';import{writeFileSync}from'node:fs';import{pathToFileURL}from'node:url';
const{default:G}=await import(pathToFileURL(process.argv[2])),kinds=[...'OISZTLJ'],rots=['R0','R90','R180','R270'],words=s=>[...'abcdefghij'].map(f=>s.board[f]).concat(s.remaining);
const flat=[{piece:0,move:0},{piece:1,move:2},{piece:2,move:6},{piece:3,move:0},{piece:4,move:3},{piece:5,move:7}],stack=kinds.slice(0,6).map((_,piece)=>({piece,move:0}));
function after(prefix){let state=G.init();for(const a of prefix){const d=G.draw(state,{$:kinds[a.piece]});assert.equal(d.$,'Some');const r=G.play(d.value,{$:rots[Math.floor(a.move/10)]},a.move%10);assert.equal(r.$,'Played');state=r.state;}return state;}
function finish(state,guard){const d=G.draw(state,{$:'J'});for(let code=0;code<40;code++){const r=G.play(d.value,{$:rots[Math.floor(code/10)]},code%10);if(r.$==='Played'&&(!guard||words(r.state).slice(0,10).every(x=>x<=255)))return{code,start:words(r.state)};}throw Error('missing fixture endpoint');}
const f=after(flat),s=after(stack);assert(words(s).slice(0,10).some(x=>x>255));writeFileSync(process.argv[3],JSON.stringify({flat:{prefix:flat,start:words(f),finish:finish(f,true)},two:{prefix:flat.slice(0,5),start:words(after(flat.slice(0,5)))},stack:{prefix:stack,start:words(s),finish:finish(s,false)}}));
''')
run([*bun, fixtures, engine, out / 'fixtures.json'], 'fixtures')
f = read(out / 'fixtures.json')

def target(name, keys):
    folder = out / name
    folder.mkdir()
    database = folder / 'target.sqlite'
    db = sqlite3.connect(database)
    db.execute('CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10)) WITHOUT ROWID')
    db.executemany('INSERT INTO states VALUES(?)', [(bytes(k),) for k in keys])
    db.commit()
    db.close()
    return write(folder / 'target.json', dict(format='exact-exhausted-height8-sqlite-v1',
        file=str(database), states=len(keys), keyBytes=10, sha256=sha(database)))

empty = target('empty', [])
hit = target('hit', [f['flat']['finish']['start'][:10]])
alias = target('alias', [[x & 255 for x in f['stack']['finish']['start'][:10]]])

def request(name, fixture, desc):
    return write(out / (name + '.json'), dict(format='tetris-current-bag-obstruction-request-v1',
        start=fixture['start'], prefix=fixture['prefix'], targetDescriptor=str(desc),
        targetDescriptorSha256=sha(desc), work=16000000, memo=32768, rowCap=65536))

def produce(name, req):
    run([*bun, producer, req, engine, out / name], name)
    return out / name / 'report.json'

def verify(name, req, report, error=None):
    run([*bun, verifier, req, engine, report, out / name], name, error)
    if error:
        assert not (out / name / 'report.json').exists()
    else:
        assert read(out / name / 'report.json')['status'] == 'PASS_COMPLETE_CURRENT_BAG_C_RETURN_OBSTRUCTION'

one_req = request('one-request', f['flat'], empty)
one = produce('one', one_req)
assert read(one)['certificate']['rows'] == 1
verify('one-checked', one_req, one)
two_req = request('two-request', f['two'], empty)
two = produce('two', two_req)
assert read(two)['certificate']['rows'] > 2
verify('two-checked', two_req, two)
positive_req = request('positive-request', f['flat'], hit)
positive = produce('positive', positive_req)
assert read(positive)['status'] == 'UNKNOWN_NO_NEGATIVE_CERTIFICATE' and read(positive)['certificate'] is None
# A real terminal added to the target invalidates the old refutation, with all hashes rebound.
value = read(one)
value.update(inputSha256=sha(positive_req), targetDescriptorSha256=sha(hit), targetDatabaseSha256=read(hit)['sha256'])
verify('target-extension', positive_req, write(out / 'target-extension.json', value), 'TERMINAL_IN_TARGET')

# Changes to all action obligations are tested against an otherwise valid two-level witness.
for name in ['missing-child', 'wrong-child', 'forward-reference', 'unavailable-piece', 'wrong-rank']:
    value = read(two)
    cert = value['certificate']
    data = bytearray(Path(cert['file']).read_bytes())
    root_at = (cert['root'] - 1) * 212
    if name in ['missing-child', 'wrong-child', 'forward-reference']:
        refs = struct.unpack_from('<40I', data, root_at + 52)
        code = next(i for i, ref in enumerate(refs) if ref)
        replacement = 0 if name == 'missing-child' else cert['root'] if name == 'forward-reference' else 2 if refs[code] == 1 else 1
        struct.pack_into('<I', data, root_at + 52 + code * 4, replacement)
    elif name == 'unavailable-piece':
        struct.pack_into('<I', data, root_at + 48, 0)
    else:
        struct.pack_into('<I', data, root_at + 44, 1)
    path = out / (name + '.bin')
    path.write_bytes(data)
    cert.update(file=str(path), sha256=sha(path))
    message = {'missing-child':'MISSING_CHILD','wrong-child':'CHILD_STATE','forward-reference':'FORWARD_REFERENCE',
               'unavailable-piece':'UNAVAILABLE_WITNESS_PIECE','wrong-rank':'RANK_MASK_MISMATCH'}[name]
    verify(name, two_req, write(out / (name + '.json'), value), message)

forged = read(two_req)
forged['prefix'][0]['move'] = 1
forged_req = write(out / 'forged-prefix-request.json', forged)
value = read(two)
value['inputSha256'] = sha(forged_req)
verify('forged-prefix', forged_req, write(out / 'forged-prefix.json', value), 'ACTUAL_PREFIX_MISMATCH')

# Full U32 columns must be guarded before compact SQL keys, even on an actual reachable prefix.
alias_req = request('alias-request', f['stack'], alias)
alias_proof = produce('alias-proof', alias_req)
assert read(alias_proof)['status'] == 'NEGATIVE_CANDIDATE'
verify('alias-checked', alias_req, alias_proof)
assert read(out / 'alias-checked/report.json')['guardMisses'] > 0

for name, limit, fixture, reason in [('work-cap', {'work':1}, f['flat'], 'WORK_LIMIT_UNKNOWN'),
                                     ('row-cap', {'rowCap':1}, f['two'], 'NEGATIVE_ROW_CAP_UNKNOWN')]:
    cfg = read(one_req if name == 'work-cap' else two_req)
    cfg.update(limit)
    report = produce(name, write(out / (name + '-request.json'), cfg))
    value = read(report)
    assert value['status'] == 'UNKNOWN_NO_NEGATIVE_CERTIFICATE' and value['reason'] == reason and value['certificate'] is None

before = sha(read(one)['certificate']['file'])
run([*bun, producer, one_req, engine, out / 'one'], 'preserve-completed-output', 'EEXIST')
assert sha(read(one)['certificate']['file']) == before
# Reuse is restricted to a prior whole root with the identical actual origin.
planner = project / 'research/plan-return-obstruction.py'
sources = write(out / 'plan-sources.json', dict(format='checked-whole-root-obstruction-sources-v1',
    sources=[dict(request=str(one_req), report=str(one), receipt=str(out / 'one-checked/report.json'))]))
changed_prefix = read(one_req)['prefix']
changed_prefix[0]['move'] = 1
jobs = write(out / 'plan-jobs.json', dict(format='current-bag-obstruction-batch-v1',
    horizon='current-bag-exact', engineSha256=sha(engine), targetDescriptor=str(empty),
    targetDescriptorSha256=sha(empty), roots=[dict(id=42, start=f['flat']['start'], prefix=f['flat']['prefix']),
        dict(id=43, start=f['flat']['start'], prefix=changed_prefix)]))
plan = out / 'plan.json'
run(['python3', planner, jobs, sources, plan], 'plan-known-root')
assert read(plan)['run'] == [43] and [x['id'] for x in read(plan)['skipped']] == [42]
for name, changes, message in [('plan-later-horizon', dict(horizon='bounded-refill'), 'EXACT_CURRENT_BAG_ONLY'),
    ('plan-changed-target', dict(targetDescriptor=str(hit), targetDescriptorSha256=sha(hit)), 'TARGET_IDENTITY_MISMATCH')]:
    request = write(out / (name + '-request.json'), {**read(jobs), **changes})
    run(['python3', planner, request, sources, out / (name + '.json')], name, message)
plan_before = sha(plan)
run(['python3', planner, jobs, sources, plan], 'plan-preserve-output', 'FRESH_OUTPUT_REQUIRED')
assert sha(plan) == plan_before
result = dict(status='PASS_RETURN_OBSTRUCTION_SEMANTIC_CONTROLS', sourceSha256=sha(__file__),
    producerSha256=sha(producer), verifierSha256=sha(verifier), plannerSha256=sha(planner), engineSha256=sha(engine),
    commands=commands, scope='Actual-Game positive obstruction fixtures and semantic rejection/resource/guard controls. '
    'Reviewed finite host checker; not a kernel/Bend soundness or foreign-backend theorem, survival or hard RSS bound.')
write(out / 'report.json', result)
print(json.dumps({k:v for k,v in result.items() if k != 'commands'}))
