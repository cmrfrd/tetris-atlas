#!/usr/bin/env python3
"""Fresh actual-Game forest fixture, complete replay and semantic mutations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess

project = Path(__file__).resolve().parents[1]
repo = project.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('out', type=Path)
out = parser.parse_args().out.resolve()
out.mkdir(parents=True, exist_ok=False)
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bun = ['bun', '--smol', '--no-env-file', '--config=' + str(project / 'scripts/bunfig.toml'), '--no-install']
commands = []


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')
    return path


def run(argv, name, error=None):
    log = out / (name + '.log')
    with log.open('x') as stream:
        child = subprocess.Popen(['/usr/bin/time', '-l', *map(str, argv)], cwd=repo,
                                 stdout=stream, stderr=stream, start_new_session=True)
        try:
            code = child.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(name + ' exceeded fifty wall seconds')
    assert (code == 0) == (error is None), (name, code, str(log))
    if error:
        assert error in log.read_text(), (name, error, str(log))
    return dict(name=name, exit=code, logSha256=sha(log))


engine = out / 'game.mjs'
commands.append(run([project / 'scripts/bend', project / 'Tetris/Game.bend', '-o', engine], 'compile-game'))
database = out / 'empty.sqlite'
with sqlite3.connect(database) as db:
    db.execute('CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10)) WITHOUT ROWID')
descriptor = write(out / 'target.json', dict(format='exact-exhausted-height8-sqlite-v1',
    file=str(database), states=0, keyBytes=10, sha256=sha(database)))
fixture = out / 'fixture.mjs'
fixture.write_text('''import assert from 'node:assert/strict';import{writeFileSync}from'node:fs';import{pathToFileURL}from'node:url';
const{default:G}=await import(pathToFileURL(process.argv[2])),kinds=[...'OISZTLJ'],rots=['R0','R90','R180','R270'],words=s=>[...'abcdefghij'].map(f=>s.board[f]).concat(s.remaining);
const prefix=[{piece:2,move:0},{piece:3,move:3},{piece:4,move:6},{piece:5,move:0},{piece:6,move:7}];let state=G.init();
for(const a of prefix){const d=G.draw(state,{$:kinds[a.piece]});assert.equal(d.$,'Some');const r=G.play(d.value,{$:rots[Math.floor(a.move/10)]},a.move%10);assert.equal(r.$,'Played');state=r.state;}
assert.equal(state.remaining,3);const node={id:'root',start:words(state),prefix,piece:0,children:[]},components=[],seen=new Map();let terminal=null;
const draw=G.draw(state,{$:'O'});for(let move=0;move<40;move++){const r=G.play(draw.value,{$:rots[Math.floor(move/10)]},move%10);if(r.$!=='Played'){node.children.push(null);continue;}const key=JSON.stringify(words(r.state));let id=seen.get(key);if(id===undefined){id='c'+components.length;components.push({id,start:words(r.state),prefix:[...prefix,{piece:0,move}]});seen.set(key,id);}
node.children.push(id);const last=G.draw(r.state,{$:'I'});for(let m=0;m<40&&!terminal;m++){const end=G.play(last.value,{$:rots[Math.floor(m/10)]},m%10);if(end.$==='Played'&&words(end.state).slice(0,10).every(x=>x<=255))terminal=words(end.state);}}
assert(terminal);writeFileSync(process.argv[3],JSON.stringify({node,components,terminal}));
''')
commands.append(run([*bun, fixture, engine, out / 'fixture.json'], 'fixture'))
data = read(out / 'fixture.json')
producer = project / 'research/produce-return-obstruction.mjs'
checker = project / 'research/check-return-obstruction-forest.py'


def produce(item):
    request = write(out / (item['id'] + '-request.json'), dict(
        format='tetris-current-bag-obstruction-request-v1', start=item['start'], prefix=item['prefix'],
        targetDescriptor=str(descriptor), targetDescriptorSha256=sha(descriptor), work=4000000, memo=32768, rowCap=65536))
    result = run([*bun, producer, request, engine, out / item['id']], item['id'] + '-produce')
    report = out / item['id'] / 'report.json'
    assert read(report)['status'] == 'NEGATIVE_CANDIDATE'
    return dict(**item, request=str(request), requestSha256=sha(request), report=str(report), reportSha256=sha(report)), result


with ThreadPoolExecutor(max_workers=4) as pool:
    produced = list(pool.map(produce, data['components']))
commands.extend(result for _, result in produced)
manifest = dict(format='tetris-current-bag-obstruction-forest-v1', horizon='current-bag-exact',
    root='root', nodes=[data['node']], components=[item for item, _ in produced],
    engineSha256=sha(engine), targetDescriptor=str(descriptor), targetDescriptorSha256=sha(descriptor))
manifest_file = write(out / 'forest.json', manifest)


def check(name, value, error=None):
    file = write(out / (name + '-forest.json'), value)
    commands.append(run(['python3', checker, file, engine, out / (name + '-checked')], name, error))


commands.append(run(['python3', checker, manifest_file, engine, out / 'accepted'], 'accepted'))
assert read(out / 'accepted/report.json')['status'] == 'PASS_COMPLETE_CURRENT_BAG_C_RETURN_OBSTRUCTION_FOREST'
legal = [i for i, ref in enumerate(manifest['nodes'][0]['children']) if ref is not None]
assert len(set(manifest['nodes'][0]['children'][i] for i in legal)) > 1

for name in ['missing-child', 'wrong-child', 'cycle', 'unavailable-piece', 'forged-prefix',
             'orphan-component', 'duplicate-id', 'short-responses', 'failed-response-reference',
             'missing-component', 'component-origin', 'changed-horizon']:
    value = copy.deepcopy(manifest)
    node = value['nodes'][0]
    if name == 'missing-child':
        node['children'][legal[0]] = None
        error = 'MISSING_CHILD'
    elif name == 'wrong-child':
        node['children'][legal[0]] = next(ref for ref in node['children'] if ref and ref != node['children'][legal[0]])
        error = 'CHILD_STATE'
    elif name == 'cycle':
        node['children'][legal[0]] = 'root'
        error = 'CHILD_RANK'
    elif name == 'unavailable-piece':
        node['piece'] = 2
        error = 'UNAVAILABLE_WITNESS_PIECE'
    elif name == 'forged-prefix':
        node['prefix'][0]['move'] = 1
        error = 'ACTUAL_PREFIX_MISMATCH'
    elif name == 'orphan-component':
        extra = copy.deepcopy(value['components'][0])
        extra['id'] = 'orphan'
        value['components'].append(extra)
        error = 'UNREACHABLE_FOREST_ITEM'
    elif name == 'duplicate-id':
        value['components'][0]['id'] = 'root'
        error = 'DUPLICATE_FOREST_ID'
    elif name == 'short-responses':
        node['children'].pop()
        error = 'ALL_FORTY_RESPONSES_REQUIRED'
    elif name == 'failed-response-reference':
        node['children'][node['children'].index(None)] = node['children'][legal[0]]
        error = 'REF_FOR_FAILED_MOVE'
    elif name == 'missing-component':
        value['components'].pop(0)
        error = 'MISSING_CHILD'
    elif name == 'component-origin':
        value['components'][0]['prefix'][0]['move'] = 1
        error = 'COMPONENT_ORIGIN'
    else:
        value['horizon'] = 'later-return'
        error = 'EXACT_CURRENT_BAG_ONLY'
    check(name, value, error)

# All context digests are rebound; actual terminal membership must still reject.
extended_db = out / 'extended.sqlite'
with sqlite3.connect(extended_db) as db:
    db.execute('CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10)) WITHOUT ROWID')
    db.execute('INSERT INTO states VALUES(?)', (bytes(data['terminal'][:10]),))
extended_desc = write(out / 'extended-target.json', dict(format='exact-exhausted-height8-sqlite-v1',
    file=str(extended_db), states=1, keyBytes=10, sha256=sha(extended_db)))
value = copy.deepcopy(manifest)
value.update(targetDescriptor=str(extended_desc), targetDescriptorSha256=sha(extended_desc))
for i, item in enumerate(value['components']):
    request = read(item['request'])
    request.update(targetDescriptor=str(extended_desc), targetDescriptorSha256=sha(extended_desc))
    request_file = write(out / ('extended-' + str(i) + '-request.json'), request)
    report = read(item['report'])
    report.update(inputSha256=sha(request_file), targetDescriptorSha256=sha(extended_desc), targetDatabaseSha256=sha(extended_db))
    report_file = write(out / ('extended-' + str(i) + '-report.json'), report)
    item.update(request=str(request_file), requestSha256=sha(request_file), report=str(report_file), reportSha256=sha(report_file))
check('extended-target', value, 'VERIFICATION_FAILED')
assert any('TERMINAL_IN_TARGET' in p.read_text() for p in (out / 'extended-target-checked').glob('component-*.log'))

# A supplied receipt is irrelevant: the wrapper reruns the component checker.
value = copy.deepcopy(manifest)
item = value['components'][0]
report = read(item['report'])
raw = bytearray(Path(report['certificate']['file']).read_bytes())
raw[48:52] = (0).to_bytes(4, 'little')  # O was already consumed: unavailable witness piece.
bad_cert = out / 'bad-component.bin'
bad_cert.write_bytes(raw)
report['certificate'].update(file=str(bad_cert), sha256=sha(bad_cert))
bad_report = write(out / 'bad-component-report.json', report)
item.update(report=str(bad_report), reportSha256=sha(bad_report), receipt=str(out / 'accepted/component-0/report.json'))
check('forged-receipt', value, 'VERIFICATION_FAILED')
assert 'UNAVAILABLE_WITNESS_PIECE' in (out / 'forged-receipt-checked/component-0.log').read_text()

before = sha(out / 'accepted/report.json')
commands.append(run(['python3', checker, manifest_file, engine, out / 'accepted'], 'preserve-output', 'FRESH_OUTPUT_REQUIRED'))
assert sha(out / 'accepted/report.json') == before
result = dict(status='PASS_OBSTRUCTION_FOREST_SEMANTIC_CONTROLS', sourceSha256=sha(__file__),
    checkerSha256=sha(checker), branchVerifierSha256=sha(project / 'research/verify-return-obstruction-branches.mjs'),
    flatVerifierSha256=sha(project / 'research/verify-return-obstruction.mjs'), engineSha256=sha(engine),
    components=len(manifest['components']), commands=commands,
    scope='Finite actual-Game fixture and rebound semantic rejection controls; not a Bend/kernel soundness or survival proof.')
write(out / 'report.json', result)
print(json.dumps({k:v for k,v in result.items() if k != 'commands'}))
