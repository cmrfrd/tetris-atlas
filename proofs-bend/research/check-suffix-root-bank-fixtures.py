#!/usr/bin/env python3
"""Self-contained positive, multi-root and semantic suffix-bank controls."""
import argparse
import copy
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
parser.add_argument('out', type=Path)
out = parser.parse_args().out.resolve()
out.mkdir(parents=True, exist_ok=False)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())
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
            raise RuntimeError(name + ': wall limit')
    assert (code == 0) == (error is None), (name, code, str(log))
    if error:
        assert error in log.read_text(), (name, error, str(log))
    commands.append(dict(name=name, exit=code, logSha256=sha(log)))


engine, checker, bounded = [out / name for name in ['game.mjs', 'exact.mjs', 'bounded.mjs']]
for source, binary in [('Tetris/Game.bend', engine), ('Tetris/ReturnDag.bend', checker),
                       ('Tetris/BoundedReturnDag.bend', bounded)]:
    run([project / 'scripts/bend', project / source, '-o', binary], binary.stem + '-compile')


def target(name, keys):
    path = out / (name + '.sqlite')
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10)) WITHOUT ROWID')
        db.executemany('INSERT INTO states VALUES(?)', [(bytes(key),) for key in keys])
    return write(out / (name + '-target.json'), dict(format='exact-exhausted-height8-sqlite-v1',
        file=str(path), keyBytes=10, states=len(keys), sha256=sha(path)))


leaves = [[0,0,0,0,1,1,1,1,3,3], [0,0,0,0,3,3,1,1,1,1], [3,3,0,0,0,0,0,0,0,0]]
descriptor = target('positive', leaves)
missing = target('missing', leaves[:2])
empty = target('empty', [[0] * 10])


def row(board, mask, rank, choices):
    moves, refs = [40] * 7, [0] * 7
    for piece, move, ref in choices:
        moves[piece], refs[piece] = move, ref
    return board + [mask, rank] + moves + refs


rows = [row([0,0,0,0,0,0,0,0,3,3], 2, 1, [(1,4,0)]),
        row([0,0,0,0,0,0,1,1,1,1], 1, 1, [(0,4,0)]),
        row([0] * 10, 3, 2, [(0,8,1),(1,6,2)]),
        row([0] * 10, 1, 1, [(0,0,0)])]
wrapper = project / 'research/check-suffix-root-bank.py'


def source(name, data, desc=descriptor, mode='none'):
    table = out / (name + '.bin')
    table.write_bytes(b''.join(struct.pack('<26I', *value) for value in data))
    return write(out / (name + '-source.json'), dict(format='tetris-exact-suffix-root-bank-v1',
        rowClearMode=mode, table=dict(file=str(table), rows=len(data), bytes=table.stat().st_size, sha256=sha(table)),
        targetDescriptor=str(desc), targetDescriptorSha256=sha(desc),
        targetDatabaseSha256=read(desc)['sha256'], engineSha256=sha(engine)))


def check(name, report, error=None, module=checker):
    run(['python3', wrapper, report, engine, module, out / (name + '-checked'),
         '--batch-roots', '2', '--workers', '2'], name, error)


valid = source('valid', rows)
check('valid', valid)
assert read(out / 'valid-checked/report.json')['facts'] == 4
duplicate = copy.deepcopy(rows)
duplicate[3] = duplicate[0]
check('duplicate', source('duplicate', duplicate))
assert read(out / 'duplicate-checked/report.json')['facts'] == 3
clearing = [row([0] + [15] * 9, 2, 1, [(1,10,0)])]
check('four-line-clear', source('four-line-clear', clearing, empty, 'any'))
check('forbid-clear', source('forbid-clear', clearing, empty), 'UNEXPECTED_CLEAR')
for name in ['missing-draw', 'unavailable-edge', 'wrong-child', 'forward-child', 'wrong-rank',
             'invalid-move', 'full-word-alias', 'unnormalized-source']:
    data = copy.deepcopy(rows)
    if name == 'missing-draw':
        data[2][13] = 40
        error = 'AVAILABLE_EDGE'
    elif name == 'unavailable-edge':
        data[0][12] = 0
        error = 'UNAVAILABLE_EDGE'
    elif name == 'wrong-child':
        data[2][20] = 1
        error = 'CHILD_STATE'
    elif name == 'forward-child':
        data[2][19] = 3
        error = 'POSTORDER'
    elif name == 'wrong-rank':
        data[2][11] = 3
        error = 'RANK_MASK'
    elif name == 'invalid-move':
        data[0][13] = 9
        error = 'FAILED_MOVE'
    elif name == 'full-word-alias':
        data[3][9] = 256
        error = 'FULL_WORD_TARGET_GUARD'
    else:
        data[3][:10] = [1] * 10
        error = 'state is not admitted'
    check(name, source(name, data), error)
check('missing-target', source('missing-target', rows, missing), 'TERMINAL_OUTSIDE_TARGET')
check('checker-substitution', valid, 'EXACT_CHECKER_IDENTITY', bounded)
check('empty-source', source('empty-source', []), 'AssertionError')
bad = read(valid)
bad['table']['sha256'] = '0' * 64
check('wrong-digest', write(out / 'wrong-digest-source.json', bad), 'AssertionError')
before = sha(out / 'valid-checked/report.json')
run(['python3', wrapper, valid, engine, checker, out / 'valid-checked'], 'preserve-output', 'FRESH_OUTPUT_REQUIRED')
assert sha(out / 'valid-checked/report.json') == before
result = dict(status='PASS_SUFFIX_ROOT_BANK_SEMANTIC_CONTROLS', sourceSha256=sha(__file__),
    wrapperSha256=sha(wrapper), verifierSha256=sha(project / 'research/verify-suffix-root-range.mjs'),
    engineSha256=sha(engine), checkerSha256=sha(checker), commands=commands,
    scope='Finite independent-root/dependent-root, duplicate-index and semantic rejection controls. '
    'No inverse completeness, init reachability, kernel/backend or survival theorem.')
write(out / 'report.json', result)
print(json.dumps({key:value for key,value in result.items() if key != 'commands'}))
