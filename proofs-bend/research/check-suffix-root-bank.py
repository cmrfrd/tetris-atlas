#!/usr/bin/env python3
"""Fresh complete range replay, canonical checks, independent SQL and exact index.

Every record is a conditional root. This does not prove initial reachability,
inverse completeness, target closure, compiler soundness or infinite play.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import struct
import subprocess
import time

project = Path(__file__).resolve().parents[1]
repo = project.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('report', type=Path)
parser.add_argument('engine', type=Path)
parser.add_argument('checker', type=Path)
parser.add_argument('out', type=Path)
parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
parser.add_argument('--batch-roots', type=int, default=1024)
args = parser.parse_args()
assert 1 <= args.batch_roots <= 1024
out = args.out.resolve()
assert not out.exists(), 'FRESH_OUTPUT_REQUIRED'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(65536):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    path = Path(path)
    assert path.stat().st_size <= 1048576, 'JSON_SIZE_LIMIT'
    return json.loads(path.read_text())


def database(path, readonly=False):
    db = sqlite3.connect(Path(path).resolve().as_uri() + ('?mode=ro' if readonly else ''), uri=True)
    db.execute('PRAGMA cache_size=-8192')
    db.execute('PRAGMA mmap_size=0')
    db.execute('PRAGMA temp_store=FILE')
    if readonly:
        db.execute('PRAGMA query_only=ON')
    return db


r = read(args.report)
assert r['format'] == 'tetris-exact-suffix-root-bank-v1'
assert r['rowClearMode'] in ['none', 'any']
table = r['table']
assert type(table['rows']) is int and 1 <= table['rows'] <= 65536
assert Path(table['file']).stat().st_size == table['bytes'] == table['rows'] * 104 <= 8388608
assert sha(table['file']) == table['sha256']
report_sha = sha(args.report)
target = read(r['targetDescriptor'])
assert sha(r['targetDescriptor']) == r['targetDescriptorSha256']
assert target['format'] == 'exact-exhausted-height8-sqlite-v1' and target['keyBytes'] == 10
assert type(target['states']) is int and 0 <= target['states'] <= 2000000
assert Path(target['file']).stat().st_size <= 268435456
assert sha(target['file']) == target['sha256'] == r['targetDatabaseSha256']
verifier = project / 'research/verify-suffix-root-range.mjs'
verifier_sha = sha(verifier)
out.mkdir(parents=True)
bun = ['bun', '--smol', '--no-env-file', '--config=' + str(project / 'scripts/bunfig.toml'), '--no-install']
spans = [(first, min(table['rows'], first + args.batch_roots - 1))
         for first in range(1, table['rows'] + 1, args.batch_roots)]


def verify(span):
    first, last = span
    folder = out / ('range-' + str(first))
    log = folder.with_suffix('.log')
    with log.open('x') as stream:
        child = subprocess.Popen(['/usr/bin/time', '-l', *bun, str(verifier),
            str(args.report.resolve()), str(args.engine.resolve()), str(args.checker.resolve()),
            str(folder), str(first), str(last)], cwd=repo,
            stdout=stream, stderr=stream, start_new_session=True)
        try:
            code = child.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(str(first) + ': CHECK_WALL_LIMIT_UNKNOWN')
    if code != 0:
        with log.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 8192))
            diagnostic = stream.read(8192).decode(errors='replace')
        raise AssertionError(('RANGE_REJECTED', first, code, diagnostic))
    receipt = read(folder / 'report.json')
    assert receipt['status'] == 'PASS_SUFFIX_ROOT_RANGE_ONLY'
    assert (receipt['first'], receipt['last']) == span
    assert receipt['rows'] == last - first + 1
    assert receipt['sourceSha256'] == verifier_sha
    assert receipt['reportSha256'] == report_sha and receipt['tableSha256'] == table['sha256']
    assert receipt['targetDatabaseSha256'] == target['sha256']
    assert receipt['targetDescriptorSha256'] == r['targetDescriptorSha256']
    assert receipt['engineSha256'] == sha(args.engine) and receipt['checkerSha256'] == sha(args.checker)
    assert receipt['rawGameCalls'] + receipt['canonicalGameCallsUpperBound'] <= 16000000
    return dict(first=first, last=last, receipt=str(folder / 'report.json'),
                receiptSha256=sha(folder / 'report.json'), logSha256=sha(log))


started = time.monotonic()
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    receipts = list(pool.map(verify, spans))
# Freshly generated ranges partition all rows exactly, including independent roots.
assert sum(item['last'] - item['first'] + 1 for item in receipts) == table['rows']
facts_file = out / 'facts.sqlite'
db = database(facts_file)
db.execute('CREATE TABLE facts(state BLOB PRIMARY KEY,source INTEGER,row INTEGER) WITHOUT ROWID')
sql = database(target['file'], True)
assert sql.execute('SELECT count(*) FROM states').fetchone()[0] == target['states']
leaves = 0
for item in receipts:
    receipt = read(item['receipt'])
    assert sha(item['receipt']) == item['receiptSha256']
    assert sha(receipt['facts']['file']) == receipt['facts']['sha256']
    part = database(receipt['facts']['file'], True)
    for state, source, row in part.execute('SELECT state,source,row FROM facts ORDER BY row'):
        assert source == 0 and item['first'] <= row <= item['last']
        db.execute('INSERT OR IGNORE INTO facts VALUES(?,?,?)', (state, 0, row))
    db.commit()
    part.close()
    raw_leaves = receipt['leaves']
    assert raw_leaves['rows'] == receipt['terminalEdges']
    assert Path(raw_leaves['file']).stat().st_size == 44 * raw_leaves['rows']
    assert sha(raw_leaves['file']) == raw_leaves['sha256']
    with Path(raw_leaves['file']).open('rb') as stream:
        while raw := stream.read(44):
            assert len(raw) == 44
            words = struct.unpack('<11I', raw)
            assert words[10] == 0 and all(value <= 255 for value in words[:10])
            assert sql.execute('SELECT 1 FROM states WHERE key=?', (bytes(words[:10]),)).fetchone() == (1,)
            leaves += 1
sql.close()
# Reconstruct the complete deterministic index independently from raw source bytes.
expected_file = out / 'expected.sqlite'
expected = database(expected_file)
expected.execute('CREATE TABLE facts(state BLOB PRIMARY KEY,row INTEGER) WITHOUT ROWID')
rank_counts = {}
with Path(table['file']).open('rb') as stream:
    for row in range(1, table['rows'] + 1):
        raw = stream.read(104)
        assert len(raw) == 104
        rank = struct.unpack_from('<I', raw, 44)[0]
        rank_counts[rank] = rank_counts.get(rank, 0) + 1
        expected.execute('INSERT OR IGNORE INTO facts VALUES(?,?)', (raw[:44], row))
    assert not stream.read(1)
expected.commit()
facts = 0
for state, row in expected.execute('SELECT state,row FROM facts'):
    assert db.execute('SELECT source,row FROM facts WHERE state=?', (state,)).fetchone() == (0, row), 'INDEX_MISMATCH'
    facts += 1
assert db.execute('SELECT count(*) FROM facts').fetchone()[0] == facts
assert leaves == rank_counts.get(1, 0)
assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
db.close()
expected.close()
assert sha(args.report) == report_sha and sha(table['file']) == table['sha256']
assert sha(target['file']) == target['sha256'] and sha(verifier) == verifier_sha
result = dict(status='PASS_COMPLETE_EXACT_SUFFIX_ROOT_BANK', sourceSha256=sha(__file__),
    verifierSha256=verifier_sha, reportSha256=report_sha, tableSha256=table['sha256'],
    targetDescriptorSha256=r['targetDescriptorSha256'], targetDatabaseSha256=target['sha256'],
    engineSha256=sha(args.engine), checkerSha256=sha(args.checker), rows=table['rows'],
    rankCounts=rank_counts, facts=facts, terminalLeavesChecked=leaves,
    rawGameCalls=sum(read(item['receipt'])['rawGameCalls'] for item in receipts),
    canonicalGameCallsUpperBound=sum(read(item['receipt'])['canonicalGameCallsUpperBound'] for item in receipts),
    maxProjection=max(read(item['receipt'])['maxProjection'] for item in receipts),
    database=str(facts_file), databaseSha256=sha(facts_file),
    receipts=receipts, workers=args.workers, batchRoots=args.batch_roots,
    seconds=time.monotonic() - started,
    scope='All stored conditional roots pass complete actual and per-root canonical checks, '
    'both full leaf controls, independent SQL inclusion and exact index reconstruction. '
    'No init reachability, inverse completeness, kernel/backend soundness or safe-family claim.')
(out / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({key:value for key,value in result.items() if key != 'receipts'}))
