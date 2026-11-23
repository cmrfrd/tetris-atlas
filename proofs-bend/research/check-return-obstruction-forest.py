#!/usr/bin/env python3
"""Independently recheck bounded flat components, then all forest branch edges.

Input receipts are never accepted in place of replay. Each invocation writes fresh
component receipts using the current flat verifier before checking composition.
This is a finite host checker, not a Bend/kernel soundness proof.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import time

project = Path(__file__).resolve().parents[1]
repo = project.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('manifest', type=Path)
parser.add_argument('engine', type=Path)
parser.add_argument('out', type=Path, help='fresh output directory')
parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
args = parser.parse_args()
out = args.out.resolve()
assert not out.exists(), 'FRESH_OUTPUT_REQUIRED'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    path = Path(path)
    assert path.stat().st_size <= 1048576, 'JSON_SIZE_LIMIT'
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


manifest_sha = sha(args.manifest)
forest = read(args.manifest)
assert forest['format'] == 'tetris-current-bag-obstruction-forest-v1'
assert forest['horizon'] == 'current-bag-exact', 'EXACT_CURRENT_BAG_ONLY'
assert isinstance(forest['nodes'], list) and isinstance(forest['components'], list)
assert 1 <= len(forest['nodes']) <= 4096
assert len(forest['nodes']) + len(forest['components']) <= 4096, 'FOREST_SIZE_LIMIT'
engine_sha = sha(args.engine)
assert engine_sha == forest['engineSha256'] == 'b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07'
assert sha(project / 'Tetris/Game.bend') == 'ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec'
descriptor = read(forest['targetDescriptor'])
assert sha(forest['targetDescriptor']) == forest['targetDescriptorSha256']
assert descriptor['format'] == 'exact-exhausted-height8-sqlite-v1' and descriptor['keyBytes'] == 10
assert type(descriptor['states']) is int and 0 <= descriptor['states'] <= 2000000
database = Path(descriptor['file']).resolve()
assert database.stat().st_size <= 268435456
assert sha(database) == descriptor['sha256']
with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as db:
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA cache_size=-8192')
    db.execute('PRAGMA mmap_size=0')
    assert db.execute('SELECT count(*) FROM states').fetchone()[0] == descriptor['states']
db.close()

verifier = project / 'research/verify-return-obstruction.mjs'
branches = project / 'research/verify-return-obstruction-branches.mjs'
verifier_sha, branches_sha = sha(verifier), sha(branches)
components = []
total_bytes = 0
for item in forest['components']:
    request, report = read(item['request']), read(item['report'])
    assert sha(item['request']) == item['requestSha256'], 'COMPONENT_REQUEST_IDENTITY'
    assert sha(item['report']) == item['reportSha256'], 'COMPONENT_REPORT_IDENTITY'
    assert request['start'] == item['start'] and request['prefix'] == item['prefix'], 'COMPONENT_ORIGIN'
    assert request['targetDescriptorSha256'] == forest['targetDescriptorSha256'], 'COMPONENT_TARGET'
    assert report['status'] == 'NEGATIVE_CANDIDATE', 'MISSING_NEGATIVE_COMPONENT'
    cert = report['certificate']
    assert type(cert['rows']) is int and 1 <= cert['rows'] <= 65536
    assert cert['rowBytes'] == 212 and cert['bytes'] == cert['rows'] * 212
    assert Path(cert['file']).stat().st_size == cert['bytes'] <= 16777216
    assert sha(cert['file']) == cert['sha256']
    total_bytes += cert['bytes']
    assert total_bytes <= 1073741824, 'FOREST_CERTIFICATE_BYTES_LIMIT'
    components.append((item, cert))

out.mkdir(parents=True)
bun = ['bun', '--smol', '--no-env-file', '--config=' + str(project / 'scripts/bunfig.toml'), '--no-install']


def command(argv, name):
    log = out / (name + '.log')
    with log.open('x') as stream:
        child = subprocess.Popen(['/usr/bin/time', '-l', *map(str, argv)], cwd=repo,
                                 stdout=stream, stderr=stream, start_new_session=True)
        try:
            code = child.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(name + ' exceeded fifty wall seconds; UNKNOWN')
    if code != 0:
        with log.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 8192))
            diagnostic = stream.read(8192).decode(errors='replace')
        raise AssertionError((name, 'VERIFICATION_FAILED', code, str(log), diagnostic))
    return dict(exit=code, logSha256=sha(log))


def check_component(pair):
    index, (item, cert) = pair
    folder = out / ('component-' + str(index))
    result = command([*bun, verifier, item['request'], args.engine.resolve(), item['report'], folder],
                     'component-' + str(index))
    receipt = read(folder / 'report.json')
    assert receipt['status'] == 'PASS_COMPLETE_CURRENT_BAG_C_RETURN_OBSTRUCTION'
    assert receipt['sourceSha256'] == verifier_sha
    assert receipt['requestSha256'] == item['requestSha256'] == sha(item['request'])
    assert receipt['producerReportSha256'] == item['reportSha256'] == sha(item['report'])
    assert receipt['certificateSha256'] == cert['sha256'] == sha(cert['file'])
    assert receipt['targetDescriptorSha256'] == forest['targetDescriptorSha256']
    assert receipt['targetDatabaseSha256'] == descriptor['sha256']
    return dict(id=item['id'], receipt=str(folder / 'report.json'),
                receiptSha256=sha(folder / 'report.json'), command=result)


started = time.monotonic()
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    receipts = list(pool.map(check_component, enumerate(components)))
index_file = out / 'component-receipts.json'
write(index_file, dict(format='fresh-obstruction-component-receipts-v1',
                       manifestSha256=manifest_sha, receipts=receipts))
command([*bun, branches, args.manifest.resolve(), args.engine.resolve(), index_file, out / 'branches'], 'branches')
branch_report = read(out / 'branches/report.json')
assert branch_report['status'] == 'PASS_OBSTRUCTION_FOREST_BRANCH_EDGES_ONLY'
assert branch_report['sourceSha256'] == branches_sha
assert branch_report['manifestSha256'] == manifest_sha == sha(args.manifest)
assert branch_report['componentReceiptsSha256'] == sha(index_file)
assert sha(args.engine) == engine_sha and sha(database) == descriptor['sha256']
assert sha(verifier) == verifier_sha and sha(branches) == branches_sha
result = dict(status='PASS_COMPLETE_CURRENT_BAG_C_RETURN_OBSTRUCTION_FOREST',
              manifestSha256=manifest_sha, sourceSha256=sha(__file__),
              flatVerifierSha256=verifier_sha, branchVerifierSha256=branches_sha,
              engineSha256=engine_sha, targetDescriptorSha256=forest['targetDescriptorSha256'],
              targetDatabaseSha256=descriptor['sha256'], componentCount=len(components),
              componentCertificateBytes=total_bytes,
              componentRows=sum(cert['rows'] for _, cert in components),
              componentGameCalls=sum(read(item['receipt'])['gameCalls'] for item in receipts),
              branchReportSha256=sha(out / 'branches/report.json'),
              branchGameCalls=branch_report['gameCalls'], depth=branch_report['depth'],
              workers=args.workers, seconds=time.monotonic() - started,
              scope='Complete finite actual-Game component replay and all-forty-response composition. '
              'Reviewed rank induction, not a Bend/kernel or host/backend soundness theorem. '
              'Exact current-bag target obstruction only; no later-return or unrestricted-loss claim.')
write(out / 'report.json', result)
print(json.dumps(result))
