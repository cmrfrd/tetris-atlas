#!/usr/bin/env python3
"""Reuse prior whole-root obstruction receipts when planning exact first-bag jobs.

This is a search planner, not an independent proof checker. Sources must already
have passed verify-return-obstruction.mjs; their checked bytes and origins are bound here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('jobs', type=Path)
parser.add_argument('sources', type=Path)
parser.add_argument('out', type=Path, help='new output file')
args = parser.parse_args()
assert not args.out.exists(), 'FRESH_OUTPUT_REQUIRED'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(65536):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    path = Path(path)
    assert path.stat().st_size <= 1048576
    return json.loads(path.read_text())

def origin(value):
    words, prefix = value['start'], value['prefix']
    assert isinstance(words, list) and len(words) == 11
    assert all(type(x) is int and 0 <= x <= 0xffffffff for x in words)
    mask = 127
    assert isinstance(prefix, list) and len(prefix) <= 6
    for action in prefix:
        piece, move = action['piece'], action['move']
        assert type(piece) is int and 0 <= piece < 7
        assert type(move) is int and 0 <= move < 40
        assert mask & (1 << piece), 'PREFIX_BAG_MISMATCH'
        mask &= ~(1 << piece)
    assert words[10] == mask and len(prefix) == 7 - mask.bit_count(), 'FIRST_BAG_ORIGIN_REQUIRED'
    return struct.pack('<11I', *words), json.dumps(prefix, sort_keys=True, separators=(',', ':'))

jobs, catalog = read(args.jobs), read(args.sources)
assert jobs['format'] == 'current-bag-obstruction-batch-v1'
assert jobs['horizon'] == 'current-bag-exact', 'EXACT_CURRENT_BAG_ONLY'
assert jobs['engineSha256'] == 'b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07'
assert sha(project / 'Tetris/Game.bend') == 'ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec'
assert sha(jobs['targetDescriptor']) == jobs['targetDescriptorSha256']
target = read(jobs['targetDescriptor'])
assert target['format'] == 'exact-exhausted-height8-sqlite-v1' and target['keyBytes'] == 10
assert Path(target['file']).stat().st_size <= 268435456
assert sha(target['file']) == target['sha256']
assert catalog['format'] == 'checked-whole-root-obstruction-sources-v1'
assert isinstance(catalog['sources'], list) and len(catalog['sources']) <= 4096
assert isinstance(jobs['roots'], list) and len(jobs['roots']) <= 4096
verifier_sha = sha(project / 'research/verify-return-obstruction.mjs')
known, receipts, total_bytes = {}, [], 0
for index, source in enumerate(catalog['sources']):
    request, report, receipt = read(source['request']), read(source['report']), read(source['receipt'])
    assert request['format'] == 'tetris-current-bag-obstruction-request-v1'
    assert receipt['status'] == 'PASS_COMPLETE_CURRENT_BAG_C_RETURN_OBSTRUCTION'
    assert receipt['sourceSha256'] == verifier_sha, 'RECHECK_VERIFIER_REVISION'
    assert receipt['requestSha256'] == report['inputSha256'] == sha(source['request'])
    assert receipt['producerReportSha256'] == sha(source['report'])
    assert request['targetDescriptorSha256'] == receipt['targetDescriptorSha256'] == jobs['targetDescriptorSha256'], 'TARGET_IDENTITY_MISMATCH'
    assert receipt['targetDatabaseSha256'] == report['targetDatabaseSha256'] == target['sha256']
    assert receipt['engineSha256'] == report['engineSha256'] == jobs['engineSha256']
    assert report['status'] == 'NEGATIVE_CANDIDATE'
    key = origin(request)
    certificate = report['certificate']
    assert certificate['rowBytes'] == 212 and type(certificate['rows']) is int and 1 <= certificate['rows'] <= 65536
    assert type(certificate['root']) is int and 1 <= certificate['root'] <= certificate['rows']
    assert certificate['bytes'] == certificate['rows'] * 212 == Path(certificate['file']).stat().st_size
    total_bytes += certificate['bytes']
    assert total_bytes <= 67108864, 'SOURCE_BATCH_BYTE_CAP'
    assert receipt['certificateSha256'] == certificate['sha256'] == sha(certificate['file']), 'CERTIFICATE_IDENTITY_MISMATCH'
    assert receipt['rows'] == certificate['rows'] and receipt['root'] == certificate['root']
    assert receipt['depth'] == report['depth'] == request['start'][10].bit_count()
    assert report['start'] == request['start']
    with Path(certificate['file']).open('rb') as stream:
        stream.seek((certificate['root'] - 1) * 212)
        root = struct.unpack('<53I', stream.read(212))
    assert list(root[:11]) == request['start'] and root[11] == receipt['depth']
    receipts.append(dict(requestSha256=sha(source['request']), reportSha256=sha(source['report']),
                         receiptSha256=sha(source['receipt']), certificateSha256=certificate['sha256']))
    known.setdefault(key, index)

run, skipped, ids = [], [], set()
for index, root in enumerate(jobs['roots']):
    job_id = root.get('id', index)
    assert type(job_id) is int and 0 <= job_id <= 0xffffffff and job_id not in ids, 'UNIQUE_JOB_IDS_REQUIRED'
    ids.add(job_id)
    key = origin(root)
    if key in known:
        skipped.append(dict(id=job_id, source=known[key], status='SKIPPED_PREVIOUSLY_CHECKED_WHOLE_ROOT_OBSTRUCTION'))
    else:
        run.append(job_id)

result = dict(status='PLANNED_EXACT_CURRENT_BAG_JOBS', sourceSha256=sha(__file__),
    jobsSha256=sha(args.jobs), sourcesSha256=sha(args.sources), verifierSha256=verifier_sha,
    targetDescriptorSha256=jobs['targetDescriptorSha256'], engineSha256=jobs['engineSha256'],
    run=run, skipped=skipped, boundReceipts=receipts,
    scope='Untrusted search planning from prior independent whole-root replay receipts and identical actual origins. '
    'No new proof acceptance, internal-row reuse, later-horizon exclusion, speed or survival theorem.')
with args.out.open('x') as stream:
    json.dump(result, stream, indent=2)
    stream.write('\n')
print(json.dumps({'status': result['status'], 'scheduled': len(run), 'skipped': len(skipped)}))
