#!/usr/bin/env python3
"""Bounded routing and rank-one candidate tables from frozen inverse occurrences.

This is an untrusted producer. Its reports do not admit a Program source.
Use check-suffix-root-bank.py before any positive-bank inclusion.
"""
from collections import OrderedDict
from pathlib import Path
import argparse
import hashlib
import json
import sqlite3
import struct
import time

BUCKETS = 32
EDGE = struct.Struct('<15I')
NODE = struct.Struct('<26I')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(65536):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    path = Path(path)
    assert path.stat().st_size <= 8388608, 'JSON_INPUT_CAP'
    return json.loads(path.read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def part_of(state):
    assert len(state) == 44
    return hashlib.sha256(state).digest()[0] & (BUCKETS - 1)


def timed(started):
    assert time.monotonic() - started < 40, 'WALL_CAP_UNKNOWN'


def route(plan_path, job_index, out):
    started = time.monotonic()
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    assert plan['status'] == 'FROZEN_FULL_R_ONE_STEP_REQUESTS'
    assert type(job_index) is int and 0 <= job_index < len(plan['jobs'])
    item = plan['jobs'][job_index]
    assert sha(item['input']) == item['inputSHA256'], 'QUERY_IDENTITY'
    config = read(item['input'])
    queries = config['queries']
    assert 1 <= len(queries) == item['count'] <= 64
    for query in queries:
        assert set(query) == {'child', 'piece'}
        assert len(query['child']) == 11 and query['child'][10] == 0
        assert all(type(n) is int and 0 <= n <= 255 for n in query['child'][:10])
        assert type(query['piece']) is int and 0 <= query['piece'] < 7
    source_path = Path(item['out']) / 'report.json'
    source = read(source_path)
    assert source['status'] == 'COMPLETE_RANGES'
    assert len(source['queries']) == len(queries)
    assert source['identities']['input'] == item['inputSHA256']
    edges = source['edges']
    assert edges['rowBytes'] == EDGE.size and 0 <= edges['rows'] <= 65536
    assert edges['bytes'] == edges['rows'] * EDGE.size == Path(edges['file']).stat().st_size
    assert sha(edges['file']) == edges['sha256'], 'EDGE_IDENTITY'
    identities = dict(plan=sha(plan_path), query=sha(item['input']), report=sha(source_path), edges=edges['sha256'])
    out = Path(out).resolve()
    out.mkdir()
    paths = [out / f'bucket-{i:02}.bin' for i in range(BUCKETS)]
    # Six output handles plus one input handle; at most32 buffers of4080 bytes.
    handles = OrderedDict()
    buffers = [bytearray() for _ in paths]
    counts = [0] * BUCKETS
    peak = 0

    def flush(bucket):
        nonlocal peak
        data = buffers[bucket]
        if not data:
            return
        if bucket in handles:
            handle = handles.pop(bucket)
        else:
            if len(handles) == 6:
                _, oldest = handles.popitem(last=False)
                oldest.close()
            handle = paths[bucket].open('ab' if paths[bucket].exists() else 'xb')
        handles[bucket] = handle
        peak = max(peak, len(handles))
        assert handle.write(data) == len(data)
        data.clear()

    try:
        with Path(edges['file']).open('rb') as stream:
            previous = (-1, -1, -1)
            for _ in range(edges['rows']):
                timed(started)
                raw = stream.read(EDGE.size)
                assert len(raw) == EDGE.size
                values = list(EDGE.unpack(raw))
                query, slot, ordinal = values[:3]
                assert query < len(queries) and slot < 1920 and ordinal < 16
                assert (query, slot, ordinal) > previous, 'OCCURRENCE_ORDER'
                previous = (query, slot, ordinal)
                piece = queries[query]['piece']
                assert values[13] == 1 << piece and values[14] <= 4, 'SINGLE_PIECE_PARENT'
                values[0] += item['first']
                assert values[0] < plan['queries'] and values[0] % 7 == piece
                converted = EDGE.pack(*values)
                bucket = part_of(converted[12:56])
                buffers[bucket].extend(converted)
                counts[bucket] += 1
                if len(buffers[bucket]) == 4080:
                    flush(bucket)
            assert stream.read(1) == b''
        for bucket in range(BUCKETS):
            flush(bucket)
    finally:
        for handle in handles.values():
            handle.close()
    parts = []
    for bucket, path in enumerate(paths):
        if not path.exists():
            path.touch(exist_ok=False)
        assert path.stat().st_size == counts[bucket] * EDGE.size
        parts.append(dict(bucket=bucket, file=str(path), rows=counts[bucket], bytes=path.stat().st_size, sha256=sha(path)))
    assert sum(counts) == edges['rows']
    assert sha(plan_path) == identities['plan'] and sha(item['input']) == identities['query']
    assert sha(source_path) == identities['report'] and sha(edges['file']) == identities['edges']
    timed(started)
    result = dict(status='ROUTED_UNTRUSTED_INVERSE_OCCURRENCES', job=job_index, first=item['first'],
                  rows=edges['rows'], buckets=BUCKETS, peakOutputHandles=peak, identities=identities,
                  sourceSha256=sha(__file__), seconds=time.monotonic()-started, parts=parts)
    write(out/'report.json', result)
    return result


def source(catalog_path, bucket, out):
    started = time.monotonic()
    catalog_path = Path(catalog_path).resolve()
    catalog_identity = sha(catalog_path)
    catalog = read(catalog_path)
    assert sha(catalog['scanPlan']) == catalog['scanPlanSha256'], 'SCAN_PLAN_IDENTITY'
    plan = read(catalog['scanPlan'])
    assert catalog['format'] == 'tetris-inverse-routes-v1' and catalog['buckets'] == BUCKETS
    assert type(bucket) is int and 0 <= bucket < BUCKETS
    assert 1 <= len(catalog['routes']) <= 4096
    reports = []
    for item in catalog['routes']:
        assert sha(item['file']) == item['sha256']
        row = read(item['file'])
        assert row['status'] == 'ROUTED_UNTRUSTED_INVERSE_OCCURRENCES' and row['buckets'] == BUCKETS
        reports.append(row)
    assert len(reports) == len(plan['jobs']), 'ROUTE_COVERAGE'
    assert [r['first'] for r in reports] == [j['first'] for j in plan['jobs']], 'ROUTE_ORDER'
    assert all(r['job'] == i and r['identities']['plan'] == catalog['scanPlanSha256'] for i,r in enumerate(reports)), 'ROUTE_PLAN_BINDING'
    assert catalog['queries'] == plan['queries'] == sum(j['count'] for j in plan['jobs'])
    inputs = sum(r['parts'][bucket]['rows'] for r in reports)
    assert inputs <= 262144, 'BUCKET_INPUT_CAP_UNKNOWN'
    out = Path(out).resolve()
    out.mkdir()
    database = out/'parents.sqlite'
    db = sqlite3.connect(database)
    db.execute('PRAGMA cache_size=-8192')
    db.execute('PRAGMA mmap_size=0')
    db.execute('PRAGMA temp_store=FILE')
    db.execute('CREATE TABLE parents(state BLOB PRIMARY KEY,q INTEGER,slot INTEGER,ordinal INTEGER,lines INTEGER) WITHOUT ROWID')
    scanned = 0
    previous = (-1, -1, -1)
    for report in reports:
        part = report['parts'][bucket]
        assert part['bucket'] == bucket and sha(part['file']) == part['sha256']
        assert Path(part['file']).stat().st_size == part['rows'] * EDGE.size
        with Path(part['file']).open('rb') as stream:
            for _ in range(part['rows']):
                timed(started)
                raw = stream.read(EDGE.size)
                assert len(raw) == EDGE.size and part_of(raw[12:56]) == bucket, 'BUCKET_ROUTING'
                q, slot, ordinal, *words = EDGE.unpack(raw)
                assert q < catalog['queries'] and slot < 1920 and ordinal < 16
                assert (q,slot,ordinal) > previous, 'ROUTED_OCCURRENCE_ORDER'
                previous = (q,slot,ordinal)
                assert words[10] == 1 << (q % 7) and words[11] <= 4
                db.execute('INSERT OR IGNORE INTO parents VALUES(?,?,?,?,?)', (raw[12:56], q, slot, ordinal, words[11]))
                scanned += 1
            assert stream.read(1) == b''
    db.commit()
    count = db.execute('SELECT count(*) FROM parents').fetchone()[0]
    if count > 65536:
        db.close()
        result = dict(status='UNKNOWN', reason='SOURCE_ROW_CAP', candidates=count, inputRows=scanned)
        write(out/'report.json', result)
        return result
    if count == 0:
        db.close()
        result = dict(status='EMPTY_BUCKET', rows=0, inputRows=scanned)
        write(out/'report.json', result)
        return result
    table = out/'nodes.bin'
    packed = 0
    with table.open('xb') as stream:
        for state, q, slot, ordinal, lines in db.execute('SELECT state,q,slot,ordinal,lines FROM parents ORDER BY state'):
            timed(started)
            words = struct.unpack('<11I', state)
            piece = q % 7
            assert words[10] == 1 << piece
            union = 0
            for column in words[:10]:
                assert column < 1 << 20
                union |= column
            packed += (union & (union+1)) == 0
            moves = [40] * 7
            moves[piece] = slot // 48
            assert stream.write(NODE.pack(*words, 1, *moves, *([0]*7))) == NODE.size
    db.close()
    assert table.stat().st_size == count * NODE.size <= 8388608
    assert sha(catalog_path) == catalog_identity, 'CATALOG_CHANGED'
    for item,report in zip(catalog['routes'],reports,strict=True):
        assert sha(item['file']) == item['sha256'], 'ROUTE_CHANGED'
        part = report['parts'][bucket]
        assert sha(part['file']) == part['sha256'], 'BUCKET_CHANGED'
    target = read(catalog['targetDescriptor'])
    assert sha(catalog['targetDescriptor']) == catalog['targetDescriptorSha256']
    assert sha(target['file']) == catalog['targetDatabaseSha256'] == target['sha256']
    timed(started)
    result = dict(format='tetris-exact-suffix-root-bank-v1', status='UNTRUSTED_INVERSE_PROGRAM_SOURCE',
                  rowClearMode='any', engineSha256=catalog['engineSha256'],
                  targetDescriptor=catalog['targetDescriptor'], targetDescriptorSha256=catalog['targetDescriptorSha256'],
                  targetDatabaseSha256=catalog['targetDatabaseSha256'],
                  table=dict(file=str(table), bytes=table.stat().st_size, rows=count, sha256=sha(table)),
                  producerSha256=sha(__file__), routeCatalog=str(catalog_path), routeCatalogSha256=sha(catalog_path),
                  bucket=bucket, inputRows=scanned, packedRows=packed, globallyGappedRows=count-packed,
                  seconds=time.monotonic()-started,
                  scope='Untrusted complete-choice rank-one candidate rows, including unreachable gapped parents. Full independent admission is required; no safe closure or init reachability.')
    write(out/'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    routing = commands.add_parser('route')
    routing.add_argument('plan', type=Path)
    routing.add_argument('job', type=int)
    routing.add_argument('out', type=Path)
    building = commands.add_parser('source')
    building.add_argument('catalog', type=Path)
    building.add_argument('bucket', type=int)
    building.add_argument('out', type=Path)
    args = parser.parse_args()
    result = route(args.plan,args.job,args.out) if args.command == 'route' else source(args.catalog,args.bucket,args.out)
    print(json.dumps({k:v for k,v in result.items() if k not in ['parts','identities']}))


if __name__ == '__main__':
    main()
