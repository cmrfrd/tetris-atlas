#!/usr/bin/env python3
"""Build an exact on-disk candidate frontier from audited finite-entry leaves.

This checks file integrity and necessary board invariants. It does not replace
the strategy audit in compose-return-entry.mjs or certify frontier closure.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import struct

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("manifest", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--cache-mib", type=int, default=8)
args = parser.parse_args()
if not 1 <= args.cache_mib <= 64:
    parser.error("cache must be 1..64 MiB")
if args.output.exists() or args.output.with_suffix(args.output.suffix + ".partial").exists():
    parser.error("use a new output path")
if args.manifest.stat().st_size > 32 * 1024 * 1024:
    parser.error("oversized manifest")
raw_manifest = args.manifest.read_bytes()
manifest = json.loads(raw_manifest)
assert manifest["format"] == "tetris-two-bag-entry-v1" and manifest["status"] == "ACCEPTED_FINITE_ENTRY"
assert manifest["missingStates"] == 0 and manifest["coveredTwoBagOrders"] == "25401600"
assert 1 <= len(manifest["selected"]) <= 65536 and len(manifest["selected"]) == manifest["startStates"]
for check in manifest["checks"]:
    assert hashlib.sha256(Path(check["file"]).read_bytes()).hexdigest() == check["sha256"]
assert hashlib.sha256(Path(manifest["entryFile"]).read_bytes()).hexdigest() == manifest["entrySha256"]

partial = args.output.with_suffix(args.output.suffix + ".partial")
db = sqlite3.connect(partial)
db.execute(f"PRAGMA cache_size=-{args.cache_mib * 1024}")
db.execute("PRAGMA temp_store=FILE")
db.execute("PRAGMA journal_mode=OFF")
db.execute("PRAGMA synchronous=OFF")
db.execute("CREATE TABLE boards (state BLOB PRIMARY KEY CHECK(length(state)=44)) WITHOUT ROWID")
count = 0
for i, selected in enumerate(manifest["selected"]):
    continuation = selected["continuation"]
    assert continuation is not None and 0 <= continuation["height"] <= 20
    leaf = continuation["leafFile"]
    assert leaf is not None and leaf["records"] == 5040
    source = Path(leaf["file"])
    assert source.stat().st_size == leaf["records"] * 44
    digest = hashlib.sha256()
    read = 0
    with source.open("rb") as stream:
        while chunk := stream.read(44 * 4096):
            assert len(chunk) % 44 == 0
            digest.update(chunk)
            batch = []
            for offset in range(0, len(chunk), 44):
                record = chunk[offset:offset+44]
                words = struct.unpack("<11I", record)
                assert words[10] == 0 and all(c < 1 << continuation["height"] for c in words[:10])
                full = 0xffffffff
                for c in words[:10]:
                    full &= c
                assert full == 0 and sum(c.bit_count() for c in words[:10]) % 10 == 6
                batch.append((record,))
            db.executemany("INSERT OR IGNORE INTO boards VALUES (?)", batch)
            read += len(batch)
    assert read == leaf["records"] and digest.hexdigest() == leaf["sha256"]
    count += read
    if (i + 1) % 128 == 0:
        db.commit()
        print(json.dumps({"completedStarts": i+1, "totalStarts": manifest["startStates"], "leafRecords": count}), flush=True)

db.commit()
unique = db.execute("SELECT COUNT(*) FROM boards").fetchone()[0]
cells, heights = Counter(), Counter()
cursor = db.execute("SELECT state FROM boards ORDER BY state")
while rows := cursor.fetchmany(4096):
    for row in rows:
        words = struct.unpack("<11I", row[0])
        cells[sum(c.bit_count() for c in words[:10])] += 1
        heights[max(c.bit_length() for c in words[:10])] += 1
db.close()
partial.rename(args.output)
evidence = {"format": "tetris-candidate-frontier-v1", "manifest": str(args.manifest),
    "manifestSha256": hashlib.sha256(raw_manifest).hexdigest(), "leafRecords": count, "uniqueStates": unique,
    "sqliteCacheMiB": args.cache_mib, "chunkRecords": 4096, "cellCounts": dict(sorted(cells.items())),
    "heights": dict(sorted(heights.items())), "databaseBytes": args.output.stat().st_size,
    "sourceSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "scope": "Exact candidate endpoint census from previously audited files; no safe-set closure proof."}
args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(evidence, indent=2)+"\n")
print(json.dumps(evidence), flush=True)
