#!/usr/bin/env python3
"""Compose checked finite-corpus exclusions; this does not classify game loss."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import struct

parser = argparse.ArgumentParser(description=__doc__)
for name in ["input", "summary", "coverage", "exclusion", "output"]:
    parser.add_argument(name, type=Path)
args = parser.parse_args()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    assert Path(path).stat().st_size <= 2097152
    return json.loads(Path(path).read_text())


assert not args.output.exists(), "use a fresh output path"
cfg, scan, checked, excluded = [read(p) for p in [args.input, args.summary, args.coverage, args.exclusion]]
interface_universe = read(cfg["universe"])
universe_file = cfg["universe"]
projection_evidence = None
if "projection" in interface_universe:
    projection = interface_universe
    assert projection["projection"] == "all-exact-six-piece-states-v1"
    assert projection["status"] == "FROZEN_UNCERTIFIED_STATE_UNIVERSE"
    assert type(projection["nodes"]) is int and 1 <= projection["nodes"] <= 2000000
    assert sha(projection["database"]) == projection["databaseSha256"]
    universe_file = projection["sourceUniverse"]
    assert sha(universe_file) == projection["sourceUniverseSha256"]
    full = read(universe_file)
    assert full["status"] == "FROZEN_UNCERTIFIED_STATE_UNIVERSE"
    assert type(full["nodes"]) is int and 1 <= full["nodes"] <= 2000000
    assert sha(full["database"]) == projection["sourceDatabaseSha256"] == full["databaseSha256"]
    projected_db = sqlite3.connect(Path(projection["database"]).resolve().as_uri() + "?mode=ro", uri=True)
    full_db = sqlite3.connect(Path(full["database"]).resolve().as_uri() + "?mode=ro", uri=True)
    for connection in [projected_db, full_db]:
        connection.executescript("PRAGMA cache_size=-8192;PRAGMA mmap_size=0;PRAGMA temp_store=FILE;")
    expected = 0
    for origin, state in full_db.execute("SELECT id,state FROM nodes ORDER BY id"):
        assert len(state) == 44
        bag = struct.unpack_from("<I", state, 40)[0]
        assert bag <= 127
        if bag.bit_count() != 6:
            continue
        assert projected_db.execute("SELECT state FROM nodes WHERE origin=?", (origin,)).fetchone() == (state,)
        expected += 1
    assert expected == projection["nodes"]
    assert projected_db.execute("SELECT count(*),min(id),max(id),count(DISTINCT origin) FROM nodes").fetchone() == (expected, 1, expected, expected)
    for state, origin in projected_db.execute("SELECT state,origin FROM nodes"):
        assert len(state) == 44 and struct.unpack_from("<I", state, 40)[0].bit_count() == 6
        assert full_db.execute("SELECT state FROM nodes WHERE id=?", (origin,)).fetchone() == (state,)
    projected_db.close()
    full_db.close()
    projection_evidence = {"projectionSha256": sha(cfg["universe"]),
                           "sourceUniverseSha256": sha(universe_file), "sixPieceStates": expected}
universe = read(universe_file)
assert cfg["format"] == "boundary-interface-input-v1"
assert 1 <= cfg["roots"] <= 1600000 and cfg["bytes"] == cfg["roots"] * 10
assert universe["status"] == "FROZEN_UNCERTIFIED_STATE_UNIVERSE"
assert sha(cfg["file"]) == cfg["sha256"] and Path(cfg["file"]).stat().st_size == cfg["bytes"]
assert sha(cfg["universe"]) == cfg["universeSha256"]
assert sha(universe_file) == excluded["universeSha256"]
assert sha(universe["database"]) == universe["databaseSha256"]
assert sha(cfg["targetDatabase"]) == cfg["targetDatabaseSha256"]
assert scan["status"] == "COMPLETE_UNTRUSTED_INTERFACE"
assert checked["status"] == "PASS_COMPLETE_FINITE_INTERFACE"
assert checked["sourceSha256"] == sha(Path(__file__).with_name("verify-boundary-interface.py"))
assert checked["checkerSha256"] == sha(Path(__file__).with_name("check-boundary-interface.mjs"))
assert checked["inputSha256"] == sha(args.input) and checked["scanSha256"] == sha(args.summary)
assert excluded["status"] == "PASS_COMPLETE_FINITE_UNIVERSE_EXCLUSION"
assert excluded["sourceSha256"] == sha(Path(__file__).with_name("check-state-universe-exclusion.py"))
assert excluded["nodes"] == universe["nodes"] and excluded["closedSubset"] == 0
for flag in ["allImportedEdgesMatch", "allAdversaryPiecesAvailable", "allResponseChildrenEarlierRank"]:
    assert excluded[flag] is True

# The old exclusion is a checked dependency, not a regenerated Game enumeration.
# Bind its graph, coverage and removal-rank receipts by their original hashes.
old_dir = args.exclusion.resolve().parent
old_graph = read(old_dir / "expansion/summary.json")
old_coverage = old_dir / "independent/report.json"
old_closure = old_dir / "closure/progress.json"
assert sha(old_dir / "expansion/summary.json") == excluded["actionSummarySha256"]
assert sha(old_coverage) == excluded["coverageSha256"]
assert sha(old_closure) == excluded["closureSha256"]
closure = read(old_closure)
assert sha(closure["database"]) == excluded["databaseSha256"] == closure["databaseSha256"]
assert old_graph["nodes"] == universe["nodes"]

records = sorted(scan["records"], key=lambda r: r["chunk"])
proofs = sorted(checked["results"], key=lambda r: r["chunk"])
chunks = list(range((cfg["roots"] + 4095) // 4096))
assert [r["chunk"] for r in records] == [r["chunk"] for r in proofs] == chunks
source = sqlite3.connect(Path(cfg["targetDatabase"]).resolve().as_uri() + "?mode=ro", uri=True)
source.executescript("PRAGMA cache_size=-8192;PRAGMA mmap_size=0;PRAGMA temp_store=FILE;")
nodes = sqlite3.connect(Path(universe["database"]).resolve().as_uri() + "?mode=ro", uri=True)
nodes.executescript("PRAGMA cache_size=-8192;PRAGMA mmap_size=0;PRAGMA temp_store=FILE;")
# The entire bag-zero interface in U must be included in B and pass. Otherwise
# a rejected B row might already have an old rank, invalidating the partition.
boundaries = {}
for state, in nodes.execute("SELECT state FROM nodes WHERE substr(state,41,4)=x'00000000'"):
    ws = struct.unpack("<11I", state)
    assert max(ws[:10]) <= 255
    boundaries[bytes(ws[:10])] = False
assert len(boundaries) <= 65536, "use disk marks for a larger boundary interface"
count, positives = 0, 0
failures = [0] * 7
actual = iter(source.execute("SELECT key FROM states ORDER BY key"))
with Path(cfg["file"]).open("rb") as roots:
    for item, proof in zip(records, proofs):
        assert sha(item["receipt"]) == item["receiptSha256"] == proof["receiptSha256"]
        assert proof["status"] == "PASS_COMPLETE_FINITE_INTERFACE_SHARD"
        assert proof["sourceSha256"] == checked["checkerSha256"] and proof["inputSha256"] == sha(args.input)
        r = read(item["receipt"])
        assert r["chunk"] == item["chunk"] and r["low"] == count
        assert r["rows"] == min(4096, cfg["roots"] - count) == proof["rows"]
        assert sha(r["file"]) == r["sha256"]
        assert Path(r["file"]).stat().st_size == r["bytes"] == r["rows"] * 104 <= 8388608
        local_positive, local_failures = 0, [0] * 7
        with Path(r["file"]).open("rb") as stream:
            while chunk := stream.read(104 * 256):
                assert len(chunk) % 104 == 0
                for words in struct.iter_unpack("<26I", chunk):
                    key = roots.read(10)
                    assert len(key) == 10 and next(actual, None) == (key,)
                    assert words[:11] == tuple(key) + (0,)
                    failed = words[11]
                    assert failed <= 7
                    if failed == 7:
                        assert key in boundaries, "positive boundary outside old universe"
                        assert not boundaries[key], "duplicate interface key"
                        boundaries[key] = True
                        positives += 1
                        local_positive += 1
                    else:
                        assert key not in boundaries, "rejected boundary is already in old universe"
                        failures[failed] += 1
                        local_failures[failed] += 1
                    count += 1
        assert local_positive == proof["positive"] == r["positive"]
        assert local_failures == proof["failures"] == r["failures"]
    assert roots.read(1) == b"" and next(actual, None) is None
assert count == cfg["roots"] == checked["rows"] == scan["rows"]
assert positives == len(boundaries) == checked["positive"] == scan["positive"] and all(boundaries.values())
assert failures == checked["failures"] == scan["failures"]
source.close()
nodes.close()
# New boundaries: rank 1, adverse piece from the failed interface. Its complete
# replay found no U child; every Played child had a nonzero six-piece bag, so
# it also cannot be a newly added bag-zero boundary. Old states: old rank + 1.
# Old U children have smaller shifted rank; any new-boundary child has rank 1.
result = {"status": "PASS_COMPOSED_FINITE_BOUNDARY_UNION_EXCLUSION", "sourceSha256": sha(__file__),
          "inputSha256": sha(args.input), "scanSha256": sha(args.summary), "coverageSha256": sha(args.coverage),
          "priorExclusionSha256": sha(args.exclusion), "priorUniverseSha256": sha(universe_file),
          "priorStates": universe["nodes"], "boundaryStates": count, "overlapStates": positives,
          "unionStates": universe["nodes"] + count - positives, "addedBoundaryStates": count - positives,
          "allPositiveBoundariesAlreadyInUniverse": True, "allOldBoundariesPass": True,
          "rankAssignment": {"newBoundaryRank": 1, "oldRankShift": 1}, "closedSubset": 0,
          "scope": "Host composition of prior complete compiled-Game exclusion and complete first-response coverage. No nonempty closed subset of this exact union. Forced exit is not unrestricted Tetris loss; no literal/kernel or backend theorem."}
if projection_evidence is not None:
    result["projection"] = projection_evidence
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("x") as stream:
    stream.write(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
