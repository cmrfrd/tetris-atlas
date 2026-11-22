#!/usr/bin/env python3
"""Check a finite corpus exclusion using complete Game coverage and ranked witnesses."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import struct

parser = argparse.ArgumentParser(description=__doc__)
for name in ["universe", "actions", "coverage", "closure", "output"]:
    parser.add_argument(name, type=Path)
args = parser.parse_args()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    assert Path(path).stat().st_size <= 1048576, "oversized corpus metadata"
    return json.loads(Path(path).read_text())


assert not args.output.exists(), "use a fresh output path"
u, g, covered, result = [read(path) for path in [args.universe, args.actions, args.coverage, args.closure]]
assert u["status"] == "FROZEN_UNCERTIFIED_STATE_UNIVERSE"
assert type(u["nodes"]) is int and 1 <= u["nodes"] <= 2000000
assert g["status"] == "ENUMERATED_UNTRUSTED_COMPLETE_ACTION_GRAPH" and g["nodes"] == u["nodes"]
assert covered["status"] == "PASS_COMPLETE_FINITE_ALTERNATIVE_COVERAGE"
assert covered["oracleSha256"] == sha(Path(__file__).with_name("check-state-universe.mjs"))
assert covered["engineSha256"] == "b1c0fbcfeea9985b67091efa47296fe76f98022d72742b74521595ac3a702d07"
assert covered["universeSha256"] == sha(args.universe)
assert covered["nodes"] == u["nodes"] and covered["edges"] == g["edges"]
assert covered["actionSummarySha256"] == sha(args.actions) == result["actionSummarySha256"]
assert result["status"] == "EMPTY_RETAINED_ACTION_GRAPH" and result["phase"] == "DONE"
assert result["active"] == 0 and result["nodes"] == u["nodes"]
assert sha(u["database"]) == u["databaseSha256"]
assert sha(result["database"]) == result["databaseSha256"]
db = sqlite3.connect(Path(result["database"]).resolve().as_uri() + "?mode=ro", uri=True)
db.executescript("PRAGMA cache_size=-8192;PRAGMA mmap_size=0;PRAGMA temp_store=FILE;")
db.execute("ATTACH DATABASE ? AS u", (Path(u["database"]).resolve().as_uri() + "?mode=ro",))
assert db.execute("SELECT count(*) FROM u.nodes").fetchone()[0] == u["nodes"]
assert db.execute("SELECT count(*) FROM active").fetchone()[0] == 0
assert db.execute("SELECT count(*) FROM removed").fetchone()[0] == u["nodes"]
assert db.execute("SELECT id FROM u.nodes EXCEPT SELECT id FROM removed LIMIT 1").fetchone() is None
assert db.execute("SELECT id FROM removed EXCEPT SELECT id FROM u.nodes LIMIT 1").fetchone() is None
assert db.execute("SELECT count(DISTINCT rank),min(rank),max(rank) FROM removed").fetchone() == (u["nodes"], 1, u["nodes"])

# Compare every imported edge with its independently replayed raw record. This
# does not assume that a correct count implies a correct import.
actual = iter(db.execute("SELECT parent,piece,move,child FROM edges ORDER BY parent,piece,move"))
records = sorted(g["receipts"], key=lambda item: item["chunk"])
assert [item["chunk"] for item in records] == list(range((u["nodes"] + 2047) // 2048))
edges = 0
for item in records:
    assert sha(item["receipt"]) == item["receiptSha256"]
    receipt = read(item["receipt"])
    path = Path(receipt["file"])
    assert path.stat().st_size == receipt["edges"] * 12 <= 8388608
    assert sha(path) == receipt["sha256"]
    with path.open("rb") as stream:
        while chunk := stream.read(12 * 512):
            assert len(chunk) % 12 == 0
            for parent, child, code in struct.iter_unpack("<3I", chunk):
                piece, move = divmod(code, 40)
                assert next(actual, None) == (parent, piece, move, child), "imported edge differs"
                edges += 1
assert next(actual, None) is None and edges == g["edges"]

# Every state has one available adversarial piece, and all of its in-corpus
# responses lead strictly earlier in the certificate's well-founded order.
assert db.execute("""SELECT 1 FROM removed r
    JOIN edges e ON e.parent=r.id AND e.piece=r.piece
    LEFT JOIN removed child ON child.id=e.child
    WHERE child.rank IS NULL OR child.rank>=r.rank LIMIT 1""").fetchone() is None
nodes, calls = 0, 0
for state, piece in db.execute("SELECT n.state,r.piece FROM u.nodes n JOIN removed r ON r.id=n.id ORDER BY n.id"):
    assert len(state) == 44
    bag = struct.unpack_from("<I", state, 40)[0]
    assert bag <= 127 and type(piece) is int and 0 <= piece < 7
    enabled = bag or 127
    assert enabled & (1 << piece), "unavailable adversarial piece"
    calls += enabled.bit_count() * 40
    nodes += 1
assert nodes == u["nodes"] and calls == covered["calls"]
initial = db.execute("SELECT n.id,r.rank,r.piece FROM u.nodes n JOIN removed r ON r.id=n.id WHERE n.state=?",
                     (struct.pack("<11I", *([0] * 10 + [127])),)).fetchone()
assert db.execute("SELECT count(*) FROM policy").fetchone()[0] == 0
assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
db.close()
evidence = {"status": "PASS_COMPLETE_FINITE_UNIVERSE_EXCLUSION", "sourceSha256": sha(__file__),
            "universeSha256": sha(args.universe), "actionSummarySha256": sha(args.actions),
            "coverageSha256": sha(args.coverage), "closureSha256": sha(args.closure),
            "databaseSha256": result["databaseSha256"], "nodes": nodes, "edges": edges, "gameCallsChecked": calls,
            "allImportedEdgesMatch": True, "allAdversaryPiecesAvailable": True,
            "allResponseChildrenEarlierRank": True, "actualInitWitness": initial, "closedSubset": 0,
            "scope": "Finite compiled-Game/host exclusion of closed subsets of this exact corpus. Forced exit is not loss in unrestricted Tetris; no literal/kernel/backend theorem."}
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("x") as stream:
    stream.write(json.dumps(evidence, indent=2) + "\n")
print(json.dumps(evidence))
