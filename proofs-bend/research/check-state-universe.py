#!/usr/bin/env python3
"""Finite Game enumeration controls and abstract policy-closure controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import sqlite3
import struct
import subprocess

project = Path(__file__).resolve().parents[1]
repo = project.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="fresh artifact directory")
out = parser.parse_args().out.resolve()
out.mkdir(parents=True, exist_ok=False)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
bun = ["bun", "--smol", "--no-env-file", "--config=" + str(project / "scripts/bunfig.toml"), "--no-install"]
commands = []


def run(args, name, success=True):
    log = out / (name + ".log")
    with log.open("x") as stream:
        child = subprocess.Popen(["/usr/bin/time", "-l", *map(str, args)], stdout=stream, stderr=stream,
                                 cwd=repo, start_new_session=True)
        try:
            code = child.wait(timeout=50)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(name + " exceeded fifty wall seconds")
    assert (code == 0) == success, (name, code, str(log))
    if not success:
        assert "AssertionError" in log.read_text(), str(log)
    commands.append({"name": name, "exit": code, "logSha256": sha(log)})


def universe(folder, rows):
    folder.mkdir()
    database = folder / "nodes.sqlite"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE nodes(id INTEGER PRIMARY KEY,state BLOB UNIQUE CHECK(length(state)=44))")
    for i, words in enumerate(rows):
        db.execute("INSERT INTO nodes VALUES(?,?)", (i + 1, struct.pack("<11I", *words)))
    db.commit()
    db.close()
    value = {"status": "FROZEN_UNCERTIFIED_STATE_UNIVERSE", "nodes": len(rows),
             "database": str(database), "databaseSha256": sha(database)}
    (folder / "universe.json").write_text(json.dumps(value) + "\n")
    return value


engine = out / "game.mjs"
run([project / "scripts/bend", project / "Tetris/Game.bend", "-o", engine], "game-build")
producer = project / "research/expand-state-universe.mjs"
oracle = project / "research/check-state-universe.mjs"
closure = project / "research/close-state-universe.py"
exclusion = project / "research/check-state-universe-exclusion.py"
tiny = out / "tiny"
universe(tiny, [[0] * 10 + [127], [0] * 10 + [0], [3, 3] + [0] * 8 + [126],
                [0, 3, 3] + [0] * 7 + [126], [0] * 10 + [1], [3, 3] + [0] * 8 + [0],
                [(1 << 20) - 1] * 9 + [0, 1]])
run([*bun, producer, tiny / "universe.json", engine, tiny / "emitted", 0, 1, 1], "produce")
receipt = tiny / "emitted/part-00000.json"
run([*bun, oracle, tiny / "universe.json", engine, receipt], "oracle")
original = json.loads(receipt.read_text())
original_table_sha = sha(original["file"])
original_receipt_sha = sha(receipt)
run([*bun, producer, tiny / "universe.json", engine, tiny / "emitted", 0, 1, 1], "preserve-output", False)
assert sha(original["file"]) == original_table_sha and sha(receipt) == original_receipt_sha
for name in ["wrong-child", "omitted", "bad-range", "oversized"]:
    report = json.loads(receipt.read_text())
    raw = bytearray(Path(report["file"]).read_bytes())
    path = tiny / (name + ".bin")
    if name == "wrong-child":
        struct.pack_into("<I", raw, 4, 7)
        path.write_bytes(raw)
    elif name == "omitted":
        path.write_bytes(raw[12:])
        report["edges"] -= 1
    elif name == "bad-range":
        path.write_bytes(raw)
        report["high"] += 1
    else:
        with path.open("wb") as stream:
            stream.truncate(8388624)
    report.update({"file": str(path), "bytes": path.stat().st_size, "sha256": sha(path)})
    bad = tiny / (name + ".json")
    bad.write_text(json.dumps(report) + "\n")
    run([*bun, oracle, tiny / "universe.json", engine, bad], name, False)

# This exclusion uses the real Game edges above, rather than synthetic cycles.
expansion = tiny / "expansion"
expansion.mkdir()
summary = {"status": "ENUMERATED_UNTRUSTED_COMPLETE_ACTION_GRAPH", "nodes": original["nodes"],
           "edges": original["edges"], "receipts": [{"chunk": 0, "receipt": str(receipt), "receiptSha256": sha(receipt)}]}
actions = expansion / "summary.json"
actions.write_text(json.dumps(summary) + "\n")
observed = json.loads((out / "oracle.log").read_text().splitlines()[0])
coverage = tiny / "coverage.json"
coverage.write_text(json.dumps({"status": "PASS_COMPLETE_FINITE_ALTERNATIVE_COVERAGE",
    "oracleSha256": observed["sourceSha256"], "engineSha256": observed["engineSha256"],
    "universeSha256": sha(tiny / "universe.json"), "actionSummarySha256": sha(actions),
    "nodes": observed["nodes"], "edges": observed["edges"], "calls": observed["calls"]}) + "\n")
run(["python3", closure, "--base", tiny], "game-closure")
progress = tiny / "closure/progress.json"
run(["python3", exclusion, tiny / "universe.json", actions, coverage, progress, tiny / "exclusion.json"], "game-exclusion")
for name in ["import-mismatch", "unavailable-piece"]:
    value = json.loads(progress.read_text())
    database = tiny / (name + ".sqlite")
    shutil.copy2(value["database"], database)
    db = sqlite3.connect(database)
    if name == "import-mismatch":
        db.execute("UPDATE edges SET move=10 WHERE parent=1 AND piece=0 AND child=3")
    else:
        db.execute("UPDATE removed SET piece=0 WHERE id=3")
    db.commit()
    db.close()
    value.update({"database": str(database), "databaseSha256": sha(database)})
    bad = tiny / (name + ".json")
    bad.write_text(json.dumps(value) + "\n")
    run(["python3", exclusion, tiny / "universe.json", actions, coverage, bad, tiny / (name + "-accepted.json")], name, False)

# These are abstract graphs with state labels, not claimed Tetris transitions.
cases = [("cycle", [1, 1], [(1, 2, 0), (2, 1, 0)], [1, 2]),
         ("adversary", [3, 1], [(1, 2, 0), (2, 2, 0)], [2]),
         ("repair", [1, 1, 1], [(1, 2, 0), (1, 3, 1), (3, 3, 0)], [1, 3]),
         ("empty", [1, 1], [(1, 2, 0)], [])]
for name, bags, edges, expected in cases:
    folder = out / name
    rows = [[i] + [0] * 9 + [bag] for i, bag in enumerate(bags)] + [[0] * 10 + [127]]
    value = universe(folder, rows)
    expansion = folder / "expansion"
    expansion.mkdir()
    raw = expansion / "part-00000.bin"
    raw.write_bytes(b"".join(struct.pack("<3I", *edge) for edge in edges))
    record = {"chunk": 0, "low": 1, "high": len(rows), "databaseSha256": value["databaseSha256"],
              "file": str(raw), "sha256": sha(raw), "edges": len(edges)}
    receipt = expansion / "part-00000.json"
    receipt.write_text(json.dumps(record) + "\n")
    summary = {"status": "ENUMERATED_UNTRUSTED_COMPLETE_ACTION_GRAPH", "nodes": len(rows),
               "edges": len(edges), "receipts": [{"chunk": 0, "receipt": str(receipt), "receiptSha256": sha(receipt)}]}
    (expansion / "summary.json").write_text(json.dumps(summary) + "\n")
    run(["python3", closure, "--base", folder], name)
    result = json.loads((folder / "closure/progress.json").read_text())
    assert result["phase"] == "DONE"
    db = sqlite3.connect(folder / "closure/work.sqlite")
    assert [row[0] for row in db.execute("SELECT id FROM active ORDER BY id")] == expected
    if name == "repair":
        assert db.execute("SELECT child,move FROM policy WHERE parent=1 AND piece=0").fetchone() == (3, 1)
    db.close()
    # A completed pass is safe to resume with the same frozen inputs/source.
    run(["python3", closure, "--base", folder], name + "-resume")

result = {"status": "PASS", "sourceSha256": sha(__file__), "producerSha256": sha(producer),
          "oracleSha256": sha(oracle), "closureSha256": sha(closure), "exclusionCheckerSha256": sha(exclusion), "engineSha256": sha(engine),
          "gameCases": {"nodes": original["nodes"], "calls": original["gameCalls"], "edges": original["edges"]},
          "mutationsRejected": 4, "exclusionMutantsRejected": 2, "actualGameExclusionChecked": True,
          "existingOutputPreserved": True, "graphCases": [item[0] for item in cases], "commands": commands,
          "scope": "Finite Game all-move/oracle controls and four abstract closure/resume controls. Abstract graph edges are not Tetris witnesses; no safe family or universal backend theorem."}
(out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key != "commands"}))
