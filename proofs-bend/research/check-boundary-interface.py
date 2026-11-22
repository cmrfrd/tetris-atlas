#!/usr/bin/env python3
"""Finite actual-Game controls for boundary classification and exclusion composition."""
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
parser.add_argument("output", type=Path, help="fresh artifact directory")
out = parser.parse_args().output.resolve()
out.mkdir(parents=True, exist_ok=False)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
bun = ["bun", "--smol", "--no-env-file", "--config=" + str(project / "scripts/bunfig.toml"), "--no-install"]
commands = []


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def read(path):
    return json.loads(path.read_text())


def run(command, name, success=True):
    log = out / (name + ".log")
    with log.open("x") as stream:
        child = subprocess.Popen(["/usr/bin/time", "-l", *map(str, command)], cwd=repo,
                                 stdout=stream, stderr=stream, start_new_session=True)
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


engine = out / "game.mjs"
run([project / "scripts/bend", project / "Tetris/Game.bend", "-o", engine], "game-build")
fixture = out / "fixture.mjs"
fixture.write_text('''import {writeFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const {default:G}=await import(pathToFileURL(process.argv[2]));
const fields=[...'abcdefghij'];const words=s=>fields.map(f=>s.board[f]).concat(s.remaining);
const rows=[words(G.init()),[...Array(10).fill(0),0]];
for(const piece of ['O','I','S','Z','T','L','J']){
 const draw=G.draw(G.init(),{$:piece}),r=G.play(draw.value,{$:'R0'},0);
 if(r.$!=='Played')throw Error('fixture must play');rows.push(words(r.state));
}
writeFileSync(process.argv[3],JSON.stringify(rows)+'\\n');
''')
run([*bun, fixture, engine, out / "states.json"], "fixture")
tiny = out / "tiny"
tiny.mkdir()
database = tiny / "nodes.sqlite"
db = sqlite3.connect(database)
db.execute("CREATE TABLE nodes(id INTEGER PRIMARY KEY,state BLOB UNIQUE CHECK(length(state)=44))")
rows = read(out / "states.json")
for i, words in enumerate(rows):
    db.execute("INSERT INTO nodes VALUES (?,?)", (i + 1, struct.pack("<11I", *words)))
db.commit()
db.close()
u = {"status": "FROZEN_UNCERTIFIED_STATE_UNIVERSE", "nodes": len(rows),
     "database": str(database), "databaseSha256": sha(database)}
write(tiny / "universe.json", u)
target = tiny / "target.sqlite"
db = sqlite3.connect(target)
db.execute("CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10)) WITHOUT ROWID")
keys = [bytes(10), bytes([1] + [0] * 9)]
db.executemany("INSERT INTO states VALUES (?)", [(key,) for key in keys])
db.commit()
db.close()
roots = tiny / "roots.bin"
roots.write_bytes(b"".join(keys))
input_file = tiny / "input.json"
cfg = {"format": "boundary-interface-input-v1", "file": str(roots), "sha256": sha(roots),
       "bytes": roots.stat().st_size, "roots": len(keys), "universe": str(tiny / "universe.json"),
       "universeSha256": sha(tiny / "universe.json"), "targetDatabase": str(target), "targetDatabaseSha256": sha(target)}
write(input_file, cfg)
producer = project / "research/classify-boundary-interface.mjs"
checker = project / "research/check-boundary-interface.mjs"
verifier = project / "research/verify-boundary-interface.py"
union = project / "research/check-boundary-union.py"
run([*bun, producer, input_file, engine, tiny / "emitted", 0, 1, 1], "produce-interface")
receipt = tiny / "emitted/part-0000.json"
r = read(receipt)
assert r["positive"] == 1 and sum(r["failures"]) == 1
run([*bun, checker, input_file, engine, receipt], "check-interface")
original_table_sha, original_receipt_sha = sha(r["file"]), sha(receipt)
run([*bun, producer, input_file, engine, tiny / "emitted", 0, 1, 1], "preserve-output", False)
assert sha(r["file"]) == original_table_sha and sha(receipt) == original_receipt_sha
for name in ["false-negative", "wrong-successor", "wrong-mask", "short-file"]:
    bad = read(receipt)
    raw = bytearray(Path(bad["file"]).read_bytes())
    if name == "false-negative":
        struct.pack_into("<I", raw, 44, 0)
        struct.pack_into("<I", raw, 48, 40)
        struct.pack_into("<I", raw, 76, 0)
    elif name == "wrong-successor":
        struct.pack_into("<I", raw, 76, 1)  # init has bag 127, not an actual played successor
    elif name == "wrong-mask":
        struct.pack_into("<I", raw, 40, 127)
    else:
        raw = raw[:-104]
    table = tiny / (name + ".bin")
    table.write_bytes(raw)
    bad.update({"file": str(table), "sha256": sha(table), "bytes": len(raw)})
    path = tiny / (name + ".json")
    write(path, bad)
    run([*bun, checker, input_file, engine, path], name, False)
summary = tiny / "interface.json"
scan = {"status": "COMPLETE_UNTRUSTED_INTERFACE", "records": [
    {"chunk": 0, "receipt": str(receipt), "receiptSha256": sha(receipt)}],
    "rows": len(keys), "positive": r["positive"], "failures": r["failures"]}
write(summary, scan)
run(["python3", verifier, input_file, engine, summary, tiny / "verified", "--workers", 1], "verify-interface")
for name, records in [("missing-chunk", []), ("duplicate-chunk", scan["records"] * 2)]:
    bad = {**scan, "records": records}
    path = tiny / (name + ".json")
    write(path, bad)
    run(["python3", verifier, input_file, engine, path, tiny / name], name, False)

# Independently enumerate and exclude the old tiny universe with actual Game.
expansion = tiny / "expansion"
expansion.mkdir()
run([*bun, project / "research/expand-state-universe.mjs", tiny / "universe.json", engine,
     expansion / "emitted", 0, 1, 1], "old-enumerate")
action_receipt = expansion / "emitted/part-00000.json"
a = read(action_receipt)
actions = expansion / "summary.json"
write(actions, {"status": "ENUMERATED_UNTRUSTED_COMPLETE_ACTION_GRAPH", "nodes": len(rows), "edges": a["edges"],
                "receipts": [{"chunk": 0, "receipt": str(action_receipt), "receiptSha256": sha(action_receipt)}]})
run([*bun, project / "research/check-state-universe.mjs", tiny / "universe.json", engine, action_receipt], "old-replay")
observed = json.loads((out / "old-replay.log").read_text().splitlines()[0])
independent = tiny / "independent"
independent.mkdir()
write(independent / "report.json", {"status": "PASS_COMPLETE_FINITE_ALTERNATIVE_COVERAGE",
      "oracleSha256": observed["sourceSha256"], "engineSha256": observed["engineSha256"],
      "universeSha256": sha(tiny / "universe.json"), "actionSummarySha256": sha(actions),
      "nodes": observed["nodes"], "edges": observed["edges"], "calls": observed["calls"]})
run(["python3", project / "research/close-state-universe.py", "--base", tiny], "old-closure")
run(["python3", project / "research/check-state-universe-exclusion.py", tiny / "universe.json", actions,
     independent / "report.json", tiny / "closure/progress.json", tiny / "exclusion.json"], "old-exclusion")
union_args = ["python3", union, input_file, summary, tiny / "verified/report.json", tiny / "exclusion.json"]
run([*union_args, tiny / "union.json"], "union")
assert read(tiny / "union.json")["unionStates"] == len(rows) + 1
assert read(tiny / "union.json")["closedSubset"] == 0
# A complete classification cannot be reused with a different boundary family.
wrong_target = tiny / "wrong-target.sqlite"
db = sqlite3.connect(wrong_target)
db.execute("CREATE TABLE states(key BLOB PRIMARY KEY)")
db.execute("INSERT INTO states VALUES (?)", (bytes(10),))
db.commit()
db.close()
bad_cfg = {**cfg, "targetDatabase": str(wrong_target), "targetDatabaseSha256": sha(wrong_target)}
bad_input = tiny / "wrong-target.json"
write(bad_input, bad_cfg)
run(["python3", union, bad_input, summary, tiny / "verified/report.json", tiny / "exclusion.json",
     tiny / "wrong-target-union.json"], "changed-target", False)

# A fresh-bag placement always has six pieces remaining. Check that projecting
# to exactly those full states preserves the interface and its union witness.
projected = tiny / "six.sqlite"
db = sqlite3.connect(projected)
db.execute("CREATE TABLE nodes(id INTEGER PRIMARY KEY,state BLOB UNIQUE,origin INTEGER UNIQUE)")
for origin, words in enumerate(rows, 1):
    if words[10].bit_count() == 6:
        db.execute("INSERT INTO nodes(state,origin) VALUES (?,?)", (struct.pack("<11I", *words), origin))
db.commit()
db.close()
projection = {"status": "FROZEN_UNCERTIFIED_STATE_UNIVERSE", "projection": "all-exact-six-piece-states-v1",
              "nodes": 7, "database": str(projected), "databaseSha256": sha(projected),
              "sourceUniverse": str(tiny / "universe.json"), "sourceUniverseSha256": sha(tiny / "universe.json"),
              "sourceDatabaseSha256": u["databaseSha256"]}
projection_file = tiny / "six.json"
write(projection_file, projection)
projected_cfg = {**cfg, "universe": str(projection_file), "universeSha256": sha(projection_file)}
projected_input = tiny / "projected-input.json"
write(projected_input, projected_cfg)
run([*bun, producer, projected_input, engine, tiny / "projected-emitted", 0, 1, 1], "projected-produce")
projected_receipt = tiny / "projected-emitted/part-0000.json"
projected_scan = {**scan, "records": [{"chunk": 0, "receipt": str(projected_receipt),
                                      "receiptSha256": sha(projected_receipt)}]}
projected_summary = tiny / "projected-summary.json"
write(projected_summary, projected_scan)
run(["python3", verifier, projected_input, engine, projected_summary, tiny / "projected-verified",
     "--workers", 1], "projected-replay")
projected_args = ["python3", union, projected_input, projected_summary,
                  tiny / "projected-verified/report.json", tiny / "exclusion.json"]
run([*projected_args, tiny / "projected-union.json"], "projected-union")
assert read(tiny / "projected-union.json")["unionStates"] == len(rows) + 1
assert read(tiny / "projected-union.json")["projection"]["sixPieceStates"] == 7
for name in ["omit", "wrong-origin", "extra-mask"]:
    bad_db = tiny / ("projection-" + name + ".sqlite")
    shutil.copy2(projected, bad_db)
    db = sqlite3.connect(bad_db)
    if name == "omit":
        db.execute("DELETE FROM nodes WHERE id=1")
    elif name == "wrong-origin":
        db.execute("UPDATE nodes SET origin=100 WHERE id=1")
    else:
        db.execute("INSERT INTO nodes(state,origin) VALUES (?,1)", (struct.pack("<11I", *rows[0]),))
    db.commit()
    count = db.execute("SELECT count(*) FROM nodes").fetchone()[0]
    db.close()
    bad_projection = tiny / ("projection-" + name + ".json")
    write(bad_projection, {**projection, "database": str(bad_db), "databaseSha256": sha(bad_db), "nodes": count})
    bad_input = tiny / ("projection-" + name + "-input.json")
    write(bad_input, {**projected_cfg, "universe": str(bad_projection), "universeSha256": sha(bad_projection)})
    run(["python3", union, bad_input, projected_summary, tiny / "projected-verified/report.json",
         tiny / "exclusion.json", tiny / ("projection-" + name + "-union.json")], "projection-" + name, False)
report = {"status": "PASS", "sourceSha256": sha(__file__), "producerSha256": sha(producer),
          "checkerSha256": sha(checker), "verifierSha256": sha(verifier), "unionCheckerSha256": sha(union),
          "engineSha256": sha(engine), "roots": len(keys), "positive": 1, "negative": 1,
          "mutationsRejected": 10, "commands": commands,
          "scope": "Finite actual-Game direct/projected interface and ten-state union exclusion controls. The odd-cell fixture is not asserted reachable; no safe-family or infinite-play theorem."}
write(out / "report.json", report)
print(json.dumps(report))
