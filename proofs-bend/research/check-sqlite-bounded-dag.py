#!/usr/bin/env python3
"""Finite bounded SQL/native controls and independent complete leaf membership."""
import argparse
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
parser.add_argument("out", type=Path, help="fresh test directory, or existing accepted report directory")
parser.add_argument("--accept", type=Path, help="validate an existing bounded discovery report instead of running fixtures")
parser.add_argument("--engine", type=Path)
parser.add_argument("--checker", type=Path)
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=bool(args.accept))
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


bun = ["bun", "--smol", "--no-env-file", "--config=" + str(project / "scripts/bunfig.toml"), "--no-install"]
commands = []


def run(command, name, success=True):
    started = time.monotonic()
    with (out / (name + ".log")).open("x") as log:
        child = subprocess.Popen(["/usr/bin/time", "-l", *map(str, command)], stdout=log, stderr=log,
                                 cwd=repo, start_new_session=True)
        try:
            code = child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(name + " exceeded sixty wall seconds")
    assert (code == 0) == success, (name, code, str(out / (name + ".log")))
    commands.append({"name": name, "exit": code, "seconds": time.monotonic() - started,
                     "logSha256": sha(out / (name + ".log"))})


helper = project / "research/check-sqlite-bounded-dag.mjs"


def accept(report_file, engine, checker, label):
    report_file = report_file.resolve()
    run([*bun, helper, "replay", engine, checker, report_file], label + "-replay")
    report = json.loads(report_file.read_text())
    folder = report_file.parent
    leaves = json.loads((folder / "leaf-atlas.json").read_text())
    database = Path(report["externalTarget"]["file"])
    assert sha(database) == report["externalTarget"]["sha256"]
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA cache_size=-8192")
    for leaf in leaves:
        words = leaf["start"]
        assert len(words) == 11 and words[10] == 0 and all(type(w) is int and 0 <= w <= 255 for w in words[:10])
        assert db.execute("SELECT 1 FROM states WHERE key=?", (bytes(words[:10]),)).fetchone() == (1,)
    db.close()
    assert sha(database) == report["externalTarget"]["sha256"]
    membership = {"status": "PASS", "sourceSha256": sha(__file__), "reportSha256": sha(report_file),
                  "leafAtlasSha256": sha(folder / "leaf-atlas.json"), "targetDatabaseSha256": sha(database),
                  "leavesChecked": len(leaves)}
    (folder / "membership.json").write_text(json.dumps(membership, indent=2) + "\n")
    run([*bun, helper, "accept", engine, checker, report_file], label + "-accept")
    return json.loads((folder / "acceptance.json").read_text())


if args.accept:
    assert args.engine and args.checker
    result = accept(args.accept, args.engine.resolve(), args.checker.resolve(), "full")
    (out / "validation.json").write_text(json.dumps({"status": "PASS", "sourceSha256": sha(__file__),
        "acceptance": result, "commands": commands}, indent=2) + "\n")
    print(json.dumps(result))
    raise SystemExit(0)

native, engine, checker, exact = [out / n for n in ("native", "game.mjs", "checker.mjs", "exact.mjs")]
run(["python3", project / "scripts/check.py", project / "research/SqliteBoundedDag.bend", "--check-only"], "pure-check")
for source, binary, name in [(project / "research/SqliteBoundedDagMain.bend", native, "native-build"),
                              (project / "Tetris/Game.bend", engine, "game-build"),
                              (project / "Tetris/BoundedReturnDag.bend", checker, "checker-build"),
                              (project / "Tetris/ReturnDag.bend", exact, "exact-build")]:
    run([project / "scripts/bend", source, "-o", binary], name)
run([*bun, project / "research/check-sqlite-dag.mjs", "fixtures", engine, checker, out / "fixtures.json"], "fixtures")
keys = json.loads((out / "fixtures.json").read_text())["twoPieceKeys"]
for name, rows in [("one-o", [bytes([3, 3] + [0] * 8)]), ("two-pieces", [bytes.fromhex(k) for k in keys]),
                   ("empty", []), ("root", [bytes(10)])]:
    db = sqlite3.connect(out / (name + ".sqlite"))
    db.execute("CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10))WITHOUT ROWID")
    db.executemany("INSERT INTO states VALUES (?)", [(key,) for key in rows])
    db.commit()
    db.close()
sqlite3.connect(out / "bad-schema.sqlite").close()
driver = project / "research/sqlite-bounded-dag.mjs"
attempts, positives = [], []


def produce(name, database, bag, depth, power=0, work=100000, extra=(), executable=native):
    folder = out / name
    run([*bun, driver, "--native", executable, "--engine", engine, "--database", database,
         "--out", folder, "--start", json.dumps([0] * 10 + [bag]), "--depth", depth,
         "--cache", power, "--work", work, *extra], name)
    report = json.loads((folder / "report.json").read_text())
    attempts.append({"name": name, "reportSha256": sha(folder / "report.json"),
                     "status": report["status"], "fault": report["fault"], "producer": report["producer"]})
    return report, folder


for power in (0, 1, 16):
    for label, bag, depth, duration, paths, coverage in [("one-o", 1, 2, 1, "1", "7"),
                                                        ("two-pieces", 3, 3, 2, "2", "14")]:
        name = label + "-" + str(power)
        report, folder = produce(name, out / (label + ".sqlite"), bag, depth, power)
        assert report["status"] == "WIN" and report["checked"]["root"] > 0
        accepted = accept(folder / "report.json", engine, checker, name)
        assert accepted["durations"] == [{"length": duration, "paths": paths}]
        assert accepted["fullHorizonOrders"] == coverage
        positives.append({"report": str(folder / "report.json"), "acceptanceSha256": sha(folder / "acceptance.json")})
    report, folder = produce("root-" + str(power), out / "root.sqlite", 0, 1, power)
    assert report["status"] == "UNKNOWN" and report["table"] is None
    assert report["producer"]["status"] == "LOSE" and report["producer"]["rows"] == 0

# An all-positive prefilter exercises native loading and exact SQL on every
# candidate. Its contents deliberately provide no membership authority.
filter_file = out / "all-positive.bin"
filter_file.write_bytes(b"\xff" * 2097152)
for label, bag, depth in [("one-o", 1, 2), ("two-pieces", 3, 3)]:
    descriptor = out / (label + "-filter.json")
    descriptor.write_text(json.dumps({"format": "exact-target-prefilter-u32le-v1", "bytes": 2097152,
        "hashes": 4, "targetDatabaseSha256": sha(out / (label + ".sqlite")),
        "file": str(filter_file), "sha256": sha(filter_file), "members": 1 if bag == 1 else len(keys)}) + "\n")
    name = label + "-filtered"
    report, folder = produce(name, out / (label + ".sqlite"), bag, depth, 1, extra=("--filter", descriptor))
    assert report["status"] == "WIN" and report["producer"]["filterRejected"] == 0
    accept(folder / "report.json", engine, checker, name)
    positives.append({"report": str(folder / "report.json"), "acceptanceSha256": sha(folder / "acceptance.json")})
for name, patch in [("corrupt", {"sha256": "0" * 64}), ("wrong-db", {"targetDatabaseSha256": "0" * 64})]:
    descriptor = json.loads((out / "one-o-filter.json").read_text())
    descriptor.update(patch)
    path = out / (name + "-filter.json")
    path.write_text(json.dumps(descriptor) + "\n")
    run([*bun, driver, "--native", native, "--engine", engine, "--database", out / "one-o.sqlite",
         "--filter", path, "--out", out / name], name, success=False)
    assert not (out / name).exists()

# A rejected first boundary does not end a longer search. It explores the next
# bag (more than forty Game calls), while an empty SQL target never accepts.
for depth in (1, 2):
    report, _ = produce("miss-" + str(depth), out / "empty.sqlite", 1, depth)
    assert report["status"] == "UNKNOWN" and report["producer"]["status"] == "LOSE" and report["table"] is None
    if depth == 2:
        assert report["producer"]["transitions"] > 40 and report["producer"]["membershipLookups"] > 1
for name, database, bag, work in [("work-cap", out / "two-pieces.sqlite", 3, 1),
                                  ("wrong-piece", out / "one-o.sqlite", 4, 100000),
                                  ("database-error", out / "bad-schema.sqlite", 1, 100000)]:
    report, _ = produce(name, database, bag, 2, work=work)
    assert report["status"] == "UNKNOWN" and report["table"] is None
one_file = out / "one-o-0/report.json"
run([*bun, project / "research/check-dag-bend.mjs", engine, exact, one_file], "wrong-checker", success=False)
assert "graph checker duration mismatch" in (out / "wrong-checker.log").read_text()

# A legal Boundary move outside the SQL family must fail independent inclusion,
# even when its tampered table digest is recomputed correctly.
forged = out / "forged-membership"
forged.mkdir()
report = json.loads(one_file.read_text())
raw = bytearray(Path(report["table"]["file"]).read_bytes())
assert struct.unpack_from("<I", raw, 48)[0] == 0
struct.pack_into("<I", raw, 48, 1)
table = forged / "nodes.bin"
table.write_bytes(raw)
report["table"] = {"file": str(table), "bytes": len(raw), "sha256": sha(table)}
report_file = forged / "report.json"
report_file.write_text(json.dumps(report) + "\n")
run(["python3", __file__, forged, "--accept", report_file, "--engine", engine, "--checker", checker],
    "forged-membership", success=False)
assert not (forged / "membership.json").exists() and not (forged / "acceptance.json").exists()

# Protocol substitutions cannot silently change exact versus bounded duration.
lines = (out / "one-o-0/producer.jsonl").read_text().splitlines()
for name, mode in [("absent", None), ("null", None), ("exact", "exact"), ("unknown", "later")]:
    header = json.loads(lines[0])
    if name == "absent":
        del header["termination"]
    else:
        header["termination"] = mode
    trace = out / (name + ".jsonl")
    trace.write_text(json.dumps(header) + "\n" + "\n".join(lines[1:]) + "\n")
    stub = out / (name + ".py")
    stub.write_text("#!/usr/bin/env python3\nfrom pathlib import Path\nprint(Path(" + repr(str(trace)) + ").read_text(),end='')\n")
    stub.chmod(0o700)
    report, _ = produce("header-" + name, out / "one-o.sqlite", 1, 2, executable=stub)
    assert report["status"] == "UNKNOWN" and report["fault"] and report["table"] is None
for name, body, extra in [("wall-cap", "import time\ntime.sleep(5)\n", ("--wall", 1)),
                          ("byte-cap", "print('x'*2049,flush=True)\n", ("--bytes", 1024))]:
    stub = out / (name + ".py")
    stub.write_text("#!/usr/bin/env python3\n" + body)
    stub.chmod(0o700)
    report, _ = produce(name, out / "one-o.sqlite", 1, 2, executable=stub, extra=extra)
    assert report["status"] == "UNKNOWN" and report["table"] is None
    assert report["fault"] == ("WALL_CAP" if name == "wall-cap" else "OUTPUT_BYTE_CAP")
for name, extra in [("bad-depth", ("--depth", 0)), ("bad-cache", ("--cache", 17)),
                    ("bad-bytes", ("--bytes", 8388609))]:
    run([*bun, driver, "--native", native, "--engine", engine, "--database", out / "one-o.sqlite",
         "--out", out / name, *extra], name, success=False)
    assert not (out / name).exists()
result = {"status": "PASS", "sourceSha256": sha(__file__), "helperSha256": sha(helper),
          "driverSha256": sha(driver), "nativeSha256": sha(native), "engineSha256": sha(engine),
          "checkerSha256": sha(checker), "positives": positives, "attempts": attempts, "commands": commands,
          "scope": "Finite bounded native SQL controls; eight early programs pass complete actual/SQL/canonical leaf-Atlas checks. Root progress, failed-boundary continuation, cache, filter identity, forged-membership and duration controls pass. No search/backend theorem or safe closure."}
(out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: v for k, v in result.items() if k not in ("attempts", "commands", "positives")}))
