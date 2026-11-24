#!/usr/bin/env python3
"""Finite native SQL DAG integration controls; this supplies no proof terms."""
import argparse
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
parser.add_argument("out", type=Path, help="new artifact directory")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bun = ["bun", "--smol", "--no-env-file", "--config=" + str(project / "scripts/bunfig.toml"), "--no-install"]
commands = []


def run(command, name, success=True):
    started = time.monotonic()
    with (out / (name + ".log")).open("w") as log:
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


native = out / "native"
engine = out / "game.mjs"
checker = out / "checker.mjs"
for source, binary, name in [(project / "research/SqliteDagMain.bend", native, "native-build"),
                              (project / "Tetris/Game.bend", engine, "game-build"),
                              (project / "Tetris/BoundedReturnDag.bend", checker, "checker-build")]:
    run([project / "scripts/bend", source, "-o", binary], name)
helper = project / "research/check-sqlite-dag.mjs"
run([*bun, helper, "fixtures", engine, checker, out / "fixtures.json"], "fixtures")
keys = json.loads((out / "fixtures.json").read_text())["twoPieceKeys"]
for name, rows in [("one-o", [bytes([3, 3] + [0] * 8)]), ("two-pieces", [bytes.fromhex(key) for key in keys]), ("empty", [])]:
    db = sqlite3.connect(out / (name + ".sqlite"))
    db.execute("CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10))WITHOUT ROWID")
    db.executemany("INSERT INTO states VALUES (?)", [(key,) for key in rows])
    db.commit()
    db.close()

sqlite3.connect(out / "bad-schema.sqlite").close()
positives = []
attempts = []
driver = project / "research/sqlite-dag.mjs"


def produce(name, database, start, depth, power, work=100000, extra=(), executable=native):
    folder = out / name
    run([*bun, driver, "--native", executable, "--engine", engine, "--database", database,
         "--out", folder, "--start", json.dumps(start), "--depth", depth, "--cache", power,
         "--work", work, *extra], name)
    report = json.loads((folder / "report.json").read_text())
    attempts.append({"name": name, "reportSha256": sha(folder / "report.json"),
                     "status": report["status"], "fault": report["fault"], "producer": report["producer"]})
    return report, folder


for power in (0, 1, 13):
    for label, bag, depth in [("one-o", 1, 1), ("two-pieces", 3, 2)]:
        report, folder = produce(label + "-" + str(power), out / (label + ".sqlite"), [0] * 10 + [bag], depth, power)
        assert report["status"] == "WIN"
        run([*bun, helper, "replay", engine, checker, folder / "report.json"], folder.name + "-replay")
        leaves = json.loads((folder / "leaf-atlas.json").read_text())
        db = sqlite3.connect("file:" + report["externalTarget"]["file"] + "?mode=ro", uri=True)
        for leaf in leaves:
            words = leaf["start"]
            assert len(words) == 11 and words[10] == 0 and all(type(w) is int and 0 <= w <= 255 for w in words[:10])
            assert db.execute("SELECT 1 FROM states WHERE key=?", (bytes(words[:10]),)).fetchone() == (1,)
        db.close()
        assert sha(report["externalTarget"]["file"]) == report["externalTarget"]["sha256"]
        membership = {"status": "PASS", "sourceSha256": sha(__file__), "reportSha256": sha(folder / "report.json"),
                      "leafAtlasSha256": sha(folder / "leaf-atlas.json"), "targetDatabaseSha256": report["externalTarget"]["sha256"],
                      "leavesChecked": len(leaves)}
        (folder / "membership.json").write_text(json.dumps(membership, indent=2) + "\n")
        run([*bun, helper, "accept", engine, checker, folder / "report.json"], folder.name + "-accept")
        positives.append({"report": str(folder / "report.json"), "acceptanceSha256": sha(folder / "acceptance.json")})
    report, folder = produce("empty-" + str(power), out / "empty.sqlite", [0] * 10 + [1], 1, power)
    assert report["status"] == "UNKNOWN" and report["producer"]["status"] == "LOSE" and report["table"] is None

for name, database, bag, work in [("work-cap", out / "two-pieces.sqlite", 3, 1),
                                  ("wrong-current-piece", out / "one-o.sqlite", 4, 100000),
                                  ("database-error", out / "bad-schema.sqlite", 1, 100000)]:
    report, _ = produce(name, database, [0] * 10 + [bag], 1, 0, work)
    assert report["status"] == "UNKNOWN" and report["table"] is None
    if name == "work-cap":
        assert report["producer"]["status"] == "UNKNOWN" and report["producer"]["work"] == 1
assert not (out / "missing.sqlite").exists()

# Protocol-only producers deliberately test byte/wall caps. They are never
# accepted as native source evidence or installed as continuation programs.
for name, body in [("wall-cap", "import time\ntime.sleep(5)\n"),
                   ("byte-cap", "import json\nprint(json.dumps({'format':'tetris-return-dag-v1','start':[0]*10+[1],'depth':1,'height':8,'maxWork':100000,'cachePower':0,'target':'boundary'}),flush=True)\nfor i in range(1,101): print(json.dumps([i,1,[0]*10+[1],[0,-1,-1,-1,-1,-1,-1],[0]*7]),flush=True)\n")]:
    stub = out / (name + ".py")
    stub.write_text("#!/usr/bin/env python3\n" + body)
    stub.chmod(0o700)
    extra = ("--wall", 1) if name == "wall-cap" else ("--bytes", 1024)
    report, _ = produce(name, out / "one-o.sqlite", [0] * 10 + [1], 1, 0, extra=extra, executable=stub)
    assert report["status"] == "UNKNOWN" and report["fault"] == name.upper().replace("-", "_").replace("BYTE_CAP", "OUTPUT_BYTE_CAP")

for name, extra in [("bad-depth", ("--depth", 0)), ("bad-cache", ("--cache", 17)),
                    ("bad-start", ("--start", json.dumps([0.5] + [0] * 9 + [1]))),
                    ("bad-bytes", ("--bytes", 8388609))]:
    run([*bun, driver, "--native", native, "--engine", engine, "--database", out / "one-o.sqlite",
         "--out", out / name, *extra], name, success=False)
    assert not (out / name).exists()

result = {"status": "PASS", "sourceSha256": sha(__file__), "helperSha256": sha(helper),
          "driverSha256": sha(driver), "nativeSha256": sha(native), "engineSha256": sha(engine),
          "checkerSha256": sha(checker), "twoPieceFixtureKeys": len(keys), "positives": positives,
          "attempts": attempts, "commands": commands,
          "scope": "Finite exact SQL target/native DAG integration. Six complete positive graphs pass actual replay, independent SQL inclusion and canonical compiled leaf-Atlas acceptance with full controls. Negatives, caps and IO errors stay UNKNOWN. No kernel/backend, full safe-family or throughput theorem."}
(out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: v for k, v in result.items() if k not in ("attempts", "commands", "positives")}))
