#!/usr/bin/env python3
"""Native SQLite compatibility and exact-target IO checks; no proof claims."""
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
parser.add_argument("--target", type=Path, help="also compare finite queries against this read-only states(key BLOB) database")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, name, expect_success=True):
    started = time.monotonic()
    with (out / (name + ".log")).open("w") as log:
        child = subprocess.Popen(["/usr/bin/time", "-l", *map(str, command)],
                                 cwd=repo, stdout=log, stderr=log, start_new_session=True)
        try:
            code = child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise RuntimeError(name + " exceeded sixty wall seconds")
    assert (code == 0) == expect_success, (name, code, str(out / (name + ".log")))
    return {"name": name, "seconds": time.monotonic() - started,
            "exit": code, "logSha256": sha(out / (name + ".log"))}


def imported(path):
    return "./" + os.path.relpath(path, out)


vendor = project / "vendor/bend-over-sqlite"
pin = json.loads((project / "vendor/bend-over-sqlite.upstream.json").read_text())
patched = {item["path"]: item["sha256"] for item in pin["localModifications"]}
for item in pin["files"]:
    assert sha(vendor / item["path"]) == patched.get(item["path"], item["sha256"])
assert {str(p.relative_to(vendor)) for p in vendor.rglob("*") if p.is_file()} == {r["path"] for r in pin["files"]}

# This fixture uses complete ten-byte keys; it contains extreme byte values too.
keys = [bytes(10), bytes(range(10)), bytes([255] * 10), bytes([1, 0] * 5)]
database = out / "fixture.sqlite"
db = sqlite3.connect(database)
db.execute("CREATE TABLE states(key BLOB PRIMARY KEY CHECK(length(key)=10)) WITHOUT ROWID")
db.executemany("INSERT INTO states VALUES (?)", [(key,) for key in keys])
db.commit()
db.close()

cases = [(list(key) + [0], True) for key in keys]
cases += [(list(key) + [1], False) for key in keys]
cases += [([0] * n + [256] + [0] * (9 - n) + [0], False) for n in range(10)]
cases += [([0] * 9 + [4294967295, 0], False), ([0] * 10 + [127], False)]
cases += [([37] * 10 + [0], False)]
cases = cases * 8  # Rebind/reset repeatedly on the same connection and statement.


def state(words):
    return "G.State{G.Board{" + ",".join(map(str, words[:10])) + "}," + str(words[10]) + "}"


def program(rows):
    literals = ",\n".join("(" + state(ws) + "," + ("True{}" if yes else "False{}") + ")" for ws, yes in rows)
    return '''import Base
import GAME as G
import TARGET as T

def verify.when(ok: Bool, target: T.Target) -> IO(T.Target):
  match ok:
    case True{}: IO.pure(T.Target, target)
    case False{}: IO.die(T.Target, 1, "Target membership mismatch")

def verify(expected: Bool, pair: T.Target & Result<&1, &1, U32 & String, Bool>) -> IO(T.Target):
  (target, result) = pair
  do IO<T.Target>:
    actual : Bool <- IO.try(Bool, IO.pure(Result<&1, &1, U32 & String, Bool>, result))
    verify.when(Cmp.is_eq(Bool.cmp(actual, expected)), target)

def walk(cases: List<&1, G.State & Bool>, target: T.Target) -> IO(T.Target):
  match cases:
    case Nil{}: IO.pure(T.Target, target)
    case Con{(state, expected), rest}:
      do IO<T.Target>:
        pair : T.Target & Result<&1, &1, U32 & String, Bool> <- T.contains(target, state)
        next : T.Target <- verify(expected, pair)
        walk(rest, next)

def execute(path: String) -> IO(Unit):
  do IO<Unit>:
    target : T.Target <- IO.try(T.Target, T.open(path))
    next : T.Target <- walk([CASES], target)
    u : Unit <- IO.try(Unit, T.close(next))
    IO.print("PASS exact membership")

def arguments(args: List<String>) -> IO(Unit):
  match args:
    case [program, path]: execute(path)
    case _: IO.die(Unit, 2, "Expected database path")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    arguments(args)
'''.replace("GAME", imported(project / "Tetris/Game.bend")).replace("TARGET", imported(project / "research/SqliteTarget.bend")).replace("CASES", literals)


source = out / "membership.bend"
source.write_text(program(cases))
binary = out / "membership"
results = [run([project / "scripts/bend", source, "-o", binary], "membership-build")]
before = sha(database)
results.append(run([binary, database], "membership-run"))
assert sha(database) == before and "PASS exact membership" in (out / "membership-run.log").read_text()
missing = out / "missing.sqlite"
results.append(run([binary, missing], "missing-database", expect_success=False))
assert not missing.exists()
empty = out / "missing-schema.sqlite"
sqlite3.connect(empty).close()
before_empty = sha(empty)
results.append(run([binary, empty], "missing-schema", expect_success=False))
assert sha(empty) == before_empty

# Compile the upstream counter to exercise writes, transactions, integer results,
# scoped disposal and the package's original public API on the current ABI.
counter = out / "counter"
results.append(run([project / "scripts/bend", vendor / "examples/counter.bend", "-o", counter], "counter-build"))
results.append(run([counter], "counter-run"))
assert "Counter: 1" in (out / "counter-run.log").read_text()

typed = out / "typed.bend"
typed.write_text('''import Base
import SQLITE as S

def typed.rows(rows: S.Rows) -> Result<&1, &1, U32 & String, Unit>:
  match rows:
    case S.Rows{columns, [S.Row{[S.Integer{S.I64{0, 2147483648}}, S.SqlText{"bend"}, S.Blob{[0, 127, 255]}]}]}:
      Done{Unit{}}
    case _: Fail{(1, "Typed SQLite row mismatch")}

def typed.queried(pair: S.Connection & Result<&1, &1, U32 & String, S.Rows>) -> S.Connection & Result<&1, &1, U32 & String, Unit>:
  match pair:
    case (db, Fail{error}): (db, Fail{error})
    case (db, Done{rows}): (db, typed.rows(rows))

def typed.inserted(pair: S.Connection & Result<&1, &1, U32 & String, S.Stats>) -> IO(S.Connection & Result<&1, &1, U32 & String, Unit>):
  match pair:
    case (db, Done{S.Stats{S.I64{1, 0}, S.I64{1, 0}}}):
      do IO<S.Connection & Result<&1, &1, U32 & String, Unit>>:
        result : S.Connection & Result<&1, &1, U32 & String, S.Rows> <- S.query(db, "SELECT ?1, ?2, ?3", [S.Integer{S.I64{0, 2147483648}}, S.SqlText{"bend"}, S.Blob{[0, 127, 255]}])
        return typed.queried(result)
    case (db, Done{other}): IO.pure(S.Connection & Result<&1, &1, U32 & String, Unit>, (db, Fail{(1, "Insert stats mismatch")}))
    case (db, Fail{error}): IO.pure(S.Connection & Result<&1, &1, U32 & String, Unit>, (db, Fail{error}))

def typed.created(pair: S.Connection & Result<&1, &1, U32 & String, Unit>) -> IO(S.Connection & Result<&1, &1, U32 & String, Unit>):
  match pair:
    case (db, Fail{error}): IO.pure(S.Connection & Result<&1, &1, U32 & String, Unit>, (db, Fail{error}))
    case (db, Done{u}):
      do IO<S.Connection & Result<&1, &1, U32 & String, Unit>>:
        inserted : S.Connection & Result<&1, &1, U32 & String, S.Stats> <- S.execute(db, "INSERT INTO sample VALUES (?1)", [S.Integer{S.I64{7, 0}}])
        typed.inserted(inserted)

def typed.body(db: S.Connection) -> IO(S.Connection & Result<&1, &1, U32 & String, Unit>):
  do IO<S.Connection & Result<&1, &1, U32 & String, Unit>>:
    created : S.Connection & Result<&1, &1, U32 & String, Unit> <- S.script(db, "CREATE TABLE sample(n INTEGER)")
    typed.created(created)

def main() -> IO(Unit):
  do IO<Unit>:
    u : Unit <- IO.try(Unit, S.with_connection(Unit, ":memory:", db => S.transaction(Unit, db, typed.body)))
    IO.print("PASS native typed values")
'''.replace("SQLITE", imported(vendor / "sqlite.bend")))
typed_binary = out / "typed"
results.append(run([project / "scripts/bend", typed, "-o", typed_binary], "typed-build"))
results.append(run([typed_binary], "typed-run"))
assert "PASS native typed values" in (out / "typed-run.log").read_text()

external = None
if args.target:
    target = args.target.resolve()
    before_external = sha(target)
    db = sqlite3.connect("file:" + str(target) + "?mode=ro", uri=True)
    db.execute("PRAGMA cache_size=-8192")
    db.execute("PRAGMA mmap_size=0")
    selected = [key for key, in db.execute("SELECT key FROM states ORDER BY key LIMIT 64")]
    external_cases = [(list(key) + [0], True) for key in selected]
    external_cases += [([n] * 10 + [0], db.execute("SELECT 1 FROM states WHERE key=?", (bytes([n] * 10),)).fetchone() is not None) for n in range(64)]
    external_cases += [([0] * n + [256] + [0] * (9 - n) + [0], False) for n in range(10)]
    external_cases += [(list(key) + [127], False) for key in selected[:4]]
    db.close()
    external_source = out / "external.bend"
    external_source.write_text(program(external_cases * 4))
    external_binary = out / "external"
    results.append(run([project / "scripts/bend", external_source, "-o", external_binary], "external-build"))
    results.append(run([external_binary, target], "external-run"))
    assert sha(target) == before_external
    external = {"database": str(target), "sha256": before_external, "queries": len(external_cases) * 4}

report = {"status": "PASS", "sourceSha256": sha(Path(__file__)), "upstreamRevision": pin["revision"],
          "upstreamManifestSha256": sha(project / "vendor/bend-over-sqlite.upstream.json"),
          "targetModuleSha256": sha(project / "research/SqliteTarget.bend"),
          "fixtureQueries": len(cases), "fixtureDatabaseUnchanged": True, "external": external,
          "results": results,
          "scope": "Native runtime compatibility and finite exact membership/guard/rebinding checks. System SQLite and foreign effects are not proved; no speedup, full target enumeration, backend or safe-family theorem. JS/Wasm is not installed or executed."}
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
