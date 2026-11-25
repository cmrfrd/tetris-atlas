#!/usr/bin/env python3
"""Exercise snapshot guards and baseline reuse with real bounded Bend checks."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from proof_cases import accepted, rejected, require_case, source_files, write_case, public_slice, bounded_map

project = Path(__file__).resolve().parents[1]
scratch = Path(tempfile.mkdtemp(prefix="bend-proof-cases-", dir=project.parent / "artifacts"))
fixture = scratch / "project"
(fixture / "scripts").mkdir(parents=True)
(fixture / "Tetris").mkdir()
(scratch / "artifacts").mkdir()
(fixture / "Tetris/Game.bend").write_text("import Base\ndef identity(x: Nat) -> Nat:\n  x\n")
(fixture / "LAWS.bend").write_text("""import Base
import ./Tetris/Game.bend as G
law identity_exact:
  for +x: Nat
  {G.identity(x) == x : Nat}
""")
(fixture / "PROOF.bend").write_text("""import Base
import ./LAWS.bend as Laws
def Laws.identity_exact(x): {==}
""")
# Delegate to the real project's unchanged limited checker; this adapter never
# substitutes a verdict or removes its CPU/wall limit.
(fixture / "scripts/check.py").write_text(
    "import subprocess,sys\nraise SystemExit(subprocess.call("
    + repr([sys.executable, str(project / "scripts/check.py")]) + "+sys.argv[1:]))\n")
for name in ("scripts/bend", "scripts/common.sh", "scripts/proof_cases.py", "toolchain.env"):
    shutil.copyfile(project / name, fixture / name)
(fixture / "scripts/check-mutations.py").write_text("""from pathlib import Path
import argparse
from proof_cases import run_mutations
p=argparse.ArgumentParser()
p.add_argument('--positive-per-mutation',action='store_true')
p.add_argument('--jobs',type=int,choices=(1,2),default=2)
a=p.parse_args()
run_mutations(Path(__file__).resolve().parents[1],[
 ('zero','def identity(x: Nat) -> Nat:\\n  x','def identity(x: Nat) -> Nat:\\n  0n','identity_exact','PROOF.bend'),
 ('increment','def identity(x: Nat) -> Nat:\\n  x','def identity(x: Nat) -> Nat:\\n  1n+x','identity_exact','PROOF.bend')],{},a.positive_per_mutation,jobs=a.jobs)
""")
files = source_files(fixture, {})
case = scratch / "snapshot"
write_case(case, files)
checks = []
for kind in ("changed", "missing", "extra"):
    victim = case / ("Unexpected.bend" if kind == "extra" else "LAWS.bend")
    if kind == "missing":
        victim.unlink()
    else:
        victim.write_text("import Base\n")
    try:
        require_case(case, files)
    except RuntimeError as error:
        assert "snapshot mismatch" in str(error)
        checks.append(kind + " source rejected")
    else:
        raise AssertionError(kind)
    if kind == "extra":
        victim.unlink()
    else:
        victim.write_bytes(files["LAWS.bend"])

# Slicing retains exact bodies, follows public dependencies, and removes unused imports.
extra = files | {
    "LAWS.bend": files["LAWS.bend"] + b"law dependent:\n  for +x: Nat\n  {G.identity(x) == x : Nat}\n",
    "PROOF.bend": files["PROOF.bend"].replace(b"import Base", b"import Base\nimport ./Unused.bend as Unused")
        + b"def Laws.dependent(x):\n  Laws.identity_exact(x)\n",
}
sliced = public_slice(extra, "identity_exact")
assert b"Unused" not in sliced["PROOF.bend"] and b"dependent" not in sliced["LAWS.bend"]
assert b"def Laws.identity_exact(x): {==}" in sliced["PROOF.bend"]
assert b"{G.identity(x) == x : Nat}" in sliced["LAWS.bend"]
assert b"law identity_exact:" in public_slice(extra, "dependent")["LAWS.bend"]
assert b"def Laws.dependent(x):" in public_slice(extra, "dependent")["PROOF.bend"]
checks.append("exact public slices retain dependencies and drop unrelated imports")
for invalid, law in ((extra, "missing"),
                     (extra | {"LAWS.bend": extra["LAWS.bend"] + b"law orphan: Unit\n"}, "identity_exact"),
                     (extra | {"PROOF.bend": extra["PROOF.bend"] + b"def helper() -> Nat: 0n\n"}, "identity_exact")):
    try:
        public_slice(invalid, law)
    except RuntimeError:
        pass
    else:
        raise AssertionError("invalid public slice accepted")
checks.append("missing, unmatched and unsupported public declarations rejected")

bad_import = files["PROOF.bend"] + b'import ../outside.bend as Outside\n'
(fixture / "PROOF.bend").write_bytes(bad_import)
try:
    source_files(fixture, {})
except RuntimeError as error:
    assert "outside the frozen" in str(error)
    checks.append("outside import rejected")
else:
    raise AssertionError("outside import")
(fixture / "PROOF.bend").write_bytes(files["PROOF.bend"])

for result in (subprocess.CompletedProcess([], 0, "prefix ALL PROOFS CHECK\n"),
               subprocess.CompletedProcess([], 1, "ALL PROOFS CHECK\n")):
    assert not accepted(result)
checks.append("malformed positive verdicts rejected")
for result in (subprocess.CompletedProcess([], 0, "SOME PROOFS FAIL\nLocation: Laws.identity_exact\n"),
               subprocess.CompletedProcess([], 1, "SOME PROOFS FAIL\nLocation: wrong_function\n"),
               subprocess.CompletedProcess([], 1, "Location: Laws.identity_exact\n")):
    assert not rejected(result, "Laws.identity_exact")
checks.append("wrong exit/banner/location rejections refused")

# Exercise scheduling limits and ordered results without weakening checker work.
active = 0
peak = 0
lock = threading.Lock()
both = threading.Event()
def scheduled(value):
    global active, peak
    with lock:
        active += 1
        peak = max(peak, active)
        if active == 2:
            both.set()
    try:
        assert both.wait(2), "two workers never overlapped"
        time.sleep(0.01 * (4 - value))
        return value
    finally:
        with lock:
            active -= 1
assert list(bounded_map(scheduled, range(4), 2)) == list(range(4))
assert peak == 2 and active == 0
checks.append("parallel scheduling bounds active work and preserves result order")

def fails(value):
    if value == 0:
        raise RuntimeError("worker failure")
    return value
try:
    list(bounded_map(fails, range(4), 2))
except RuntimeError as error:
    assert str(error) == "worker failure"
else:
    raise AssertionError("parallel error swallowed")
try:
    list(bounded_map(fails, [], 3))
except ValueError:
    pass
else:
    raise AssertionError("unbounded jobs accepted")
checks.append("parallel worker failures propagate and excessive jobs are refused")

reports = []
for mode in (["--jobs", "1"], ["--jobs", "2"], ["--positive-per-mutation", "--jobs", "2"], ["--jobs", "2"]):
    got = subprocess.run([sys.executable, str(fixture / "scripts/check-mutations.py"), *mode],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    path = max((scratch / "artifacts").glob("bend-mutations-*/report.json"), key=lambda p: p.stat().st_mtime_ns)
    (scratch / f"run-{len(reports)}.log").write_text(got.stdout)
    report = json.loads(path.read_text())
    assert got.returncode == 0, got.stdout
    assert report["status"] == "PASS_ALL_ISOLATED_MUTATIONS"
    assert len(report["baselines"]) == (2 if "--positive-per-mutation" in mode else 1)
    assert len(report["mutations"]) == 2
    reports.append({"report": str(path), "positiveChecks": len(report["baselines"]), "mutations": 2})
checks.append("serial, parallel and repeated-positive modes agree; next run checks a fresh positive")

# An invalid unmodified baseline must stop before any mutant can borrow it.
(fixture / "PROOF.bend").write_text("import Base\nimport ./LAWS.bend as Laws\ndef Laws.identity_exact(x): 0n\n")
got = subprocess.run([sys.executable, str(fixture / "scripts/check-mutations.py")],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
(scratch / "invalid-baseline.log").write_text(got.stdout)
path = max((scratch / "artifacts").glob("bend-mutations-*/report.json"), key=lambda p: p.stat().st_mtime_ns)
report = json.loads(path.read_text())
assert got.returncode != 0 and report["status"] == "FAILED"
assert not report["baselines"] and not report["mutations"] and "Positive control" in report["error"]
checks.append("invalid baseline stops before mutations")
result = {"status": "PASS_PROOF_CASE_CONTROLS", "checks": checks, "runs": reports,
          "invalidBaselineReport": str(path)}
(scratch / "report.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"status": result["status"], "controls": len(checks), "report": str(scratch / 'report.json')}))
