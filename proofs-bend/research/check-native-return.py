#!/usr/bin/env python3
"""Native/runtime integration and adversarial witness checks; no proof terms."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

native, engine, checker, scratch = map(Path, sys.argv[1:])
project = Path(__file__).resolve().parents[1]
scratch.mkdir(parents=True, exist_ok=True)
bun = ["bun", "--no-env-file", f"--config={project / 'scripts/bunfig.toml'}", "--no-install"]
driver = project / "research/native-return.mjs"


def command(args, name, reject=None):
    got = subprocess.run(list(map(str, args)), text=True, capture_output=True)
    text = got.stdout + got.stderr
    (scratch / f"{name}.log").write_text(text)
    if reject is None:
        assert got.returncode == 0, (name, text)
    else:
        assert got.returncode != 0 and reject in text, (name, text)
    return got.stdout


for i, (bag, depth, height, expected) in enumerate([(1, 1, 0, "LOSE"), (1, 1, 2, "WIN"), (2, 1, 1, "WIN"), (3, 2, 1, "LOSE"), (3, 2, 4, "WIN")]):
    result = json.loads(command([native, "solve", depth, height, 1000000, bag, *([0] * 10), "+RTS", "--threads", 1, "--gpu", "off"], f"native-case-{i}"))
    assert result["status"] == expected and result["work"] + result["left"] == 1000000

for i, (depth, height, budget, bag, columns) in enumerate([(7, 21, 10, 127, [0]*10), (71, 4, 10, 127, [0]*10),
        (7, 4, 0, 127, [0]*10), (7, 4, 10, 128, [0]*10), (7, 4, 10, 127, [1]*10),
        (7, 4, 10, 127, [1048576]+[0]*9), (7, 4, 10, 127, [4294967296]+[0]*9)]):
    command([native, "solve", depth, height, budget, bag, *columns, "+RTS", "--threads", 1, "--gpu", "off"], f"native-invalid-{i}", "admitted state required")

starts = scratch / "starts.json"
starts.write_text(json.dumps([[0]*10+[127], [0]*11]))
good = scratch / "good"
command([*bun, driver, "--native", native, "--engine", engine, "--starts", starts, "--out", good,
         "--workers", 2, "--height", 4, "--work", 8000000, "--leaves", 1], "parallel-native")
report = json.loads((good / "report.json").read_text())
assert report["accepted"] == 2 and all(r["leaves"] == 5040 and r["rows"] == 8660 and r["peakPending"] <= 43 for r in report["results"])
command([*bun, driver, "--engine", engine, "--verify", good / "report.json"], "reverify-native")
command([*bun, project / "research/check-native-bend.mjs", engine, checker, good / "report.json", good / "bend-acceptance.json"], "bend-native")
assert len(json.loads((good / "bend-acceptance.json").read_text())["acceptedIndices"]) == 2

for name, extra in [("work", ["--work", 1]), ("bytes", ["--work", 8000000, "--bytes", 1024]),
                    ("leaf-bytes", ["--work", 8000000, "--bytes", 200000, "--leaves", 1])]:
    directory = scratch / name
    command([*bun, driver, "--native", native, "--engine", engine, "--out", directory, "--height", 4, *extra], name)
    result = json.loads((directory / "report.json").read_text())["results"][0]
    assert result["status"] == "UNKNOWN" and result["certificate"] is None and result["leafFile"] is None


def reject_report(name, altered, message):
    path = scratch / f"{name}.json"
    path.write_text(json.dumps(altered))
    command([*bun, driver, "--engine", engine, "--verify", path], name, message)


changed = copy.deepcopy(report)
changed["results"][1]["index"] = 0
reject_report("duplicate-root", changed, "incomplete or incompatible")
changed = copy.deepcopy(report)
changed["height"] = 0.5
bad = scratch / "fractional-height.json"; bad.write_text(json.dumps(changed))
command([*bun, project / "research/check-native-bend.mjs", engine, checker, bad], "fractional-bend-height", "incompatible report")
changed = copy.deepcopy(report)
source = Path(changed["results"][0]["certificate"]["file"])
lines = source.read_text().splitlines()
row = json.loads(lines[1]); row[6] = 40; lines[1] = json.dumps(row)
bad = scratch / "bad-j.jsonl"; bad.write_text("\n".join(lines)+"\n")
changed["results"][0]["certificate"] = {"file": str(bad), "sha256": hashlib.sha256(bad.read_bytes()).hexdigest()}
reject_report("omitted-j", changed, "invalid move code")
changed = copy.deepcopy(report)
bad = scratch / "truncated.jsonl"; bad.write_text("\n".join(source.read_text().splitlines()[:-1])+"\n")
changed["results"][0]["certificate"] = {"file": str(bad), "sha256": hashlib.sha256(bad.read_bytes()).hexdigest()}
reject_report("truncated-native", changed, "truncated native certificate")
changed = copy.deepcopy(report)
leaf = changed["results"][0]["leafFile"]
raw = bytearray(Path(leaf["file"]).read_bytes()); raw[0] ^= 1
bad = scratch / "wrong.leaves"; bad.write_bytes(raw)
leaf["file"], leaf["sha256"] = str(bad), hashlib.sha256(raw).hexdigest()
reject_report("forged-frontier", changed, "leaf state mismatch")
print("Passed native integration: two CPU producers/5040 orders each, pure Bend replay, exact small decisions, input bounds, work/output limits, omitted J, truncated proof and forged frontier rejection.")
