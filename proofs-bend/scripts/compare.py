#!/usr/bin/env python3
"""Archive and compare the current core with an immutable Git baseline."""
import argparse
import gzip
import hashlib
import json
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--baseline", default="0dd1be044173d5d6c8756979080610944b214e0d")
parser.add_argument("--steps", type=int, default=20_000_000)
parser.add_argument("--blocks", type=int, default=3)
args = parser.parse_args()
if not 1 <= args.steps <= 281474976710655 or args.blocks <= 0:
    parser.error("steps must fit Bend Nat (1..281474976710655), and blocks must be positive")
revision = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                    args.baseline + "^{commit}"], cwd=project, text=True).strip()
baseline = subprocess.check_output(["git", "show", revision + ":proofs-bend/Tetris/Game.bend"], cwd=project)
candidate = (project / "Tetris" / "Game.bend").read_bytes()
archive = project.parent / "artifacts" / "bend-compare" / f"run-{time.time_ns()}"
archive.mkdir(parents=True)
runner = str(project / "scripts" / "bend")
result = {"baseline_revision": revision, "steps": args.steps, "blocks": args.blocks,
          "host": platform.platform(), "threads": 1, "gpu": "off",
          "toolchain": (project / "toolchain.env").read_text(),
          "clang": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
          "timing_boundary": "process start through exit; compilation excluded; every binary warmed first",
          "variants": {}, "workloads": {}}
for name, source in (("baseline", baseline), ("control", baseline), ("candidate", candidate)):
    root = archive / name
    (root / "Tetris").mkdir(parents=True)
    (root / "bench").mkdir()
    (root / "Tetris" / "Game.bend").write_bytes(source)
    for file in ("Main.bend", "Successors.bend"):
        (root / "bench" / file).write_bytes((project / "bench" / file).read_bytes())
    result["variants"][name] = {
        "core_sha256": hashlib.sha256(source).hexdigest(), "source_bytes": len(source),
        "source_gzip_bytes": len(gzip.compress(source, mtime=0)), "builds": {}}
    for workload, file in (("game", "Main.bend"), ("successors", "Successors.bend")):
        start = time.perf_counter()
        for suffix in ("native", "c", "js"):
            subprocess.run([runner, str(root / "bench" / file), "-o", str(root / f"{workload}.{suffix}")],
                           check=True, capture_output=True)
        native = root / f"{workload}.native"
        c_source = (root / f"{workload}.c").read_text()
        metrics = {"build_seconds": time.perf_counter() - start,
                   "binary_bytes": native.stat().st_size, "c_bytes": len(c_source.encode()),
                   "binary_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                   "column_constants_fully_folded": "Tetris_Game_col_" not in c_source}
        if platform.system() == "Darwin":
            sizes = subprocess.check_output(["size", "-m", str(native)], text=True)
            metrics["native_text_bytes"] = int(re.search(r"Section __text: (\d+)", sizes)[1])
        result["variants"][name]["builds"][workload] = metrics


def run(name, workload, count):
    binary = archive / name / f"{workload}.native"
    start = time.perf_counter()
    output = subprocess.check_output([str(binary), str(count), "+RTS", "--threads", "1", "--gpu", "off"], text=True).strip()
    return time.perf_counter() - start, output


for workload in ("game", "successors"):
    expected = None
    for name in ("baseline", "candidate"):
        got = subprocess.check_output(["bun", "--no-env-file", f"--config={project / 'scripts/bunfig.toml'}",
            "--no-install", str(archive / name / f"{workload}.js"), str(args.steps)], text=True).strip()
        if expected is not None and got != expected:
            raise RuntimeError(f"JS baseline/candidate mismatch: {got} != {expected}")
        expected = got
    for name in ("baseline", "control", "candidate"):
        run(name, workload, min(args.steps, 5_000_000))
    rows = []
    for block in range(args.blocks + 2):
        other = "control" if block in (0, args.blocks + 1) else "candidate"
        for name in ("baseline", other, other, "baseline"):
            elapsed, got = run(name, workload, args.steps)
            if got != expected:
                raise RuntimeError(f"Native mismatch in {workload}/{name}: {got} != {expected}")
            rows.append({"block": block, "comparison": other, "variant": name, "seconds": elapsed})
        print(f"{workload}: completed ABBA block {block + 1}/{args.blocks + 2} ({other})", flush=True)
    medians = {name: statistics.median(r["seconds"] for r in rows
               if r["variant"] == name and r["comparison"] == ("control" if name == "control" else "candidate"))
               for name in ("baseline", "candidate", "control")}
    control_base = statistics.median(r["seconds"] for r in rows if r["variant"] == "baseline" and r["comparison"] == "control")
    result["workloads"][workload] = {"checksum": expected, "rows": rows, "medians": medians,
        "speedup": medians["baseline"] / medians["candidate"],
        "candidate_steps_per_second": args.steps / medians["candidate"],
        "control_speedup": control_base / medians["control"]}
    (archive / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"archive": str(archive), "results": {
    k: {key: value[key] for key in ("medians", "speedup", "candidate_steps_per_second", "control_speedup")}
    for k, value in result["workloads"].items()}}, indent=2))
