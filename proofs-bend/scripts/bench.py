#!/usr/bin/env python3
"""Measure the compiled game; require native/JS workload checksums to agree."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

project = Path(__file__).resolve().parents[1]
repo = project.parent
output = repo / "artifacts" / "bend-bench"
output.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=1_000_000)
parser.add_argument("--runs", type=int, default=3)
args = parser.parse_args()
if args.steps <= 0 or args.runs <= 0:
    parser.error("steps and runs must be positive")
runner = project / "scripts" / "bend"
source = project / "bench" / "Main.bend"
native, js = output / "game-bench", output / "game-bench.js"
for target in (native, js):
    subprocess.run([str(runner), str(source), "-o", str(target)], check=True)
js_command = ["bun", "--no-env-file", f"--config={project / 'scripts' / 'bunfig.toml'}", "--no-install", str(js)]
expected = subprocess.check_output([*js_command, str(args.steps)], text=True).strip()
if expected.split()[0] == "4294967295":
    raise RuntimeError("benchmark encountered an invalid draw or placement")
subprocess.run([str(native), "10000", "+RTS", "--threads", "1", "--gpu", "off"], check=True, capture_output=True)
elapsed = []
for _ in range(args.runs):
    start = time.perf_counter()
    got = subprocess.check_output([str(native), str(args.steps), "+RTS", "--threads", "1", "--gpu", "off"], text=True).strip()
    elapsed.append(time.perf_counter() - start)
    if got != expected:
        raise RuntimeError(f"native/JS mismatch: {got!r} != {expected!r}")
result = {
    "host": platform.platform(), "steps_per_run": args.steps, "runs": args.runs,
    "cpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Darwin" else platform.processor(),
    "native_seconds": elapsed, "median_steps_per_second": args.steps / statistics.median(elapsed),
    "checksum_and_topouts": expected, "threads": 1, "gpu": "off",
    "timing_boundary": "native process start through exit, including checksum output; excludes compilation",
    "workload": "fixed seven-piece cycle, LCG rotations/columns 0..6, reset on top-out",
    "scope": "initial throughput baseline, no comparison or survival claim",
    "toolchain": (project / "toolchain.env").read_text(),
    "clang": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
    "source_sha256": {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (project / "Tetris" / "Game.bend", source)},
}
(output / f"run-{time.time_ns()}.json").write_text(json.dumps(result, indent=2) + "\n")
(output / "latest.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
