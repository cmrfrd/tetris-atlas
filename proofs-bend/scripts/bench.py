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
parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=1_000_000)
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--workload", choices=("game", "successors", "expansion"), default="game")
parser.add_argument("--out", type=Path, help="fresh output directory; defaults to a unique artifact run")
args = parser.parse_args()
if not 1 <= args.steps <= 281474976710655 or args.runs <= 0:
    parser.error("steps must fit Bend Nat (1..281474976710655), and runs must be positive")
runner = project / "scripts" / "bend"
output = args.out or repo / "artifacts" / "bend-bench" / args.workload / f"run-{time.time_ns()}"
output.mkdir(parents=True, exist_ok=False)
mode = ["expand"] if args.workload == "expansion" else []
warmup = 1000 if mode else 10000
source = project / "bench" / ("Main.bend" if args.workload == "game" else "Successors.bend")
native, js = output / "game-bench", output / "game-bench.js"
for target in (native, js):
    subprocess.run([str(runner), str(source), "-o", str(target)], check=True)
js_command = ["bun", "--no-env-file", f"--config={project / 'scripts' / 'bunfig.toml'}", "--no-install", str(js)]
expected = subprocess.check_output([*js_command, str(args.steps), *mode], text=True).strip()
if args.workload == "game" and expected.split()[0] == "4294967295":
    raise RuntimeError("benchmark encountered an invalid draw or placement")
subprocess.run([str(native), str(warmup), *mode, "+RTS", "--threads", "1", "--gpu", "off"], check=True, capture_output=True)
elapsed = []
for _ in range(args.runs):
    start = time.perf_counter()
    got = subprocess.check_output([str(native), str(args.steps), *mode, "+RTS", "--threads", "1", "--gpu", "off"], text=True).strip()
    elapsed.append(time.perf_counter() - start)
    if got != expected:
        raise RuntimeError(f"native/JS mismatch: {got!r} != {expected!r}")
result = {
    "host": platform.platform(), "steps_per_run": args.steps, "runs": args.runs,
    "warmup_iterations": warmup,
    "cpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Darwin" else platform.processor(),
    "native_seconds": elapsed, "median_steps_per_second": args.steps / statistics.median(elapsed),
    "checksum_output": expected, "threads": 1, "gpu": "off",
    "timing_boundary": "native process start through exit, including checksum output; excludes compilation",
    "workload": "fixed seven-piece cycle, LCG rotations/columns 0..6, reset on top-out"
        if args.workload == "game" else ("synthetic normalized boards, 280 action codes per board, including invalid/top-out outcomes"
              if args.workload == "expansion" else "one sampled legal-column action per synthetic normalized board"),
    "transitions_per_iteration": 280 if mode else 1,
    "median_transitions_per_second": args.steps * (280 if mode else 1) / statistics.median(elapsed),
    "scope": "native/JS workload measurement; no comparison or survival claim",
    "toolchain": (project / "toolchain.env").read_text(),
    "clang": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
    "source_sha256": {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (project / "Tetris" / "Game.bend", project / "bench" / "Main.bend", source)},
}
(output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
result["report"] = str(output / "report.json")
print(json.dumps(result, indent=2))
