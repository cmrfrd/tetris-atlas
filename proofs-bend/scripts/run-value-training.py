#!/usr/bin/env python3
"""Run the native learner and publish periodic JSON Lines progress."""

import argparse
import json
import math
import os
import selectors
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def mean(total, count):
    return total / count if count else None


@dataclass
class Counterexamples:
    attempts: int = 0
    top_outs: int = 0
    capped: int = 0
    incomplete: int = 0
    replay_mismatches: int = 0
    duplicates: int = 0
    repairs: int = 0
    samples: int = 0
    replay_survived: int = 0
    replay_top_outs: int = 0
    replay_incomplete: int = 0
    shortest_top_out: int | None = None
    ordinary_loss: float | None = None
    probe_milliseconds: int = 0
    latest_probe_milliseconds: int | None = None
    latest: dict = field(default_factory=dict)

    def record(self, step, status, length, distance, unique, injected, replay):
        self.attempts += 1
        self.top_outs += status == "top-out"
        self.capped += status == "capped"
        self.incomplete += status == "incomplete"
        self.replay_mismatches += status == "replay-mismatch"
        self.duplicates += status == "duplicate"
        self.repairs += bool(distance)
        self.samples += injected
        self.replay_survived += replay == "survived"
        self.replay_top_outs += replay == "top-out"
        self.replay_incomplete += replay == "incomplete"
        if status == "top-out":
            self.shortest_top_out = length if self.shortest_top_out is None else min(self.shortest_top_out, length)
        self.latest = {
            "step": step, "status": status, "trace_draws": length,
            "repair_distance": distance or None, "unique_samples": unique,
            "injected_samples": injected, "replay": replay,
        }

    def snapshot(self):
        return {
            "counterexample_attempts": self.attempts,
            "counterexample_top_outs": self.top_outs,
            "counterexample_capped": self.capped,
            "counterexample_incomplete": self.incomplete,
            "counterexample_replay_mismatches": self.replay_mismatches,
            "counterexample_duplicates": self.duplicates,
            "counterexample_repairs": self.repairs,
            "counterexample_samples": self.samples,
            "counterexample_probe_seconds": self.probe_milliseconds / 1000,
            "counterexample_last_probe_seconds": self.latest_probe_milliseconds / 1000
                if self.latest_probe_milliseconds is not None else None,
            "counterexample_top_outs_per_probe_minute": mean(60000 * self.top_outs, self.probe_milliseconds),
            "counterexample_replay_survived": self.replay_survived,
            "counterexample_replay_top_outs": self.replay_top_outs,
            "counterexample_replay_incomplete": self.replay_incomplete,
            "counterexample_shortest_top_out": self.shortest_top_out,
            "counterexample_ordinary_loss": self.ordinary_loss,
            "counterexample_last": self.latest or None,
        }


@dataclass
class Progress:
    phase: str = "starting"
    optimizer_step: int | None = None
    loss: float | None = None
    completed_updates: int = 0
    episodes: int = 0
    cap_hits: int = 0
    top_outs: int = 0
    unknown_episodes: int = 0
    pieces: int = 0
    best_pieces: int = 0
    simulations: int = 0
    samples: int = 0
    lines_cleared: int = 0
    line_rate_pieces: int = 0
    quality_total: float = 0.0
    quality_pieces: int = 0
    batch: dict = field(default_factory=dict)
    counterexamples: Counterexamples = field(default_factory=Counterexamples)

    def receipt(self, line):
        fields = line.rstrip("\n").split(",")
        match fields:
            case ["episode", _, end, pieces, simulations, samples, _, *quality]:
                played = int(pieces)
                self.episodes += 1
                self.pieces += played
                self.best_pieces = max(self.best_pieces, played)
                self.simulations += int(simulations)
                self.samples += int(samples)
                self.cap_hits += end == "horizon"
                self.top_outs += end == "top-out"
                self.unknown_episodes += end == "unknown"
                if quality:
                    self.quality_total += played * float(quality[0])
                    self.quality_pieces += played
                print(line, end="", flush=True)
            case ["update", step, loss]:
                self.optimizer_step = int(step)
                self.loss = float(loss)
                self.completed_updates += 1
                print(line, end="", flush=True)
            case ["metrics", "lines", pieces, rows]:
                self.line_rate_pieces += int(pieces)
                self.lines_cleared += int(rows)
            case ["counterexample", *_]:
                print(line, end="", flush=True)
            case ["metrics", "phase", phase]:
                self.phase = phase
                if phase == "counterexample":
                    self.counterexamples.ordinary_loss = self.batch.get("batch_loss")
            case ["metrics", "counterexample-time", milliseconds]:
                duration = int(milliseconds)
                self.counterexamples.probe_milliseconds += duration
                self.counterexamples.latest_probe_milliseconds = duration
            case ["metrics", "counterexample", step, status, length, distance, unique, injected, replay]:
                self.counterexamples.record(int(step), status, int(length), int(distance), int(unique), int(injected), replay)
            case ["metrics", "batch", step, count, loss, value, entropy, target, height, peak, holes, bumpiness]:
                samples = int(count)
                self.batch = {
                    "batch_step": int(step),
                    "batch_samples": samples,
                    "batch_loss": mean(float(loss), samples),
                    "mean_value": mean(float(value), samples),
                    "value_entropy_nats": mean(float(entropy), samples),
                    "mean_target": mean(float(target), samples),
                    "mean_stack_height": mean(int(height), samples),
                    "peak_stack_height": int(peak) if samples else None,
                    "mean_holes": mean(int(holes), samples),
                    "mean_bumpiness": mean(int(bumpiness), samples),
                }
            case ["metrics", *_]:
                raise ValueError(f"invalid native metrics receipt: {line.rstrip()}")
            case _:
                print(line, file=sys.stderr, end="", flush=True)

    def snapshot(self, elapsed, rates):
        return {
            "schema_version": 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(elapsed, 3),
            "phase": self.phase,
            "optimizer_step": self.optimizer_step,
            "loss": self.loss,
            "completed_updates": self.completed_updates,
            "episodes": self.episodes,
            "cap_hits": self.cap_hits,
            "top_outs": self.top_outs,
            "unknown_episodes": self.unknown_episodes,
            "pieces": self.pieces,
            "average_pieces": mean(self.pieces, self.episodes),
            "best_pieces": self.best_pieces if self.episodes else None,
            "samples": self.samples,
            "simulations": self.simulations,
            "lines_cleared": self.lines_cleared,
            "line_clear_rate": mean(self.lines_cleared, self.line_rate_pieces),
            "mean_board_quality": mean(self.quality_total, self.quality_pieces),
            **dict.fromkeys((
                "batch_step", "batch_samples", "batch_loss", "mean_value", "value_entropy_nats",
                "mean_target", "mean_stack_height", "peak_stack_height", "mean_holes", "mean_bumpiness",
            )),
            **self.batch,
            **self.counterexamples.snapshot(),
            **rates,
        }


def supervise(child, interval, log, board_limits):
    progress = Progress()
    start = last_time = time.monotonic()
    last_pieces = last_simulations = last_lines = 0

    def publish(event, now, returncode=None):
        nonlocal last_time, last_pieces, last_simulations, last_lines
        duration = now - last_time
        row = progress.snapshot(now - start, {
            "pieces_per_second": mean(progress.pieces - last_pieces, duration),
            "simulations_per_second": mean(progress.simulations - last_simulations, duration),
            "lines_per_second": mean(progress.lines_cleared - last_lines, duration),
        })
        row["requested_board_limits"] = board_limits
        row["event"] = event
        if returncode is not None:
            row["returncode"] = returncode
        nonfinite = [name for name, value in row.items() if isinstance(value, float) and not math.isfinite(value)]
        if nonfinite:
            for name in nonfinite:
                row[name] = None
            row["nonfinite_metrics"] = nonfinite
        line = json.dumps(row, separators=(",", ":"), allow_nan=False)
        print(line, file=log, flush=True)
        print(line, file=sys.stderr, flush=True)
        last_time, last_pieces, last_simulations, last_lines = now, progress.pieces, progress.simulations, progress.lines_cleared

    publish("started", start)
    next_tick = start + interval
    pending = b""
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            while True:
                now = time.monotonic()
                if now >= next_tick:
                    publish("progress", now)
                    next_tick = start + (int((now - start) / interval) + 1) * interval
                if not selector.select(max(0, next_tick - now)):
                    continue
                chunk = os.read(child.stdout.fileno(), 65536)
                if not chunk:
                    if pending:
                        progress.receipt(pending.decode(errors="replace"))
                    break
                *lines, pending = (pending + chunk).split(b"\n")
                for line in lines:
                    progress.receipt(line.decode(errors="replace") + "\n")
        status = child.wait()
    except KeyboardInterrupt:
        publish("interrupted", time.monotonic(), 130)
        return 130
    publish("completed" if status == 0 else "failed", time.monotonic(), status)
    return status if status >= 0 else 128 - status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=10.0, help="seconds between progress lines")
    parser.add_argument("--log", type=Path, required=True, help="new JSON Lines output file")
    parser.add_argument("--max-height", type=int, help="inclusive height cap after line clears")
    parser.add_argument("--max-holes", type=int, help="inclusive hole cap after line clears")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="native training command after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide the native training command after --")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a finite positive number")

    environment = {**os.environ, "TETRIS_TRAINING_METRICS": "1"}
    if args.max_height is not None:
        environment["TETRIS_MAX_HEIGHT"] = str(args.max_height)
    if args.max_holes is not None:
        environment["TETRIS_MAX_HOLES"] = str(args.max_holes)
    board_limits = {
        "max_height": environment.get("TETRIS_MAX_HEIGHT"),
        "max_holes": environment.get("TETRIS_MAX_HOLES"),
    }
    try:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("x", encoding="utf-8") as log:
            child = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                env=environment,
            )
            try:
                return supervise(child, args.interval, log, board_limits)
            finally:
                child.stdout.close()
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
