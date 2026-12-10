# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8,<4"]
# ///
"""Plot a saved value-training JSON Lines log."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_log(path):
    snapshots = []
    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if not line.endswith(b"\n"):
                    break  # The writer can be appending its next progress line.
                raise ValueError(f"invalid JSON on line {line_number}: {error}") from error
            if not isinstance(row, dict) or row.get("schema_version") != 1 or "elapsed_seconds" not in row:
                raise ValueError(f"expected a version 1 training snapshot on line {line_number}")
            snapshots.append(row)
    if not snapshots:
        raise ValueError("the training log is empty")
    return snapshots


def series(rows, name):
    if name in {"cap_rate", "top_out_rate"}:
        count = {"cap_rate": "cap_hits", "top_out_rate": "top_outs"}[name]
        return [row[count] / row["episodes"] if row.get("episodes") else None for row in rows]
    return [row.get(name) for row in rows]


def plot_panel(ax, elapsed, rows, title, ylabel, fields, limits=None, drawstyle="steps-post"):
    ax.set(title=title, ylabel=ylabel)
    if limits is not None:
        ax.set_ylim(*limits)
    ax.grid(alpha=0.25)
    for index, (name, label) in enumerate(fields):
        values = series(rows, name)
        if any(value is not None for value in values):
            ax.plot(elapsed, values, label=label, marker=".", markersize=3,
                    linestyle=("-", "--", ":")[index], drawstyle=drawstyle)
    if ax.lines:
        ax.legend(loc="best", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Awaiting samples", ha="center", va="center", transform=ax.transAxes)


def render(rows, output):
    elapsed = [row["elapsed_seconds"] for row in rows]
    challenges = any(row.get("counterexample_attempts") for row in rows)
    timed_probes = any(row.get("counterexample_last_probe_seconds") for row in rows)
    height = 8 if timed_probes else (7 if challenges else 5)
    fig, axes = plt.subplots(height, 2, figsize=(12, height * 2.6), sharex=True, layout="constrained")
    plot_panel(axes[0, 0], elapsed, rows, "Learner loss", "Cross-entropy (nats)",
               [("loss", "Completed update"), ("batch_loss", "Replay batch"),
                ("counterexample_ordinary_loss", "Ordinary self-play")])
    plot_panel(axes[0, 1], elapsed, rows, "Value and uncertainty", "Value / entropy (nats)",
               [("mean_value", "Mean prediction"), ("mean_target", "Mean target"),
                ("value_entropy_nats", "Value entropy")], (0, 1))
    plot_panel(axes[1, 0], elapsed, rows, "Rollout survival", "Pieces per episode",
               [("average_pieces", "Average"), ("best_pieces", "Best")])
    plot_panel(axes[1, 1], elapsed, rows, "Rollout outcomes and quality", "Fraction / quality",
               [("cap_rate", "Cap hit rate"), ("top_out_rate", "Top-out rate"),
                ("mean_board_quality", "Mean board quality")], (0, 1.02))
    plot_panel(axes[2, 0], elapsed, rows, "Stack height", "Rows",
               [("mean_stack_height", "Mean"), ("peak_stack_height", "Peak")])
    plot_panel(axes[2, 1], elapsed, rows, "Board shape", "Cells",
               [("mean_holes", "Mean holes"), ("mean_bumpiness", "Mean bumpiness")])
    plot_panel(axes[3, 0], elapsed, rows, "Game throughput", "Pieces per second",
               [("pieces_per_second", "Pieces")], drawstyle="steps-pre")
    plot_panel(axes[3, 1], elapsed, rows, "Search throughput", "Simulations per second",
               [("simulations_per_second", "Simulations")], drawstyle="steps-pre")
    plot_panel(axes[4, 0], elapsed, rows, "Line clear rate", "Lines per piece",
               [("line_clear_rate", "Run average")])
    plot_panel(axes[4, 1], elapsed, rows, "Line clear throughput", "Lines per second",
               [("lines_per_second", "Lines")], drawstyle="steps-pre")
    if challenges:
        plot_panel(axes[5, 0], elapsed, rows, "Counterexample mining", "Cumulative attempts",
                   [("counterexample_attempts", "Probed"), ("counterexample_top_outs", "Confirmed top-outs"),
                    ("counterexample_repairs", "Verified repairs")])
        plot_panel(axes[5, 1], elapsed, rows, "Retest after training", "Cumulative traces",
                   [("counterexample_replay_survived", "Survived"), ("counterexample_replay_top_outs", "Top-out"),
                    ("counterexample_replay_incomplete", "Incomplete")])
        plot_panel(axes[6, 0], elapsed, rows, "Counterexample replay", "Cumulative training samples",
                   [("counterexample_samples", "Injected samples")])
        plot_panel(axes[6, 1], elapsed, rows, "Shortest confirmed top-out", "Draws",
                   [("counterexample_shortest_top_out", "Shortest trace")])
    if timed_probes:
        plot_panel(axes[7, 0], elapsed, rows, "Probe and repair time", "Seconds per update",
                   [("counterexample_last_probe_seconds", "Latest update")])
        plot_panel(axes[7, 1], elapsed, rows, "Confirmed failure throughput", "Top-outs per probe minute",
                   [("counterexample_top_outs_per_probe_minute", "Run average")])
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed training time (s)")
    fig.suptitle("Tetris value training", fontsize=16)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="output image (default: LOG with a .png extension)")
    args = parser.parse_args()
    output = args.output or args.log.with_suffix(".png")
    if output.resolve() == args.log.resolve():
        parser.error("the plot output must differ from the input log")
    try:
        render(read_log(args.log), output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
