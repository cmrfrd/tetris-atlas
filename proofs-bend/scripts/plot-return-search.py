# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8,<4", "numpy>=1.26,<3"]
# ///
"""Plot a diagnostic Bend return-search JSON Lines receipt."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


LANES = ("O", "I", "S", "Z", "T", "L", "J")
FUNNEL = ("generated", "in_band", "distinct", "retained", "tried")
FUNNEL_LABELS = ("Generated", "Height ≤ 6", "Distinct", "Retained", "Tried")


def read_receipt(path):
    run = None
    attempts = defaultdict(list)
    histograms = defaultdict(dict)
    with path.open("rb") as receipt:
        for number, line in enumerate(receipt, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                # A live receipt can end in the middle of the writer's current line.
                if not line.endswith(b"\n"):
                    break
                raise ValueError(f"invalid JSON on line {number}: {error}") from error
            match row["event"]:
                case "run":
                    run = row
                case "diag_hist":
                    histograms[row["attempt_fuel"]][row["root"], row["lane"]] = row
                case "attempt_start" | "diag_root" | "diag_draws" | "diag_lane" | "attempt_stop":
                    attempts[row["attempt_fuel"]].append(row)
    if run is None or run.get("schema_version") != 1:
        raise ValueError("expected a version 1 diagnostic JSON Lines receipt")
    return run, attempts, histograms


def attempt_series(events):
    lanes = sorted(
        (row for row in events if row["event"] == "diag_lane"),
        key=lambda row: row["tick_ms"],
    )
    if not lanes:
        return None
    began = min(row["tick_ms"] - row["elapsed_ms"] for row in lanes)
    offset = next(row["run_seconds"] for row in events if row["event"] == "attempt_start")

    def time_at(tick):
        return offset + (tick - began) / 1000

    # At a join, replacement preserves the final counters for finished lanes and roots.
    draws = [row for row in events if row["event"] == "diag_draws"]
    draw_ticks = {row["tick_ms"] for row in draws}
    last = {}
    totals = Counter()
    series = defaultdict(list)
    deepest_bag = 0
    series["time"].append(offset)
    series["checkpoints"].append((offset, 0, 0))
    for field in ("tried", "low_returns", "completed_placements", "deepest_bag"):
        series[field].append(0)
    for tick, group in groupby(lanes, key=lambda row: row["tick_ms"]):
        for row in group:
            key = (row["root"], row["lane"])
            prior = last.get(key, {})
            for field in (*FUNNEL, "low_returns", "completed_placements"):
                totals[field] += row.get(field, 0) - prior.get(field, 0)
            last[key] = row
            deepest_bag = max(deepest_bag, row["deepest_bag"])
        series["time"].append(time_at(tick))
        for field in ("tried", "low_returns", "completed_placements"):
            series[field].append(totals[field])
        series["deepest_bag"].append(deepest_bag)
        if tick in draw_ticks:
            series["checkpoints"].append((time_at(tick), totals["tried"], totals["low_returns"]))

    roots = [row for row in events if row["event"] == "diag_root"]
    limit = next((row for row in events if row["event"] == "attempt_stop"), {})
    return series, totals, lanes, draws, roots, limit, time_at


def plot_overview(run, attempts, output):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    trials, rate, returns, obligations, fuel_left, funnel = axes.flat
    for axis, title, ylabel in (
        (trials, "Placement trials", "Trials (millions)"),
        (rate, "Trial throughput", "Trials/sec (millions)"),
        (returns, "Return progress", "Count"),
        (obligations, "First-draw obligations and bag depth", "Draws / bags"),
        (fuel_left, "Remaining fuel by lane", "Structural fuel"),
    ):
        axis.set(title=title, xlabel="Run time (s)", ylabel=ylabel)
        axis.grid(alpha=0.2)
    obligations.yaxis.set_major_locator(MaxNLocator(integer=True))

    peak_kib = 0
    for index, (fuel, data) in enumerate(attempts.items()):
        series, totals, lanes, draws, roots, limit, time_at = data
        peak_kib = max(peak_kib, limit.get("peak_kib", 0))
        color = f"C{index % 10}"
        times = series["time"]
        counts = series["tried"]
        trials.plot(times, [v / 1e6 for v in counts], color=color)
        trials.annotate(f"Fuel {fuel}", (times[-1], counts[-1] / 1e6), xytext=(0, 5),
                        textcoords="offset points", ha="right", fontsize=8, color=color)
        # Between draw checkpoints, an individual lane can report its completion early.
        # Derive throughput only from joins with a whole-root report.
        samples = series["checkpoints"]
        intervals = [
            ((t1 + t2) / 2, (b - a) / (t2 - t1) / 1e6)
            for (t1, a, _), (t2, b, _) in zip(samples, samples[1:])
            if t2 > t1
        ]
        if intervals:
            rate.plot(*zip(*intervals), marker=".", color=color)
        returns.plot(times, series["completed_placements"], label="Completed placements" if not index else None,
                     color="#15666c")
        returns.plot(times, series["low_returns"], label="Direct target hits" if not index else None,
                     color="#bf562e")
        if draws:
            x = [time_at(row["tick_ms"]) for row in draws]
            obligations.step(x, [row["open"] for row in draws], where="post", color="#262f56",
                             label="Open draws" if not index else None)
            obligations.step(x, [row["solved"] for row in draws], where="post", color="#15666c",
                             label="Solved draws" if not index else None)
        obligations.step(times, series["deepest_bag"], where="post", color="#bf562e", linestyle="--",
                         label="Deepest completed bag" if not index else None)
    returns.legend()
    obligations.legend(loc="center right")

    values = [totals[field] for field in FUNNEL]
    # The final attempt can be incomplete, so label every panel with that snapshot's fuel.
    suffix = f"fuel {fuel}, last checkpoint"
    latest_root = lanes[-1]["root"]
    ranked_openings = any("." in row["lane"] for row in lanes)
    fuel_lanes = [f"{piece}.1" for piece in LANES] if ranked_openings else LANES
    for lane in fuel_lanes:
        samples = [
            (time_at(row["tick_ms"]), row["fuel_left"])
            for row in lanes
            if row["root"] == latest_root and row["lane"] == lane and row.get("fuel_left") is not None
        ]
        if samples:
            fuel_left.plot(*zip(*samples), marker=".", label=lane)
    name = "Fuel by first-ranked opening" if ranked_openings else "Remaining fuel by lane"
    fuel_left.set_title(f"{name} · {suffix}")
    if fuel_left.lines:
        fuel_left.legend(ncols=4, fontsize=8)
    else:
        fuel_left.text(0.5, 0.5, "No fuel samples", ha="center", transform=fuel_left.transAxes)
    bars = funnel.barh(FUNNEL_LABELS, [v / 1e6 for v in values], color="#15666c")
    funnel.invert_yaxis()
    funnel.bar_label(bars, labels=[f"{v:,}" for v in values], padding=4, fontsize=8)
    funnel.set(xlim=(0, max(1, values[0] / 1e6) * 1.3), xlabel="Placements (millions)",
               title=f"Placement funnel · {suffix}")

    last_root = roots[-1] if roots else {}
    wall = run["wall_seconds"]
    budget = f"wall budget {wall} s" if wall else "no wall limit"
    caption = f"Beam {run['beam_width']} · {run['threads']} threads · {budget}"
    if last_root:
        caption += f" · known roots {last_root['discovered_roots']}"
    if limit:
        caption += f" · {limit['reason'].replace('_', ' ')} on last attempt"
    if peak_kib:
        caption += f" · {peak_kib / 1024:.1f} MiB peak sampled RSS"
    fig.suptitle(f"Tetris renewal search\n{caption}", fontsize=16)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def fit_hit_power(time, hits, exponents):
    # At a fixed exponent, the least-squares scale has a closed form.
    best_error = float("inf")
    for exponent in exponents:
        basis = time ** exponent
        scale = (basis @ hits) / (basis @ basis)
        residual = hits - scale * basis
        error = residual @ residual
        if error < best_error:
            best_error = error
            best = scale, exponent
    return best


def plot_hit_fit(axis, elapsed, hits):
    # Fit on early wall time and compare on later whole-root checkpoints.
    split = np.searchsorted(elapsed, 0.75 * elapsed[-1], side="right")
    if split < 4 or len(elapsed) - split < 3 or hits[split - 1] == 0:
        return "Need more checkpoints with hits to fit growth."
    fit_seconds = elapsed[split - 1]
    time = elapsed / fit_seconds
    models = (
        ("Linear", "#15666c", (1.0,)),
        ("Power", "#685491", np.arange(10, 301) / 100),
    )
    axis.axvspan(elapsed[split] / 60, elapsed[-1] / 60, color="#eedfd1", alpha=0.45,
                 label="Holdout", zorder=0)
    summaries = []
    for name, color, exponents in models:
        scale, exponent = fit_hit_power(time[:split], hits[:split], exponents)
        prediction = scale * time ** exponent
        mae = np.mean(np.abs(prediction[split:] - hits[split:]))
        parameter = f"{scale / fit_seconds:,.2f} hits/s" if name == "Linear" else f"p={exponent:.2f}"
        label = f"{name} · {parameter} · holdout MAE {mae:,.1f}"
        axis.plot(elapsed / 60, prediction, linestyle="--", color=color, label=label)
        summaries.append(label)
    return " | ".join(summaries)


def plot_target_hits(fuel, checkpoints, output):
    elapsed, trials, hits = np.array(checkpoints, dtype=float).T
    elapsed = elapsed - elapsed[0]
    fig, (curve, efficiency) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    curve.plot(elapsed / 60, hits, color="#bf562e", linewidth=2, label="Observed direct hits")
    summary = plot_hit_fit(curve, elapsed, hits)
    curve.set(ylabel="Cumulative hits", title="Observed hits and growth fits")
    curve.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    curve.legend(loc="upper left", fontsize=9)

    if len(elapsed) > 1 and trials[-1] > 0:
        edges = np.linspace(0, len(elapsed) - 1, min(len(elapsed), 13), dtype=int)
        work = np.diff(trials[edges])
        rates = np.divide(1e6 * np.diff(hits[edges]), work,
                          out=np.full(len(work), np.nan), where=work > 0)
        efficiency.stairs(rates, elapsed[edges] / 60, baseline=None, color="#bf562e", label="Interval hit rate")
        mean = 1e6 * hits[-1] / trials[-1]
        efficiency.axhline(mean, color="#15666c", linestyle="--", label=f"Run mean {mean:,.2f}")
        efficiency.legend(loc="upper left", fontsize=9)
    efficiency.set(xlabel="Attempt time (minutes)", ylabel="Hits per million trials",
                   title="Hit rate normalized by placement trials")
    for axis in (curve, efficiency):
        axis.grid(alpha=0.2)
    fig.suptitle(f"Direct target hits · fuel {fuel} · {int(hits[-1]):,} hits after {elapsed[-1] / 60:.1f} min",
                 fontsize=14)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return f"{int(hits[-1]):,} hits in {elapsed[-1] / 60:.1f} min | {summary}"


def plot_histograms(histograms, output):
    fuel, lanes = next(reversed(histograms.items()))
    counts = Counter()
    for row in lanes.values():
        for bin_ in row["bins"]:
            counts[bin_["reason"], bin_["completed_bags"], bin_["pieces_remaining"]] += bin_["count"]
    if not counts:
        return False
    # Each histogram is cumulative for its own root and lane. Sum its latest sample once.
    bags = max(bag for _, bag, _ in counts) + 1
    reasons = ("fuel", "horizon", "draw_failed", "no_placement", "beam_failed", "low_return")
    largest = max((n for (reason, _, _), n in counts.items() if reason in reasons), default=0)
    norm = LogNorm(vmin=1, vmax=max(2, largest))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for axis, reason in zip(axes.flat, reasons):
        grid = [[counts[reason, bag, piece] or float("nan") for bag in range(bags)] for piece in range(8)]
        image = axis.imshow(grid, norm=norm, cmap="magma", origin="lower", aspect="auto")
        axis.set(title=reason.replace("_", " ").capitalize(), xlabel="Completed bags", ylabel="Pieces remaining",
                 xticks=range(bags), yticks=range(8))
    roots = {root for root, _ in lanes}
    fig.suptitle(f"Search bottlenecks · fuel {fuel}\n"
                 f"{len(lanes)} lane snapshots · {len(roots)} roots sampled · blank means zero recorded",
                 fontsize=16)
    fig.colorbar(image, ax=axes, label="Visits (log scale)")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="diagnostic .jsonl receipt")
    parser.add_argument("--output-dir", type=Path, help="defaults to a plots directory beside the receipt")
    args = parser.parse_args()
    try:
        run, records, histograms = read_receipt(args.receipt)
        attempts = {fuel: data for fuel, rows in records.items() if (data := attempt_series(rows))}
        if not attempts:
            raise ValueError("receipt contains no diagnostic lane checkpoints")
        directory = args.output_dir or args.receipt.with_suffix(".plots")
        directory.mkdir(parents=True, exist_ok=True)
        overview = directory / "overview.png"
        plot_overview(run, attempts, overview)
        print(overview)
        fuel, data = next(reversed(attempts.items()))
        target_hits = directory / "target-hits.png"
        summary = plot_target_hits(fuel, data[0]["checkpoints"], target_hits)
        print(target_hits)
        print(f"Direct-hit growth fit · {summary}")
        bottlenecks = directory / "bottlenecks.png"
        if histograms and plot_histograms(histograms, bottlenecks):
            print(bottlenecks)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
