"""Shared command-line controls and frame sampling for trajectory views."""

import argparse
import math

import numpy as np

FPS = 30
DURATION_SECS = 10
DPI = 100
FIG_SIZE = (10, 10)
DEFAULT_TAIL = 400


def playback_options(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--speed",
        type=float,
        default=0,
        help="Steps per second, or zero to show all steps",
    )
    parser.add_argument(
        "--duration", type=int, default=DURATION_SECS, help="Video duration in seconds"
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=0,
        help="Trail length in steps, or zero for automatic",
    )
    parser.add_argument("-o", "--output", default="", help="Output file path")
    args = parser.parse_args()
    if (
        args.duration <= 0
        or args.tail < 0
        or not math.isfinite(args.speed * 5)
        or args.speed < 0
    ):
        parser.error(
            "duration must be positive, speed and tail must be nonnegative and finite"
        )
    return args


def timeline(steps, duration, speed, tail):
    """Map frames to fractional step indices. Full-speed output includes both endpoints."""
    count = FPS * duration
    if speed > 0:
        stop = min(speed * duration, steps - 1)
        return np.linspace(0, stop, count, endpoint=False), tail or max(
            10, int(speed * 5)
        )
    return np.linspace(0, steps - 1, count), tail or DEFAULT_TAIL


def sample_frame(projection, points, position):
    """Interpolate continuous quantities and display the last completed step's line count."""
    i = int(position)
    j = min(i + 1, len(points) - 1)
    fraction = position - i
    point = points[i] + fraction * (points[j] - points[i])
    heights, norms = projection.heights, projection.norms
    height = heights[i] + fraction * (heights[j] - heights[i])
    norm = norms[i] + fraction * (norms[j] - norms[i])
    lines = projection.cumulative_lines[i]
    hud = f"step {i:>6,} / {len(points):,}   height {int(height):>2}   norm {norm:>5.1f}   lines {int(lines):>6,}"
    return i, point, hud
