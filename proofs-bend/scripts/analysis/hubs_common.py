"""Shared reading, board features and output helpers for the hub analysis.

Input is a family-grow checkpoint (`grow.txt`): a header line, then rows
`TAG c0 .. c9` of ten column bitmasks, bit 0 the bottom row.

    TAG 1   a member not yet processed (the end boards, the unsolved roots)
    TAG 2   a solved root; the TAG 9 rows after it are its strategy's end boards
    TAG 3   a dead root
    TAG 9   an end board of the last TAG 2 root

A board's "uses" is the number of solved roots whose strategy lands on it.
Plain Python, no third-party modules.
"""
import os
import sys
from collections import Counter

WIDTH = 10
DEFAULT_DATA = ("/Users/cmrfrd/Desktop/repos/cmrfrd/tetris-proofs-bend-worker-2/"
                "artifacts/w2/g1-long/grow.txt")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "../../../artifacts/w3/hubs"))


def args():
    """(data path, output dir) from argv, with defaults."""
    data = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    return data, out


def load(path):
    """Return (roots, dead, queued): roots is a list of (root, [end boards])."""
    roots, dead, queued, current = [], [], [], None
    with open(path) as fh:
        next(fh)
        for line in fh:
            f = line.split()
            if not f:
                continue
            tag, board = f[0], tuple(int(x) for x in f[1:11])
            if tag == "2":
                current = (board, [])
                roots.append(current)
            elif tag == "9":
                current[1].append(board)
            elif tag == "1":
                queued.append(board)
                current = None
            elif tag == "3":
                dead.append(board)
                current = None
    return roots, dead, queued


def uses_of(roots):
    """Counter board -> number of roots landing on it."""
    uses = Counter()
    for _, ends in roots:
        uses.update(set(ends))
    return uses


def ranked(uses):
    """Boards by uses, most used first; ties broken by the board itself."""
    return sorted(uses, key=lambda b: (-uses[b], b))


# ------------------------------------------------------------------ features

def heights(b):
    return [c.bit_length() for c in b]


def mirror(b):
    return tuple(reversed(b))


def canon(b):
    """One representative of a board's mirror pair."""
    return min(b, mirror(b))


def wells(h):
    """[(column, depth)] for columns at least 2 below both neighbours (a wall
    counts as an infinitely high neighbour)."""
    out = []
    for i in range(WIDTH):
        left = h[i - 1] if i > 0 else 99
        right = h[i + 1] if i < WIDTH - 1 else 99
        d = min(left, right) - h[i]
        if d >= 2:
            out.append((i, d))
    return out


def valleys(h):
    """Interior local minima of the surface: maximal runs of equal heights with
    a higher column on both sides (a wall does not count). 0 = unimodal."""
    s = [h[0]]
    for x in h[1:]:
        if x != s[-1]:
            s.append(x)
    return sum(1 for i in range(1, len(s) - 1) if s[i - 1] > s[i] < s[i + 1])


def holes_detail(b, h):
    """[(column, row, cover, side_open)] for every empty cell under its column
    top. cover: filled cells above it in its column. side_open: a neighbouring
    column's top is at or below this row, so the hole is open to the side (an
    overhang); otherwise it is buried."""
    out = []
    for i, c in enumerate(b):
        for r in range(h[i]):
            if not (c >> r) & 1:
                cover = bin(c >> (r + 1)).count("1")
                side = ((i > 0 and h[i - 1] <= r) or
                        (i < WIDTH - 1 and h[i + 1] <= r))
                out.append((i, r, cover, side))
    return out


def features(b):
    h = heights(b)
    hd = holes_detail(b, h)
    w = wells(h)
    lo = min(h)
    deep = max(w, key=lambda x: x[1]) if w else None
    rest = [h[i] for i in range(WIDTH) if deep is None or i != deep[0]]
    return {
        "height": max(h),
        "min_height": lo,
        "cells": sum(bin(c).count("1") for c in b),
        "holes": len(hd),
        "bump": sum(abs(h[i] - h[i + 1]) for i in range(WIDTH - 1)),
        "wells": len(w),
        "valleys": valleys(h),
        "well_cols": tuple(i for i, _ in w),
        "well_depth": max((d for _, d in w), default=0),
        "deep_well_col": deep[0] if deep else -1,
        "spread_no_well": max(rest) - min(rest),   # height range without the deepest well
        "overhang_holes": sum(1 for x in hd if x[3]),
        "buried_holes": sum(1 for x in hd if not x[3]),
        "max_cover": max((x[2] for x in hd), default=0),
        "hole_rows": len(set(x[1] for x in hd)),
        "empty_cols": sum(1 for x in h if x == 0),
        "profile": tuple(x - lo for x in h),      # surface up to a vertical shift
        "heights": tuple(h),
        "symmetric": b == mirror(b),
    }


def picture(b, rows=None):
    h = max(heights(b)) if rows is None else rows
    h = max(h, 1)
    return "\n".join("".join("#" if (c >> r) & 1 else "." for c in b)
                     for r in range(h - 1, -1, -1))


def side_by_side(boards, captions, gap=3):
    pics = [picture(b).split("\n") for b in boards]
    n = max(len(p) for p in pics)
    pics = [[" " * WIDTH] * (n - len(p)) + p for p in pics]
    lines = [(" " * gap).join(c.ljust(WIDTH) for c in captions)]
    lines += [(" " * gap).join(p[k] for p in pics) for k in range(n)]
    return "\n".join(lines)


# ------------------------------------------------------------------ output

def dist(values):
    """Counter of values as 'v:n' pairs, sorted by value."""
    c = Counter(values)
    return " ".join(f"{k}:{c[k]}" for k in sorted(c))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


class Report:
    """Collects text and writes it to a file while echoing to stdout."""

    def __init__(self, path):
        self.path, self.parts = path, []

    def __call__(self, *lines):
        for line in lines:
            print(line)
            self.parts.append(str(line))

    def save(self):
        with open(self.path, "w") as fh:
            fh.write("\n".join(self.parts) + "\n")
