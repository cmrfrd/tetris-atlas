#!/usr/bin/env python3
"""(b) Search for a simple predicate that covers the top-1000 hubs' uses.

    python3 hub_predicate.py [GROW_TXT] [OUT_DIR]

Predicates searched exhaustively: conjunctions of one to three threshold
conditions on the board features of hubs_common.features (each "feature
<= t", or ">= t" for empty_cols). Recall is the share of the top-1000 hubs'
uses (the sum of their use counts) whose board satisfies the predicate;
admitted is the number of the 135,670 distinct end boards that satisfy it;
precision is the share of admitted boards that are top-1000 hubs. For each
number of conditions the predicate with recall >= 0.8 and fewest admitted
boards is reported, with the Pareto front.

Also: a greedy cover by surface profiles (heights up to a vertical shift),
and the number of boards in the whole game universe (no full row, cell count
6 mod 10) that satisfy the chosen predicate, counted by a column DP.

Writes predicate.txt to OUT_DIR. CHOSEN below is the predicate used by
hub_roots.py.
"""
from collections import Counter, defaultdict
from itertools import combinations, product

import hubs_common as H

TOP = 1000
TARGET = 0.8
# feature -> (direction, thresholds)
SEARCH = {
    "cells": ("<=", [6, 16, 26, 36]),
    "holes": ("<=", [0, 1]),
    "height": ("<=", [1, 2, 3, 4, 5]),
    "bump": ("<=", list(range(2, 16))),
    "well_depth": ("<=", [0, 2, 3, 4, 5]),
    "wells": ("<=", [0, 1, 2]),
    "valleys": ("<=", [0, 1, 2]),
    "spread_no_well": ("<=", [1, 2, 3, 4, 5]),
    "max_cover": ("<=", [0, 1, 2, 3]),
    "empty_cols": (">=", [1, 2, 3, 4, 5]),
    "min_height": ("<=", [0, 1]),
}


def CHOSEN(f):
    """The predicate reported and used downstream (see predicate.txt)."""
    return f["holes"] == 0 and f["height"] <= 3 and f["bump"] <= 6


CHOSEN_TEXT = "holes == 0 and height <= 3 and bumpiness <= 6"


def holds(f, conds):
    for name, t in conds:
        d = SEARCH[name][0]
        if (f[name] > t) if d == "<=" else (f[name] < t):
            return False
    return True


def text(conds):
    return " and ".join(f"{n} {SEARCH[n][0]} {t}" for n, t in conds)


def search(feats, uses, top, report):
    hub_uses = sum(uses[b] for b in top)
    tops = set(top)
    best = {}
    front = []
    for k in (1, 2, 3):
        for names in combinations(SEARCH, k):
            # group boards by the values of these features only
            groups = defaultdict(lambda: [0, 0, 0])   # boards, top boards, top uses
            for b, f in feats.items():
                g = groups[tuple(f[n] for n in names)]
                g[0] += 1
                if b in tops:
                    g[1] += 1
                    g[2] += uses[b]
            for ts in product(*(SEARCH[n][1] for n in names)):
                conds = list(zip(names, ts))
                adm = tb = tu = 0
                for key, (n0, n1, n2) in groups.items():
                    if holds(dict(zip(names, key)), conds):
                        adm += n0
                        tb += n1
                        tu += n2
                rec = tu / hub_uses
                if rec >= TARGET:
                    row = (adm, -rec, k, text(conds), tb)
                    if k not in best or row < best[k]:
                        best[k] = row
                    front.append(row)
    report(f"top-{TOP} hub uses: {hub_uses}; boards searched: {len(feats)}")
    report("", "best predicate with recall >= 0.8, per number of conditions:")
    report(f"{'k':>2} {'admitted':>9} {'recall':>7} {'precision':>9}  predicate")
    for k in sorted(best):
        adm, nrec, _, t, tb = best[k]
        report(f"{k:>2} {adm:>9} {-nrec:7.3f} {tb / adm:9.3f}  {t}")
    report("", "ten smallest admitted sets with recall >= 0.8 (any k):")
    seen = set()
    for adm, nrec, k, t, tb in sorted(front):
        if t in seen:
            continue
        seen.add(t)
        report(f"{k:>2} {adm:>9} {-nrec:7.3f} {tb / adm:9.3f}  {t}")
        if len(seen) == 10:
            break


def profile_cover(feats, uses, top, report, key, label):
    """Greedy: add the surface class with most top-hub uses per admitted board."""
    hub_uses = sum(uses[b] for b in top)
    tops = set(top)
    cls = defaultdict(lambda: [0, 0])
    for b, f in feats.items():
        c = cls[key(f)]
        c[0] += 1
        if b in tops:
            c[1] += uses[b]
    order = sorted(cls.items(), key=lambda kv: (-kv[1][1] / kv[1][0], -kv[1][1]))
    got = adm = n = 0
    for _, (cnt, u) in order:
        got += u
        adm += cnt
        n += 1
        if got >= TARGET * hub_uses:
            break
    prec = sum(1 for b, f in feats.items() if b in tops and key(f) in
               {k for k, _ in order[:n]}) / adm
    report(f"{label}: {n} classes of {len(cls)} reach recall {got / hub_uses:.3f}, "
           f"admitting {adm} boards (precision {prec:.3f})")


def universe_count(maxh, cells_max, residue=6, bump_max=None):
    """Boards of height <= maxh with no full row, no holes, cells <= cells_max,
    cells = residue mod 10 and bumpiness <= bump_max (None: no limit).
    Hole-free columns are determined by their heights, so the DP runs over
    (previous height, cells, bumpiness, min height so far)."""
    states = Counter({(None, 0, 0, maxh): 1})
    for _ in range(H.WIDTH):
        nxt = Counter()
        for (ph, c, bp, lo), n in states.items():
            for h in range(maxh + 1):
                nb = bp + (abs(h - ph) if ph is not None else 0)
                if c + h > cells_max or (bump_max is not None and nb > bump_max):
                    continue
                nxt[(h, c + h, nb, min(lo, h))] += n
        states = nxt
    # no full row and no holes: some column is empty
    return sum(n for (_, c, _, lo), n in states.items() if lo == 0 and c % 10 == residue)


def main():
    data, out = H.args()
    report = H.Report(f"{out}/predicate.txt")
    roots, _, queued = H.load(data)
    uses = H.uses_of(roots)
    rank = H.ranked(uses)
    top = rank[:TOP]
    feats = {b: H.features(b) for b in rank}
    report("== (b) a describable class for the top-1000 hubs ==")
    search(feats, uses, top, report)

    report("", "surface-shape covers (greedy, best uses per admitted board first):")
    profile_cover(feats, uses, top, report, lambda f: f["profile"], "profile up to shift")
    profile_cover(feats, uses, top, report, lambda f: (f["profile"], f["holes"] == 0),
                  "profile up to shift, hole-free split")
    profile_cover(feats, uses, top, report, lambda f: f["heights"], "exact surface")

    report("", f"chosen predicate: {CHOSEN_TEXT}")
    tops = set(top)
    hub_uses = sum(uses[b] for b in top)
    adm = [b for b in rank if CHOSEN(feats[b])]
    rec = sum(uses[b] for b in top if CHOSEN(feats[b])) / hub_uses
    prec = sum(1 for b in adm if b in tops) / len(adm)
    all_uses = sum(uses[b] for b in adm) / sum(uses.values())
    report(f"  end boards admitted: {len(adm)} of {len(rank)}; recall {rec:.3f}; "
           f"precision {prec:.3f}; share of all 466,402 uses {all_uses:.3f}")
    for k in (100, 1000, 5000):
        inn = sum(1 for b in rank[:k] if CHOSEN(feats[b]))
        report(f"  of the top {k}: {inn} satisfy it")
    every = set(queued) | {r for r, _ in roots}
    report(f"  boards of the whole file satisfying it: "
           f"{sum(1 for b in every if CHOSEN(H.features(b)))} of {len(every)} distinct")
    report("  admitted end boards by cell count: "
           + H.dist(feats[b]["cells"] for b in adm))
    report("  boards of the game satisfying it (no full row, cells = 6 mod 10): "
           f"{universe_count(3, 30, bump_max=6)}")
    report("", "hole-free boards of the game (cells = 6 mod 10) against end boards and hubs:")
    report(f"{'cells':>5} {'game':>10} {'end boards':>10} {'top 1000':>8} {'top 5000':>8}")
    for c in (6, 16, 26, 36):
        game = universe_count(20, c) - universe_count(20, c - 10) if c > 6 else universe_count(20, c)
        ends = sum(1 for b in rank if feats[b]["holes"] == 0 and feats[b]["cells"] == c)
        t1 = sum(1 for b in rank[:1000] if feats[b]["holes"] == 0 and feats[b]["cells"] == c)
        t5 = sum(1 for b in rank[:5000] if feats[b]["holes"] == 0 and feats[b]["cells"] == c)
        report(f"{c:>5} {game:>10} {ends:>10} {t1:>8} {t5:>8}")
    report.save()


if __name__ == "__main__":
    main()
