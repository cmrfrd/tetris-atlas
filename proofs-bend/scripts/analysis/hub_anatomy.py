#!/usr/bin/env python3
"""(a) and (e): what the most used end boards look like, and how they group.

    python3 hub_anatomy.py [GROW_TXT] [OUT_DIR]

Writes anatomy.txt (all tables), hubs_top5000.tsv (one row per board, rank
order) and pictures.txt (the ten most used boards, and examples) to OUT_DIR.

Groups compared: top 100, top 1,000, top 5,000 by uses, and the boards used
by exactly one root. Features are those of hubs_common.features; a well is a
column at least 2 below both neighbours (a wall counts as high); a hole is
"overhang" when a neighbouring column's top is at or below it (open to the
side), "buried" otherwise; cover is the number of filled cells above it.
"""
from collections import Counter, defaultdict

import hubs_common as H

KS = (100, 1000, 5000)
NUMERIC = ["cells", "height", "holes", "bump", "wells", "well_depth", "valleys",
           "spread_no_well", "overhang_holes", "buried_holes", "max_cover",
           "empty_cols", "min_height"]


def groups(rank, uses):
    g = [(f"top{k}", rank[:k]) for k in KS]
    g.append(("once", [b for b in rank if uses[b] == 1]))
    g.append(("all", rank))
    return g


def anatomy(rank, uses, feats, report):
    report("== (a) anatomy of hubs against boards used once ==")
    gs = groups(rank, uses)
    report("sizes: " + ", ".join(f"{n} {len(bs)}" for n, bs in gs))
    report(f"uses at rank 100 / 1000 / 5000: {uses[rank[99]]} / {uses[rank[999]]} / "
           f"{uses[rank[4999]]}; most used: {uses[rank[0]]}")
    report("", "means:")
    report(f"{'feature':>15} " + " ".join(f"{n:>8}" for n, _ in gs))
    for k in NUMERIC:
        report(f"{k:>15} " + " ".join(f"{H.mean(feats[b][k] for b in bs):8.2f}"
                                       for _, bs in gs))
    report("", "distributions (value:count):")
    for k in NUMERIC + ["deep_well_col"]:
        report(f"  {k}")
        for n, bs in gs:
            report(f"    {n:>8}  {H.dist(feats[b][k] for b in bs)}")

    report("", "uses by cell count (cells = 56 - 10 x rows cleared in the bag):")
    report(f"{'cells':>5} {'boards':>7} {'uses':>7} {'share':>6} {'uses/board':>10} "
           f"{'in top1000':>10}")
    total = sum(uses.values())
    top = set(rank[:1000])
    for c in sorted({f["cells"] for f in feats.values()}):
        bs = [b for b in rank if feats[b]["cells"] == c]
        u = sum(uses[b] for b in bs)
        report(f"{c:>5} {len(bs):>7} {u:>7} {u / total:6.3f} {u / len(bs):10.2f} "
               f"{sum(1 for b in bs if b in top):>10}")

    report("", "within one cell count, hole-free hubs (top 1000) against hole-free once-boards:")
    report(f"{'cells':>5} {'group':>6} {'n':>6} " + " ".join(
        f"{k:>8}" for k in ("height", "bump", "wells", "wdepth", "valleys", "spread", "empty")))
    for c in (6, 16, 26):
        for name, sel in (("hub", lambda b: b in top), ("once", lambda b: uses[b] == 1)):
            bs = [b for b in rank if feats[b]["cells"] == c and feats[b]["holes"] == 0 and sel(b)]
            if not bs:
                continue
            report(f"{c:>5} {name:>6} {len(bs):>6} " + " ".join(
                f"{H.mean(feats[b][k] for b in bs):8.2f}" for k in
                ("height", "bump", "wells", "well_depth", "valleys", "spread_no_well",
                 "empty_cols")))

    report("", "uses by (holes, bumpiness band), hole-free and holed boards:")
    for hol in (0, 1, 2):
        row = []
        for lo, hi in ((0, 4), (5, 6), (7, 8), (9, 12), (13, 99)):
            bs = [b for b in rank if feats[b]["holes"] == hol and lo <= feats[b]["bump"] <= hi]
            if bs:
                row.append(f"bump {lo}-{min(hi, 29)}: {len(bs)} boards, "
                           f"{H.mean(uses[b] for b in bs):.2f} uses/board")
        report(f"  holes {hol}: " + "; ".join(row))

    report("", "holes of holed boards (overhang = open to the side; cover = cells above):")
    for n, bs in gs:
        holed = [b for b in bs if feats[b]["holes"] > 0]
        report(f"  {n:>8}: {len(holed)} holed; overhang holes "
               f"{sum(feats[b]['overhang_holes'] for b in holed)}, buried "
               f"{sum(feats[b]['buried_holes'] for b in holed)}; max cover "
               f"{H.dist(feats[b]['max_cover'] for b in holed)}")

    report("", "surface profiles (column heights minus the lowest):")
    for n, bs in gs:
        prof = Counter(feats[b]["profile"] for b in bs)
        report(f"  {n:>8}: {len(bs)} boards, {len(prof)} distinct profiles; "
               f"largest profile class {max(prof.values())}")

    report("", "mirror images (b reversed left to right):")
    pos = {b: i for i, b in enumerate(rank)}
    for n, bs in gs:
        sym = sum(1 for b in bs if feats[b]["symmetric"])
        asym = [b for b in bs if not feats[b]["symmetric"]]
        in_ends = [b for b in asym if H.mirror(b) in uses]
        line = (f"  {n:>8}: {sym} symmetric; of {len(asym)} others the mirror is an end "
                f"board for {len(in_ends)} ({len(in_ends) / max(1, len(asym)):.3f})")
        for k in KS:
            line += f", in top{k} {sum(1 for b in asym if pos.get(H.mirror(b), 1e9) < k)}"
        report(line)
    pairs = [(uses[b], uses[H.mirror(b)]) for b in rank[:1000]
             if not feats[b]["symmetric"] and H.mirror(b) in uses]
    mranks = sorted(pos[H.mirror(b)] + 1 for b in rank[:1000]
                    if not feats[b]["symmetric"] and H.mirror(b) in pos)
    report(f"  top1000 with mirror in ends ({len(pairs)}): mean uses {H.mean(a for a, _ in pairs):.1f}, "
           f"mirror's mean uses {H.mean(m for _, m in pairs):.1f}; "
           f"mirror's median rank {mranks[len(mranks) // 2]}")
    left = sum(1 for b in rank[:1000] if feats[b]["deep_well_col"] in (0, 1, 2, 3, 4))
    right = sum(1 for b in rank[:1000] if feats[b]["deep_well_col"] in (5, 6, 7, 8, 9))
    report(f"  top1000 deepest well in left half {left}, right half {right}")


def moved_one_cell(b, h):
    """Boards that differ from b by moving one filled cell to an empty cell,
    within the rows up to the board's height + 1."""
    rows = h + 1
    filled = [(i, r) for i in range(H.WIDTH) for r in range(rows) if (b[i] >> r) & 1]
    empty = [(i, r) for i in range(H.WIDTH) for r in range(rows) if not (b[i] >> r) & 1]
    for fi, fr in filled:
        base = list(b)
        base[fi] &= ~(1 << fr)
        for ei, er in empty:
            nb = list(base)
            nb[ei] |= 1 << er
            yield tuple(nb)


def shifted(b, d):
    """b moved d columns sideways, or None if a non-empty column would fall off."""
    if d > 0:
        return None if any(b[H.WIDTH - d:]) else (0,) * d + b[:H.WIDTH - d]
    return None if any(b[:-d]) else b[-d:] + (0,) * (-d)


def families(roots, rank, uses, feats, report):
    report("", "== (e) families ==")
    for k in (1000, 5000):
        top = set(rank[:k])
        near = Counter()
        linked = 0
        for b in rank[:k]:
            n = sum(1 for nb in set(moved_one_cell(b, feats[b]["height"])) if nb in top)
            near[min(n, 5)] += 1
            linked += n
        report(f"top{k}: boards with j other top{k} boards one moved cell away "
               f"(j capped at 5): {H.dist([x for x, c in near.items() for _ in range(c)])}; "
               f"pairs {linked // 2}")
    # baseline: a sample of once-boards against all end boards
    once = [b for b in rank if uses[b] == 1][::40][:1000]
    allb = set(uses)
    got = sum(1 for b in once if any(nb in allb for nb in set(moved_one_cell(b, feats[b]["height"]))))
    report(f"baseline: of {len(once)} sampled once-boards, {got} have another end board "
           f"one moved cell away")

    for k in (1000, 5000):
        top = set(rank[:k])
        sh = sum(1 for b in rank[:k] for d in (-1, 1) if shifted(b, d) in top)
        sh_any = sum(1 for b in rank[:k] if any(shifted(b, d) in top for d in (-3, -2, -1, 1, 2, 3)))
        report(f"top{k}: ordered pairs one column apart sideways {sh}; boards with a sideways "
               f"copy (1 to 3 columns) in top{k}: {sh_any}")

    # rich-get-richer check: the search prefers boards already seen, so early
    # boards could become hubs by order alone. Roots are in file (processing) order.
    first = {}
    for i, (_, ends) in enumerate(roots):
        for b in ends:
            first.setdefault(b, i)
    n = len(roots)
    for name, bs in (("top100", rank[:100]), ("top1000", rank[:1000]),
                     ("once", [b for b in rank if uses[b] == 1])):
        fs = sorted(first[b] / n for b in bs)
        report(f"{name}: first use at fraction of the run, median {fs[len(fs) // 2]:.3f}, "
               f"share first used in the first tenth {sum(1 for x in fs if x < .1) / len(fs):.3f}")
    late = [b for b in rank[:1000] if first[b] >= n // 2]
    report(f"top1000 boards first used in the second half of the run: {len(late)}")
    report("by tenth of the run in which a board is first used (uses counted over the whole run;"
           " uses per later root = uses / roots from the board's birth on):")
    report(f"{'tenth':>5} {'boards':>7} {'mean uses':>9} {'max':>4} {'uses/later root':>15} "
           f"{'cells':>6} {'holes':>6} {'bump':>6} {'root cells':>10}")
    for d in range(10):
        bs = [b for b in rank if d * n // 10 <= first[b] < (d + 1) * n // 10]
        rs = [H.features(r)["cells"] for r, _ in roots[d * n // 10:(d + 1) * n // 10]]
        report(f"{d + 1:>5} {len(bs):>7} {H.mean(uses[b] for b in bs):9.2f} "
               f"{max(uses[b] for b in bs):>4} "
               f"{H.mean(uses[b] / (n - first[b]) for b in bs):15.4f} "
               f"{H.mean(feats[b]['cells'] for b in bs):6.2f} "
               f"{H.mean(feats[b]['holes'] for b in bs):6.2f} "
               f"{H.mean(feats[b]['bump'] for b in bs):6.2f} {H.mean(rs):10.2f}")
    early = [b for b in rank if first[b] < n // 10]
    for name, bs in (("first-tenth births, 1000 most used", early[:1000]),
                     ("first-tenth births, the rest", early[1000:])):
        report(f"{name}: {len(bs)} boards, mean cells {H.mean(feats[b]['cells'] for b in bs):.2f}, "
               f"holes {H.mean(feats[b]['holes'] for b in bs):.2f}, "
               f"bump {H.mean(feats[b]['bump'] for b in bs):.2f}, "
               f"height {H.mean(feats[b]['height'] for b in bs):.2f}")
    born_late = [b for b in rank if first[b] >= n // 2]
    report("ten most used boards first used in the second half: " + ", ".join(
        f"u{uses[b]} c{feats[b]['cells']} h{feats[b]['holes']} b{feats[b]['bump']}"
        for b in born_late[:10]))

    surf = defaultdict(set)
    for b in uses:
        surf[feats[b]["heights"]].add(b)
    multi = [s for s in surf.values() if len(s) > 1]
    report(f"surfaces (exact column heights) shared by two or more end boards: {len(multi)} of "
           f"{len(surf)}, covering {sum(len(s) for s in multi)} boards")

    report("", "per root: distinct end boards, surfaces, profiles, cell counts")
    ratios, cells_per_root, prof_ratio = [], Counter(), []
    for _, ends in roots:
        e = set(ends)
        ratios.append(len({feats[b]["heights"] for b in e}) / len(e))
        prof_ratio.append(len({feats[b]["profile"] for b in e}) / len(e))
        cells_per_root[len({feats[b]["cells"] for b in e})] += 1
    report(f"  mean distinct surfaces / end boards {H.mean(ratios):.3f}; "
           f"profiles / end boards {H.mean(prof_ratio):.3f}")
    report(f"  roots by number of distinct end cell counts: "
           f"{' '.join(f'{k}:{v}' for k, v in sorted(cells_per_root.items()))}")
    # bottom rows shared by end boards of one root
    bottom = []
    for _, ends in roots:
        rows0 = Counter(tuple((c & 1) for c in b) for b in set(ends))
        bottom.append(rows0.most_common(1)[0][1] / len(set(ends)))
    report(f"  mean share of a root's end boards with its most common bottom row: "
           f"{H.mean(bottom):.3f}")


def pictures(rank, uses, feats, out):
    lines = ["ten most used end boards (top row first, # filled):", ""]
    for i in range(0, 10, 5):
        bs = rank[i:i + 5]
        lines.append(H.side_by_side(bs, [f"#{i + j + 1} u{uses[b]}" for j, b in enumerate(bs)]))
        lines.append("")
    once16 = [b for b in rank if uses[b] == 1 and feats[b]["cells"] == 26][:5]
    lines.append("five boards used once (26 cells):")
    lines.append(H.side_by_side(once16, [f"h{feats[b]['holes']} b{feats[b]['bump']}"
                                         for b in once16]))
    with open(f"{out}/pictures.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")


def tsv(rank, uses, feats, out):
    cols = ["cells", "height", "holes", "bump", "wells", "well_depth", "deep_well_col", "valleys",
            "spread_no_well", "overhang_holes", "buried_holes", "max_cover", "empty_cols"]
    with open(f"{out}/hubs_top5000.tsv", "w") as fh:
        fh.write("rank\tuses\tboard\t" + "\t".join(cols) + "\tmirror_uses\n")
        for i, b in enumerate(rank[:5000]):
            f = feats[b]
            fh.write(f"{i + 1}\t{uses[b]}\t{','.join(map(str, b))}\t" +
                     "\t".join(str(f[c]) for c in cols) + f"\t{uses.get(H.mirror(b), 0)}\n")


def main():
    data, out = H.args()
    report = H.Report(f"{out}/anatomy.txt")
    roots, _, _ = H.load(data)
    uses = H.uses_of(roots)
    rank = H.ranked(uses)
    feats = {b: H.features(b) for b in rank}
    anatomy(rank, uses, feats, report)
    families(roots, rank, uses, feats, report)
    pictures(rank, uses, feats, out)
    tsv(rank, uses, feats, out)
    report.save()


if __name__ == "__main__":
    main()
