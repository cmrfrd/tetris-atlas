#!/usr/bin/env python3
"""(c) and (d): how much of each root's strategy lands on hubs, and what the
roots look like.

    python3 hub_roots.py [GROW_TXT] [OUT_DIR]

Coverage of a root = share of its distinct end boards that lie in the top-K
hubs (K = 100, 1,000, 5,000) or satisfy hub_predicate.CHOSEN. Roots are then
split into quartiles by top-1000 coverage and their features compared, and
the solved roots are compared with the unsolved (TAG 1, cell count 8 mod 10)
and dead (TAG 3) ones. Writes roots.txt and roots.tsv to OUT_DIR.
"""
import hubs_common as H
from hub_predicate import CHOSEN, CHOSEN_TEXT

KS = (100, 1000, 5000)
FEATS = ["cells", "height", "holes", "bump", "wells", "well_depth", "valleys",
         "spread_no_well", "max_cover", "empty_cols"]


def quantiles(xs):
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return f"min {xs[0]:.3f} q25 {q(.25):.3f} median {q(.5):.3f} q75 {q(.75):.3f} max {xs[-1]:.3f}"


def main():
    data, out = H.args()
    report = H.Report(f"{out}/roots.txt")
    roots, dead, queued = H.load(data)
    uses = H.uses_of(roots)
    rank = H.ranked(uses)
    pos = {b: i for i, b in enumerate(rank)}
    efeat = {b: H.features(b) for b in rank}
    inpred = {b for b in rank if CHOSEN(efeat[b])}

    rows = []
    for root, ends in roots:
        e = set(ends)
        cov = [sum(1 for b in e if pos[b] < k) / len(e) for k in KS]
        pc = sum(1 for b in e if b in inpred) / len(e)
        # rows cleared in the bag, mean over end boards
        cleared = H.mean((H.features(root)["cells"] + 28 - efeat[b]["cells"]) / 10 for b in e)
        rows.append((root, len(e), cov, pc, cleared, H.features(root)))

    report("== (c) coverage of each root's end boards ==")
    report(f"roots {len(rows)}; end boards per root: "
           f"{quantiles([float(n) for _, n, *_ in rows])}")
    for i, k in enumerate(KS):
        cs = [r[2][i] for r in rows]
        report(f"top{k}: {quantiles(cs)}; mean {H.mean(cs):.3f}; roots with none {sum(1 for c in cs if c == 0)}")
    pcs = [r[3] for r in rows]
    report(f"predicate ({CHOSEN_TEXT}): {quantiles(pcs)}; mean {H.mean(pcs):.3f}; "
           f"roots with none {sum(1 for c in pcs if c == 0)}")
    report(f"mean rows cleared per end board: {quantiles([r[4] for r in rows])}")

    worst = sorted(rows, key=lambda r: (r[2][1], r[3]))
    report("", "ten roots covered worst by the top 1000 (cov100 cov1000 cov5000 pred ends):")
    for root, n, cov, pc, cl, f in worst[:10]:
        report(f"  {','.join(map(str, root))}  {cov[0]:.3f} {cov[1]:.3f} {cov[2]:.3f} {pc:.3f} "
               f"{n:>5}  cells {f['cells']} h{f['height']} holes {f['holes']} bump {f['bump']} "
               f"wells {f['wells']} cleared/end {cl:.2f}")
    report("", "five worst and five best roots, pictures (caption: top-1000 coverage):")
    best = worst[::-1]
    report(H.side_by_side([r[0] for r in worst[:5]], [f"{r[2][1]:.3f}" for r in worst[:5]]))
    report("")
    report(H.side_by_side([r[0] for r in best[:5]], [f"{r[2][1]:.3f}" for r in best[:5]]))

    report("", "== (d) the roots ==")
    solved = {r for r, _ in roots}
    unsolved = [b for b in set(queued) if H.features(b)["cells"] % 10 == 8]
    groups = [("solved", [r[0] for r in rows]), ("unsolved", unsolved), ("dead", dead)]
    report(f"{'feature':>15} " + " ".join(f"{n:>9}" for n, _ in groups))
    report(f"{'count':>15} " + " ".join(f"{len(bs):>9}" for _, bs in groups))
    for k in FEATS:
        report(f"{k:>15} " + " ".join(f"{H.mean(H.features(b)[k] for b in bs):9.2f}"
                                       for _, bs in groups))
    for k in ("cells", "height", "holes", "bump"):
        for n, bs in groups:
            report(f"  {k:>6} {n:>8}: {H.dist(H.features(b)[k] for b in bs)}")
    mir = sum(1 for b in solved if H.mirror(b) in solved and H.mirror(b) != b)
    report(f"solved roots whose mirror image is also a solved root: {mir} of {len(solved)}")

    report("", "solved roots by quartile of top-1000 coverage (means):")
    srt = sorted(rows, key=lambda r: r[2][1])
    q = len(srt) // 4
    report(f"{'quartile':>8} {'cov1000':>8} {'ends':>6} {'cleared':>8} " +
           " ".join(f"{k[:8]:>8}" for k in FEATS))
    for i in range(4):
        part = srt[i * q:(i + 1) * q] if i < 3 else srt[3 * q:]
        report(f"{i + 1:>8} {H.mean(r[2][1] for r in part):8.3f} "
               f"{H.mean(r[1] for r in part):6.0f} {H.mean(r[4] for r in part):8.2f} " +
               " ".join(f"{H.mean(r[5][k] for r in part):8.2f}" for k in FEATS))
    # correlation of coverage with each root feature
    report("", "Pearson correlation of top-1000 coverage with root features:")
    cs = [r[2][1] for r in rows]
    for k in FEATS + ["ends", "cleared"]:
        xs = ([r[5][k] for r in rows] if k in FEATS else
              [r[1] for r in rows] if k == "ends" else [r[4] for r in rows])
        mx, my = H.mean(xs), H.mean(cs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, cs))
        sx = sum((x - mx) ** 2 for x in xs) ** .5
        sy = sum((y - my) ** 2 for y in cs) ** .5
        report(f"  {k:>15} {sxy / (sx * sy) if sx and sy else float('nan'):+.3f}")

    with open(f"{out}/roots.tsv", "w") as fh:
        fh.write("root\tends\tcov100\tcov1000\tcov5000\tcov_pred\tcleared_per_end\t" +
                 "\t".join(FEATS) + "\n")
        for root, n, cov, pc, cl, f in rows:
            fh.write(f"{','.join(map(str, root))}\t{n}\t" + "\t".join(f"{c:.4f}" for c in cov) +
                     f"\t{pc:.4f}\t{cl:.3f}\t" + "\t".join(str(f[k]) for k in FEATS) + "\n")
    report.save()


if __name__ == "__main__":
    main()
