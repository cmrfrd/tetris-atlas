"""Benchmark files for PlanCheck.bend.txt from plan_find.c output.

Usage: python3 -I gen.py PLANS OUTDIR KIND FIRST COUNT [PER_FILE]

OUTDIR must be three levels below the repository root (for example
artifacts/worker-1/plan-bench): PlanCheck.bend is copied there and imports
../../../proofs-bend/Tetris/{Game,Model}.bend. Boards FIRST .. FIRST+COUNT-1
of PLANS become one law each, PER_FILE laws a file (default all in one):

  f1     {PC.check(root, PC.Fixed{plan}, PC.Inside{ends}) == True{} : Bool}
  f1all  the plan with no duplicate test (all 13,699 edges; timing only)
  f2     {PC.check(root, PC.Stream{steps}, PC.Outside{others}) == True{} : Bool}
         (form 2 with the duplicate test in the hint; others: four boards
         that are no end board of that root)
  f2p    the same strategy as PC.Plain{mvs}: the duplicate test by comparison
  f2nomem / f2trust / f2lit   f2 without the membership test; also without the
         Hit comparison (PC.Trust, unsound, timing only); only the literals walked
  moves  M.play on the sampled form-1 edges of each board (X1 lines)
  skim   the same literal walked without playing (baseline for moves)
  sames  M.same on the sampled form-1 comparisons (Y1 lines)
  touch  the comparison literal walked without comparing (baseline for sames)
  base   one trivial law (the cost of loading the modules)

Prints, per file, the number of boards and the hint sizes.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROT = ["G.R0{}", "G.R90{}", "G.R180{}", "G.R270{}"]
KIND = ["G.O{}", "G.I{}", "G.S{}", "G.Z{}", "G.T{}", "G.L{}", "G.J{}"]


def nat(n):
    if n <= 256:
        return f"{n}n"
    q, r = divmod(n, 100)
    base = f"Nat.mul({nat(q)}, 100n)"
    return base if r == 0 else f"Nat.add({base}, {r}n)"


def mcol(w):
    h = w.bit_length()
    holes = [r for r in range(h - 1, -1, -1) if not w >> r & 1]
    return "M.Col{" + f"{h}n, [" + ", ".join(f"{r}n" for r in holes) + "]}"


def mboard(ws):
    top = max(w.bit_length() for w in ws)
    rows = "[" + ", ".join(f"{sum(1 for w in ws if not w >> r & 1)}n" for r in range(top)) + "]"
    return "M.Board{" + ", ".join(mcol(w) for w in ws) + ", " + rows + "}"


def blist(boards):
    return "[" + ",\n    ".join(mboard(b) for b in boards) + "]"


def parse(path):
    recs, it = [], iter(open(path).read().split("\n"))
    rec = None
    for line in it:
        p = line.split()
        if not p:
            continue
        tag = p[0]
        if tag == "B":
            rec = {"root": list(map(int, p[1:11]))}
            recs.append(rec)
        elif tag in ("P1", "P2"):
            bar = p.index("|") if "|" in p else len(p)
            rec[tag] = list(map(int, p[1:bar]))
            if tag == "P1":
                rec["plan"] = list(map(int, p[bar + 1:]))
        elif tag in ("E1", "E2"):
            rec[tag] = [list(map(int, next(it).split())) for _ in range(int(p[1]))]
        elif tag == "H2":
            v = list(map(int, p[2:]))
            rec["H2"] = [tuple(v[i:i + 3]) for i in range(0, len(v), 3)]
        elif tag == "X1":
            xs = []
            for _ in range(int(p[1])):
                q = list(map(int, next(it).split()))
                xs.append((q[0], q[1], q[2], q[3:13]))
            rec["X1"] = xs
        elif tag == "Y1":
            ys = []
            for _ in range(int(p[1])):
                q = list(map(int, next(it).split()))
                eq, a = q[0], q[1:11]
                b = list(map(int, next(it).split()))
                ys.append((eq, a, b))
            rec["Y1"] = ys
    return recs


def mv(rot, col):
    return f"PC.Mv{{{ROT[rot]}, {nat(col)}}}"


def chunks(items, n=256):
    """[] and a list of lists of at most n items (one long list literal overflows the checker)."""
    return "[], [" + ",\n    ".join("[" + ", ".join(items[i:i + n]) + "]" for i in range(0, len(items), n)) + "]"


def law(kind, k, rec, recs):
    root = mboard(rec["root"])
    if kind in ("f1", "f1all"):
        plan = "PC.Plan{" + ", ".join(mv(rec["plan"][2 * i], rec["plan"][2 * i + 1]) for i in range(7)) + "}"
        expr = f"PC.check({root}, PC.Fixed{{{plan}}}, PC.Inside{{{blist(rec['E1'])}}})"
        if kind == "f1all":
            expr = f"PC.check({root}, PC.FixedAll{{{plan}}}, PC.Outside{{[]}})"
        size = 7
    elif kind in ("f2", "f2p", "f2nomem", "f2trust", "f2lit"):
        ends = {tuple(e) for e in rec["E2"]}
        others = [] if kind in ("f2nomem", "f2trust") else [r["root"] for r in recs if tuple(r["root"]) not in ends][:4]
        if kind in ("f2", "f2nomem", "f2trust", "f2lit"):
            steps = [f"PC.Go{{{ROT[r]}, {nat(c)}}}" if s < 0 else f"PC.Hit{{{ROT[r]}, {nat(c)}, {nat(s)}}}"
                     for r, c, s in rec["H2"]]
            hint = ("PC.Trust{" if kind == "f2trust" else "PC.Stream{") + chunks(steps) + "}"
        else:
            hint = "PC.Plain{" + chunks([mv(r, c) for r, c, s in rec["H2"]]) + "}"
        expr = f"PC.check({root}, {hint}, PC.Outside{{{blist(others)}}})"
        if kind == "f2lit":
            n = len(rec["H2"]) + len(others)
            expr = f"Nat.is_eq(PC.lit_only({root}, {hint}, PC.Outside{{{blist(others)}}}), {nat(n)})"
        size = len(rec["H2"])
    elif kind in ("moves", "skim"):
        xs = rec["X1"]
        expr = (f"PC.{'moves_ok' if kind == 'moves' else 'skim'}({blist([x[3] for x in xs])}, [" + ", ".join(KIND[x[0]] for x in xs) + "], ["
                + ", ".join(mv(x[1], x[2]) for x in xs) + "])")
        size = len(xs)
    elif kind in ("sames", "touch"):
        ys = rec["Y1"]
        fn = "PC.sames" if kind == "sames" else "PC.touch"
        expr = (f"{fn}({blist([y[1] for y in ys])}, {blist([y[2] for y in ys])}, ["
                + ", ".join("True{}" if y[0] else "False{}" for y in ys) + "])")
        size = len(ys)
    return f"law b{k}:\n  {{{expr} == True{{}} : Bool}}\ndef b{k}():\n  {{==}}\n\n", size


def main():
    plans, out, kind, first, count = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    per = int(sys.argv[6]) if len(sys.argv) > 6 else count
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(HERE, "PlanCheck.bend.txt"), os.path.join(out, "PlanCheck.bend"))
    recs = parse(plans)
    head = ("import Base\nimport ../../../proofs-bend/Tetris/Game.bend as G\n"
            "import ../../../proofs-bend/Tetris/Model.bend as M\nimport ./PlanCheck.bend as PC\n\n")
    if kind == "base":
        name = os.path.join(out, "PlanCheckBenchBase.bend")
        with open(name, "w") as fh:
            fh.write(head + "law b0:\n  {PC.hint_done(PC.Plain{[], []}) == True{} : Bool}\ndef b0():\n  {==}\n")
        print(name)
        return
    for start in range(first, first + count, per):
        body, sizes = [], []
        for k in range(start, min(start + per, first + count)):
            text, size = law(kind, k, recs[k], recs)
            body.append(text)
            sizes.append(size)
        name = os.path.join(out, f"PlanCheckBench_{kind}_{start}_{len(sizes)}.bend")
        with open(name, "w") as fh:
            fh.write(head + "".join(body))
        print(name, len(sizes), "boards", sum(sizes), "hint items", os.path.getsize(name), "bytes")


if __name__ == "__main__":
    main()
