#!/usr/bin/env python3
"""Independent replay of fixed plans reported by plancover.c.

    plancover_check.py check FAMILY RESULTS [N]   replay the first N fixed plans (fp=Y lines)
    plancover_check.py control ROOT PLAN OUT      ends of PLAN from ROOT; writes ROOT, the ends and
                                                  their mirror images to OUT (a positive control)
    plancover_check.py widths FAMILY RESULTS WIDTH_BIN [N]
                                                  for the first N width strategies (wmin > 0): every
                                                  end board is in FAMILY, and `width check` confirms
                                                  that the root forces every order onto them

Boards are ten column words (bit r of word c = row r of column c). A plan is "O0.3,I1.4,..."
(kind, Game.bend rotation index, leftmost column). The oriented cell sets are decoded from the
Game.bend shape constants and checked to be quarter turns of the standard tetrominoes; the fall
(cell by cell collision from above), row clearing and loss test are written here from scratch.
Every order of the seven kinds is replayed (shared by (used set, board), which gives the same
end boards as the 5,040 separate replays).
"""
import subprocess
import sys

KINDS = "OISZTLJ"
C = {"1000": 2147483651, "1100": 3221225474, "0100": 1073741826, "1111": 4026531840,
     "0110": 1610612737, "1110": 3758096385, "0010": 536870913}
G = {  # Game.shape columns per (kind, rotation), as in Tetris/Game.bend
    "O": [["1100", "1100"]] * 4,
    "I": [["1000"] * 4, ["1111"], ["1000"] * 4, ["1111"]],
    "S": [["0100", "1100", "1000"], ["1100", "0110"]] * 2,
    "Z": [["1000", "1100", "0100"], ["0110", "1100"]] * 2,
    "T": [["1000", "1100", "1000"], ["0100", "1110"], ["0100", "1100", "0100"], ["1110", "0100"]],
    "L": [["0100", "0100", "1100"], ["1110", "0010"], ["1100", "1000", "1000"], ["1000", "1110"]],
    "J": [["1100", "0100", "0100"], ["0010", "1110"], ["1000", "1000", "1100"], ["1110", "1000"]],
}
STD = {"O": {(0, 0), (1, 0), (0, 1), (1, 1)}, "I": {(0, 0), (1, 0), (2, 0), (3, 0)},
       "S": {(0, 0), (1, 0), (1, 1), (2, 1)}, "Z": {(1, 0), (2, 0), (0, 1), (1, 1)},
       "T": {(0, 0), (1, 0), (2, 0), (1, 1)}, "L": {(0, 0), (1, 0), (2, 0), (2, 1)},
       "J": {(0, 0), (1, 0), (2, 0), (0, 1)}}


def norm(cells):
    mx = min(x for x, _ in cells)
    my = min(y for _, y in cells)
    return frozenset((x - mx, y - my) for x, y in cells)


def turns(cells):
    out, cur = set(), set(cells)
    for _ in range(4):
        out.add(norm(cur))
        cur = {(y, -x) for x, y in cur}
    return out


def shape(kind, rot):
    cells = set()
    for x, name in enumerate(G[kind][rot]):
        nib = C[name] >> 28
        for y in range(4):
            if nib >> y & 1:
                cells.add((x, y))
    return norm(cells)


def check_shapes():
    for k in KINDS:
        legal = turns(STD[k]) | turns({(-x, y) for x, y in STD[k]}) if k in "O I T" else turns(STD[k])
        for r in range(4):
            s = shape(k, r)
            assert len(s) == 4 and s in legal, (k, r, sorted(s))


def play(board, cells, col):
    """board: list of 10 column ints; returns the new board or None on loss / invalid column."""
    occ = {(c, r) for c in range(10) for r in range(32) if board[c] >> r & 1}
    if any(col + x > 9 for x, _ in cells):
        return None
    y = 26
    while y > 0 and not any((col + x, y - 1 + dy) in occ for x, dy in cells):
        y -= 1
    for x, dy in cells:
        occ.add((col + x, y + dy))
    rows = [[c for c in range(10) if (c, r) in occ] for r in range(32)]
    kept = [row for row in rows if len(row) < 10]
    new = [0] * 10
    for r, row in enumerate(kept):
        for c in row:
            new[c] |= 1 << r
    if any(w >> 20 for w in new):
        return None
    return tuple(new)


def parse_plan(text):
    plan = {}
    for tok in text.split(","):
        k, rest = tok[0], tok[1:]
        r, c = rest.split(".")
        plan[k] = (shape(k, int(r)), int(c))
    assert set(plan) == set(KINDS)
    return plan


def replay(root, plan):
    """returns (ok, ends, states, max boards per used set)"""
    level = {0: {tuple(root)}}
    per = {0: {tuple(root)}}
    for size in range(7):
        nxt = {}
        for S, boards in level.items():
            for i, k in enumerate(KINDS):
                if S >> i & 1:
                    continue
                for b in boards:
                    o = play(list(b), *plan[k])
                    if o is None:
                        return False, set(), 0, 0
                    nxt.setdefault(S | 1 << i, set()).add(o)
        level = nxt
        per.update(nxt)
    states = sum(len(v) for v in per.values())
    return True, level[127], states, max(len(v) for v in per.values())


def mirror(b):
    return tuple(reversed(b))


def main():
    check_shapes()
    if sys.argv[1] == "control":
        root = [int(t) for t in sys.argv[2].split(",")]
        ok, ends, states, mw = replay(root, parse_plan(sys.argv[3]))
        print(f"control ok={ok} ends={len(ends)} states={states} max_per_set={mw}")
        with open(sys.argv[4], "w") as f:
            seen = set()
            for b in [tuple(root), mirror(tuple(root))] + [e for e in ends] + [mirror(e) for e in ends]:
                if b not in seen:
                    seen.add(b)
                    f.write(" ".join(map(str, b)) + "\n")
        return
    fam = set()
    if sys.argv[1] == "widths":
        return widths()
    with open(sys.argv[2]) as f:
        for line in f:
            fam.add(tuple(int(t) for t in line.split()))
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    n = agree = 0
    with open(sys.argv[3]) as f:
        for line in f:
            kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
            if kv.get("fp") != "Y":
                continue
            if n == limit:
                break
            n += 1
            root = [int(t) for t in kv["board"].split(",")]
            ok, ends, states, mw = replay(root, parse_plan(kv["plan"]))
            inside = ok and all(e in fam for e in ends)
            same = inside and len(ends) == int(kv["fEnd"]) and states == int(kv["fS"]) and mw == int(kv["fW"])
            agree += same
            if not same:
                print("DISAGREE", kv["i"], kv["board"], kv["plan"], ok, inside, len(ends), states, mw)
    print(f"replayed {n} fixed plans: {agree} agree (no loss in any order, every end board in FAMILY, "
          f"end count, state count and max boards per used set equal to plancover's)")


def widths():
    fam = set()
    with open(sys.argv[2]) as f:
        for line in f:
            fam.add(tuple(int(t) for t in line.split()))
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    n = agree = 0
    with open(sys.argv[3]) as f:
        for line in f:
            kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
            if kv.get("wmin", "0") == "0" or not kv.get("wends"):  # empty: a fixed plan, see check
                continue
            if n == limit:
                break
            n += 1
            ends = [tuple(int(t) for t in e.split(",")) for e in kv["wends"].split(";")]
            inside = all(e in fam for e in ends) and len(ends) == int(kv["wEnd"])
            arg = "; ".join(" ".join(map(str, e)) for e in ends)
            r = subprocess.run([sys.argv[4], "check", "-b", kv["board"].replace(",", " "), "-e", arg, "-s", "120"],
                               capture_output=True, text=True)
            ok = inside and r.returncode == 0 and "check OK" in r.stdout
            agree += ok
            if not ok:
                print("DISAGREE", kv["i"], kv["board"], inside, r.returncode, r.stdout.strip()[-200:])
    print(f"checked {n} width strategies: {agree} agree (end boards in FAMILY, `width check` OK)")


if __name__ == "__main__":
    main()
