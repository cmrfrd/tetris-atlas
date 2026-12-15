"""Write the input of Examples/RunModelCheck.bend from model_trace.c traces.

Usage: python3 -I gen_xcheck.py OUT SEED TRACE...
Every move line of each TRACE becomes one checked line (its recorded child and
line count are compared too). Each distinct parent board also yields two
extra lines with lines = 99 (no recorded move): the board lifted so that
its top reaches row 17..20, with one hole in each lifted row, and a random
board of up to 20 rows without a full row. These reach the loss rule and
dense holes, which the strategy positions do not.
"""
import random
import sys

FULL = (1 << 10) - 1


def lift(words, rng):
    top = max(w.bit_length() for w in words)
    k = max(0, rng.randint(17, 20) - top)
    out = [w << k for w in words]
    for r in range(k):
        hole = rng.randrange(10)
        for c in range(10):
            if c != hole:
                out[c] |= 1 << r
    return out


def noise(rng):
    rows = rng.randint(1, 20)
    p = rng.random()
    out = [0] * 10
    for r in range(rows):
        cells = [c for c in range(10) if rng.random() < p]
        if len(cells) == 10:
            cells.pop(rng.randrange(10))
        for c in cells:
            out[c] |= 1 << r
    return out


def main():
    out, seed, traces = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    rng = random.Random(seed)
    seen = set()
    n = 0
    with open(out, "w") as f:
        for path in traces:
            for line in open(path):
                p = line.split()
                if p[0] != "M":
                    continue
                f.write(" ".join(p[1:4] + p[5:26]) + "\n")
                n += 1
                parent = tuple(map(int, p[5:15]))
                if parent in seen:
                    continue
                seen.add(parent)
                for b in (lift(list(parent), rng), noise(rng)):
                    f.write(" ".join(["0", "0", "0"] + [str(w) for w in b] + ["0"] * 10 + ["99"]) + "\n")
                    n += 1
    print(n, len(seen))


main()
