"""Synthetic shard files for measuring tools/bend-cache at scale.

Usage: python3 -I gen.py OUTDIR NPARTS STEPS [JOIN_N ...]

Writes OUTDIR/Shared.bend (a checker function f), OUTDIR/PartK.bend for
K = 1..NPARTS, each one law `{f(lit_K) == True{} : Bool}` closed by `{==}`
(lit_K = STEPS + K loop steps, about 22 us a step in the checker), and
OUTDIR/JoinN.bend for each JOIN_N: it imports Part1..PartN and proves the
conjunction of their laws by pairing them, so its own check is cheap and
every cost of a Join run is reading, elaboration and the cache's decisions.

Environment: SHARED_LIT=FILE.bend appends FILE's text to Shared.bend (a
large literal; FILE must define it and not import anything else).
QUERIES=FILE (with SHARED_LIT from lit.py): part K also asks
S.mem(board_K, S.set()) for the K-th member board listed in FILE.
PART_DATA=DIR: part K also holds `def data_K() -> PC.Hint`, the form-2 hint
literals of DIR/PlanCheckBench_f2_<8(K-1)>_8.bend (plan-bench output; the
data is type-checked in the part run and only loaded by the Join), and
imports DIR/PlanCheck.bend.
BATCH=B also writes BatchJ.bend importing parts (J-1)*B+1 .. J*B, so one
process checks (and caches) B parts.
"""
import os
import sys


def nat_expr(n):
    """A Nat term without literals past 256n (larger ones go through U32)."""
    if n <= 256:
        return f"{n}n"
    q, r = divmod(n, 100)
    base = f"Nat.mul({nat_expr(q)}, 100n)"
    return base if r == 0 else f"Nat.add({base}, {r}n)"


SHARED = """import Base

def step(+x: Nat) -> Nat:
  Nat.sub(Nat.add(x, 7n), Nat.min(x, 9n))

# Matching on x forces it each iteration, so no thunk chain builds up.
def loop(n: Nat, +x: Nat) -> Nat:
  match n x:
    case 0n _: x
    case 1n+p 0n: loop(p, step(0n))
    case 1n+p 1n+q: loop(p, step(1n+q))

# True for every n >= 1 (the walk 3, 7, 7, ...), False for n = 0.
def f(n: Nat) -> Bool:
  Nat.is_eq(loop(n, 3n), 7n)
"""


QUERIES = None


def claim(k, steps):
    test = f"S.f({nat_expr(steps + k)})"
    if QUERIES:
        q = "[" + ", ".join(f"{h}n" for h in QUERIES[(k - 1) % len(QUERIES)]) + "]"
        test = f"Bool.and({test}, S.mem({q}, S.set()))"
    return f"{{{test} == True{{}} : Bool}}"


def part_data(k, out):
    """The hint literals of eight boards, as one list of hints."""
    d = os.environ["PART_DATA"]
    src = open(os.path.join(d, f"PlanCheckBench_f2_{8 * (k - 1)}_8.bend")).read()
    hints = []
    for chunk in src.split("PC.check(")[1:]:
        i = chunk.index("PC.Stream{")
        depth, j = 0, i + len("PC.Stream")
        while True:
            depth += {"{": 1, "}": -1}.get(chunk[j], 0)
            j += 1
            if depth == 0:
                break
        hints.append(chunk[i:j])
    rel = os.path.relpath(d, out)
    game = os.path.relpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Tetris", "Game.bend"), out)
    return (f"import {game} as G\nimport {rel}/PlanCheck.bend as PC\n",
            f"\ndef data_{k}() -> +List<PC.Hint>:\n  [" + ",\n   ".join(hints) + "]\n")


def part(k, steps, out="."):
    imp, data = part_data(k, out) if os.environ.get("PART_DATA") else ("", "")
    return f"""import Base
import ./Shared.bend as S
{imp}{data}
law part_{k}:
  {claim(k, steps)}
def part_{k}():
  {{==}}
"""


def join(n, steps):
    imports = "".join(f"import ./Part{k}.bend as P{k}\n" for k in range(1, n + 1))
    claims = [claim(k, steps) for k in range(1, n + 1)]
    proofs = [f"P{k}.part_{k}()" for k in range(1, n + 1)]
    # A balanced tree of pairs: a right-nested conjunction of 5,000 claims
    # overflows the checker's stack.
    def tree(lo, hi):
        if hi - lo == 1:
            return claims[lo], proofs[lo]
        mid = (lo + hi) // 2
        (a, p), (b, q) = tree(lo, mid), tree(mid, hi)
        return f"({a} & {b})", f"({p}, {q})"
    ty, tm = tree(0, n)
    return f"""import Base
import ./Shared.bend as S
{imports}
law join_{n}:
  {ty}
def join_{n}():
  {tm}
"""


def main():
    out, nparts, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    joins = [int(x) for x in sys.argv[4:]]
    global QUERIES
    if os.environ.get("QUERIES"):
        QUERIES = [line.split() for line in open(os.environ["QUERIES"])]
    os.makedirs(out, exist_ok=True)
    shared = SHARED
    lit = os.environ.get("SHARED_LIT")
    if lit:
        shared += "\n" + open(lit).read()
    with open(os.path.join(out, "Shared.bend"), "w") as fh:
        fh.write(shared)
    for k in range(1, nparts + 1):
        with open(os.path.join(out, f"Part{k}.bend"), "w") as fh:
            fh.write(part(k, steps, out))
        # A def is cached under "<path from the root file's directory>:<name>"
        # when imported and under "<name>" in the root file itself, so a part
        # is checked through a root beside the Join, which imports it the same way.
        with open(os.path.join(out, f"Check{k}.bend"), "w") as fh:
            fh.write(f"import Base\nimport ./Part{k}.bend as P{k}\n")
    b = int(os.environ.get("BATCH", "0"))
    for j in range(1, (nparts + b - 1) // b + 1) if b else []:
        with open(os.path.join(out, f"Batch{j}.bend"), "w") as fh:
            fh.write("import Base\n" + "".join(f"import ./Part{k}.bend as P{k}\n"
                                             for k in range((j - 1) * b + 1, min(j * b, nparts) + 1)))
    for n in joins:
        with open(os.path.join(out, f"Join{n}.bend"), "w") as fh:
            fh.write(join(n, steps))
    print(out, nparts, "parts", "joins", joins)


if __name__ == "__main__":
    main()
