#!/usr/bin/env python3
"""Demand-driven first round of `bandclose close`.

`bandclose close` decides every board of a set in file order before it can say anything.
This driver reorders the work: it decides first the boards that the still-standing boards
end on, and repeats until none of those is undecided.

The standing set A is the largest set of boards decided `ok` whose recorded end boards are
all in A or undecided. When no end board of A is undecided, A is closed by the recorded
strategies (every bag from a board of A can be forced onto a board of A or a mirror
image). Check the result with `bandclose verify`. An empty A proves nothing about the
largest closed subset: a dropped strategy may have a replacement, which only the full
rounds of `bandclose close` look for.

Every decision is the same exact search against the whole set that `bandclose close`
runs in round 1, written to the same DIR/round_1.part, so the full run can resume from
the same directory afterwards with its original command.

usage: demand-close.py BIN COLLECT EXTRA DIR WALL_SECONDS [CUT_SECONDS]
  BIN      path of the bandclose binary
  COLLECT  the collect file given to `close -i`
  EXTRA    the board list given to `close -A`
  DIR      the close directory (holds round_1.part; no finished round)
"""
import os
import subprocess
import sys
import time


def key(text):
    t = tuple(int(x) for x in text.split())
    return min(t, t[::-1])


def show(k):
    return " ".join(str(x) for x in k)


def load_part(path):
    status, ends = {}, {}
    if not os.path.exists(path):
        return status, ends
    with open(path) as f:
        for line in f:
            p = [x.strip() for x in line.rstrip("\n").split("|")]
            if len(p) < 2 or not p[1]:
                continue
            b, word = key(p[0]), p[1].split()[0]
            status[b] = word
            if word == "ok":
                ends[b] = sorted({key(e) for e in p[2].split(";") if e.strip()})
    return status, ends


def standing(status, ends):
    gone = {b for b, w in status.items() if w != "ok"}
    alive = set(ends)
    while True:
        bad = {b for b in alive if any(e in gone for e in ends[b])}
        if not bad:
            return alive
        alive -= bad
        gone |= bad


def cone(start, ends, alive):
    seen, todo = {start}, [start]
    while todo:
        b = todo.pop()
        if b in alive:
            for e in ends[b]:
                if e not in seen:
                    seen.add(e)
                    todo.append(e)
    return seen


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    binary, collect, extra, d = sys.argv[1:5]
    wall = float(sys.argv[5])
    cut = sys.argv[6] if len(sys.argv) > 6 else "30"
    t0 = time.time()
    part = os.path.join(d, "round_1.part")
    if os.path.exists(os.path.join(d, "round_1.txt")):
        sys.exit("round 1 is finished in this directory; nothing to reorder")
    with open(extra) as f:
        boards = [line.strip() for line in f if line.strip()]
    empty = key("0 0 0 0 0 0 0 0 0 0")
    it = 0
    while True:
        it += 1
        status, ends = load_part(part)
        alive = standing(status, ends)
        need = {e for b in alive for e in ends[b] if e not in status}
        root = cone(empty, ends, alive)
        first = {e for e in root if e not in status}
        print(
            f"iter {it}: decided {len(status)}, standing {len(alive)}, undecided ends {len(need)}, "
            f"empty board standing {empty in alive}, cone of empty {len(root)} with {len(first)} undecided "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )
        if not need:
            out = os.path.join(d, "demand_closed.txt")
            with open(out + ".tmp", "w") as f:
                for b in sorted(alive):
                    f.write(f"{show(b)} | ok {len(ends[b])} {len(ends[b])} | " + "; ".join(show(e) for e in ends[b]) + "\n")
            os.replace(out + ".tmp", out)
            print(f"done: standing set of {len(alive)} boards has no undecided end; written to {out}", flush=True)
            return 0
        left = wall - (time.time() - t0)
        if left < 90:
            print("CUT by the wall limit (rerun to resume)", flush=True)
            return 3
        order = os.path.join(d, "demand_order.txt")
        with open(order + ".tmp", "w") as f:
            done = set()
            for group in (first, need):
                for b in sorted(group):
                    if b not in done:
                        done.add(b)
                        f.write(show(b) + "\n")
            for text in boards:
                if key(text) not in done:
                    f.write(text + "\n")
        os.replace(order + ".tmp", order)
        # four threads decide about two boards a second; overshoot only does later work early
        slice_s = int(min(left - 30, max(60, 0.8 * len(need) + 45)))
        cmd = [binary, "close", "-i", collect, "-A", order, "-d", d, "-t", "4", "-s", str(slice_s), "-x", cut,
               "-L", "0", "-C", "200", "-H", "20", "-K", "200"]
        with open(os.path.join(d, "demand_slices.log"), "a") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=log).returncode
        if rc not in (0, 3):
            print(f"bandclose failed with rc={rc}", flush=True)
            return 2
        if os.path.exists(os.path.join(d, "round_1.txt")):
            print("round 1 finished inside a slice; continue with bandclose close", flush=True)
            return 0


if __name__ == "__main__":
    sys.exit(main())
