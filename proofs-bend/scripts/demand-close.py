#!/usr/bin/env python3
"""Root-directed closure of a listed set of boards, on top of `bandclose close`.

Question answered: is ROOT in a closed subset of the listed boards (every bag from a board
of the subset can be forced, at any width, onto a board of the subset or a mirror image)?

`bandclose close` decides every board of the set, round after round, before it answers.
This driver decides only the boards the answer depends on:

  dead    the exact search found no strategy into the set minus the dead boards. Such a
          board is in no closed subset, and stays dead when more boards die.
  ok      a strategy was found, and its end boards are kept. It stays valid while none of
          its end boards is dead; otherwise the board is searched again.

Starting at ROOT it follows the end boards of valid strategies, searches every board met
that has no valid strategy (against the set minus the dead boards), and repeats. It ends
with one of

  CLOSED    every board reachable from ROOT has a valid strategy: these boards are a
            closed family, written to DIR/family.txt (check it with `bandclose verify`);
  ROOT_OUT  ROOT is dead: it lies in no closed subset of the set. A search cut by the
            per-board limit counts as dead, so the answer is exact only when the line
            reports zero cut boards;
  CUT       the wall limit; rerun the same command to resume from DIR/state.txt.

usage: demand-close.py BIN MEMBERS DIR WALL_SECONDS [-x CUT_SECONDS] [-p PART ...] [-r "c0 .. c9"]
                       [-R all|sweep] [-a 1]
  BIN      path of the bandclose binary
  MEMBERS  the set, one board a line (ten column words); mirror images are implied
  DIR      state directory
  -p PART  on a fresh DIR, import the decisions of a `round_1.part` made by `close`
           against the same set (a `drop` there is dead here; an `ok` keeps its ends)
  -r       the root board (default: the empty board)
  -R all   every board of the set as a root in turn, lowest cell count first, sharing the
           dead boards. Stops at the first CLOSED; ends with `ALL_OUT` when every root is
           dead, which says the set has no closed subset at all (exact with -a 1 up to the
           cut boards, which it lists as never decided)
  -R sweep no root: search every live board that has no valid strategy, slice after slice,
           until none is left. Ends with `SWEEP_CLOSED boards=N assumed=K` (the live boards
           are the largest closed subset, written to DIR/family.txt; real only when K is 0)
           or `ALL_OUT` (no closed subset; exact with -a 1 up to the cut boards)
  -a 1     a cut board counts as alive for good instead of dead: it stays a target and is
           never searched again. ROOT_OUT is then exact whatever was cut; CLOSED is a real
           family only when it reports zero assumed boards. Use a fresh DIR: a DIR made
           without -a holds deaths that depend on cut boards being dead.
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


def read_decisions(path):
    """Lines `board | ok n n | e1; e2` / `board | drop |` / `board | cut |`, later lines win."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            p = [x.strip() for x in line.rstrip("\n").split("|")]
            if len(p) < 2 or not p[1]:
                continue
            word = p[1].split()[0]
            if word == "ok" and len(p) > 2:
                out[key(p[0])] = tuple(sorted({key(e) for e in p[2].split(";") if e.strip()}))
            elif word in ("drop", "cut"):
                out[key(p[0])] = word
    return out


def write_decisions(f, decisions):
    for b, v in decisions.items():
        if isinstance(v, str):
            f.write(f"{show(b)} | {v} |\n")
        else:
            f.write(f"{show(b)} | ok {len(v)} {len(v)} | " + "; ".join(show(e) for e in v) + "\n")


def cells(b):
    return sum(bin(x).count("1") for x in b)


def main():
    a = sys.argv[1:]
    if len(a) < 4:
        sys.exit(__doc__)
    binary, members_path, d = a[0], a[1], a[2]
    wall = float(a[3])
    cut, parts, root, assume, every = "30", [], key("0 0 0 0 0 0 0 0 0 0"), False, False
    sweep = False
    i = 4
    while i < len(a):
        if a[i] == "-x":
            cut = a[i + 1]
        elif a[i] == "-p":
            parts.append(a[i + 1])
        elif a[i] == "-r":
            root = key(a[i + 1])
        elif a[i] == "-R":
            every = a[i + 1] == "all"
            sweep = a[i + 1] == "sweep"
        elif a[i] == "-a":
            assume = a[i + 1] == "1"
        else:
            sys.exit(__doc__)
        i += 2
    t0 = time.time()
    os.makedirs(d, exist_ok=True)
    with open(members_path) as f:
        members = sorted({key(line) for line in f if line.strip()})
    member_set = set(members)
    if root not in member_set:
        sys.exit("the root is not in the set")
    state_path = os.path.join(d, "state.txt")
    empty_collect = os.path.join(d, "no-collect.txt")
    open(empty_collect, "w").close()
    if not os.path.exists(state_path):
        seed = {}
        for p in parts:
            seed.update({b: v for b, v in read_decisions(p).items() if b in member_set})
        with open(state_path, "w") as f:
            write_decisions(f, seed)
    state = read_decisions(state_path)
    roots = sorted(members, key=lambda b: (cells(b), b)) if every else [root]
    it, searched_total, idle, roots_out = 0, 0, 0, 0
    while sweep:
        it += 1
        alive_cut = {b for b, v in state.items() if v == "cut"} if assume else set()
        dead = {b for b, v in state.items() if isinstance(v, str)} - alive_cut
        live = [b for b in members if b not in dead]
        wanted = [b for b in live if b not in alive_cut
                  and (state.get(b) is None or any(e in dead for e in state[b]))]
        real = [b for b in live if b not in alive_cut]
        head = (f"sweep {it}: live {len(live)} (cut, counted alive {len(alive_cut)}), dead {len(dead)}, "
                f"to search {len(wanted)}, searched so far {searched_total} ({time.time() - t0:.0f} s)")
        print(head, flush=True)
        if not real:
            print(f"ALL_OUT dead={len(dead)} never decided (cut)={len(alive_cut)}", flush=True)
            return 0
        if not wanted:
            out = os.path.join(d, "family.txt")
            with open(out + ".tmp", "w") as f:
                write_decisions(f, {b: state[b] for b in real})
            os.replace(out + ".tmp", out)
            print(f"SWEEP_CLOSED boards={len(real)} assumed={len(alive_cut)} family={out}", flush=True)
            return 0
        left = wall - (time.time() - t0)
        if left < 90:
            print("CUT by the wall limit (rerun to resume)", flush=True)
            return 3
        sdir = os.path.join(d, "slice")
        part = os.path.join(sdir, "round_1.part")
        os.makedirs(sdir, exist_ok=True)
        open(part, "w").close()
        order = os.path.join(d, "order.txt")
        first = set(wanted)
        with open(order, "w") as f:
            for b in wanted:
                f.write(show(b) + "\n")
            for b in live:
                if b not in first:
                    f.write(show(b) + "\n")
        slice_s = int(min(left - 30, 1800, max(60, 0.7 * len(wanted) + 8)))
        cmd = [binary, "close", "-i", empty_collect, "-A", order, "-d", sdir, "-t", "4", "-s", str(slice_s),
               "-x", cut, "-L", "0", "-C", "200", "-H", "20", "-K", "200"]
        closed = os.path.join(sdir, "closed.txt")
        for name in os.listdir(sdir):
            if name != "round_1.part":
                os.remove(os.path.join(sdir, name))
        with open(os.path.join(d, "slices.log"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=log).returncode
        if rc == 0 and os.path.exists(closed):
            # the slice had time for the whole closure of the live set: every live board was
            # searched again, the cut ones included, round after round, to a fixed point
            with open(closed) as f:
                left_n = sum(1 for line in f if line.strip())
            cuts = 0
            with open(os.path.join(d, "slices.log")) as f:
                for line in f:
                    w = line.replace(",", " ").split()
                    if "searched" in w and w[-1] == "cut":
                        cuts += int(w[-2])
            if left_n == 0 and cuts == 0:
                print(f"ALL_OUT exact: the last slice searched all {len(live)} live boards, the cut ones "
                      f"included, with no cut, and none is left", flush=True)
            else:
                print(f"SWEEP_CLOSED boards={left_n} assumed=0 cut_in_last_slice={cuts} family={closed}", flush=True)
            return 0
        if rc not in (0, 3) or os.path.exists(os.path.join(sdir, "round_1.txt")):
            print(f"bandclose ended a slice unexpectedly (rc={rc})", flush=True)
            return 2
        new = {b: v for b, v in read_decisions(part).items() if b in first}
        searched_total += len(new)
        idle = 0 if new else idle + 1
        if idle >= 3:
            print("stuck: three slices decided none of the wanted boards", flush=True)
            return 2
        state.update(new)
        with open(state_path, "a") as f:
            write_decisions(f, new)
    for root in roots:
        while True:
            it += 1
            ncut = sum(1 for v in state.values() if v == "cut")
            alive_cut = {b for b, v in state.items() if v == "cut"} if assume else set()
            dead = {b for b, v in state.items() if isinstance(v, str)} - alive_cut
            if root in alive_cut:
                break
            # follow valid strategies from the root; collect the boards that need a search
            seen, todo, wanted = {root}, [root], []
            root_dead = root in dead
            while todo and not root_dead:
                b = todo.pop()
                if b in alive_cut:
                    continue
                v = state.get(b)
                if v is None or isinstance(v, str) or any(e in dead for e in v):
                    if b not in dead:
                        wanted.append(b)
                    continue
                for e in v:
                    if e not in seen:
                        seen.add(e)
                        todo.append(e)
            head = (f"iter {it}: roots out {roots_out}, dead {len(dead)} (cut {ncut}), reached {len(seen)}, "
                    f"to search {len(wanted)}, searched so far {searched_total} ({time.time() - t0:.0f} s)")
            if root_dead:
                roots_out += 1
                if not every:
                    print(head, flush=True)
                    exact = "exact" if ncut == 0 or assume else f"not exact: {ncut} cut boards count as dead"
                    if assume:
                        exact += f": {ncut} cut boards count as alive"
                    print(f"ROOT_OUT dead={len(dead)} ({exact})", flush=True)
                    return 0
                break
            if not wanted:
                out = os.path.join(d, "family.txt")
                with open(out + ".tmp", "w") as f:
                    write_decisions(f, {b: state[b] for b in sorted(seen)})
                os.replace(out + ".tmp", out)
                print(head, flush=True)
                print(f"CLOSED root={show(root)} boards={len(seen)} assumed={len(seen & alive_cut)} family={out}",
                      flush=True)
                return 0
            if it % 100 == 1:
                print(head, flush=True)
            left = wall - (time.time() - t0)
            if left < 60:
                print(head, flush=True)
                print("CUT by the wall limit (rerun to resume)", flush=True)
                return 3
            # one slice: the wanted boards first, then the rest of the live set as targets
            sdir = os.path.join(d, "slice")
            part = os.path.join(sdir, "round_1.part")
            os.makedirs(sdir, exist_ok=True)
            open(part, "w").close()
            order = os.path.join(d, "order.txt")
            # after them, the undecided end boards of other valid strategies: a slice has time
            # left over, and these are the boards most likely to be wanted later
            likely = sorted({e for v in state.values() if not isinstance(v, str) and not any(x in dead for x in v)
                             for e in v if e not in state} - set(wanted))
            wanted_then_likely = wanted + likely
            first = set(wanted_then_likely)
            with open(order, "w") as f:
                for b in wanted_then_likely:
                    f.write(show(b) + "\n")
                for b in members:
                    if b not in dead and b not in first:
                        f.write(show(b) + "\n")
            slice_s = int(min(left - 20, max(12, 0.7 * len(wanted) + 8)))
            cmd = [binary, "close", "-i", empty_collect, "-A", order, "-d", sdir, "-t", "4", "-s", str(slice_s),
                   "-x", cut, "-L", "0", "-C", "200", "-H", "20", "-K", "200"]
            with open(os.path.join(d, "slices.log"), "w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=log).returncode
            if rc not in (0, 3) or os.path.exists(os.path.join(sdir, "round_1.txt")):
                print(f"{head}\nbandclose ended a slice unexpectedly (rc={rc})", flush=True)
                return 2
            new = read_decisions(part)
            got = sum(1 for b in wanted if b in new)
            searched_total += len(new)
            idle = 0 if got else idle + 1
            if idle >= 3:
                print(f"{head}\nstuck: three slices decided none of the wanted boards", flush=True)
                return 2
            state.update(new)
            with open(state_path, "a") as f:
                write_decisions(f, new)
    ncut = sum(1 for v in state.values() if v == "cut")
    dead = sum(1 for v in state.values() if v == "drop")
    print(f"ALL_OUT roots={len(roots)} dead={dead} never decided (cut)={ncut} ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
