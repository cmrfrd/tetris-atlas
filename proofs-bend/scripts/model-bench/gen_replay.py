"""Write a checker-throughput file replaying whole records with Tetris/ModelReplay.bend.

Usage: python3 -I gen_replay.py TRACE OUT.bend FIRST COUNT [MODULE]
TRACE is a search-c/model_trace.c trace. Records FIRST .. FIRST+COUNT-1 become
one law each, `{MR.wins(root, steps, fam()) == True{} : Bool}` closed by `{==}`;
fam() holds every end board of those records. MODULE (default ModelReplay)
names the replay module under Tetris/. Prints moves, positions, hits, ends.
"""
import os
import sys

PROJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def records(path):
    rec = None
    for line in open(path):
        p = line.split()
        if p[0] == "R":
            if rec:
                yield rec
            rec = (list(map(int, p[1:11])), [])
        else:
            rec[1].append((int(p[1]), int(p[2]), int(p[3]), int(p[4]), tuple(map(int, p[15:25])), p[26]))
    if rec:
        yield rec


def mcol(w):
    h = w.bit_length()
    holes = [r for r in range(h - 1, -1, -1) if not w >> r & 1]
    return "M.Col{" + f"{h}n, [" + ", ".join(f"{r}n" for r in holes) + "]}"


def mrows(ws):
    top = max(w.bit_length() for w in ws)
    return "[" + ", ".join(f"{sum(1 for w in ws if not w >> r & 1)}n" for r in range(top)) + "]"


def mboard(ws):
    return "M.Board{" + ", ".join(mcol(w) for w in ws) + ", " + mrows(ws) + "}"


def steps(moves):
    """Memo slots: buckets per bag, newest first; a Go position enters after its subtree."""
    memo, out, stack = {}, [], [[None, 127, 7]]
    for k, rank, col, s, child, flag in moves:
        s2 = s & ~(1 << k)
        # close every open position whose subtree has ended: its last kind was played
        while stack[-1][2] == 0:
            b, m, _ = stack.pop()
            memo.setdefault(m, []).insert(0, b)
        assert stack[-1][1] == s
        stack[-1][2] -= 1
        if flag == "N":
            out.append(f"MR.Go{{{rank}n, {col}n}}")
            stack.append([child, s2, bin(s2).count("1")])
        elif flag == "H":
            slot = memo[s2].index(child)
            out.append(f"MR.Hit{{{rank}n, {col}n, {slot}n}}")
        else:
            out.append(f"MR.End{{{rank}n, {col}n}}")
    return out


def fam_text(ends):
    def build(prefix):
        if len(prefix) == 10:
            return "MR.In{}"
        kids = [build(prefix + (h,)) if any(e[:len(prefix) + 1] == prefix + (h,) for e in ends) else "MR.Out{}"
                for h in range(7)]
        return "MR.F7{" + ", ".join(kids) + "}"
    return build(())


def main():
    trace, out, first, count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    module = sys.argv[5] if len(sys.argv) > 5 else "ModelReplay"
    proj = os.path.relpath(PROJ, os.path.dirname(os.path.abspath(out)))
    recs = list(records(trace))[first:first + count]
    ends, laws, stats = set(), [], [0, 0, 0, 0]
    for n, (root, moves) in enumerate(recs):
        for k, rank, col, s, child, flag in moves:
            stats[0] += 1
            stats[1] += flag == "N"
            stats[2] += flag == "H"
            stats[3] += flag == "T"
            if flag == "T":
                ends.add(tuple(w.bit_length() for w in child))
        st = steps(moves)
        chunks = [st[i:i + 1000] for i in range(0, len(st), 1000)]
        defs = "".join(f"def steps{n}_{i}() -> +List<MR.Step>:\n  [" + ", ".join(c) + "]\n\n" for i, c in enumerate(chunks))
        cat = "[]"
        for i in reversed(range(len(chunks))):
            cat = f"List.append(&2, MR.Step, steps{n}_{i}(), {cat})" if cat != "[]" else f"steps{n}_{i}()"
        laws.append(defs + f"law record{n}:\n  {{MR.wins({mboard(root)}, {cat}, fam()) == True{{}} : Bool}}\n"
                    f"def record{n}():\n  {{==}}\n\n")
    text = (f"import Base\nimport {proj}/Tetris/Model.bend as M\nimport {proj}/Tetris/{module}.bend as MR\n\n"
            f"def fam() -> MR.Fam:\n  {fam_text(sorted(ends))}\n\n" + "".join(laws))
    with open(out, "w") as f:
        f.write(text)
    print(f"records={len(recs)} moves={stats[0]} positions={stats[1] + len(recs)} hits={stats[2]} ends={stats[3]}")


main()
