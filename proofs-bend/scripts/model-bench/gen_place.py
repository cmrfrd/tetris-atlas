"""Checker-throughput files for one move of the cheap model (Tetris/Model.bend).

Usage: python3 -I gen_place.py TRACE OUTDIR N
For the first N moves of a model_trace.c trace, writes
  place_nop_N.bend   walk the case list only (literal cost)
  place_eq_N.bend    compare each expected model board with its copy
  place_play_N.bend  M.play each move and compare with the expected board
Each is one law `{all(cases_k(), ...) == True{} : Bool}` over chunks of 1000 cases, closed by `{==}`.
"""
import os
import sys

KINDS = "IJLOSTZ"
ROT = {
    ("T", 0): "R180", ("T", 1): "R0", ("T", 2): "R270", ("T", 3): "R90",
    ("J", 1): "R180", ("J", 2): "R90", ("J", 3): "R270",
    ("L", 1): "R180", ("L", 2): "R90", ("L", 3): "R270",
    ("I", 1): "R90", ("S", 1): "R90", ("Z", 1): "R90",
}


def rot(kind, rank):
    return ROT.get((kind, rank), "R0" if rank == 0 else None)


def mcol(w):
    h = w.bit_length()
    holes = [r for r in range(h - 1, -1, -1) if not w >> r & 1]
    return "M.Col{" + f"{h}n, [" + ", ".join(f"{r}n" for r in holes) + "]}"


def mrows(ws):
    top = max(w.bit_length() for w in ws)
    return "[" + ", ".join(f"{sum(1 for w in ws if not w >> r & 1)}n" for r in range(top)) + "]"


def mboard(ws):
    return "M.Board{" + ", ".join(mcol(w) for w in ws) + ", " + mrows(ws) + "}"


def moves(path):
    for line in open(path):
        p = line.split()
        if p[0] == "M":
            yield KINDS[int(p[1])], int(p[2]), int(p[3]), list(map(int, p[5:15])), list(map(int, p[15:25]))


HEAD = """import Base
import {proj}/Tetris/Game.bend as G
import {proj}/Tetris/Model.bend as M

type Case is Data:
  Case{{board: M.Board, piece: G.Piece, rot: G.Rotation, col: Nat, want: M.Board, also: M.Board}}

def ok(o: M.Out, want: M.Board) -> Bool:
  match o:
    case M.MOk{{b, n}}: M.same(b, want)
    case _: False{{}}

def all(cs: List<Case>, acc: Bool) -> Bool:
  match cs acc:
    case Nil{{}} a: a
    case Con{{c, rest}} False{{}}: False{{}}
    case Con{{Case{{b, p, r, x, w, v}}, rest}} True{{}}: all(rest, {test})

"""

TESTS = {"nop": "True{}", "eq": "M.same(w, v)", "play": "ok(M.play(b, p, r, x), w)"}


def main():
    trace, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    proj = os.path.relpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), out)
    ms = list(moves(trace))[:n]
    rows = [f"    Case{{{mboard(b)}, G.{k}{{}}, G.{rot(k, r)}{{}}, {x}n, {mboard(c)}, {mboard(c)}}}"
            for k, r, x, b, c in ms]
    chunks = [rows[i:i + 1000] for i in range(0, len(rows), 1000)]
    body = "".join(f"def cases{i}() -> List<Case>:\n  [\n" + ",\n".join(c) + "\n  ]\n\n" for i, c in enumerate(chunks))
    run = "True{}"
    for i in range(len(chunks)):
        run = f"all(cases{i}(), {run})"
    for name, test in TESTS.items():
        text = HEAD.format(proj=proj, test=test) + body
        text += f"law run_{name}:\n  {{{run} == True{{}} : Bool}}\ndef run_{name}():\n  {{==}}\n"
        with open(os.path.join(out, f"place_{name}_{len(ms)}.bend"), "w") as f:
            f.write(text)
    print(len(ms))


main()
