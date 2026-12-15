"""Generate the baseline checker-throughput files for one move of G.play and Fast.play.

Usage: python3 -I gen_base.py TRACE OUTDIR N
TRACE is the output of search-c/model_trace.c. Writes, for the first N moves of the trace:
  base_nop_N.bend   walk the case list, read nothing (literal cost)
  base_eq_N.bend    compare each expected board with itself (equality cost)
  base_g_N.bend     G.play each move and compare with the expected board
  base_fast_N.bend  Fast.play each move and compare with the expected board
Each file is one law `{all(cases, True{}) == True{} : Bool}` closed by `{==}`.
"""
import os
import sys

KINDS = "IJLOSTZ"
BIT = {"O": 1, "I": 2, "S": 4, "Z": 8, "T": 16, "L": 32, "J": 64}
ROT = {  # FamilyStream.choice: rank of the sorted distinct masks -> Game rotation
    ("T", 0): "R180", ("T", 1): "R0", ("T", 2): "R270", ("T", 3): "R90",
    ("J", 1): "R180", ("J", 2): "R90", ("J", 3): "R270",
    ("L", 1): "R180", ("L", 2): "R90", ("L", 3): "R270",
    ("I", 1): "R90", ("S", 1): "R90", ("Z", 1): "R90",
}


def rot(kind, rank):
    return ROT.get((kind, rank), "R0" if rank == 0 else None)


def moves(path):
    for line in open(path):
        p = line.split()
        if p[0] != "M":
            continue
        k, rank, col, s = int(p[1]), int(p[2]), int(p[3]), int(p[4])
        kind = KINDS[k]
        mask = sum(BIT[KINDS[i]] for i in range(7) if s >> i & 1)
        yield dict(kind=kind, rot=rot(kind, rank), col=col, mask=mask & ~BIT[kind],
                   parent=list(map(int, p[5:15])), child=list(map(int, p[15:25])),
                   lines=int(p[25]), flag=p[26])


def mix(h, x):
    return ((h ^ x) * 16777619) & 0xFFFFFFFF


def bucket(ws):
    h = 2166136261
    for w in ws:
        h = mix(h, w)
    h = mix(mix(h, 0), 0)
    return h ^ (h >> 16)


def gboard(ws):
    return "G.Board{" + ", ".join(str(w) for w in ws) + "}"


HEAD = """import Base
import {proj}/Tetris/Game.bend as G
import {proj}/Tetris/FastPlay.bend as Fast
import {proj}/Tetris/FamilyStream.bend as R

type Case is Data:
  Case{{turn: G.Turn, rot: G.Rotation, col: Nat, want: G.Board, also: G.Board, hash: U32}}

def same(a: G.Board, b: G.Board) -> Bool:
  match a b:
    case G.Board{{a0, a1, a2, a3, a4, a5, a6, a7, a8, a9}} G.Board{{b0, b1, b2, b3, b4, b5, b6, b7, b8, b9}}:
      Bool.and(U32.is_eq(a0, b0), Bool.and(U32.is_eq(a1, b1), Bool.and(U32.is_eq(a2, b2), Bool.and(U32.is_eq(a3, b3),
      Bool.and(U32.is_eq(a4, b4), Bool.and(U32.is_eq(a5, b5), Bool.and(U32.is_eq(a6, b6), Bool.and(U32.is_eq(a7, b7),
      Bool.and(U32.is_eq(a8, b8), U32.is_eq(a9, b9))))))))))

def ok(o: G.Outcome, want: G.Board) -> Bool:
  match o:
    case G.Played{{G.State{{b, r}}, n}}: same(b, want)
    case _: False{{}}

def all(cs: List<Case>, acc: Bool) -> Bool:
  match cs acc:
    case Nil{{}} a: a
    case Con{{c, rest}} False{{}}: False{{}}
    case Con{{Case{{t, r, x, w, v, h}}, rest}} True{{}}: all(rest, {test})

def cases() -> List<Case>:
  [
"""

TESTS = {
    "nop": "True{}",
    "eq": "same(w, v)",
    "g": "ok(G.play(t, r, x), w)",
    "fast": "ok(Fast.play(t, r, x), w)",
    "hash": "U32.is_eq(R.bucket(G.State{w, 0}), h)",
}


def main():
    trace, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    proj = os.path.relpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), out)
    ms = list(moves(trace))[:n]
    rows = []
    for m in ms:
        turn = f"G.Turn{{{gboard(m['parent'])}, {m['mask']}, G.{m['kind']}{{}}}}"
        rows.append(f"    Case{{{turn}, G.{m['rot']}{{}}, {m['col']}n, {gboard(m['child'])}, {gboard(m['child'])}, {bucket(m['child'])}}}")
    body = ",\n".join(rows) + "\n  ]\n\n"
    for name, test in TESTS.items():
        text = HEAD.format(proj=proj, test=test) + body
        text += f"law run_{name}:\n  {{all(cases(), True{{}}) == True{{}} : Bool}}\ndef run_{name}():\n  {{==}}\n"
        with open(os.path.join(out, f"base_{name}_{len(ms)}.bend"), "w") as f:
            f.write(text)
    print(len(ms))


main()
