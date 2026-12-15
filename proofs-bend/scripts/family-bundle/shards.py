#!/usr/bin/env python3
"""Emit a two-start Bend example and the conditional assembly for the full frozen family."""
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[1]
bag = SimpleNamespace(**runpy.run_path(str(SCRIPTS / "gen-family-opening.py")))
# A landing of the actual opening. Its representative in the path diagram is its mirror.
START = (0, 3, 7, 7, 7, 1, 7, 1, 1, 1)
STREAM = "007.bin"


def main(source, directory):
    if START not in bag.emit_opening(source, directory):
        raise ValueError("the later start must be an opening landing")
    _, moves = bag.find_record(source / "streams" / STREAM, START)
    table, order, ends = bag.read_strategy(moves, START)
    bag.check_ends(table, ends, START)
    out = bag.proof.Out(str(directory), "Pair")
    state = bag.literal(START, 0)
    conclusion = f"def later() -> Cache.Won(~Reps.family(~Atlas.accepts), 7n, {state}):\n"
    bag.emit_bag(out, table, order, ends, "Later.bend", state, conclusion)
    header = bag.proof.header(out, "Pair.bend", [
        ("Tetris/Game.bend", "G", True),
        ("Tetris/BoardSet.bend", "S", True),
        ("Tetris/Mirror.bend", "M", True),
        ("Proofs/FamilyRepresentative.bend", "Reps", True),
        ("Proofs/FamilyCache.bend", "Cache", True),
        ("Proofs/FamilyShardCover.bend", "Cover", True),
        ("Examples/FamilyShardPair.bend", "Example", True),
        ("Boundary.bend", "Atlas", False),
        ("Opening.bend", "Opening", False),
        ("Later.bend", "Later", False),
    ])
    out.write("Pair.bend", header + PAIR.replace("START_BOARD", bag.gst.board_text(START)))
    header = bag.proof.header(out, "FromShards.bend", [
        ("Tetris/Game.bend", "G", True),
        ("Tetris/BoardSet.bend", "S", True),
        ("Proofs/FamilyRepresentative.bend", "Reps", True),
        ("Proofs/FamilyShards.bend", "Shards", True),
        ("Proofs/FamilyShardCover.bend", "Cover", True),
        ("Proofs/ReturnBranches.bend", "Branches", True),
        ("Proofs/FamilyPolicy.bend", "Policy", True),
        ("Proofs/FirstLossWords.bend", "Words", True),
        ("Boundary.bend", "Atlas", False),
        ("Closure.bend", "Closure", False),
    ])
    out.write("FromShards.bend", header + ASSEMBLY)


ASSEMBLY = """# Use the opening and the exact predicate from Closure. A two-record
# example cannot supply the universal coverage argument below.
def Ready(root: S.BoardSet) -> Data:
  {Shards.checked(~Reps.family(~Atlas.accepts), root) == True{} : Bool}

def Covers(+root: S.BoardSet) -> Type:
  @+b: G.Board -> {Atlas.accepts(b) == True{} : Bool} -> {Cover.contains(root, b) == True{} : Bool}

def refute(+root: S.BoardSet, ready: Ready(root), cover: Covers(root)) ->
  Reps.FailedRepresentative(~Atlas.accepts) -> Empty:
  bad => Cover.covered_representatives_return(~Atlas.accepts, root, ready, cover, bad)

def survive(+root: S.BoardSet, ready: Ready(root), cover: Covers(root)) -> Branches.InfinitePlay():
  Closure.frozen_boundary_suffices(refute(root, ready, cover))

def zero(+root: S.BoardSet, ready: Ready(root), cover: Covers(root), +offset: Nat) ->
  {Words.mass(~Unit, ~Policy.choose(~Reps.family(~Atlas.accepts)), Unit{}, offset, G.pieces(), G.init()) == 0n : Nat}:
  Closure.frozen_policy_zero(refute(root, ready, cover), offset)
"""


PAIR = """def start() -> G.Board:
  START_BOARD

def starts() -> S.BoardSet:
  S.Fork{S.Bucket{[G.empty()]}, S.Bucket{[start()]}}

def other_side() -> {Atlas.accepts(M.board(start())) == True{} : Bool}:
  {==}

def reversed() -> {Atlas.accepts(start()) == False{} : Bool}:
  {==}

def absent() -> {S.has(starts(), M.board(start())) == False{} : Bool}:
  {==}

def missing() -> {Cover.contains(starts(), G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 3}) == False{} : Bool}:
  {==}

def direct() -> Cache.Won(~Reps.family(~Atlas.accepts), 7n, G.State{G.empty(), 0}):
  Example.pair(~Atlas.accepts, G.empty(), START_BOARD, G.init(), {==}, G.empty(),
    Opening.frozen_family_opening(), Later.later(), {==})

def reflected() -> Cache.Won(~Reps.family(~Atlas.accepts), 7n, G.State{M.board(START_BOARD), 0}):
  Example.pair(~Atlas.accepts, G.empty(), START_BOARD, G.init(), {==}, M.board(START_BOARD),
    Opening.frozen_family_opening(), Later.later(), {==})
"""


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: shards.py CERTIFICATE_RUN_DIR NEW_OUTPUT_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
