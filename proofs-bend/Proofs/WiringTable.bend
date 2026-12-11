import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/StrategyTable.bend as T
import ./WiringTablePart0.bend as Part0
import ./WiringTablePart1.bend as Part1
import ./WiringTablePart2.bend as Part2
import ./WiringTablePart3.bend as Part3

# The strategy table of the Wiring family (Proofs/WiringFamily.bend), written by
# scripts/gen-family-proof.py from table.txt. Absent pieces carry the move R0
# at 0, which the check never plays.
# 3 roots, 631 decision states, 1966 edges, 12 end boards, trie depth 21,
# 4 part file(s), 2 run(s).
#
# rest<k>() is the entry list after the first k runs (`T.entries`
# order); run k checks its first n_k entries.

def move_r0_0() -> P.AtlasMove:
  P.AtlasMove{G.R0{}, 0n}

def table() -> T.Table:
  T.Fork{
    T.Fork{
      Part0.part(),
      Part1.part()},
    T.Fork{
      Part2.part(),
      Part3.part()}}

def rest0() -> +List<T.Entry>:
  T.entries(table())

def rest1() -> +List<T.Entry>:
  List.drop(&2, T.Entry, rest0(), 314n)

def rest2() -> +List<T.Entry>:
  List.drop(&2, T.Entry, rest1(), 317n)
