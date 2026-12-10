import Base
import ./Game.bend as G
import ./BoardSet.bend as Boards

# The layers of the chain of one-bag handoffs, as data.
#
#   layer 0 ──link 0──> layer 1 ──link 1──> layer 2 ──> ...
#
# A link says that every board of one layer, with a full bag ahead, wins
# that bag against every order and lands on a board of the next layer
# (`L.handoff`, Tetris/LayeredFamily.bend). Layer 0 is the empty board.
# Layer 1 is the pair of end boards of the five-lane opening of
# Proofs/BagOpening.bend; Proofs/ChainLink0.bend proves link 0 into it.
# Each layer is written as a literal trie (scripts/gen-strategy-table.py
# boards), so a law instance never rebuilds it. No layer is a cap: these are
# chosen boards, and a link is a statement about the standard game.
#
# Layer 1 was chosen on 2026-12-10 among the end sets of bag plans from the
# empty board (two to eight boards each) by native search, all at
# MID 12/2, w0: every board must win its next bag into boards of height
# <= 6 with at most 2 holes. The opening's pair, five four-board sets and
# one eight-board set passed. The pair has the fewest boards; in equal
# five-minute walks (height <= 6, holes <= 2, w8) it left 14% of roots
# unsolved, against 17% for the smoothest four-board set and 13% for the
# eight-board set. These are search results under search knobs, evidence
# for choosing, not proofs.
#
#   layer 1 (bottom row last; one full row of the bag has cleared,
#   leaving 18 cells and two holes on each board):
#
#     Z before T     T before Z
#     #.........     .#........
#     ###.....#.     ###.....#.
#     ####....#.     ####....#.
#     #.#.######     .##.######

def layer0() -> Boards.BoardSet:
  Boards.insert(Boards.empty(), G.empty())

def layer1() -> Boards.BoardSet:
  Boards.Fork{
    Boards.Vacant{},
    Boards.Fork{
      Boards.Vacant{},
      Boards.Fork{
        Boards.Bucket{[G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 1}]},
        Boards.Bucket{[G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 1}]}}}}

# Layer 2 was chosen on 2026-12-10 for link 1 (Proofs/ChainLink1.bend). It
# lists one board of each mirror pair (no two of these ten are mirror
# images). A greedy minimiser dropped end boards from the native exact
# search (w0, MID 12/2) of both layer-1 boards into every board of height
# <= 6 with at most 2 holes (728 and 555 end boards) while both roots still
# won: six end boards for Z before T, four for T before Z, none shared,
# 1,438 table edges. Static bag plans end on fewer boards (two per root) but
# every such end board loses its next bag in the native search. Every board
# below wins its next bag into boards of height <= 6 with at most 2 holes:
# six by the exact search, the four marked * by the w8 search (MID 14). All
# have 26 cells, height 4 and two holes. Search knobs, not caps.
#
#   from Z before T                       from T before Z
#     [3, 6, 15, 6, 7, 1, 7, 7, 7, 7]       [6, 15, 3, 6, 7, 1, 7, 7, 7, 7] *
#     [3, 6, 15, 6, 7, 7, 7, 7, 1, 7]       [6, 15, 3, 6, 7, 7, 7, 7, 1, 7] *
#     [7, 6, 15, 6, 3, 1, 7, 7, 7, 7]       [6, 15, 15, 6, 1, 1, 7, 7, 7, 7]
#     [7, 6, 15, 6, 3, 7, 7, 7, 1, 7]       [6, 15, 15, 6, 1, 7, 7, 7, 1, 7] *
#     [7, 6, 3, 6, 15, 1, 7, 7, 7, 7] *
#     [7, 6, 3, 6, 15, 7, 7, 7, 1, 7]
#
#   [7, 6, 15, 6, 3, 1, 7, 7, 7, 7] (bottom row last):
#
#     ..#.......
#     ####..####
#     #####.####
#     #.#.######

def layer2() -> Boards.BoardSet:
  Boards.Fork{
    Boards.Fork{
      Boards.Bucket{[G.Board{7, 6, 15, 6, 3, 1, 7, 7, 7, 7}]},
      Boards.Fork{
        Boards.Fork{
          Boards.Fork{
            Boards.Bucket{[G.Board{6, 15, 3, 6, 7, 1, 7, 7, 7, 7}]},
            Boards.Bucket{[G.Board{6, 15, 3, 6, 7, 7, 7, 7, 1, 7}]}},
          Boards.Vacant{}},
        Boards.Fork{
          Boards.Fork{
            Boards.Bucket{[G.Board{3, 6, 15, 6, 7, 1, 7, 7, 7, 7}]},
            Boards.Bucket{[G.Board{3, 6, 15, 6, 7, 7, 7, 7, 1, 7}]}},
          Boards.Vacant{}}}},
    Boards.Fork{
      Boards.Fork{
        Boards.Vacant{},
        Boards.Fork{
          Boards.Fork{
            Boards.Bucket{[G.Board{6, 15, 15, 6, 1, 7, 7, 7, 1, 7}]},
            Boards.Fork{
              Boards.Bucket{[G.Board{6, 15, 15, 6, 1, 1, 7, 7, 7, 7}]},
              Boards.Bucket{[G.Board{7, 6, 15, 6, 3, 7, 7, 7, 1, 7}]}}},
          Boards.Fork{
            Boards.Bucket{[G.Board{7, 6, 3, 6, 15, 7, 7, 7, 1, 7}]},
            Boards.Bucket{[G.Board{7, 6, 3, 6, 15, 1, 7, 7, 7, 7}]}}}},
      Boards.Vacant{}}}
