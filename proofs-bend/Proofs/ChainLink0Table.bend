import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/StrategyTable.bend as T

# The strategy table of link 0 (Proofs/ChainLink0.bend): the first bag from
# the empty board, every order, landing on the two boards of Chain.layer1().
# It is the five-lane opening of Proofs/BagOpening.bend, as found by the
# native table search guided by that plan:
#   run-family-search.sh table link0 6 2 12/2 w0 2000000 1 ROOTS LAYER1 PLAN 12
# with ROOTS the empty board, LAYER1 the two boards and PLAN the plan row of
# O:R0@5,I:R90@2,S:R90@3,Z:R90@0,T:Z?R90@0:R270@0,L:J?R0@7:R90@8,J:L?R0@7:R90@7
# (gen-strategy-table.py plan-row). Absent pieces carry the move R0 at 0,
# which the check never plays.
#
# Written by scripts/gen-strategy-table.py from table.txt.
# 1 roots, 158 decision states, 528 edges, 2 end boards, trie depth 14.

def table0() -> T.Table:
  T.Fork{
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 3, 3, 0, 0, 0}, 96}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 3, 15, 3}, 1}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 1, 1, 3}, 73}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 3, 1, 1}, 41}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Vacant{}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 0, 0, 0}, 100}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 3, 15, 3}, 31}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 0, 0, 0}, 100}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 1, 1, 3}, 71}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 1, 1, 3}, 91}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 3, 1, 1}, 59}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 3, 1, 1}, 39}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 3, 15, 3}, 1}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 1, 1, 3}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 0, 0, 0}, 101}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 3, 15, 3}, 20}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 3, 1, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
              T.Vacant{}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 3, 15, 3}, 11}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 3, 15, 3}, 22}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 7, 2, 1, 1, 1, 1, 7, 1}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Vacant{},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 3, 1, 1}, 43}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 1, 1, 3}, 75}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                              T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 0, 0, 0}, 126}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                            T.Vacant{}},
                          T.Vacant{}}}},
                    T.Vacant{}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 0, 0, 0}, 108}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 3, 1, 1}, 54}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 3, 15, 3}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 1, 1, 3}, 86}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 1, 1, 3}, 84}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 0, 0, 0}, 110}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 0, 0, 0}, 120}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 3, 1, 1}, 52}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 0, 0, 0}, 111}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 3, 1, 1}, 63}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 1, 1, 3}, 65}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 0, 0, 0}, 109}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}},
                    T.Vacant{}}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 3, 1, 1}, 33}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 1, 1, 3}, 95}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
                    T.Vacant{}},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 3, 15, 3}, 9}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
            T.Fork{
              T.Vacant{},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 3, 15, 3}, 27}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 3, 15, 3}, 7}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 3, 1, 1}, 33}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 3, 3, 0, 0, 0}, 104}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 1, 1, 3}, 65}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 3, 3, 3, 1, 1}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 3, 3, 1, 1, 3}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
                    T.Vacant{}},
                  T.Vacant{}}},
              T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 0, 0, 3, 15, 3}, 21}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 0, 0, 0, 0, 0}, 99}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 3, 3, 3, 15, 3}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 0, 0, 3, 15, 3}, 25}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 3, 3, 1, 1, 3}, 92}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 3, 0, 0, 0, 0, 0}, 113}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                    T.Vacant{}}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 3, 3, 3, 1, 1}, 60}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 0, 0, 0, 0, 0}, 115}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 3, 3, 3, 1, 1}, 50}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 3, 3, 1, 1, 3}, 82}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 0, 0, 3, 15, 3}, 3}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                T.Vacant{}},
              T.Vacant{}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 0, 0, 3, 1, 1}, 55}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 0, 0, 1, 1, 3}, 87}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 0, 0, 1, 1, 3}, 69}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 3, 3, 3, 1, 1}, 58}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 3, 3, 1, 1, 3}, 90}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 3, 3, 1, 1, 3}, 70}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 0, 0, 3, 1, 1}, 37}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 3, 3, 3, 1, 1}, 38}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 3, 3, 0, 0, 0}, 98}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 0, 0, 3, 15, 3}, 5}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Vacant{}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 3, 3, 3, 15, 3}, 26}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 3, 3, 3, 15, 3}, 18}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 3, 3, 3, 15, 3}, 6}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 0, 0, 3, 15, 3}, 23}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 3, 3, 0, 0, 0}, 102}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 0, 0, 1, 1, 3}, 67}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 0, 0, 3, 1, 1}, 35}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 3, 3, 3, 3, 1, 1}, 48}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 0, 0, 1, 1, 3}, 89}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 3, 3, 3, 1, 1, 3}, 80}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 0, 0, 0, 0, 0}, 103}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 0, 0, 3, 1, 1}, 57}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 3, 3, 3, 1, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 3, 3, 3, 1, 1}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 3, 3, 1, 1, 3}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 0, 0, 3, 1, 1}, 53}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 3, 3, 3, 15, 3}, 28}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 0, 0, 0, 0, 0}, 125}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 0, 0, 1, 1, 3}, 85}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
              T.Vacant{}}}}}},
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 0, 0, 3, 15, 3}, 29}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 3, 3, 0, 0, 0}, 96}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 0, 0, 3, 15, 3}, 7}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 3, 3, 0, 0, 0}, 124}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}}},
              T.Vacant{}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 3, 0, 0, 3, 1, 1}, 49}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 0, 0, 3, 1, 1}, 35}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 0, 0, 1, 1, 3}, 67}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 3, 0, 0, 1, 1, 3}, 81}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 0, 0, 3, 1, 1}, 51}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 0, 0, 1, 1, 3}, 83}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}}},
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 3, 3, 0, 0, 0}, 122}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
              T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 3, 3, 0, 0, 0}, 114}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 0, 0, 0, 0, 0}, 101}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 3, 3, 0, 0, 0}, 102}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 3, 3, 3, 15, 3}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 0, 0, 0, 0, 0}, 119}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 3, 3, 3, 15, 3}, 6}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 3, 3, 3, 1, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 3, 3, 1, 1, 3}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
              T.Vacant{}},
            T.Fork{
              T.Vacant{},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 0, 0, 0, 0, 0}, 99}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 3, 3, 3, 1, 1}, 38}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Vacant{}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 3, 3, 1, 1, 3}, 70}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{1, 2, 7, 2, 1, 1, 1, 1, 7, 1}, 16}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 0, 0, 3, 1, 1}, 61}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 6, 3, 0, 0, 3, 15, 3}, 19}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 0, 0, 0, 0, 1, 1, 3}, 93}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 3, 3, 3, 0, 0, 0}, 112}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 6, 3, 0, 0, 3, 15, 3}, 3}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 0, 0, 1, 1, 3}, 71}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 0, 0, 0, 0, 0, 3, 1, 1}, 39}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 0, 0, 0, 0, 0}, 117}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 3, 0, 0, 3, 15, 3}, 17}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 3, 3, 0, 0, 0}, 106}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 0, 0, 0, 0, 0}, 121}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 3, 3, 3, 1, 1}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 3, 3, 1, 1, 3}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
                  T.Vacant{}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 3, 15, 3}, 13}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 0, 0, 0}, 123}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}},
              T.Vacant{}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 0, 0, 0}, 103}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 3, 1, 1}, 36}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 0, 0, 0}, 105}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}},
                        T.Vacant{}},
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 3, 15, 3}, 15}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 3, 1, 1}, 36}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 1, 1, 3}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 1, 1, 3}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 0, 0, 0}, 98}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 3, 15, 3}, 30}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                      T.Vacant{}}}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 3, 15, 3}, 14}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 3, 1, 1}, 37}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Vacant{}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 1, 1, 3}, 69}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 3, 15, 3}, 12}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 3, 15, 3}, 24}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
              T.Vacant{}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 3, 1, 1}, 44}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 1, 1, 3}, 88}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 3, 1, 1}, 56}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 1, 1, 3}, 76}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 1, 1, 3}, 78}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 3, 1, 1}, 46}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 1, 1, 3}, 94}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 0, 0, 0}, 107}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 3, 1, 1}, 62}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 0, 0, 0}, 116}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 0, 0, 0}, 118}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}},
              T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 3, 15, 3}, 5}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 3, 15, 3}, 4}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 3, 15, 3}, 4}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 0, 0, 0}, 97}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 3, 3, 1, 1, 3}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 3, 1, 1}, 47}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 1, 1, 3}, 79}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 1, 1, 3}, 77}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 7n}}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 127}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 3, 1, 1}, 45}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 8n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 0, 0, 0}, 97}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 7n}}}]}}}}}}}}}}}
