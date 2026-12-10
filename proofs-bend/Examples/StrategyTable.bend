import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/StrategyTable.bend as T
import ../Proofs/StrategyTable.bend as Table

# A stored strategy for the first bag from the new game, checked by one flat pass.
#
# Every piece has one fixed placement in its own column band, so the board
# after a bag prefix depends only on which pieces were placed, up to the
# order inside the two shared bands:
#
#   col  0    1-2   3-4    5-6    7-8   9
#        I    O     S/Z    L/J    T     (empty: no row ever clears)
#
# The trie below is written out as a literal by the ignored generator
# artifacts/w1/gen/gen.py, which mirrors `T.insert`: 196 decision states
# (bag masks 1..127), 620 edges (state, available piece), 200 reached
# states. A literal keeps the law instances cheap: re-checking a template
# instance never rebuilds the trie. The family test accepts every board,
# so this certifies the first bag only.

def anything(board: G.Board) -> Bool:
  True{}

def reply() -> T.Reply:
  T.Reply{P.AtlasMove{G.R0{}, 1n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 3n},
    P.AtlasMove{G.R90{}, 7n}, P.AtlasMove{G.R90{}, 5n}, P.AtlasMove{G.R90{}, 5n}}

def table() -> T.Table:
  T.Fork{
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 0, 0, 0, 0, 0}, 114}, reply()}]},
                            T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 57, 15, 0, 0, 0}, 17}, reply()}]}}}},
                      T.Vacant{}},
                    T.Vacant{}},
                  T.Vacant{}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 57, 15, 0, 0, 0}, 24}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 15, 57, 0, 0, 0}, 31}, reply()}]}},
                  T.Vacant{}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 15, 57, 0, 0, 0}, 21}, reply()}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 1, 7, 0, 0, 0}, 51}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 0, 0, 0, 0, 0}, 116}, reply()}]}}}},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 0, 0, 2, 7, 0}, 101}, reply()}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 1, 7, 0, 0, 0}, 63}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 7, 1, 0, 0, 0}, 84}, reply()}]}}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 57, 15, 2, 7, 0}, 14}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 1, 7, 0, 0, 0}, 61}, reply()}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 15, 57, 2, 7, 0}, 14}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 7, 1, 2, 7, 0}, 65}, reply()}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 15, 57, 2, 7, 0}, 13}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 57, 15, 2, 7, 0}, 4}, reply()}]}}}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 1, 7, 2, 7, 0}, 44}, reply()}]}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 0, 0, 0, 0, 0}, 114}, reply()}]},
                      T.Fork{
                        T.Fork{
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 0, 0, 2, 7, 0}, 96}, reply()}]},
                            T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 1, 7, 2, 7, 0}, 46}, reply()}]}},
                          T.Vacant{}},
                        T.Vacant{}}}},
                  T.Vacant{}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 1, 7, 2, 7, 0}, 41}, reply()}]},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 57, 15, 2, 7, 0}, 10}, reply()}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 1, 7, 0, 0, 0}, 56}, reply()}]}},
                        T.Vacant{}},
                      T.Vacant{}},
                    T.Vacant{}}},
                T.Vacant{}},
              T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 15, 57, 2, 7, 0}, 9}, reply()}]}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 0, 0, 2, 7, 0}, 103}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 57, 15, 2, 7, 0}, 2}, reply()}]}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 7, 1, 0, 0, 0}, 83}, reply()}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 57, 15, 0, 0, 0}, 23}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 7, 1, 0, 0, 0}, 82}, reply()}]}}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 7, 1, 2, 7, 0}, 65}, reply()}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 15, 57, 2, 7, 0}, 11}, reply()}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 7, 1, 0, 0, 0}, 80}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 7, 1, 2, 7, 0}, 70}, reply()}]}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 0, 0, 2, 7, 0}, 104}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 57, 15, 2, 7, 0}, 5}, reply()}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 57, 15, 2, 7, 0}, 13}, reply()}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 0, 0, 0, 0, 0}, 118}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 1, 7, 0, 0, 0}, 48}, reply()}]}}}},
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 7, 1, 0, 0, 0}, 87}, reply()}]}},
              T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 0, 0, 2, 7, 0}, 99}, reply()}]}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 15, 57, 2, 7, 0}, 12}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 57, 15, 2, 7, 0}, 11}, reply()}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 57, 15, 0, 0, 0}, 19}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 7, 1, 0, 0, 0}, 85}, reply()}]}},
                  T.Vacant{}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 1, 7, 2, 7, 0}, 42}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 0, 0, 0, 0, 0}, 121}, reply()}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 7, 1, 0, 0, 0}, 82}, reply()}]}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 1, 7, 0, 0, 0}, 59}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 15, 57, 0, 0, 0}, 26}, reply()}]}}},
                  T.Vacant{}}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 7, 1, 2, 7, 0}, 79}, reply()}]},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 15, 57, 2, 7, 0}, 3}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 1, 7, 2, 7, 0}, 34}, reply()}]}}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 57, 15, 0, 0, 0}, 25}, reply()}]}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 15, 57, 0, 0, 0}, 19}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 15, 57, 0, 0, 0}, 18}, reply()}]}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 0, 0, 0, 0, 0}, 124}, reply()}]}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 0, 0, 2, 7, 0}, 96}, reply()}]},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 0, 0, 0, 0, 0}, 126}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 7, 1, 0, 0, 0}, 94}, reply()}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 57, 15, 0, 0, 0}, 31}, reply()}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 7, 1, 2, 7, 0}, 73}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 1, 7, 0, 0, 0}, 53}, reply()}]}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 15, 57, 2, 7, 0}, 7}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 1, 7, 2, 7, 0}, 36}, reply()}]}}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 15, 57, 2, 7, 0}, 2}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 0, 0, 2, 7, 0}, 99}, reply()}]}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 7, 1, 0, 0, 0}, 88}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 15, 57, 2, 7, 0}, 4}, reply()}]}}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 0, 0, 2, 7, 0}, 109}, reply()}]},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 2, 7, 0}, 111}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 1, 7, 2, 7, 0}, 34}, reply()}]}}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 15, 57, 0, 0, 0}, 17}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 1, 7, 0, 0, 0}, 48}, reply()}]}},
                    T.Vacant{}},
                  T.Vacant{}}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 1, 7, 0, 0, 0}, 49}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 57, 15, 2, 7, 0}, 2}, reply()}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 57, 15, 2, 7, 0}, 3}, reply()}]}},
                T.Vacant{}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 2, 7, 0}, 107}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 1, 7, 2, 7, 0}, 38}, reply()}]}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 15, 57, 2, 7, 0}, 1}, reply()}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 57, 15, 0, 0, 0}, 22}, reply()}]},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 0, 0, 0, 0, 0}, 122}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 7, 1, 0, 0, 0}, 92}, reply()}]}},
                      T.Vacant{}}}},
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 7, 1, 0, 0, 0}, 90}, reply()}]}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 1, 7, 2, 7, 0}, 33}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 1, 7, 0, 0, 0}, 51}, reply()}]}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 57, 15, 2, 7, 0}, 1}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 7, 1, 2, 7, 0}, 75}, reply()}]}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 1, 7, 2, 7, 0}, 32}, reply()}]}},
              T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 7, 1, 2, 7, 0}, 77}, reply()}]}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 1, 7, 0, 0, 0}, 55}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 7, 1, 0, 0, 0}, 80}, reply()}]}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 57, 15, 2, 7, 0}, 12}, reply()}]},
                              T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 0, 0, 0, 0, 0}, 113}, reply()}]}}},
                          T.Vacant{}}},
                      T.Vacant{}},
                    T.Vacant{}}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 15, 57, 2, 7, 0}, 8}, reply()}]},
                          T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 7, 1, 0, 0, 0}, 83}, reply()}]}},
                        T.Vacant{}},
                      T.Vacant{}}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 15, 57, 0, 0, 0}, 22}, reply()}]}},
                T.Vacant{}}}}}}},
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 57, 15, 0, 0, 0}, 21}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 7, 1, 0, 0, 0}, 86}, reply()}]}}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 7, 1, 2, 7, 0}, 64}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 15, 57, 0, 0, 0}, 16}, reply()}]}}},
                  T.Vacant{}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 7, 1, 2, 7, 0}, 67}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 7, 1, 0, 0, 0}, 81}, reply()}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 0, 0, 0, 0, 0}, 119}, reply()}]}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 57, 15, 2, 7, 0}, 7}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 57, 15, 0, 0, 0}, 18}, reply()}]}}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 0, 0, 0, 0, 0}, 120}, reply()}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 15, 57, 0, 0, 0}, 27}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 7, 1, 2, 7, 0}, 66}, reply()}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 57, 15, 0, 0, 0}, 29}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 7, 1, 2, 7, 0}, 66}, reply()}]}}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 57, 15, 2, 7, 0}, 3}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 0, 0, 0, 0, 0}, 113}, reply()}]}},
                  T.Vacant{}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 7, 1, 2, 7, 0}, 69}, reply()}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 15, 57, 2, 7, 0}, 10}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 57, 15, 0, 0, 0}, 27}, reply()}]}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 15, 57, 0, 0, 0}, 28}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 1, 7, 2, 7, 0}, 43}, reply()}]}},
                      T.Vacant{}}},
                  T.Vacant{}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 0, 0, 0, 0, 0}, 115}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 0, 0, 2, 7, 0}, 105}, reply()}]}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 7, 1, 2, 7, 0}, 71}, reply()}]},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 1, 7, 0, 0, 0}, 58}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 0, 0, 2, 7, 0}, 102}, reply()}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 1, 7, 2, 7, 0}, 32}, reply()}]}}}}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 57, 15, 2, 7, 0}, 8}, reply()}]},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 7, 1, 2, 7, 0}, 68}, reply()}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 15, 57, 2, 7, 0}, 15}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 0, 0, 0, 0, 0}, 117}, reply()}]}}}},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 0, 0, 2, 7, 0}, 98}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 15, 57, 2, 7, 0}, 5}, reply()}]}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 57, 15, 0, 0, 0}, 30}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 0, 0, 2, 7, 0}, 100}, reply()}]}}}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 1, 7, 2, 7, 0}, 47}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 1, 7, 2, 7, 0}, 45}, reply()}]}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 1, 7, 2, 7, 0}, 35}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 57, 15, 2, 7, 0}, 1}, reply()}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 15, 57, 0, 0, 0}, 30}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 15, 57, 0, 0, 0}, 29}, reply()}]}},
                      T.Vacant{}}},
                  T.Vacant{}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 1, 7, 0, 0, 0}, 62}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 1, 7, 0, 0, 0}, 60}, reply()}]}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 0, 0, 0, 0, 0}, 112}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 57, 15, 0, 0, 0}, 26}, reply()}]}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 1, 7, 0, 0, 0}, 57}, reply()}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 0, 0, 2, 7, 0}, 98}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 57, 15, 0, 0, 0}, 20}, reply()}]}}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 15, 57, 0, 0, 0}, 25}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 7, 1, 0, 0, 0}, 81}, reply()}]}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 1, 7, 2, 7, 0}, 40}, reply()}]}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 1, 7, 0, 0, 0}, 49}, reply()}]},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 57, 15, 2, 7, 0}, 6}, reply()}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 0, 0, 0}, 123}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 1, 7, 2, 7, 0}, 35}, reply()}]}}}}},
              T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 15, 57, 0, 0, 0}, 17}, reply()}]}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 57, 15, 0, 0, 0}, 19}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 0, 0, 2, 7, 0}, 106}, reply()}]}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 1, 7, 0, 0, 0}, 54}, reply()}]},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 3, 7, 1, 2, 7, 0}, 74}, reply()}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 7, 1, 2, 7, 0}, 76}, reply()}]}}}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 1, 7, 2, 7, 0}, 33}, reply()}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 57, 15, 0, 0, 0}, 18}, reply()}]}}}}}}},
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 7, 1, 0, 0, 0}, 93}, reply()}]},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 1, 7, 2, 7, 0}, 39}, reply()}]},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 51, 30, 0, 0, 2, 7, 0}, 97}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 3, 6, 15, 57, 2, 7, 0}, 6}, reply()}]}},
                      T.Vacant{}},
                    T.Vacant{}}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 7, 1, 2, 7, 0}, 64}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 7, 1, 2, 7, 0}, 67}, reply()}]}},
                      T.Vacant{}}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 7, 1, 0, 0, 0}, 91}, reply()}]}}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 57, 15, 0, 0, 0}, 28}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 15, 57, 0, 0, 0}, 24}, reply()}]}},
              T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 57, 15, 0, 0, 0}, 17}, reply()}]}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 0, 0, 0, 0, 0}, 112}, reply()}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 57, 15, 2, 7, 0}, 9}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 51, 30, 57, 15, 0, 0, 0}, 16}, reply()}]}}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 15, 57, 2, 7, 0}, 3}, reply()}]},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 7, 1, 0, 0, 0}, 95}, reply()}]}},
                      T.Vacant{}}},
                  T.Vacant{}}},
              T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 15, 57, 2, 7, 0}, 2}, reply()}]}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 30, 51, 15, 57, 0, 0, 0}, 19}, reply()}]},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 7, 1, 2, 7, 0}, 78}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 57, 15, 0, 0, 0}, 16}, reply()}]}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 0, 0, 0, 0, 2, 7, 0}, 108}, reply()}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 0, 0, 0, 0, 2, 7, 0}, 110}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 1, 7, 0, 0, 0}, 50}, reply()}]}}},
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 57, 15, 2, 7, 0}, 15}, reply()}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 51, 30, 1, 7, 0, 0, 0}, 50}, reply()}]},
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 15, 57, 2, 7, 0}, 1}, reply()}]}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 6, 3, 7, 1, 0, 0, 0}, 89}, reply()}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 6, 3, 7, 1, 2, 7, 0}, 72}, reply()}]}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 125}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 30, 51, 15, 57, 0, 0, 0}, 18}, reply()}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 15, 57, 0, 0, 0}, 20}, reply()}]}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 30, 51, 0, 0, 2, 7, 0}, 97}, reply()}]}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 0, 0, 3, 6, 1, 7, 2, 7, 0}, 37}, reply()}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 30, 51, 15, 57, 0, 0, 0}, 16}, reply()}]},
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Vacant{},
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 3, 6, 15, 57, 0, 0, 0}, 23}, reply()}]},
                                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 51, 30, 0, 0, 0, 0, 0}, 115}, reply()}]}}}}}}}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 127}, reply()}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 3, 3, 3, 6, 1, 7, 0, 0, 0}, 52}, reply()}]}},
                  T.Vacant{}}}}}}}}}

def table_size() -> {T.size(table()) == 196n : Nat}:
  {==}

# The flat check: 620 plays, each followed by one move lookup and one key lookup.
def table_checked() -> {T.check(~anything, table()) == True{} : Bool}:
  {==}

def table_starts() -> {T.has(table(), G.init()) == True{} : Bool}:
  {==}

# The first bag from the new game is won under the table's moves.
def first_bag_wins() -> {F.wins(~T.moves(table()), ~anything, 7n, G.init()) == True{} : Bool}:
  Table.table_entry(~table(), ~anything, table_checked(), table_starts())

# A table holding only the new game's state fails: its successors are not stored.
def lone_root_fails() -> {T.check(~anything, T.from_list([T.Entry{G.init(), reply()}])) == False{} : Bool}:
  {==}
