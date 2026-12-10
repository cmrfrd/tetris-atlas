import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/StrategyTable.bend as T

# The strategy table of link 1 (Proofs/ChainLink1.bend): one bag from each
# board of Chain.layer1(), every order, landing on the ten boards of
# Chain.layer2() (none on a mirror image). Found by the native table search
#   run-family-search.sh table link1 6 2 12/2 w0 4000000 1 ROOTS LAYER2
# with ROOTS the two layer-1 boards and LAYER2 the ten layer-2 boards, which
# a greedy end-board minimiser chose from the ends of the same search into
# every board of height <= 6 with at most 2 holes (search knobs, not caps).
# Absent pieces carry the move R0 at 0, which the check never plays.
#
# Written by scripts/gen-strategy-table.py from table.txt.
# 2 roots, 473 decision states, 1438 edges, 10 end boards, trie depth 21.

def table1() -> T.Table:
  T.Fork{
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 7, 1, 1, 7}, 13}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 3, 3, 1, 7}, 76}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 3, 3, 1, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 3, 3, 7, 7, 1}, 67}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 3, 3, 7, 7, 1}, 95}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 1, 3, 3, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 31}, 84}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 31, 31, 31, 1}, 14}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 7, 7, 7, 1, 7}, 4}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Vacant{}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 31, 31, 31, 1}, 6}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 7, 1, 7, 31}, 100}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 3, 3, 7, 7, 1}, 71}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 3, 3, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 31}, 52}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 7, 1, 1, 7}, 9}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 3, 3, 1, 7}, 44}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 1, 1, 1, 7, 31}, 97}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}},
                        T.Vacant{}},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 31, 31, 31, 7, 1}, 18}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 7, 15, 15, 1}, 46}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 1, 3, 3, 7}, 44}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 1, 7, 1, 1, 7}, 25}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 7, 1, 7, 1}, 98}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 3, 3, 7, 31}, 61}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Vacant{}}},
                    T.Vacant{}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 15, 15, 7, 1}, 46}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 15, 15, 7, 1}, 78}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 3, 3, 7, 1}, 47}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 1, 1, 1, 7, 1}, 103}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 31}, 60}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                    T.Vacant{}},
                  T.Vacant{}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{7, 6, 15, 6, 3, 3, 3, 1, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 31, 31, 31, 7, 1}, 22}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Vacant{}}},
                    T.Vacant{}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 31, 31, 31, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 31, 31, 31, 7, 31}, 20}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 2, 7, 3, 1, 1, 3, 15}, 45}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 15, 15, 7, 7, 1}, 78}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 31, 7, 7, 1}, 15}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 31}, 92}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 31, 31, 31, 1}, 30}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 31, 31, 31, 1}, 18}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 7, 1, 7, 31}, 124}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 7, 1, 7, 1}, 98}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 7, 1, 1, 7}, 1}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 1, 7, 1, 1, 7}, 9}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 31, 31, 31, 7, 1}, 26}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 1, 7, 7, 7, 7}, 4}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 1}, 86}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 3, 3, 7, 1}, 43}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 7, 1, 7, 1}, 102}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 2, 7, 3, 1, 1, 3, 15}, 37}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 3, 3, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 31}, 125}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 31, 31, 31, 7, 31}, 28}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 3, 3, 1, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 1, 1, 1, 7, 1}, 115}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 7, 7, 7, 1, 7}, 24}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 3, 3, 7, 7, 1}, 67}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 1, 3, 3, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Vacant{}}},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 1}, 54}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Vacant{}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 31, 7, 7, 1}, 3}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 3, 3, 1, 1, 7}, 88}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 7, 1, 7, 31}, 100}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 31, 31, 31, 7, 1}, 18}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 1, 1, 1, 7, 31}, 113}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 31, 31, 31, 7, 1}, 26}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 31, 31, 31, 7, 1}, 30}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 2, 7, 1, 1, 15, 15, 15}, 76}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 31}, 52}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 7, 14, 15, 3, 1, 1, 3, 15}, 33}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 31, 7, 7, 1}, 3}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 3, 3, 7, 1}, 35}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 3, 3, 7, 7, 1}, 75}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{7, 2, 7, 14, 15, 3, 1, 1, 3, 15}, 41}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 31}, 84}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 1}, 127}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 6, 3, 1, 1, 3, 3, 15}, 89}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 7, 15, 15, 1}, 58}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 1, 1, 1, 7, 31}, 101}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 31, 31, 31, 31}, 28}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Vacant{}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 1}, 94}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 15, 15, 7, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Vacant{}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 3, 3, 1, 1, 7}, 76}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 31, 31, 31, 7, 1}, 22}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 3, 3, 31, 31, 31}, 92}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 31, 31, 31, 7, 31}, 20}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 31, 14, 3, 3, 1, 1, 3, 15}, 41}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 7, 1, 7, 31}, 96}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 1}, 62}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 7, 1, 7, 1}, 126}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 15, 15, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
                        T.Vacant{}}}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 3, 3, 1, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 3, 3, 7, 7, 1}, 71}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 3, 3, 7, 1}, 39}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 7, 1, 1, 7}, 17}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 14, 31, 14, 7, 1, 1, 3, 3, 15}, 65}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 7, 1, 7, 31}, 96}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 15, 15, 7, 7, 1}, 90}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 6, 15, 3, 3, 1, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 3, 3, 7, 1}, 63}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 6, 3, 1, 1, 15, 15, 15}, 88}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 15, 15, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 15, 15, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 1}, 54}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 3, 3, 7, 1}, 43}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 15, 15, 7, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 14, 31, 3, 1, 1, 3, 15}, 33}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 15, 15, 7, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 3, 3, 7, 1}, 59}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 31, 7, 7, 1}, 19}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 15, 15, 7, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 3, 3, 1, 1, 7}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                    T.Vacant{}},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 1, 1, 1, 7, 1}, 99}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 1}, 86}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                              T.Vacant{}}}},
                        T.Vacant{}}},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 15, 15, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 14, 31, 1, 1, 3, 3, 15}, 73}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 7, 1, 7, 1}, 102}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 3, 3, 7, 7, 31}, 93}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 6, 3, 1, 1, 3, 3, 15}, 81}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 2, 7, 1, 1, 15, 15, 15}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}}}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 15, 15, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 15, 15, 7, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 3, 3, 7, 1}, 43}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                              T.Bucket{[T.Entry{G.State{G.Board{7, 14, 31, 14, 15, 1, 1, 3, 3, 15}, 65}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                            T.Vacant{}}},
                        T.Vacant{}}}}}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 3, 3, 7, 7, 31}, 85}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 31, 31, 31, 31}, 28}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Vacant{}},
                  T.Vacant{}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 15, 15, 7, 1}, 50}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 3, 6, 7, 1, 7, 1, 1, 7}, 1}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 31, 31, 31, 7, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 1}, 62}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 1, 1, 1, 7, 31}, 117}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 3, 3, 7, 31}, 53}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 7, 1, 7, 1}, 122}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 31, 31, 31, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Fork{
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 15, 15, 7, 1}, 82}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                              T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 31, 7, 7, 1}, 23}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                            T.Vacant{}},
                          T.Vacant{}},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 31, 7, 7, 1}, 27}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}},
                    T.Vacant{}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 7, 7, 7, 1, 7}, 16}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 1, 7, 1, 1, 7}, 25}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 1}, 94}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 3, 3, 7, 1}, 43}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Vacant{}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 6, 3, 1, 1, 15, 15, 15}, 80}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 31, 7, 7, 1}, 7}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Vacant{}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 2, 7, 3, 1, 1, 3, 15}, 45}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 3, 3, 1, 1, 7}, 88}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                    T.Vacant{}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 15, 15, 7, 7, 1}, 70}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 1, 1, 1, 7, 1}, 111}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 3, 3, 7, 7, 1}, 79}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
                      T.Vacant{}}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 3, 3, 1, 1, 7}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 3, 3, 7, 1}, 35}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}},
                    T.Vacant{}},
                  T.Vacant{}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 31, 31, 31, 1}, 22}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 7, 15, 15, 1}, 62}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                          T.Vacant{}}}},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 6, 3, 3, 1, 1, 3, 15}, 49}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 15, 15, 7, 1}, 78}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 1, 1, 1, 7, 31}, 121}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 1, 7, 1, 1, 7}, 5}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 3, 3, 7, 1}, 35}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 2, 7, 3, 1, 1, 3, 15}, 37}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{7, 6, 15, 6, 3, 1, 3, 3, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 15, 15, 7, 1}, 46}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 31, 31, 31, 31}, 20}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 2, 7, 1, 1, 3, 3, 15}, 77}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 31, 31, 31, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Vacant{}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{7, 6, 15, 6, 3, 1, 3, 3, 1, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 6, 15, 6, 3, 1, 1, 3, 3, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 31, 7, 7, 1}, 11}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 6, 3, 3, 1, 1, 3, 15}, 57}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 7, 15, 15, 1}, 38}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 7, 1, 7, 31}, 108}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 3, 3, 7, 1}, 55}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 2, 7, 1, 1, 3, 3, 15}, 69}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 3, 3, 1, 1, 7}, 80}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                        T.Vacant{}},
                      T.Vacant{}}},
                  T.Vacant{}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 1, 1, 1, 7, 1}, 119}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 14, 31, 3, 1, 1, 3, 15}, 41}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 7, 14, 15, 1, 1, 15, 15, 15}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{7, 14, 31, 14, 15, 3, 1, 1, 3, 15}, 33}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 15, 15, 7, 7, 1}, 94}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}}}}},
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
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 15, 15, 7, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 3, 3, 7, 1}, 51}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 7, 1, 7, 1}, 110}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 1, 3, 3, 1, 7}, 88}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 31, 7, 7, 1}, 11}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 3, 3, 1, 1, 7}, 76}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 7, 7, 7, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 15, 15, 7, 1}, 82}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{14, 31, 7, 14, 15, 1, 1, 3, 3, 15}, 65}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
                        T.Vacant{}}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 15, 15, 7, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 31, 7, 7, 1}, 3}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 15, 15, 7, 7, 31}, 92}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 31, 7, 7, 1}, 11}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Vacant{}}}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{7, 2, 7, 14, 15, 1, 1, 3, 3, 15}, 73}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 1, 1, 1, 7, 31}, 117}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 1, 1, 3, 3, 7}, 56}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 1, 3, 3, 1, 7}, 56}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 3, 3, 7, 31}, 53}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 15, 15, 7, 1}, 50}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 15, 15, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
                        T.Vacant{}}}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 31, 31, 31, 1}, 22}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 3, 3, 1, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 1, 3, 3, 7}, 44}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 7, 1, 1, 7}, 13}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 3, 3, 7, 7, 1}, 91}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 7, 15, 15, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 31, 31, 31, 1}, 26}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 1, 1, 1, 7, 1}, 123}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}},
                  T.Vacant{}},
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 15, 15, 7, 7, 1}, 70}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 6, 15, 1, 1, 3, 3, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 1, 1, 1, 7, 31}, 109}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 31, 31, 31, 31}, 20}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 1, 3, 3, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 7, 15, 15, 31}, 60}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 7, 15, 15, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 31, 14, 3, 1, 1, 15, 15, 15}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 1, 7, 1, 1, 7}, 9}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 15, 15, 7, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                    T.Vacant{}},
                  T.Vacant{}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 1, 3, 3, 1, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 1, 1, 3, 3, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 7, 7, 7, 7}, 16}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 1, 1, 3, 3, 7}, 36}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 14, 31, 1, 1, 3, 3, 15}, 65}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 15, 15, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 31, 7, 7, 31}, 21}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 31}, 92}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 31, 31, 31, 7, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 1, 1, 1, 7, 1}, 119}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 3, 3, 7, 1}, 55}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 3, 3, 7, 7, 1}, 87}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 31}, 60}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 7, 1, 7, 31}, 120}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 15, 15, 7, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 7, 15, 15, 1}, 38}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 31, 31, 31, 1}, 30}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}}}},
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 31}, 125}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 1, 1, 1, 7, 31}, 105}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 15, 15, 7, 7, 1}, 78}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 1, 7, 7, 7, 7}, 24}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 7, 1, 7, 31}, 96}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 3, 3, 1, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 6, 3, 3, 1, 1, 3, 15}, 49}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 1, 1, 1, 7, 1}, 107}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 1, 1, 1, 7, 31}, 121}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}}},
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 1, 1, 1, 7, 31}, 105}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 31, 7, 7, 1}, 15}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 31, 31, 31, 7, 1}, 30}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 7, 7, 7, 7}, 12}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 15, 15, 7, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 7, 1, 7, 1}, 114}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 7, 1, 7, 31}, 116}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 31, 7, 7, 1}, 7}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 15, 15, 7, 7, 31}, 92}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                          T.Vacant{}}},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 7, 7, 7, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 3, 3, 7, 1}, 47}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 7, 1, 7, 1}, 118}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 31, 31, 31, 7, 1}, 14}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 31, 31, 31, 7, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 15, 15, 7, 1}, 38}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Fork{
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 7, 7, 7, 1, 7}, 4}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 7, 1, 7, 31}, 112}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}},
                              T.Vacant{}},
                            T.Vacant{}},
                          T.Bucket{[T.Entry{G.State{G.Board{2, 7, 7, 14, 15, 3, 1, 1, 3, 15}, 41}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                      T.Vacant{}},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 1, 7, 7, 7, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 1, 7, 1, 1, 7}, 5}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 7, 15, 15, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 15, 15, 7, 1}, 70}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 7, 1, 7, 31}, 104}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 3, 3, 7, 31}, 61}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 1, 1, 1, 7, 1}, 111}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}},
                      T.Vacant{}}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 3, 3, 1, 1, 7}, 80}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 1, 3, 3, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 3, 3, 7, 7, 1}, 75}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 1, 1, 1, 7, 31}, 97}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 7, 1, 7, 31}, 96}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}},
                      T.Vacant{}},
                    T.Vacant{}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 31, 7, 7, 1}, 31}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 15, 15, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 3, 3, 1, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 7, 15, 15, 1}, 46}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 31, 31, 31, 1}, 14}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                              T.Vacant{}}},
                          T.Vacant{}}}}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 1, 1, 3, 3, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 6, 15, 1, 7, 1, 1, 7}, 1}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 7, 1, 7, 31}, 96}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 3, 3, 7, 7, 1}, 95}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 1, 3, 3, 1, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 7, 15, 15, 31}, 60}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 3, 3, 7, 7, 1}, 75}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 3, 3, 7, 7, 1}, 91}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 1, 1, 1, 7, 31}, 101}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 31, 7, 7, 1}, 19}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 31, 7, 7, 1}, 3}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 15, 15, 7, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Vacant{}}}}}}},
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
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 1, 1, 1, 7, 1}, 99}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 7, 1, 7, 1}, 98}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 7, 15, 15, 1}, 62}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Vacant{}},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 3, 3, 7, 7, 31}, 93}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                T.Vacant{}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 7, 1, 7, 1}, 98}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Fork{
                                T.Fork{
                                  T.Vacant{},
                                  T.Fork{
                                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 1, 1, 1, 7, 1}, 103}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 31, 31, 31, 7, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                                T.Vacant{}},
                              T.Vacant{}}},
                          T.Vacant{}}},
                      T.Vacant{}},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 31, 7, 7, 31}, 29}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Vacant{}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 7, 1, 7, 1}, 114}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 15, 15, 7, 1}, 58}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 7, 7, 7, 1, 7}, 24}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 3, 6, 7, 1, 1, 3, 3, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 3, 3, 7, 1}, 63}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 2, 7, 1, 1, 3, 3, 15}, 77}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 31, 31, 31, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 7, 1, 7, 31}, 116}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 15, 15, 7, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Fork{
                              T.Vacant{},
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 3, 6, 7, 1, 3, 3, 1, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 15, 15, 7, 7, 1}, 90}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}},
                            T.Vacant{}}},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 1, 3, 3, 1, 7}, 88}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                      T.Vacant{}}}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 15, 15, 7, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 15, 15, 7, 1}, 90}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 6, 3, 1, 1, 15, 15, 15}, 88}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 1, 1, 1, 7, 31}, 109}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                              T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 1, 1, 3, 3, 7}, 56}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                          T.Vacant{}}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 31, 31, 31, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 3, 3, 7, 1}, 59}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 3, 6, 7, 1, 3, 3, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                        T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 1, 3, 3, 1, 7}, 56}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 7, 1, 7, 1}, 106}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 2, 7, 1, 1, 3, 3, 15}, 69}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 7, 15, 15, 1}, 58}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Fork{
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 15, 15, 7, 1}, 70}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                                T.Fork{
                                  T.Vacant{},
                                  T.Fork{
                                    T.Vacant{},
                                    T.Fork{
                                      T.Fork{
                                        T.Fork{
                                          T.Vacant{},
                                          T.Fork{
                                            T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 7, 15, 15, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                                            T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 6, 15, 1, 3, 3, 1, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                                        T.Vacant{}},
                                      T.Vacant{}}}}},
                              T.Vacant{}},
                            T.Vacant{}}},
                        T.Vacant{}},
                      T.Vacant{}}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 7, 1, 7, 31}, 112}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{7, 14, 31, 14, 15, 1, 1, 15, 15, 15}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 31, 31, 31, 1}, 18}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 15, 15, 7, 7, 1}, 94}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 6, 3, 1, 1, 15, 15, 15}, 80}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 14, 31, 14, 7, 3, 1, 1, 3, 15}, 33}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 7, 15, 15, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Fork{
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 15, 15, 7, 1}, 38}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 6, 15, 1, 3, 3, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                              T.Vacant{}},
                            T.Vacant{}}},
                        T.Vacant{}}},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 3, 3, 31, 31, 31}, 92}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 7, 1, 7, 1}, 118}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 7, 7, 7, 1, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 31, 31, 31, 7, 31}, 28}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 3, 3, 7, 7, 1}, 79}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 14, 31, 1, 1, 15, 15, 15}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 1, 3, 3, 1, 7}, 36}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 31, 31, 31, 7, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 6, 3, 1, 1, 3, 3, 15}, 89}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 7, 7, 7, 7}, 16}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                              T.Vacant{}}},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 1, 3, 3, 1, 7}, 36}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                        T.Vacant{}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 1, 1, 1, 7, 1}, 123}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 1, 1, 3, 3, 7}, 36}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                      T.Fork{
                        T.Fork{
                          T.Fork{
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 1, 1, 1, 7, 1}, 107}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                              T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 15, 15, 7, 1}, 90}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                            T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 7, 7, 7, 1, 7}, 12}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                          T.Vacant{}},
                        T.Vacant{}}},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 7, 7, 7, 1, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 7, 1, 7, 1}, 98}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 1}, 127}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 3, 3, 1, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 15, 15, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 15, 15, 7, 1}, 58}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 1, 1, 1, 7, 31}, 105}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 1, 3, 3, 1, 7}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 15, 15, 7, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                      T.Vacant{}},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 1, 3, 3, 1, 7}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 1, 1, 1, 7, 1}, 107}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 14, 31, 14, 7, 1, 1, 15, 15, 15}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 31, 14, 3, 3, 1, 1, 3, 15}, 33}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{7, 6, 15, 6, 3, 1, 7, 1, 1, 7}, 1}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 7, 1, 7, 31}, 108}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 7, 15, 15, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 1, 1, 1, 7, 31}, 97}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 6, 3, 3, 1, 1, 3, 15}, 57}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 3, 3, 7, 7, 1}, 87}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
                        T.Vacant{}},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 31, 31, 31, 1}, 6}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 7, 7, 7, 1, 7}, 16}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                  T.Vacant{}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Fork{
                              T.Fork{
                                T.Fork{
                                  T.Fork{
                                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 3, 3, 7, 7, 1}, 83}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 31, 31, 31, 7, 1}, 14}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                                  T.Vacant{}},
                                T.Vacant{}},
                              T.Vacant{}},
                            T.Vacant{}},
                          T.Vacant{}}},
                      T.Vacant{}},
                    T.Vacant{}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 7, 15, 15, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 15, 15, 7, 7, 1}, 86}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                    T.Vacant{}}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 6, 3, 1, 1, 3, 3, 15}, 81}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 1, 1, 1, 7, 31}, 105}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 1, 1, 1, 7, 31}, 97}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]}}},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 7, 1, 7, 1}, 126}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 3, 3, 7, 1}, 51}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
                  T.Vacant{}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 3, 3, 7, 1}, 35}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 7, 7, 7, 1, 7}, 12}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Vacant{}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 31, 7, 7, 1}, 3}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 31, 31, 31, 7, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Fork{
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 15, 15, 7, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                              T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 31, 31, 31, 7, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                            T.Vacant{}},
                          T.Vacant{}},
                        T.Vacant{}}}}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 31, 7, 7, 31}, 29}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 7, 1, 7, 31}, 104}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 1, 7, 7, 7, 7}, 24}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                    T.Vacant{}},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 7, 15, 15, 1}, 50}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 3, 3, 31, 31, 31}, 84}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 31, 31, 31, 7, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 31, 31, 31, 1}, 26}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 7, 15, 15, 1}, 42}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 7, 15, 15, 31}, 52}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 1, 1, 1, 7, 31}, 97}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 7, 1, 7, 1}, 122}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 15, 15, 7, 7, 1}, 82}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 7, 1, 7, 1}, 106}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 7, 15, 15, 1}, 54}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 2, 7, 1, 1, 15, 15, 15}, 68}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 3, 3, 7, 1}, 39}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{2, 7, 7, 14, 15, 1, 1, 3, 3, 15}, 73}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 7, 1, 7, 1}, 106}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 7, 15, 15, 1}, 34}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 15, 15, 7, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 2, 7, 1, 1, 15, 15, 15}, 76}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 31, 31, 31, 7, 1}, 6}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 1, 7, 7, 7, 7}, 4}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 3, 3, 1, 7}, 80}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                      T.Vacant{}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 1, 1, 1, 7, 1}, 115}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 7, 7, 7, 1, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 3, 3, 1, 7}, 80}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 31, 31, 31, 7, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 3, 3, 1, 7}, 48}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 15, 15, 7, 7, 31}, 84}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 15, 15, 7, 7, 1}, 66}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 1, 3, 3, 7}, 48}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 31, 7, 7, 31}, 21}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 31, 31, 31, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 1, 3, 3, 7}, 48}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{6, 15, 3, 6, 7, 3, 3, 1, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 31, 7, 7, 1}, 11}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                          T.Vacant{}}},
                      T.Vacant{}}},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 3, 3, 1, 7}, 48}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 15, 15, 7, 7, 1}, 74}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}}}}}}},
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
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 31, 7, 7, 1}, 27}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 31, 7, 7, 1}, 23}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 15, 15, 7, 7, 1}, 86}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}}}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 7, 7, 7, 7}, 12}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{2, 7, 31, 14, 3, 1, 1, 15, 15, 15}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 1, 1, 1, 7, 31}, 113}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 7, 7, 7, 1, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 1, 1, 1, 7, 1}, 99}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 3, 3, 1, 7}, 44}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                      T.Vacant{}},
                    T.Vacant{}},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 3, 3, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 7, 15, 15, 31}, 52}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 31, 31, 31, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 7, 1, 1, 7}, 9}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 3, 3, 7, 7, 1}, 67}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{7, 2, 7, 14, 15, 1, 1, 15, 15, 15}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
                  T.Vacant{}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 3, 3, 1, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 31, 31, 31, 1}, 2}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 1, 3, 3, 7}, 40}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 7, 1, 7, 31}, 104}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 31, 31, 31, 7, 1}, 6}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 3, 3, 1, 7}, 76}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}}},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 7, 1, 7, 31}, 104}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}}}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{14, 31, 7, 14, 15, 1, 1, 15, 15, 15}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 7, 1, 7, 31}, 120}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 31, 31, 31, 1}, 10}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}}}},
                    T.Vacant{}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 7, 15, 15, 1}, 50}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{2, 7, 31, 14, 3, 1, 1, 3, 3, 15}, 73}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 7, 15, 15, 1}, 54}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 14, 31, 1, 1, 15, 15, 15}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 7, 1, 7, 1}, 106}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 1n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 7, 1, 1, 7}, 1}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 3, 3, 31, 31, 31}, 84}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 31, 7, 7, 1}, 31}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 15, 15, 7, 7, 1}, 82}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 2n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 7, 1, 1, 7}, 17}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]}},
                  T.Vacant{}},
                T.Vacant{}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 15, 15, 7, 7, 31}, 84}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Fork{
                            T.Fork{
                              T.Vacant{},
                              T.Fork{
                                T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 3, 3, 1, 1, 7}, 72}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 3, 3, 7, 1}, 35}, T.Reply{P.AtlasMove{G.R0{}, 6n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}},
                            T.Vacant{}},
                          T.Vacant{}},
                        T.Vacant{}},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 7, 1, 7, 1}, 110}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 2n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 3, 3, 7, 7, 1}, 67}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                        T.Vacant{}}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 3, 3, 7, 7, 1}, 83}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 1, 1, 1, 7, 1}, 99}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 3, 3, 1, 7}, 64}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}}}]}},
                          T.Vacant{}},
                        T.Vacant{}}},
                    T.Vacant{}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 3, 3, 7, 7, 31}, 85}, T.Reply{P.AtlasMove{G.R0{}, 7n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 1, 7, 7, 7, 7}, 8}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}}}]},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 7, 1, 7, 31}, 124}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R90{}, 0n}, P.AtlasMove{G.R90{}, 3n}, P.AtlasMove{G.R270{}, 6n}, P.AtlasMove{G.R270{}, 7n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 3, 3, 7, 7, 1}, 67}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}}}}},
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 31, 14, 3, 1, 1, 3, 3, 15}, 65}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 3, 3, 1, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 5n}, P.AtlasMove{G.R0{}, 0n}}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 3, 3, 7, 7, 1}, 75}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R90{}, 5n}}}]}},
                        T.Vacant{}}},
                    T.Vacant{}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 1, 1, 1, 7, 1}, 99}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                    T.Fork{
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Vacant{},
                            T.Fork{
                              T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 1, 1, 1, 7, 1}, 107}, T.Reply{P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R90{}, 9n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 5n}, P.AtlasMove{G.R0{}, 5n}}}]},
                              T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 1, 3, 3, 7}, 32}, T.Reply{P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R0{}, 0n}, P.AtlasMove{G.R180{}, 6n}, P.AtlasMove{G.R0{}, 0n}}}]}}}}},
                      T.Vacant{}}}}}}}}}}}
