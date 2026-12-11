import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/StrategyTable.bend as T

# Part 0 of the Wiring strategy table (Proofs/WiringTable.bend): 163 decision states.

def move_r0_0() -> P.AtlasMove:
  P.AtlasMove{G.R0{}, 0n}

def move_r0_2() -> P.AtlasMove:
  P.AtlasMove{G.R0{}, 2n}

def move_r0_5() -> P.AtlasMove:
  P.AtlasMove{G.R0{}, 5n}

def move_r0_6() -> P.AtlasMove:
  P.AtlasMove{G.R0{}, 6n}

def move_r0_7() -> P.AtlasMove:
  P.AtlasMove{G.R0{}, 7n}

def move_r90_0() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 0n}

def move_r90_1() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 1n}

def move_r90_2() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 2n}

def move_r90_3() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 3n}

def move_r90_5() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 5n}

def move_r90_6() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 6n}

def move_r90_7() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 7n}

def move_r90_8() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 8n}

def move_r90_9() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 9n}

def move_r180_5() -> P.AtlasMove:
  P.AtlasMove{G.R180{}, 5n}

def move_r180_6() -> P.AtlasMove:
  P.AtlasMove{G.R180{}, 6n}

def move_r270_0() -> P.AtlasMove:
  P.AtlasMove{G.R270{}, 0n}

def move_r270_2() -> P.AtlasMove:
  P.AtlasMove{G.R270{}, 2n}

def move_r270_6() -> P.AtlasMove:
  P.AtlasMove{G.R270{}, 6n}

def move_r270_7() -> P.AtlasMove:
  P.AtlasMove{G.R270{}, 7n}

def part() -> T.Table:
  T.Fork{
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 7, 1, 1, 7}, 13}, T.Reply{move_r0_7(), move_r0_0(), move_r0_2(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 3, 3, 1, 7}, 76}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 3, 3, 0, 0, 0}, 96}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 3, 3, 1, 7}, 40}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r180_5(), move_r0_0()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 3, 3, 7, 7, 1}, 67}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 3, 3, 7, 7, 1}, 95}, T.Reply{move_r0_5(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 3, 15, 3}, 1}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 1, 3, 3, 7}, 40}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r180_6(), move_r0_0()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 31}, 84}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_6()}}]}}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 1, 1, 3}, 73}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 31, 31, 31, 1}, 14}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 7, 7, 7, 1, 7}, 4}, T.Reply{move_r0_0(), move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 3, 1, 1}, 41}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 31, 31, 31, 1}, 6}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 7, 1, 7, 31}, 100}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]}}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 3, 3, 7, 7, 1}, 71}, T.Reply{move_r0_5(), move_r90_9(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 3, 3, 1, 7}, 72}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r0_0(), move_r180_6()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 31}, 52}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_5(), move_r0_0()}}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 7, 1, 1, 7}, 9}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 3, 3, 1, 7}, 44}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 1, 1, 1, 7, 31}, 97}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]}},
                    T.Vacant{}},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 31, 31, 31, 7, 1}, 18}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 7, 15, 15, 1}, 46}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 1, 3, 3, 7}, 44}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 1, 7, 1, 1, 7}, 25}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 0, 0, 0}, 100}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 3, 15, 3}, 31}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r0_0(), move_r0_0()}}]}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 7, 1, 7, 1}, 98}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 3, 3, 7, 31}, 61}, T.Reply{move_r0_6(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r90_6(), move_r0_0()}}]}},
                    T.Vacant{}}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 0, 0, 0}, 100}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}},
              T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 15, 15, 7, 1}, 46}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 1, 1, 3}, 71}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 1, 1, 3}, 91}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r90_0(), move_r0_0(), move_r90_7()}}]}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 3, 1, 1}, 59}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r90_0(), move_r90_8(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 15, 15, 7, 1}, 78}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]}}}},
            T.Fork{
              T.Vacant{},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 3, 1, 1}, 39}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 3, 15, 3}, 1}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 3, 3, 7, 1}, 47}, T.Reply{move_r0_6(), move_r90_9(), move_r0_2(), move_r90_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 1, 1, 1, 7, 1}, 103}, T.Reply{move_r0_5(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 31}, 60}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r90_3(), move_r180_5(), move_r0_0()}}]}}},
                T.Vacant{}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 1, 1, 3}, 66}, T.Reply{move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 0, 0, 0}, 101}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{7, 6, 15, 6, 3, 3, 3, 1, 1, 7}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 31, 31, 31, 7, 1}, 22}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}},
                    T.Vacant{}}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 3, 15, 3}, 20}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r270_0(), move_r0_0(), move_r0_0()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 31, 31, 31, 1}, 2}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                  T.Vacant{}},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 3, 1, 1}, 34}, T.Reply{move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 31, 31, 31, 7, 31}, 20}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}}}},
                  T.Vacant{}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 2, 7, 3, 1, 1, 3, 15}, 45}, T.Reply{move_r0_6(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 15, 15, 7, 7, 1}, 78}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 7, 31, 7, 7, 1}, 15}, T.Reply{move_r0_7(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 31}, 92}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r90_3(), move_r0_0(), move_r180_6()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 31, 31, 31, 1}, 30}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}}},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 31, 31, 31, 1}, 18}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 7, 1, 7, 31}, 124}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r270_6(), move_r270_7()}}]}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 7, 1, 7, 1}, 98}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 7, 1, 1, 7}, 1}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                  T.Vacant{}}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 1, 7, 1, 1, 7}, 9}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 31, 31, 31, 7, 1}, 26}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 1, 7, 7, 7, 7}, 4}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 1}, 86}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_6()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 3, 3, 7, 1}, 43}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r90_1(), move_r0_0(), move_r90_6(), move_r0_0()}}]}}}}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 7, 1, 7, 1}, 102}, T.Reply{move_r0_0(), move_r90_9(), move_r90_2(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 3, 15, 3}, 11}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 2, 7, 3, 1, 1, 3, 15}, 37}, T.Reply{move_r0_6(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 3, 3, 1, 7}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 31}, 125}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_5(), move_r0_5()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 31, 31, 31, 7, 31}, 28}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 3, 3, 1, 7}, 32}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 1, 1, 1, 7, 1}, 115}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_5(), move_r0_5()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 7, 7, 7, 1, 7}, 24}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]}}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 3, 3, 7, 7, 1}, 67}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 1, 3, 3, 7}, 32}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]}},
                    T.Vacant{}}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 1}, 54}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_5(), move_r0_0()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 3, 15, 3}, 22}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r0_0(), move_r270_0(), move_r0_0(), move_r0_0()}}]}},
                    T.Vacant{}}}}},
            T.Bucket{[T.Entry{G.State{G.Board{0, 3, 7, 2, 1, 1, 1, 1, 7, 1}, 8}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}}}},
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 31, 7, 7, 1}, 3}, T.Reply{move_r0_7(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 2, 1, 3, 3, 1, 1, 7}, 88}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_5()}}]}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 7, 1, 7, 31}, 100}, T.Reply{move_r0_0(), move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 31, 31, 31, 7, 1}, 18}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]}}},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 1, 1, 1, 7, 31}, 113}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_5(), move_r0_5()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 31, 31, 31, 7, 1}, 26}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 31, 31, 31, 7, 1}, 30}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r90_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}},
                  T.Vacant{}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 2, 7, 1, 1, 15, 15, 15}, 76}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 31}, 52}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_5(), move_r0_0()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 7, 14, 15, 3, 1, 1, 3, 15}, 33}, T.Reply{move_r0_6(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 3, 1, 1}, 43}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 31, 7, 7, 1}, 3}, T.Reply{move_r0_7(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                T.Vacant{}},
              T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 3, 3, 7, 1}, 35}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 3, 3, 7, 7, 1}, 75}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r90_1(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{7, 2, 7, 14, 15, 3, 1, 1, 3, 15}, 41}, T.Reply{move_r0_6(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r90_6(), move_r0_0()}}]}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 31}, 84}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_6()}}]},
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 1, 1, 3}, 75}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 0, 0, 0}, 126}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r0_7(), move_r0_7()}}]}},
                        T.Vacant{}},
                      T.Vacant{}}}},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 1}, 127}, T.Reply{move_r0_5(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_5(), move_r0_5()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 3, 6, 3, 1, 1, 3, 3, 15}, 89}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r90_0(), move_r270_2(), move_r0_0(), move_r90_5()}}]}},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 7, 15, 15, 1}, 58}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r270_2(), move_r180_6(), move_r0_0()}}]}},
                  T.Vacant{}}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 0, 0, 0}, 108}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 1, 1, 1, 7, 31}, 101}, T.Reply{move_r0_5(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 31, 31, 31, 31}, 28}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 3, 1, 1}, 54}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r0_0(), move_r270_0(), move_r90_8(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 3, 15, 3}, 2}, T.Reply{move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 1}, 94}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r90_0(), move_r90_3(), move_r0_0(), move_r180_6()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 15, 15, 7, 1}, 34}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]}}},
              T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 1, 1, 3}, 86}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r0_0(), move_r270_0(), move_r0_0(), move_r90_7()}}]}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 1, 1, 3}, 84}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r270_0(), move_r0_0(), move_r90_7()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 3, 3, 1, 1, 7}, 76}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r90_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 0, 0, 0}, 110}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 31, 31, 31, 7, 1}, 22}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}}}}},
                  T.Vacant{}},
                T.Vacant{}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 0, 0, 0}, 120}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r90_0(), move_r0_7(), move_r0_7()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 3, 3, 31, 31, 31}, 92}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 31, 31, 31, 7, 31}, 20}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 31, 14, 3, 3, 1, 1, 3, 15}, 41}, T.Reply{move_r0_6(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 3, 1, 1}, 52}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r270_0(), move_r90_8(), move_r0_0()}}]},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 7, 1, 7, 31}, 96}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 1}, 62}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r90_0(), move_r90_3(), move_r180_5(), move_r0_0()}}]}},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 7, 1, 7, 1}, 126}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r270_6(), move_r270_7()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 15, 15, 7, 1}, 66}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]}}},
                    T.Vacant{}}}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 0, 0, 0}, 111}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{0, 3, 3, 6, 7, 3, 3, 1, 1, 7}, 72}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]}},
              T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 3, 3, 7, 7, 1}, 71}, T.Reply{move_r0_5(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 3, 3, 7, 1}, 39}, T.Reply{move_r0_6(), move_r90_9(), move_r90_2(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 7, 1, 1, 7}, 17}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 14, 31, 14, 7, 1, 1, 3, 3, 15}, 65}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 30, 63, 7, 7, 1, 7, 31}, 96}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 3, 1, 1}, 63}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r90_8(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 15, 15, 7, 7, 1}, 90}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r270_2(), move_r0_0(), move_r180_5()}}]}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 1, 1, 3}, 65}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 6, 15, 3, 3, 1, 1, 7}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 0, 0, 0}, 109}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}}}},
                T.Vacant{}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 3, 1, 1}, 33}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 1, 1, 3}, 95}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r0_0(), move_r90_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 7, 3, 3, 7, 1}, 63}, T.Reply{move_r0_6(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r90_6(), move_r0_0()}}]}},
                    T.Vacant{}}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 6, 3, 1, 1, 15, 15, 15}, 88}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 3, 15, 3}, 9}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                  T.Vacant{}},
                T.Vacant{}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 15, 15, 7, 1}, 74}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 15, 15, 7, 1}, 66}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 1}, 54}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_5(), move_r0_0()}}]}}},
              T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 3, 3, 7, 1}, 43}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 15, 15, 7, 1}, 42}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 14, 31, 3, 1, 1, 3, 15}, 33}, T.Reply{move_r0_6(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 15, 15, 7, 1}, 34}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 3, 3, 7, 1}, 59}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r90_6(), move_r0_0()}}]}}},
              T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 31, 7, 7, 1}, 19}, T.Reply{move_r0_7(), move_r90_9(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 15, 15, 7, 1}, 42}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 0, 3, 3, 3, 1, 1, 7}, 68}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 3, 15, 3}, 27}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r90_0(), move_r0_0(), move_r0_0()}}]}}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 3, 15, 3}, 7}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                      T.Fork{
                        T.Vacant{},
                        T.Fork{
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 1, 1, 1, 7, 1}, 99}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 1}, 86}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_6()}}]}},
                          T.Vacant{}}}},
                    T.Vacant{}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 15, 15, 7, 1}, 66}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 3, 1, 1}, 33}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]}}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 14, 31, 1, 1, 3, 3, 15}, 73}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 3, 3, 0, 0, 0}, 104}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 7, 1, 7, 1}, 102}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]}},
                    T.Vacant{}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 2, 1, 3, 3, 7, 7, 31}, 93}, T.Reply{move_r0_7(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 6, 3, 1, 1, 3, 3, 15}, 81}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 2, 7, 1, 1, 15, 15, 15}, 68}, T.Reply{move_r0_0(), move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}}}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 1, 1, 3}, 65}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 15, 15, 7, 1}, 74}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]}}},
                  T.Vacant{}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 15, 15, 7, 1}, 34}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]},
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 3, 3, 7, 1}, 43}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{7, 14, 31, 14, 15, 1, 1, 3, 3, 15}, 65}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}},
                        T.Vacant{}}},
                    T.Vacant{}}}}}}}}}}
