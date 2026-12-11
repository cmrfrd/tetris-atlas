import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/StrategyTable.bend as T

# Part 3 of the Wiring strategy table (Proofs/WiringTable.bend): 154 decision states.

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
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 7, 1, 7, 31}, 108}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r90_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 3, 3, 3, 1, 1}, 32}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 3, 3, 1, 1, 3}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]}}},
              T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 7, 7, 15, 15, 1}, 34}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 1, 1, 1, 7, 31}, 97}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 3, 15, 3}, 13}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 6, 3, 3, 1, 1, 3, 15}, 57}, T.Reply{move_r0_6(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r90_6(), move_r0_0()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 3, 3, 7, 7, 1}, 87}, T.Reply{move_r0_5(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]}}},
                    T.Vacant{}},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 7, 31, 31, 31, 1}, 6}, T.Reply{move_r0_0(), move_r90_9(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 7, 7, 7, 1, 7}, 16}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]}}}},
              T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 6, 3, 0, 0, 0, 0, 0}, 123}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r90_0(), move_r0_7(), move_r0_7()}}]}}},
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
                                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 3, 3, 7, 7, 1}, 83}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r90_5()}}]},
                                T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 6, 15, 31, 31, 31, 7, 1}, 14}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                              T.Vacant{}},
                            T.Vacant{}},
                          T.Vacant{}},
                        T.Vacant{}},
                      T.Vacant{}}},
                  T.Vacant{}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 7, 15, 15, 1}, 34}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 15, 15, 7, 7, 1}, 86}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_5()}}]}},
                T.Vacant{}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 6, 3, 1, 1, 3, 3, 15}, 81}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r90_5()}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 1, 1, 1, 7, 31}, 105}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 1, 1, 1, 7, 31}, 97}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]}}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 7, 1, 7, 1}, 126}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r90_0(), move_r90_3(), move_r270_6(), move_r270_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 3, 3, 7, 1}, 51}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r90_6(), move_r0_0()}}]}}}}},
              T.Vacant{}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 7, 3, 3, 7, 1}, 35}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 7, 7, 7, 1, 7}, 12}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 0, 0, 0, 0, 0, 0, 0}, 103}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 31, 7, 7, 1}, 3}, T.Reply{move_r0_7(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 31, 31, 31, 7, 1}, 2}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 15, 15, 7, 7, 1}, 66}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 31, 31, 31, 7, 1}, 10}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                        T.Vacant{}},
                      T.Vacant{}},
                    T.Vacant{}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 31, 7, 7, 31}, 29}, T.Reply{move_r0_7(), move_r0_0(), move_r90_3(), move_r90_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 7, 1, 7, 31}, 104}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 2, 1, 1, 7, 7, 7, 7}, 24}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]}}}},
                T.Vacant{}},
              T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 7, 7, 15, 15, 1}, 50}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r180_6(), move_r0_0()}}]}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 3, 1, 1}, 36}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 0, 0, 0, 0, 0}, 105}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}},
                    T.Vacant{}},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 3, 15, 3}, 15}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 3, 1, 1}, 36}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 3, 3, 31, 31, 31}, 84}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]}},
                  T.Vacant{}}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 31, 31, 31, 7, 1}, 2}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 14, 7, 7, 31, 31, 31, 1}, 26}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r270_2(), move_r0_0(), move_r0_0()}}]}}},
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 1, 1, 3}, 68}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 7, 15, 15, 1}, 42}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]}}}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 7, 15, 15, 31}, 52}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_6(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 1, 1, 3}, 68}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]}},
              T.Vacant{}}}}},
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
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 1, 1, 1, 7, 31}, 97}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{31, 14, 0, 6, 3, 3, 3, 0, 0, 0}, 98}, T.Reply{move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 3, 15, 3}, 30}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r0_0(), move_r0_0()}}]}}},
                  T.Vacant{}}}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 7, 1, 7, 1}, 122}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r270_6(), move_r270_7()}}]},
              T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 15, 15, 7, 7, 1}, 82}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_5()}}]}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 7, 1, 7, 1}, 106}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 3, 15, 3}, 14}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 3, 1, 1}, 37}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]}},
              T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 7, 15, 15, 1}, 54}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_6(), move_r0_0()}}]}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 3, 2, 7, 1, 1, 15, 15, 15}, 68}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 7, 3, 3, 7, 1}, 39}, T.Reply{move_r0_6(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 7, 14, 15, 1, 1, 3, 3, 15}, 73}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 1, 1, 3}, 69}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 7, 1, 7, 1}, 106}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 7, 7, 15, 15, 1}, 34}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 15, 15, 7, 7, 1}, 66}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{7, 2, 3, 2, 7, 1, 1, 15, 15, 15}, 76}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}}},
                  T.Vacant{}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 6, 15, 31, 31, 31, 7, 1}, 6}, T.Reply{move_r0_0(), move_r90_9(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 0, 3, 1, 7, 7, 7, 7}, 4}, T.Reply{move_r0_0(), move_r0_0(), move_r90_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 3, 3, 1, 7}, 80}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_6()}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 3, 15, 3}, 12}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 1, 1, 1, 7, 1}, 115}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_5(), move_r0_5()}}]},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 3, 15, 3}, 24}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r90_0(), move_r0_0(), move_r0_0()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 7, 7, 7, 1, 7}, 8}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}}},
                  T.Vacant{}},
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 3, 3, 1, 7}, 80}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r180_6()}}]}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 31, 31, 31, 7, 1}, 2}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 3, 3, 1, 7}, 48}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r180_5(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 15, 15, 7, 7, 31}, 84}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_5()}}]}}},
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 15, 15, 7, 7, 1}, 66}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 1, 3, 3, 7}, 48}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r180_6(), move_r0_0()}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 31, 7, 7, 31}, 21}, T.Reply{move_r0_7(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 31, 31, 31, 1}, 10}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}},
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 1, 3, 3, 7}, 48}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_2(), move_r180_6(), move_r0_0()}}]},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{6, 15, 3, 6, 7, 3, 3, 1, 1, 7}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 7, 31, 7, 7, 1}, 11}, T.Reply{move_r0_7(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}},
                      T.Vacant{}}},
                  T.Vacant{}}},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 1, 2, 1, 1, 3, 3, 1, 7}, 48}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_2(), move_r180_5(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 15, 15, 7, 7, 1}, 74}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]}}}}}}}},
    T.Fork{
      T.Fork{
        T.Fork{
          T.Fork{
            T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 3, 1, 1}, 44}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 1, 1, 3}, 88}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r90_0(), move_r0_0(), move_r90_7()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 15, 6, 3, 3, 3, 3, 1, 1}, 56}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r90_0(), move_r90_8(), move_r0_0()}}]}}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 3, 3, 1, 1, 3}, 76}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 31, 7, 7, 1}, 27}, T.Reply{move_r0_7(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 31, 7, 7, 1}, 23}, T.Reply{move_r0_7(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}}}},
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 15, 15, 7, 7, 1}, 86}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_5()}}]}}}},
          T.Fork{
            T.Fork{
              T.Vacant{},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 0, 3, 1, 7, 7, 7, 7}, 12}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 1, 1, 3}, 78}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 31, 14, 3, 1, 1, 15, 15, 15}, 72}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 1, 1, 1, 7, 31}, 113}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_5(), move_r0_5()}}]},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 7, 7, 7, 1, 7}, 8}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 3, 3, 3, 1, 1}, 46}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]}}}}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 1, 1, 1, 7, 1}, 99}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 3, 3, 1, 7}, 44}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r90_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 1, 1, 3}, 94}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r0_0(), move_r90_7()}}]}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 3, 3, 1, 7}, 72}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 7, 7, 15, 15, 31}, 52}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_6(), move_r0_0()}}]}}}},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 31, 31, 31, 1}, 10}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_1(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 6, 3, 0, 0, 0, 0, 0}, 107}, T.Reply{move_r0_5(), move_r90_2(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]},
                    T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 3, 3, 3, 1, 1}, 62}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r90_8(), move_r0_0()}}]}}}}},
            T.Fork{
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 0, 0, 3, 3, 0, 0, 0}, 116}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r270_0(), move_r0_7(), move_r0_7()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{3, 0, 3, 6, 7, 1, 7, 1, 1, 7}, 9}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}},
                    T.Bucket{[T.Entry{G.State{G.Board{30, 63, 63, 30, 7, 3, 3, 7, 7, 1}, 67}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}},
                  T.Bucket{[T.Entry{G.State{G.Board{7, 2, 7, 14, 15, 1, 1, 15, 15, 15}, 72}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_1(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}},
              T.Bucket{[T.Entry{G.State{G.Board{3, 6, 0, 0, 0, 3, 3, 0, 0, 0}, 118}, T.Reply{move_r0_0(), move_r90_2(), move_r90_3(), move_r0_0(), move_r270_0(), move_r0_7(), move_r0_7()}}]}}},
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 3, 3, 1, 7}, 40}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 31, 31, 31, 1}, 2}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{0, 3, 15, 6, 1, 1, 1, 3, 3, 7}, 40}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]}},
                T.Fork{
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{6, 15, 63, 30, 7, 7, 7, 1, 7, 31}, 104}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 6, 15, 31, 31, 31, 7, 1}, 6}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{0, 3, 1, 0, 3, 1, 3, 3, 1, 7}, 76}, T.Reply{move_r0_0(), move_r0_0(), move_r0_2(), move_r90_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]}}},
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 7, 1, 7, 31}, 104}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Bucket{[T.Entry{G.State{G.Board{14, 31, 7, 14, 15, 1, 1, 15, 15, 15}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 14, 7, 7, 7, 1, 7, 31}, 120}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r270_6(), move_r270_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 30, 31, 7, 31, 31, 31, 1}, 10}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 0, 0, 3, 15, 3}, 5}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 7, 7, 15, 15, 1}, 50}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r270_2(), move_r180_6(), move_r0_0()}}]}},
                      T.Vacant{}}}},
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 31, 14, 3, 1, 1, 3, 3, 15}, 73}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}}}}},
      T.Fork{
        T.Fork{
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 7, 7, 15, 15, 1}, 54}, T.Reply{move_r0_0(), move_r90_9(), move_r90_3(), move_r0_0(), move_r90_3(), move_r180_6(), move_r0_0()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{15, 14, 7, 14, 31, 1, 1, 15, 15, 15}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}},
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 0, 0, 3, 3, 3, 15, 3}, 4}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{15, 6, 15, 30, 31, 7, 7, 1, 7, 1}, 106}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r90_1(), move_r0_0(), move_r270_6(), move_r270_7()}}]}},
                T.Vacant{}}},
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{6, 15, 15, 6, 1, 1, 7, 1, 1, 7}, 1}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
              T.Fork{
                T.Vacant{},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 3, 3, 31, 31, 31}, 84}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 0, 0, 3, 3, 3, 15, 3}, 4}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]}}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 31, 7, 7, 1}, 31}, T.Reply{move_r0_7(), move_r90_9(), move_r90_3(), move_r90_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 14, 7, 15, 15, 7, 7, 1}, 82}, T.Reply{move_r0_0(), move_r90_9(), move_r0_0(), move_r0_0(), move_r270_2(), move_r0_0(), move_r180_5()}}]}},
                T.Bucket{[T.Entry{G.State{G.Board{7, 6, 3, 2, 1, 1, 7, 1, 1, 7}, 17}, T.Reply{move_r0_7(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r0_0()}}]}},
              T.Bucket{[T.Entry{G.State{G.Board{14, 31, 15, 6, 3, 0, 0, 0, 0, 0}, 97}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}},
            T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 6, 3, 3, 3, 1, 1, 3}, 72}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]}}},
        T.Fork{
          T.Fork{
            T.Fork{
              T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 3, 1, 1}, 47}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{30, 63, 7, 2, 1, 15, 15, 7, 7, 31}, 84}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r180_5()}}]},
                T.Fork{
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Fork{
                          T.Vacant{},
                          T.Fork{
                            T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 3, 3, 1, 1, 7}, 72}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5()}}]},
                            T.Bucket{[T.Entry{G.State{G.Board{30, 63, 15, 30, 31, 7, 3, 3, 7, 1}, 35}, T.Reply{move_r0_6(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_6(), move_r0_0()}}]}}},
                        T.Vacant{}},
                      T.Vacant{}},
                    T.Vacant{}},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 6, 15, 7, 7, 1, 7, 1}, 110}, T.Reply{move_r0_0(), move_r90_9(), move_r0_2(), move_r90_0(), move_r0_0(), move_r270_6(), move_r270_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 3, 3, 7, 7, 1}, 67}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}},
                    T.Vacant{}}}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{2, 7, 0, 0, 0, 0, 0, 1, 1, 3}, 79}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 14, 7, 3, 3, 7, 7, 1}, 83}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]}},
                T.Vacant{}},
              T.Fork{
                T.Fork{
                  T.Vacant{},
                  T.Fork{
                    T.Fork{
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{31, 30, 63, 30, 15, 1, 1, 1, 7, 1}, 99}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                        T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 3, 3, 1, 7}, 64}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6()}}]}},
                      T.Vacant{}},
                    T.Vacant{}}},
                T.Vacant{}}}},
          T.Fork{
            T.Fork{
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{31, 30, 15, 2, 1, 3, 3, 7, 7, 31}, 85}, T.Reply{move_r0_7(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_3(), move_r0_0(), move_r90_5()}}]},
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{3, 0, 1, 6, 15, 1, 7, 7, 7, 7}, 8}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0()}}]},
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{6, 15, 7, 2, 1, 7, 7, 1, 7, 31}, 124}, T.Reply{move_r0_0(), move_r0_0(), move_r90_3(), move_r90_0(), move_r90_3(), move_r270_6(), move_r270_7()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 3, 3, 7, 7, 1}, 67}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}}}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 1, 1, 3}, 77}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r0_0(), move_r90_7()}}]},
                T.Bucket{[T.Entry{G.State{G.Board{14, 31, 31, 14, 3, 1, 1, 3, 3, 15}, 65}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}}},
            T.Fork{
              T.Fork{
                T.Fork{
                  T.Bucket{[T.Entry{G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 127}, T.Reply{move_r0_5(), move_r90_2(), move_r90_3(), move_r90_0(), move_r90_0(), move_r0_7(), move_r0_7()}}]},
                  T.Fork{
                    T.Fork{
                      T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 3, 3, 1, 7}, 32}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_5(), move_r0_0()}}]},
                      T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 3, 3, 7, 7, 1}, 75}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r90_5()}}]}},
                    T.Vacant{}}},
                T.Vacant{}},
              T.Fork{
                T.Bucket{[T.Entry{G.State{G.Board{15, 30, 63, 30, 31, 1, 1, 1, 7, 1}, 99}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                T.Fork{
                  T.Fork{
                    T.Vacant{},
                    T.Fork{
                      T.Vacant{},
                      T.Fork{
                        T.Bucket{[T.Entry{G.State{G.Board{2, 7, 15, 0, 0, 0, 0, 3, 1, 1}, 45}, T.Reply{move_r0_5(), move_r0_0(), move_r90_3(), move_r90_0(), move_r0_0(), move_r90_8(), move_r0_0()}}]},
                        T.Fork{
                          T.Bucket{[T.Entry{G.State{G.Board{15, 6, 7, 30, 63, 1, 1, 1, 7, 1}, 107}, T.Reply{move_r0_5(), move_r90_9(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_5(), move_r0_5()}}]},
                          T.Bucket{[T.Entry{G.State{G.Board{3, 6, 15, 6, 7, 1, 1, 3, 3, 7}, 32}, T.Reply{move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r180_6(), move_r0_0()}}]}}}}},
                  T.Bucket{[T.Entry{G.State{G.Board{31, 14, 15, 6, 3, 0, 0, 0, 0, 0}, 97}, T.Reply{move_r0_5(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_0(), move_r0_7(), move_r0_7()}}]}}}}}}}}}
