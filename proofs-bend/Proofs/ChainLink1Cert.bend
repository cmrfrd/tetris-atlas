import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/WidthCert.bend as W

# The width certificate of link 1 (Proofs/ChainLink1Width.bend): the strategy
# of Proofs/ChainLink1Table.bend, from the same table.txt of the native table
# search (see that file), regrouped by bag mask. Each leaf lists the boards
# reached once the pieces missing from its mask have been played; mask 127
# holds the two layer-1 boards, mask 0 the ten end boards of Chain.layer2().
# Each leaf's nodes form a balanced tree and a slot is a path word in it.
# Absent pieces carry arm_none(), which the check never plays.
#
# Written by scripts/gen-width-cert.py from table.txt.
# 2 roots, 473 decision states, 1438 edges, 10 end boards, 128 leaves, widest leaf 15.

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

def move_r90_9() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 9n}

def move_r180_5() -> P.AtlasMove:
  P.AtlasMove{G.R180{}, 5n}

def move_r180_6() -> P.AtlasMove:
  P.AtlasMove{G.R180{}, 6n}

def move_r270_2() -> P.AtlasMove:
  P.AtlasMove{G.R270{}, 2n}

def move_r270_6() -> P.AtlasMove:
  P.AtlasMove{G.R270{}, 6n}

def move_r270_7() -> P.AtlasMove:
  P.AtlasMove{G.R270{}, 7n}

def arm_none() -> W.Arm:
  W.Arm{P.AtlasMove{G.R0{}, 0n}, 0}

def cert1() -> W.Cert:
  W.Split{
    W.Split{
      W.Split{
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{0,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 15, 6, 3, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                          W.Tip{W.Node{G.Board{3, 6, 15, 6, 7, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                        W.Tip{W.Node{G.Board{7, 6, 3, 6, 15, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{7, 6, 15, 6, 3, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{3, 6, 15, 6, 7, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 3, 6, 15, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                          W.Tip{W.Node{G.Board{6, 15, 3, 6, 7, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                        W.Tip{W.Node{G.Board{6, 15, 15, 6, 1, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 3, 6, 7, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{6, 15, 15, 6, 1, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}}}}},
                W.Leaf{64,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 15, 6, 3, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                          W.Tip{W.Node{G.Board{3, 6, 15, 6, 7, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 6}}}},
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 3, 6, 15, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 1}}},
                          W.Tip{W.Node{G.Board{15, 14, 31, 14, 7, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}}}},
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{15, 14, 7, 14, 31, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 4}}},
                          W.Tip{W.Node{G.Board{7, 14, 31, 14, 15, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 8}}}},
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 15, 6, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}},
                          W.Tip{W.Node{G.Board{3, 6, 15, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 8}}}}}},
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 3, 6, 15, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 4}}},
                          W.Tip{W.Node{G.Board{6, 15, 3, 6, 7, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}}},
                        W.Pair{
                          W.Tip{W.Node{G.Board{6, 15, 15, 6, 1, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 7}}},
                          W.Tip{W.Node{G.Board{14, 31, 7, 14, 15, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 9}}}}},
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{14, 31, 31, 14, 3, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 5}}},
                          W.Tip{W.Node{G.Board{6, 15, 3, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 9}}}},
                        W.Tip{W.Node{G.Board{6, 15, 15, 6, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 5}}}}}}}},
              W.Split{
                W.Leaf{32,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 15, 6, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                          W.Tip{W.Node{G.Board{3, 6, 15, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 6}, arm_none()}}},
                        W.Tip{W.Node{G.Board{7, 6, 3, 6, 15, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 1}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{7, 6, 15, 6, 3, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}},
                        W.Tip{W.Node{G.Board{3, 6, 15, 6, 7, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 8}, arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 6, 3, 6, 15, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 4}, arm_none()}},
                          W.Tip{W.Node{G.Board{6, 15, 3, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}}},
                        W.Tip{W.Node{G.Board{6, 15, 15, 6, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 7}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 3, 6, 7, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 9}, arm_none()}},
                        W.Tip{W.Node{G.Board{6, 15, 15, 6, 1, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 5}, arm_none()}}}}}},
                W.Leaf{96,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 6}, W.Arm{move_r270_7(), 2}}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 14}, W.Arm{move_r270_7(), 6}}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 1}, W.Arm{move_r270_7(), 1}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 11}, W.Arm{move_r270_7(), 3}}},
                      W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 7}, W.Arm{move_r270_7(), 7}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{16,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{7, 6, 3, 2, 1, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{7, 6, 3, 2, 1, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 1, 2, 1, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 5}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 1, 2, 1, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 7}, arm_none(), arm_none()}}}}},
                W.Leaf{80,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{7, 6, 3, 2, 1, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, arm_none(), W.Arm{move_r180_5(), 2}}},
                        W.Tip{W.Node{G.Board{15, 14, 7, 6, 3, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_5(), 0}}}},
                      W.Tip{W.Node{G.Board{7, 6, 3, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 1, 2, 1, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 5}, arm_none(), W.Arm{move_r180_5(), 3}}},
                        W.Tip{W.Node{G.Board{14, 31, 3, 6, 3, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, arm_none(), W.Arm{move_r90_5(), 1}}}},
                      W.Tip{W.Node{G.Board{6, 15, 1, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 7}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{48,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{7, 6, 3, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{7, 6, 3, 2, 1, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 1, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 5}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 1, 2, 1, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 7}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{112,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{8,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{3, 0, 3, 6, 7, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 8}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{3, 0, 1, 6, 15, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 4}, arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{3, 0, 3, 6, 7, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 6}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{3, 0, 1, 6, 15, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 1}, arm_none(), arm_none(), arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{0, 3, 3, 6, 7, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 9}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{0, 3, 15, 6, 1, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 5}, arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{0, 3, 3, 6, 7, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{0, 3, 15, 6, 1, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 7}, arm_none(), arm_none(), arm_none()}}}}}},
                W.Leaf{72,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{3, 0, 3, 6, 7, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 8}, arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                          W.Tip{W.Node{G.Board{3, 0, 1, 6, 15, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 4}, arm_none(), arm_none(), W.Arm{move_r180_5(), 6}}}},
                        W.Tip{W.Node{G.Board{7, 2, 7, 14, 15, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 10}, arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}}},
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{7, 2, 3, 14, 31, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), W.Arm{move_r90_5(), 4}}},
                          W.Tip{W.Node{G.Board{3, 0, 3, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 14}, arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}}},
                        W.Tip{W.Node{G.Board{3, 0, 1, 6, 15, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 1}, arm_none(), arm_none(), W.Arm{move_r180_6(), 4}}}}},
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{0, 3, 3, 6, 7, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 9}, arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}},
                          W.Tip{W.Node{G.Board{0, 3, 15, 6, 1, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 5}, arm_none(), arm_none(), W.Arm{move_r180_5(), 7}}}},
                        W.Tip{W.Node{G.Board{2, 7, 7, 14, 15, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 13}, arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}}},
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{2, 7, 31, 14, 3, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), W.Arm{move_r90_5(), 5}}},
                          W.Tip{W.Node{G.Board{0, 3, 3, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 11}, arm_none(), arm_none(), W.Arm{move_r180_6(), 1}}}},
                        W.Tip{W.Node{G.Board{0, 3, 15, 6, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 7}, arm_none(), arm_none(), W.Arm{move_r180_6(), 5}}}}}}}},
              W.Split{
                W.Leaf{40,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{3, 0, 3, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 8}, arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                        W.Tip{W.Node{G.Board{3, 0, 1, 6, 15, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 4}, arm_none(), W.Arm{move_r180_5(), 6}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{3, 0, 3, 6, 7, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 6}, arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}},
                        W.Tip{W.Node{G.Board{3, 0, 1, 6, 15, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 1}, arm_none(), W.Arm{move_r180_6(), 4}, arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{0, 3, 3, 6, 7, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 9}, arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}},
                        W.Tip{W.Node{G.Board{0, 3, 15, 6, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 5}, arm_none(), W.Arm{move_r180_5(), 7}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{0, 3, 3, 6, 7, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r180_6(), 1}, arm_none()}},
                        W.Tip{W.Node{G.Board{0, 3, 15, 6, 1, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 7}, arm_none(), W.Arm{move_r180_6(), 5}, arm_none()}}}}}},
                W.Leaf{104,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), W.Arm{move_r270_6(), 10}, W.Arm{move_r270_7(), 2}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r270_6(), 6}, W.Arm{move_r270_7(), 6}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r270_6(), 11}, W.Arm{move_r270_7(), 3}}},
                      W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r270_6(), 7}, W.Arm{move_r270_7(), 7}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{24,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{3, 0, 1, 2, 1, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 4}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{3, 0, 1, 2, 1, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 6}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{0, 3, 1, 2, 1, 1, 7, 7, 7, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 5}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{0, 3, 1, 2, 1, 7, 7, 7, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, W.Arm{move_r270_2(), 7}, arm_none(), arm_none()}}}}},
                W.Leaf{88,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{3, 0, 1, 2, 1, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 8}, arm_none(), W.Arm{move_r180_5(), 2}}},
                        W.Tip{W.Node{G.Board{7, 2, 3, 6, 3, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 4}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_5(), 0}}}},
                      W.Tip{W.Node{G.Board{3, 0, 1, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 6}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{0, 3, 1, 2, 1, 3, 3, 1, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 9}, arm_none(), W.Arm{move_r180_5(), 3}}},
                        W.Tip{W.Node{G.Board{2, 7, 3, 6, 3, 1, 1, 15, 15, 15}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 5}, W.Arm{move_r270_2(), 3}, arm_none(), W.Arm{move_r90_5(), 1}}}},
                      W.Tip{W.Node{G.Board{0, 3, 1, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, W.Arm{move_r270_2(), 7}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{56,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{3, 0, 1, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 4}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{3, 0, 1, 2, 1, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 6}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{0, 3, 1, 2, 1, 1, 3, 3, 1, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 5}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{0, 3, 1, 2, 1, 1, 1, 3, 3, 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, W.Arm{move_r270_2(), 7}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{120,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 7, 1, 7, 31}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}}},
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{4,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{7, 6, 3, 0, 3, 1, 7, 7, 7, 7}, arm_none(), arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{7, 6, 3, 0, 3, 7, 7, 7, 1, 7}, arm_none(), arm_none(), W.Arm{move_r90_2(), 2}, arm_none(), arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 1, 0, 3, 1, 7, 7, 7, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 9}, arm_none(), arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 1, 0, 3, 7, 7, 7, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 3}, arm_none(), arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{68,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{7, 6, 3, 0, 3, 3, 3, 1, 1, 7}, arm_none(), arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                        W.Tip{W.Node{G.Board{15, 14, 7, 2, 7, 1, 1, 15, 15, 15}, arm_none(), arm_none(), W.Arm{move_r90_2(), 12}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}}},
                      W.Tip{W.Node{G.Board{7, 6, 3, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r90_2(), 6}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 1, 0, 3, 3, 3, 1, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 9}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}},
                        W.Tip{W.Node{G.Board{14, 31, 3, 2, 7, 1, 1, 15, 15, 15}, arm_none(), arm_none(), W.Arm{move_r0_2(), 13}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}}},
                      W.Tip{W.Node{G.Board{6, 15, 1, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 11}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{36,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{7, 6, 3, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{7, 6, 3, 0, 3, 1, 1, 3, 3, 7}, arm_none(), arm_none(), W.Arm{move_r90_2(), 2}, arm_none(), arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 1, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 9}, arm_none(), arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 1, 0, 3, 1, 1, 3, 3, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 3}, arm_none(), arm_none(), W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{100,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{20,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 31, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 31, 31, 31, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 31, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 31, 31, 31, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r90_3(), 3}, arm_none(), arm_none()}}}}},
                W.Leaf{84,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 3, 3, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, arm_none(), W.Arm{move_r90_3(), 4}, arm_none(), W.Arm{move_r90_5(), 0}}},
                        W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 15, 15, 7, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r180_5(), 2}}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 3, 3, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 5}, arm_none(), W.Arm{move_r90_3(), 5}, arm_none(), W.Arm{move_r90_5(), 1}}},
                        W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 15, 15, 7, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r180_5(), 3}}}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{52,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 7, 15, 15, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 7, 15, 15, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r90_3(), 3}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{116,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{12,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{3, 0, 1, 0, 3, 1, 7, 7, 7, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{3, 0, 1, 0, 3, 7, 7, 7, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 2}, W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{0, 3, 1, 0, 3, 1, 7, 7, 7, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{0, 3, 1, 0, 3, 7, 7, 7, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 3}, W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{76,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{3, 0, 1, 0, 3, 3, 3, 1, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                        W.Tip{W.Node{G.Board{7, 2, 3, 2, 7, 1, 1, 15, 15, 15}, arm_none(), arm_none(), W.Arm{move_r0_2(), 4}, W.Arm{move_r0_0(), 4}, arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}}},
                      W.Tip{W.Node{G.Board{3, 0, 1, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 10}, W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{0, 3, 1, 0, 3, 3, 3, 1, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}},
                        W.Tip{W.Node{G.Board{2, 7, 3, 2, 7, 1, 1, 15, 15, 15}, arm_none(), arm_none(), W.Arm{move_r0_2(), 5}, W.Arm{move_r90_0(), 5}, arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}}},
                      W.Tip{W.Node{G.Board{0, 3, 1, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 11}, W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{44,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{3, 0, 1, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{3, 0, 1, 0, 3, 1, 1, 3, 3, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 2}, W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{0, 3, 1, 0, 3, 1, 3, 3, 1, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{0, 3, 1, 0, 3, 1, 1, 3, 3, 7}, arm_none(), arm_none(), W.Arm{move_r0_2(), 3}, W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{108,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{28,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 31, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 31, 31, 31, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 31, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 31, 31, 31, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 3}, W.Arm{move_r90_0(), 3}, W.Arm{move_r90_3(), 3}, arm_none(), arm_none()}}}}},
                W.Leaf{92,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 3, 3, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 4}, arm_none(), W.Arm{move_r90_5(), 0}}},
                        W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 15, 15, 7, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 4}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r180_5(), 2}}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 3, 3, 31, 31, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 5}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 5}, arm_none(), W.Arm{move_r90_5(), 1}}},
                        W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 15, 15, 7, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 5}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r180_5(), 3}}}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 3}, W.Arm{move_r90_0(), 3}, W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{60,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 7, 15, 15, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 2}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 7, 15, 15, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 3}, W.Arm{move_r90_0(), 3}, W.Arm{move_r90_3(), 3}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{124,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 7, 1, 7, 31}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}}}},
      W.Split{
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{2,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                          W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 8}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                        W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 6}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                          W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 9}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                        W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 5}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 7}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}}}}},
                W.Leaf{66,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                          W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 8}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 6}}}},
                        W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 1}}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 6}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 14}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 8}}}}},
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 4}}},
                          W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 9}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}}},
                        W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 5}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 7}}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 11}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 9}}},
                        W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 7}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 5}}}}}}}},
              W.Split{
                W.Leaf{34,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                          W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 8}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 6}, arm_none()}}},
                        W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 1}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 6}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 8}, arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Pair{
                          W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 4}, arm_none()}},
                          W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 9}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}}},
                        W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 5}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 7}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 9}, arm_none()}},
                        W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 7}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 5}, arm_none()}}}}}},
                W.Leaf{98,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 6}, W.Arm{move_r270_7(), 6}}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 1}, W.Arm{move_r270_7(), 1}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}},
                      W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_6(), 7}, W.Arm{move_r270_7(), 7}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{18,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 5}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), W.Arm{move_r270_2(), 7}, arm_none(), arm_none()}}}}},
                W.Leaf{82,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, arm_none(), W.Arm{move_r180_5(), 2}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 5}, arm_none(), W.Arm{move_r180_5(), 3}}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), W.Arm{move_r270_2(), 7}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{50,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 4}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 5}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), W.Arm{move_r270_2(), 7}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{114,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{10,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 8}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 4}, arm_none(), W.Arm{move_r0_0(), 4}, arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r90_1(), 6}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 6}, arm_none(), W.Arm{move_r0_0(), 1}, arm_none(), arm_none(), arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 9}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 5}, arm_none(), W.Arm{move_r90_0(), 5}, arm_none(), arm_none(), arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 7}, arm_none(), W.Arm{move_r90_0(), 7}, arm_none(), arm_none(), arm_none()}}}}}},
                W.Leaf{74,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 8}, arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                        W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 8}, arm_none(), W.Arm{move_r0_0(), 4}, arm_none(), arm_none(), W.Arm{move_r180_5(), 6}}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 10}, arm_none(), W.Arm{move_r90_1(), 6}, arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}},
                        W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 6}, arm_none(), W.Arm{move_r0_0(), 1}, arm_none(), arm_none(), W.Arm{move_r180_6(), 4}}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 9}, arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}},
                        W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 9}, arm_none(), W.Arm{move_r90_0(), 5}, arm_none(), arm_none(), W.Arm{move_r180_5(), 7}}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 11}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), W.Arm{move_r180_6(), 1}}},
                        W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 7}, arm_none(), W.Arm{move_r90_0(), 7}, arm_none(), arm_none(), W.Arm{move_r180_6(), 5}}}}}}}},
              W.Split{
                W.Leaf{42,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 8}, arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                        W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 4}, arm_none(), W.Arm{move_r0_0(), 4}, arm_none(), W.Arm{move_r180_5(), 6}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r90_1(), 6}, arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}},
                        W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 6}, arm_none(), W.Arm{move_r0_0(), 1}, arm_none(), W.Arm{move_r180_6(), 4}, arm_none()}}}},
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 9}, arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}},
                        W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 5}, arm_none(), W.Arm{move_r90_0(), 5}, arm_none(), W.Arm{move_r180_5(), 7}, arm_none()}}},
                      W.Pair{
                        W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r180_6(), 1}, arm_none()}},
                        W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 7}, arm_none(), W.Arm{move_r90_0(), 7}, arm_none(), W.Arm{move_r180_6(), 5}, arm_none()}}}}}},
                W.Leaf{106,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r270_6(), 6}, W.Arm{move_r270_7(), 6}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}},
                      W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r270_6(), 7}, W.Arm{move_r270_7(), 7}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{26,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 4}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 6}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 5}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, W.Arm{move_r270_2(), 7}, arm_none(), arm_none()}}}}},
                W.Leaf{90,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 4}, arm_none(), W.Arm{move_r180_5(), 2}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 6}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 5}, arm_none(), W.Arm{move_r180_5(), 3}}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, W.Arm{move_r270_2(), 7}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{58,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 4}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 6}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 5}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, W.Arm{move_r270_2(), 7}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{122,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}}},
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{6,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_2(), 2}, arm_none(), arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 9}, arm_none(), arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r0_2(), 3}, arm_none(), arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{70,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_2(), 2}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 9}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r0_2(), 3}, arm_none(), arm_none(), arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{38,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_2(), 2}, arm_none(), arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 9}, arm_none(), arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r0_2(), 3}, arm_none(), arm_none(), W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{102,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{22,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r90_3(), 3}, arm_none(), arm_none()}}}}},
                W.Leaf{86,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 4}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r180_5(), 2}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 5}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r180_5(), 3}}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{54,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r90_3(), 3}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{118,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{14,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r0_2(), 2}, W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r0_2(), 3}, W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{78,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), W.Arm{move_r180_5(), 2}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r0_2(), 2}, W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), W.Arm{move_r180_5(), 3}}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r0_2(), 3}, W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{46,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r0_2(), 2}, W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r0_2(), 3}, W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{110,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{30,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_3(), 2}, W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 31, 31, 31, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 31, 31, 31, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r90_3(), 3}, W.Arm{move_r90_0(), 3}, W.Arm{move_r90_3(), 3}, arm_none(), arm_none()}}}}},
                W.Leaf{94,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 4}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r180_5(), 2}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_3(), 2}, W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r180_6(), 0}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 15, 15, 7, 7, 1}, arm_none(), W.Arm{move_r90_9(), 5}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r180_5(), 3}}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r90_3(), 3}, W.Arm{move_r90_0(), 3}, W.Arm{move_r90_3(), 3}, arm_none(), W.Arm{move_r180_6(), 1}}}}}}},
              W.Split{
                W.Leaf{62,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r180_5(), 2}, arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 2}, W.Arm{move_r90_3(), 2}, W.Arm{move_r0_0(), 2}, W.Arm{move_r90_3(), 2}, W.Arm{move_r180_6(), 0}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 15, 15, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r180_5(), 3}, arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 7, 15, 15, 1}, arm_none(), W.Arm{move_r90_9(), 3}, W.Arm{move_r90_3(), 3}, W.Arm{move_r90_0(), 3}, W.Arm{move_r90_3(), 3}, W.Arm{move_r180_6(), 1}, arm_none()}}}}},
                W.Leaf{126,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r270_6(), 2}, W.Arm{move_r270_7(), 2}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 7, 1, 7, 1}, arm_none(), W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r270_6(), 3}, W.Arm{move_r270_7(), 3}}}}}}}}}}},
    W.Split{
      W.Split{
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{1,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{7, 6, 15, 6, 3, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{3, 6, 15, 6, 7, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 8}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                      W.Tip{W.Node{G.Board{7, 6, 3, 6, 15, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 3, 6, 7, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 9}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 15, 6, 1, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 5}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{65,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 14, 31, 14, 7, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                        W.Tip{W.Node{G.Board{7, 14, 31, 14, 15, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 8}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 4}}}},
                      W.Tip{W.Node{G.Board{15, 14, 7, 14, 31, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{14, 31, 7, 14, 15, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 9}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}},
                      W.Tip{W.Node{G.Board{14, 31, 31, 14, 3, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 5}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 3}}}}}}},
              W.Split{
                W.Leaf{33,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{15, 14, 31, 14, 7, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                        W.Tip{W.Node{G.Board{7, 14, 31, 14, 15, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 8}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 4}, arm_none()}}},
                      W.Tip{W.Node{G.Board{15, 14, 7, 14, 31, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 2}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{14, 31, 7, 14, 15, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 9}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}},
                      W.Tip{W.Node{G.Board{14, 31, 31, 14, 3, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 5}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 3}, arm_none()}}}}},
                W.Leaf{97,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 4}, W.Arm{move_r0_5(), 4}}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 2}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 2}, W.Arm{move_r0_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}},
                      W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 3}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 3}, W.Arm{move_r0_5(), 3}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{17,
                  W.Pair{
                    W.Tip{W.Node{G.Board{7, 6, 3, 2, 1, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 1, 2, 1, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, arm_none(), arm_none()}}}},
                W.Leaf{81,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 14, 7, 6, 3, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{14, 31, 3, 6, 3, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{49,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 14, 7, 6, 3, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{14, 31, 3, 6, 3, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{113,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{9,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{3, 0, 3, 6, 7, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 0}, arm_none(), arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{3, 0, 1, 6, 15, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 4}, arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{0, 3, 3, 6, 7, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{0, 3, 15, 6, 1, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 5}, arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{73,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{7, 2, 7, 14, 15, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                      W.Tip{W.Node{G.Board{7, 2, 3, 14, 31, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 8}, arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), W.Arm{move_r90_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{2, 7, 7, 14, 15, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}},
                      W.Tip{W.Node{G.Board{2, 7, 31, 14, 3, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 9}, arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), W.Arm{move_r90_5(), 3}}}}}}},
              W.Split{
                W.Leaf{41,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{7, 2, 7, 14, 15, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 0}, arm_none(), arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                      W.Tip{W.Node{G.Board{7, 2, 3, 14, 31, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 4}, arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r90_6(), 2}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{2, 7, 7, 14, 15, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}},
                      W.Tip{W.Node{G.Board{2, 7, 31, 14, 3, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 5}, arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r90_6(), 3}, arm_none()}}}}},
                W.Leaf{105,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 2}, arm_none(), arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r0_5(), 2}, W.Arm{move_r0_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}},
                      W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 3}, arm_none(), arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r0_5(), 3}, W.Arm{move_r0_5(), 3}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{25,
                  W.Pair{
                    W.Tip{W.Node{G.Board{3, 0, 1, 2, 1, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 0}, arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{0, 3, 1, 2, 1, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, arm_none(), arm_none()}}}},
                W.Leaf{89,
                  W.Pair{
                    W.Tip{W.Node{G.Board{7, 2, 3, 6, 3, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{2, 7, 3, 6, 3, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{57,
                  W.Pair{
                    W.Tip{W.Node{G.Board{7, 2, 3, 6, 3, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 0}, arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{2, 7, 3, 6, 3, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{121,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}}},
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{5,
                  W.Pair{
                    W.Tip{W.Node{G.Board{7, 6, 3, 0, 3, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 0}, arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 1, 0, 3, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), arm_none(), arm_none()}}}},
                W.Leaf{69,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 14, 7, 2, 7, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 0}, arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{14, 31, 3, 2, 7, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{37,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 14, 7, 2, 7, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 0}, arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{14, 31, 3, 2, 7, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{101,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{21,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 31, 7, 7, 31}, W.Arm{move_r0_7(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 31, 7, 7, 31}, W.Arm{move_r0_7(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}}}},
                W.Leaf{85,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 3, 3, 7, 7, 31}, W.Arm{move_r0_7(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 3, 3, 7, 7, 31}, W.Arm{move_r0_7(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{53,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 3, 3, 7, 31}, W.Arm{move_r0_6(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 3, 3, 7, 31}, W.Arm{move_r0_6(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{117,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{13,
                  W.Pair{
                    W.Tip{W.Node{G.Board{3, 0, 1, 0, 3, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 0}, arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{0, 3, 1, 0, 3, 1, 7, 1, 1, 7}, W.Arm{move_r0_7(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), arm_none()}}}},
                W.Leaf{77,
                  W.Pair{
                    W.Tip{W.Node{G.Board{7, 2, 3, 2, 7, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 0}, arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{2, 7, 3, 2, 7, 1, 1, 3, 3, 15}, W.Arm{move_r0_5(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{45,
                  W.Pair{
                    W.Tip{W.Node{G.Board{7, 2, 3, 2, 7, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 0}, arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{2, 7, 3, 2, 7, 3, 1, 1, 3, 15}, W.Arm{move_r0_6(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{109,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{29,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 31, 7, 7, 31}, W.Arm{move_r0_7(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 31, 7, 7, 31}, W.Arm{move_r0_7(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}}}},
                W.Leaf{93,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 3, 3, 7, 7, 31}, W.Arm{move_r0_7(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 3, 3, 7, 7, 31}, W.Arm{move_r0_7(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{61,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 3, 3, 7, 31}, W.Arm{move_r0_6(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 3, 3, 7, 31}, W.Arm{move_r0_6(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{125,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 31}, W.Arm{move_r0_5(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}}}},
      W.Split{
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{3,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 8}, W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 4}, W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 9}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 5}, W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{67,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 8}, W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 4}}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 4}, W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 9}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}},
                      W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 5}, W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 3}}}}}}},
              W.Split{
                W.Leaf{35,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 8}, W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 4}, arm_none()}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 4}, W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 2}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 9}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}},
                      W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 5}, W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_6(), 3}, arm_none()}}}}},
                W.Leaf{99,
                  W.Pair{
                    W.Pair{
                      W.Pair{
                        W.Tip{W.Node{G.Board{31, 30, 63, 30, 15, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                        W.Tip{W.Node{G.Board{15, 30, 63, 30, 31, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 4}, W.Arm{move_r90_9(), 4}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 4}, W.Arm{move_r0_5(), 4}}}},
                      W.Tip{W.Node{G.Board{31, 30, 15, 30, 63, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 2}, W.Arm{move_r90_9(), 2}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 2}, W.Arm{move_r0_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{30, 63, 15, 30, 31, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}},
                      W.Tip{W.Node{G.Board{30, 63, 63, 30, 7, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 3}, W.Arm{move_r90_9(), 3}, arm_none(), arm_none(), arm_none(), W.Arm{move_r0_5(), 3}, W.Arm{move_r0_5(), 3}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{19,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, arm_none(), arm_none()}}}},
                W.Leaf{83,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{51,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{115,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 14, 7, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), arm_none(), W.Arm{move_r90_3(), 2}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 14, 7, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), arm_none(), W.Arm{move_r270_2(), 3}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{11,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 4}, W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 5}, W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), arm_none()}}}}},
                W.Leaf{75,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 4}, W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), arm_none(), W.Arm{move_r90_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}},
                      W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 5}, W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), arm_none(), W.Arm{move_r90_5(), 3}}}}}}},
              W.Split{
                W.Leaf{43,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 4}, W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r90_6(), 2}, arm_none()}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}},
                      W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 5}, W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r90_6(), 3}, arm_none()}}}}},
                W.Leaf{107,
                  W.Pair{
                    W.Pair{
                      W.Tip{W.Node{G.Board{15, 6, 15, 30, 31, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r90_1(), 4}, arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                      W.Tip{W.Node{G.Board{15, 6, 7, 30, 63, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 2}, W.Arm{move_r90_9(), 2}, arm_none(), W.Arm{move_r0_0(), 2}, arm_none(), W.Arm{move_r0_5(), 2}, W.Arm{move_r0_5(), 2}}}},
                    W.Pair{
                      W.Tip{W.Node{G.Board{6, 15, 15, 30, 31, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}},
                      W.Tip{W.Node{G.Board{6, 15, 63, 30, 7, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 3}, W.Arm{move_r90_9(), 3}, arm_none(), W.Arm{move_r90_0(), 3}, arm_none(), W.Arm{move_r0_5(), 3}, W.Arm{move_r0_5(), 3}}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{27,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, arm_none(), arm_none()}}}},
                W.Leaf{91,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{59,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{123,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 14, 7, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, arm_none(), W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 2}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 14, 7, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, arm_none(), W.Arm{move_r90_0(), 1}, W.Arm{move_r270_2(), 3}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}}},
        W.Split{
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{7,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), arm_none(), arm_none()}}}},
                W.Leaf{71,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{39,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{103,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 6, 15, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_2(), 0}, arm_none(), arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 6, 15, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, arm_none(), arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{23,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}}}},
                W.Leaf{87,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{55,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{119,
                  W.Pair{
                    W.Tip{W.Node{G.Board{31, 30, 15, 2, 1, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_3(), 0}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{30, 63, 7, 2, 1, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_3(), 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}},
          W.Split{
            W.Split{
              W.Split{
                W.Leaf{15,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), arm_none()}}}},
                W.Leaf{79,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{47,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{111,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 6, 15, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r0_2(), 0}, W.Arm{move_r0_0(), 0}, arm_none(), W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 6, 15, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r0_2(), 1}, W.Arm{move_r90_0(), 1}, arm_none(), W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}},
            W.Split{
              W.Split{
                W.Leaf{31,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 31, 7, 7, 1}, W.Arm{move_r0_7(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), arm_none()}}}},
                W.Leaf{95,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, arm_none(), W.Arm{move_r90_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 3, 3, 7, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, arm_none(), W.Arm{move_r90_5(), 1}}}}}},
              W.Split{
                W.Leaf{63,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r90_6(), 0}, arm_none()}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 7, 3, 3, 7, 1}, W.Arm{move_r0_6(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_6(), 1}, arm_none()}}}},
                W.Leaf{127,
                  W.Pair{
                    W.Tip{W.Node{G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 0}, W.Arm{move_r90_9(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_0(), 0}, W.Arm{move_r90_3(), 0}, W.Arm{move_r0_5(), 0}, W.Arm{move_r0_5(), 0}}},
                    W.Tip{W.Node{G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r90_9(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r90_0(), 1}, W.Arm{move_r90_3(), 1}, W.Arm{move_r0_5(), 1}, W.Arm{move_r0_5(), 1}}}}}}}}}}}}
