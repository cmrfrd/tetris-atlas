import Base
import ../Tetris/BagFamily.bend as F
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Training/BoardEnvelope.bend as E

# Equal heights do not preserve full rows. The two boards differ only in a
# buried hole in the left column; the horizontal I lands identically.
def left_hole_high() -> G.Board:
  G.Board{5,1,1,1,1,1,0,0,0,0}

def left_hole_low() -> G.Board:
  G.Board{6,1,1,1,1,1,0,0,0,0}

law equal_skyline_can_clear_different_rows:
  {F.rows(left_hole_high(), P.AtlasMove{G.R0{},6n}, G.I{}) == 1 : U32} &
  {F.rows(left_hole_low(), P.AtlasMove{G.R0{},6n}, G.I{}) == 0 : U32}
def equal_skyline_can_clear_different_rows():
  ({==}, {==})

law reject_omitted_bag_draws:
  {F.verify(F.Survive{}, E.Bounded{6n,2n}, 1n, [G.empty()], F.Replies{[]}) == False{} : Bool}
def reject_omitted_bag_draws():
  {==}

law reject_finish_before_bag_boundary:
  {F.verify(F.Survive{}, E.Bounded{6n,2n}, 1n, [G.empty()], F.Finish{}) == False{} : Bool}
def reject_finish_before_bag_boundary():
  {==}
