import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofClass.bend as Class
import ../Tetris/Equality.bend as In
import ../Tetris/Game.bend as Game

# 102. Local placement equivalence of roof column classes

def Observation(+left: U32, +right: U32, +raw: U32, +shift: Nat) -> Data:
  {Class.observe(left, raw, shift) == Class.observe(right, raw, shift) : U32}

def Column(+left: U32, +right: U32) -> Type:
  {Game.height(left) == Game.height(right) : Nat}
    & (@+raw: U32 -> @+shift: Nat -> In.Member(U32, raw, Class.lanes()) ->
      {Nat.is_lt(shift, 33n) == True{} : Bool} -> Observation(left, right, raw, shift))

# Guarantees: the selected representative preserves height and every observation for the canonical lane set and all possible shifts.
law codec_roof_class_representative_exact:
  for +raw: U32
  Column(raw, Class.representative(raw))

def WindowMatch(+left: Game.Window4, +right: Game.Window4) -> Type:
  Game.Window4{a,b,c,d} = left
  Game.Window4{p,q,r,s} = right
  Column(a,p) & Column(b,q) & Column(c,r) & Column(d,s)

# Guarantees: replacing four columns by representatives preserves the original canonical placement test.
law codec_roof_class_candidate_exact:
  for +left: Game.Window4
  for +right: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for same: WindowMatch(left,right)
  {Roof.candidate(left,Game.shape(piece,rotation)) == Roof.candidate(right,Game.shape(piece,rotation)) : Bool}

def reduce_window(window: Game.Window4) -> Game.Window4:
  Game.Window4{a,b,c,d} = window
  Game.Window4{Class.representative(a),Class.representative(b),Class.representative(c),Class.representative(d)}

# Guarantees: the concrete representative conversion changes no canonical placement decision.
law codec_roof_class_reduce_exact:
  for +window: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Roof.candidate(window,Game.shape(piece,rotation)) ==
    Roof.candidate(reduce_window(window),Game.shape(piece,rotation)) : Bool}
