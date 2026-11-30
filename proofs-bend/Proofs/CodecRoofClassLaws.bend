import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofClass.bend as Class
import ../Tetris/Equality.bend as In
import ../Tetris/Game.bend as Game

# 102. Local placement equivalence of roof column classes

def Observation(+left: U32, +right: U32, +raw: U32, +shift: Nat) -> Data:
  {Class.observe(left, raw, shift) == Class.observe(right, raw, shift) : U32}

def ColumnAt(+count: Nat, +left: U32, +right: U32) -> Type:
  {Game.height(left) == Game.height(right) : Nat}
    & (@+raw: U32 -> @+shift: Nat -> In.Member(U32, raw, Class.lanes()) ->
      {Nat.is_lt(shift, count) == True{} : Bool} -> Observation(left, right, raw, shift))

def Column(left: U32, right: U32) -> Type:
  ColumnAt(33n, left, right)

# Guarantees: the selected representative preserves height and every observation for the canonical lane set and all possible shifts.
law codec_roof_class_representative_exact:
  for +raw: U32
  Column(raw, Class.representative(raw))

def WindowMatch(+left: Game.Window4, +right: Game.Window4) -> Type:
  Game.Window4{a,b,c,d} = left
  Game.Window4{p,q,r,s} = right
  Column(a,p) & Column(b,q) & Column(c,r) & Column(d,s)

def map_window(+count: Nat, window: Game.Window4) -> Game.Window4:
  Game.Window4{a,b,c,d} = window
  Game.Window4{Class.representative_at(count,a),Class.representative_at(count,b),Class.representative_at(count,c),Class.representative_at(count,d)}

# Guarantees: replacing four columns by representatives preserves the original canonical placement test.
law codec_roof_class_candidate_exact:
  for +left: Game.Window4
  for +right: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for same: WindowMatch(left,right)
  {Roof.candidate(left,Game.shape(piece,rotation)) == Roof.candidate(right,Game.shape(piece,rotation)) : Bool}

# Guarantees: the concrete representative conversion changes no canonical placement decision.
law codec_roof_class_reduce_exact:
  for +window: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Roof.candidate(window,Game.shape(piece,rotation)) ==
    Roof.candidate(map_window(33n,window),Game.shape(piece,rotation)) : Bool}

# Guarantees: checking at least 33 shifts preserves the canonical placement decision in a window of column representatives.
# Why it matters: a fixed native observation bound can be verified via a symbolic bound without expanding the closed loop.
law codec_roof_class_reduce_at_exact:
  for +largest: Nat
  for +window: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +enough: {Nat.is_le(32n,largest) == True{} : Bool}
  {Roof.candidate(window,Game.shape(piece,rotation)) ==
    Roof.candidate(map_window(1n+largest,window),Game.shape(piece,rotation)) : Bool}
