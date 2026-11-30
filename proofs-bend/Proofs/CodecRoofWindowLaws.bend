import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./CodecRoofBandLaws.bend as Band

# 93. Whole-window invariance from five retained cells

type ColumnSame<-a: U32, -b: U32> is Data:
  Same{height: {Game.height(a) == Game.height(b) : Nat},
    upper: {U32.shrn(a, Band.cut(a)) == U32.shrn(b, Band.cut(a)) : U32}}

def at(window: Game.Window4, index: Nat) -> U32:
  match window index:
    case Game.Window4{a,b,c,d} 0n: a
    case Game.Window4{a,b,c,d} 1n: b
    case Game.Window4{a,b,c,d} 2n: c
    case Game.Window4{a,b,c,d} _: d

type WindowSame<-a: Game.Window4, -b: Game.Window4> is Data:
  SameWindow{
    first: ColumnSame<at(a, 0n), at(b, 0n)>,
    second: ColumnSame<at(a, 1n), at(b, 1n)>,
    third: ColumnSame<at(a, 2n), at(b, 2n)>,
    fourth: ColumnSame<at(a, 3n), at(b, 3n)>
  }

# Guarantees: for any canonical piece and rotation, the local candidate decision depends only on the column heights and their top five cells.
# Why it matters: the filter can replace raw 20-bit lanes with a finite set of symbols without changing the placement test.
law codec_roof_five_cell_candidate:
  for +left: Game.Window4
  for +right: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for first: {Nat.is_le(Game.height(Roof.left_lane(left)), 20n) == True{} : Bool}
  for same: WindowSame<left, right>
  {Roof.candidate(left, Game.shape(piece, rotation)) == Roof.candidate(right, Game.shape(piece, rotation)) : Bool}
