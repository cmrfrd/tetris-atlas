import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place

# 459. Check each fit when the last occupied column is available

def right_aligned(width: Nat,window: Game.Window4) -> Game.Window4:
  match width window:
    case 1n Game.Window4{a,_,_,_}: Game.Window4{0,0,0,a}
    case 2n Game.Window4{a,b,_,_}: Game.Window4{0,0,a,b}
    case 3n Game.Window4{a,b,c,_}: Game.Window4{0,a,b,c}
    case _ _: window

# Guarantees: for every canonical shape, moving the occupied columns to the end of a rolling window preserves the fit decision.
# Why it matters: a width-one, width-two or width-three shape can be rejected before all four columns of its old window are read.
law codec_roof_fit_ready_at_right_edge:
  for +window: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  -shape = Game.shape(piece,rotation)
  {Fit.ending(right_aligned(Place.shape_width(shape),window),shape) == Fit.fits(window,shape) : Bool}

# Guarantees: if a window would anchor a shape on zero padding, the early fit test rejects it.
# Why it matters: short prefixes can use the same schedule without inventing a placement left of the board.
law codec_roof_fit_empty_anchor:
  for +window: Game.Window4
  for +shape: Game.Shape
  for off: {Roof.left_lane(Fit.end_window(Place.shape_width(shape),window)) == 0 : U32}
  {Fit.ending(window,shape) == False{} : Bool}
