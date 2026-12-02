import Base
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ./CodecRoofClassLaws.bend as Geometry

# 460. Guarded column summaries at the right edge

# Guarantees: guarded column symbols preserve the actual right-edge fit gate for every canonical shape.
# Why it matters: the counter can rely on the compact last-three-column key without changing this decision.
law codec_roof_fit_ending_guarded:
  for +left: Game.Window4
  for +right: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for columns: Geometry.WindowMatch(left,right)
  {Fit.ending(left,Game.shape(piece,rotation)) == Fit.ending(right,Game.shape(piece,rotation)) : Bool}
