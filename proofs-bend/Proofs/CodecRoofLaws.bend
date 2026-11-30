import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Placement
import ../Tetris/State.bend as State
import ./FloorBarrier.bend as Column

# 88. Height constraints on the last drop

# Guarantees: deleting any rows cannot increase the height of the surviving cells in a column.
# Why it matters: a tall successor in a touched column forces the corresponding landed lane to reach at least that height.
law codec_roof_filter_height:
  for +mask: U32
  for +before: U32
  {Nat.is_le(Game.height(Cells.filter_column(before, mask)), Game.height(before)) == True{} : Bool}

# Guarantees: in each column touched by the landed piece, the successor height is bounded by the landed lane's height before clears.
# Why it matters: a top-band predecessor scan can rule out low landing bands, even when the last play clears rows or overflows before clearing.
law codec_roof_successor_height:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +origin: Nat
  for +next: Game.State
  for +lines: Nat
  for +column: Nat
  for +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for +live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for +played: {State.play_draw(Game.draw(parent, piece), rotation, origin) == Game.Played{next, lines} : Game.Outcome}
  for touched: {U32.is_zero(Column.at(Placement.sprite(State.state_board(parent), Game.shape(piece, rotation), origin), column)) == False{} : Bool}
  {Nat.is_le(Game.height(Column.at(State.state_board(next), column)),
    Game.height(Column.at(Placement.sprite(State.state_board(parent), Game.shape(piece, rotation), origin), column))) == True{} : Bool}

# Guarantees: a gap separating occupied ceiling cells forces every touched successor column to have the landed lane's exact height.
# Why it matters: a candidate's first lane yields a precise landing height for predecessor search when the ceiling pattern forbids clears.
law codec_gapped_ceiling_landed_lane_height_exact:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +origin: Nat
  for +next: Game.State
  for +lines: Nat
  for +column: Nat
  for +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for +live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for +played: {State.play_draw(Game.draw(parent, piece), rotation, origin) == Game.Played{next, lines} : Game.Outcome}
  for gap: {Cells.row_at_most_one_run(Cells.row_observation(State.state_board(next), 19n)) == False{} : Bool}
  for touched: {U32.is_zero(Column.at(Placement.sprite(State.state_board(parent), Game.shape(piece, rotation), origin), column)) == False{} : Bool}
  {Game.height(Column.at(State.state_board(next), column)) ==
    Game.height(Column.at(Placement.sprite(State.state_board(parent), Game.shape(piece, rotation), origin), column)) : Nat}
