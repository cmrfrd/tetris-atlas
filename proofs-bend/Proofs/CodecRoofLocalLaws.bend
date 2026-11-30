import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State

# 89. Local ceiling exclusion

# Guarantees: if a normalized live parent can play to a successor with a gapped ceiling, the local fit-and-contact search finds a candidate.
# Why it matters: the filter can reject a board without constructing or replaying complete parent boards.
law codec_roof_local_complete:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +origin: Nat
  for +next: Game.State
  for +lines: Nat
  for +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for +live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for +played: {State.play_draw(Game.draw(parent, piece), rotation, origin) == Game.Played{next, lines} : Game.Outcome}
  for gap: {Roof.gapped(State.state_board(next)) == True{} : Bool}
  {Roof.possible(State.state_board(next)) == True{} : Bool}

# Guarantees: no successful history from empty ends on a board rejected by the actual local ceiling filter.
# Why it matters: whole families can share the same exclusion proof even when play is allowed through all 20 rows.
law codec_roof_local_unreachable:
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for history: History.GameHistory(records, Game.init(), end)
  {Roof.excluded(State.state_board(end)) == False{} : Bool}
