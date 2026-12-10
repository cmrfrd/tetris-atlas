import Base
import ../Tetris/Game.bend as G
import ../Tetris/Safety.bend as S
import ../Tetris/SafetySuffix.bend as F

# 19. Choice across horizons

# Guarantees: universal survival implies a successful path for a fixed legal draw sequence.
# Why it matters: failure even with the complete sequence exposed certifies an upper bound on online survival.
law safety_fixed_suffix_upper_bound:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +pieces: +List<G.Piece>
  for +ctx: D
  for +state: G.State
  for impossible: {F.possible(~D, ~admit, pieces, ctx, state) == False{} : Bool}
  {S.survives(~D, ~admit, F.length(pieces), ctx, state) == False{} : Bool}

# Guarantees: any depth of online survival includes every fixed sequence at that depth.
law safety_fixed_suffix_possible:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +pieces: +List<G.Piece>
  for +ctx: D
  for +state: G.State
  for survives: {S.survives(~D, ~admit, F.length(pieces), ctx, state) == True{} : Bool}
  {F.possible(~D, ~admit, pieces, ctx, state) == True{} : Bool}
