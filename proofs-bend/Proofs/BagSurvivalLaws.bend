import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as Cells
import ../Tetris/Safety.bend as S
import ./BagSubsetLaws.bend as Bags

# 19. Choice across horizons

def BoardAdmits(~D: Data, ~admit: D -> G.State -> Bool) -> Type:
  @+ctx:D -> @+board:G.Board -> @+small:U32 -> @+large:U32 ->
    {admit(ctx, G.State{board, large}) == True{} : Bool} ->
    {admit(ctx, G.State{board, small}) == True{} : Bool}

# Guarantees: surviving with the larger bag implies survival on the same board with a subset up to exhaustion of the smaller bag.
# Why it matters: removing adversarial choices preserves safety until refill can add new choices.
law bag_subset_survival:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for ~board_admits: BoardAdmits(~D, ~admit)
  for +depth: Nat
  for +ctx: D
  for +board: G.Board
  for +small: U32
  for +large: U32
  for +subset: Bags.Included(small, large)
  for +within: {Nat.is_le(depth, Cells.column_count(small)) == True{} : Bool}
  for +live: {S.survives(~D, ~admit, depth, ctx, G.State{board, large}) == True{} : Bool}
  {S.survives(~D, ~admit, depth, ctx, G.State{board, small}) == True{} : Bool}
