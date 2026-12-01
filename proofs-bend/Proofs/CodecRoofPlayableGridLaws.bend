import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ./CodecRoofGridLaws.bend as Grid

# 242. Exact playable game board for a physical codec grid

def column(word: Word(20n)) -> U32:
  U32{Grid.fit(32n,20n,word)}

def game(grid: Grid.Grid(10n,20n)) -> Game.Board:
  match grid:
    case Grid.Line{a,Grid.Line{b,Grid.Line{c,Grid.Line{d,Grid.Line{e,Grid.Line{f,Grid.Line{g,Grid.Line{h,Grid.Line{i,Grid.Line{j,Unit{}}}}}}}}}}}:
      Game.Board{column(a),column(b),column(c),column(d),column(e),column(f),column(g),column(h),column(i),column(j)}

# Guarantees: the game board constructed from a 10-by-20 codec grid carries exactly the same columns in the same order.
# Why it matters: native roof rejection and the catalog can classify the same assignment without assuming a bridge between their representations.
law codec_roof_grid_game_columns:
  for +grid: Grid.Grid(10n,20n)
  {Cells.columns(game(grid)) == Grid.native_columns(10n,20n,grid) : +List<U32>}

# Guarantees: the game board constructed from any physical codec grid is within the playable ceiling.
# Why it matters: the exact guarded roof trace applies to every board in the enumerated carrier.
law codec_roof_grid_game_playable:
  for +grid: Grid.Grid(10n,20n)
  {Game.is_lost(game(grid)) == False{} : Bool}
