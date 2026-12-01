import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ../Tetris/State.bend as State
import ./CodecRoofBands.bend as BandsProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPlayableGridLaws.bend as Laws
import ./CodecRoofProfile.bend as Profile
import ./Loss.bend as Loss

def Laws.codec_roof_grid_game_columns(grid):
  match grid:
    case Grid.Line{_,Grid.Line{_,Grid.Line{_,Grid.Line{_,Grid.Line{_,Grid.Line{_,Grid.Line{_,Grid.Line{_,Grid.Line{_,Grid.Line{_,Unit{}}}}}}}}}}}: {==}

def padded_zero(word: Word(0n)) -> {U32{Grid.fit(32n,0n,word)} == 0 : U32}:
  match word:
    case WNil{}: {==}

def column_clear(+word: Word(20n)) -> {State.above(Laws.column(word)) == False{} : Bool}:
  +pad = Bands.drop(20n,0n,word)
  +first : U32 = U32{Grid.fit(32n,0n,pad)}
  +shifted = U32.shrn(Laws.column(word),20n)
  +same = Profile.equal_u32(first,shifted,+row => BandsProof.shifted_cell(20n,0n,word,row,{==}))
  +zero = Equal.trans(U32,shifted,first,0,Equal.sym(U32,first,shifted,same),padded_zero(pad))
  Equal.cong(U32,Bool,w => U32.is_ne(w,0),shifted,0,zero)

def clear_columns(width: Nat,grid: Grid.Grid(width,20n)) -> {State.above_fold(Grid.native_columns(width,20n,grid),False{}) == False{} : Bool}:
  match width grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+word,+rest}:
      +columns = Grid.native_columns(k,20n,rest)
      +head = State.above(Laws.column(word))
      Equal.trans(Bool,State.above_fold(columns,head),State.above_fold(columns,False{}),False{},
        Equal.cong(Bool,Bool,flag => State.above_fold(columns,flag),head,False{},column_clear(word)),clear_columns(k,rest))

def overflow_fold(board: Game.Board) -> {State.overflow(board) == State.above_fold(Cells.columns(board),False{}) : Bool}:
  match board:
    case Game.Board{_,_,_,_,_,_,_,_,_,_}: {==}

def Laws.codec_roof_grid_game_playable(grid):
  +board = Laws.game(grid)
  +cols = Cells.columns(board)
  +native = Grid.native_columns(10n,20n,grid)
  +maybe = State.above_fold(cols,False{})
  +gone = State.above_fold(native,False{})
  Equal.trans(Bool,Game.is_lost(board),State.overflow(board),False{},Loss.ceiling(board),
    Equal.trans(Bool,State.overflow(board),maybe,False{},overflow_fold(board),
      Equal.trans(Bool,maybe,gone,False{},
        Equal.cong(+List<U32>,Bool,layout => State.above_fold(layout,False{}),cols,native,Laws.codec_roof_grid_game_columns(grid)),
        clear_columns(10n,grid))))
