import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/State.bend as R
import ../Tetris/Predecessor.bend as C
import ../Tetris/Cells.bend as Cells

def number(bits: U32) -> String:
  Nat.show(U32.to_nat(bits))

def numbers(values: +List<U32>) -> +List<String>:
  match values:
    case Nil{}: []
    case Con{bits,rest}: Con{number(bits),numbers(rest)}

def words(board: G.Board) -> String:
  String.join(numbers(Cells.columns(board)),",")

def piece_id(piece: G.Piece) -> String:
  Nat.show(U32.ctz(G.piece_mask(piece)))

def rotation_id(turn: G.Rotation) -> String:
  match turn:
    case G.R0{}: "0"
    case G.R90{}: "1"
    case G.R180{}: "2"
    case G.R270{}: "3"

def result(outcome: G.Outcome) -> String:
  match outcome:
    case G.Invalid{}: "invalid"
    case G.TopOut{}: "lost"
    case G.Played{G.State{board,bag}, lines}:
      String.join(["played",Nat.show(lines),number(bag),words(board)],",")

# Exercise ordinary draws, the last reveal, and an exhausted-bag refill
# in the same transition panel as geometry and row clearing.
def placement_mask(piece: G.Piece, phase: Nat) -> U32:
  match phase:
    case 0n: 0
    case 1n: G.piece_mask(piece)
    case _: 127

def transition(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +mask: U32) -> String:
  String.join(["p",words(board),piece_id(piece),rotation_id(rotation),Nat.show(column),number(mask),
    result(R.play_draw(G.draw(G.State{board,mask},piece),rotation,column))],",")

def place(+board: G.Board, +piece: G.Piece, moves: +List<P.AtlasMove>) -> IO(Unit):
  match moves:
    case Nil{}: IO.pure(Unit,Unit{})
    case Con{P.AtlasMove{+rotation,+column},rest}:
      do IO<Unit>:
        Unit <- IO.print(transition(board,piece,rotation,column,placement_mask(piece,Nat.mod(column,3n))))
        place(board,piece,rest)

def by_piece(+board: G.Board, pieces: +List<G.Piece>) -> IO(Unit):
  match pieces:
    case Nil{}: IO.pure(Unit,Unit{})
    case Con{+piece,rest}:
      do IO<Unit>:
        Unit <- place(board,piece,C.actions(piece))
        by_piece(board,rest)

def drawn(value: Maybe<&2,G.Turn>) -> String:
  match value:
    case None{}: "-"
    case Some{G.Turn{board,remaining,piece}}: number(remaining)

def bag(+mask: U32, pieces: +List<G.Piece>) -> IO(Unit):
  match pieces:
    case Nil{}: IO.pure(Unit,Unit{})
    case Con{+piece,rest}:
      do IO<Unit>:
        Unit <- IO.print(String.join(["b",number(mask),piece_id(piece),drawn(G.draw(G.State{G.empty(),mask},piece))],","))
        bag(mask,rest)

def masks(count: Nat, +start: U32) -> IO(Unit):
  match count:
    case 0n: IO.pure(Unit,Unit{})
    case 1n+n:
      do IO<Unit>:
        Unit <- bag(start,G.pieces())
        masks(n,U32.inc(start))

def next(seed: U32) -> U32:
  U32.add(U32.mul(seed,1664525),1013904223)

def columns(count: Nat, +seed: U32) -> +List<U32>:
  match count:
    case 0n: []
    case 1n+n:
      +x = next(seed)
      +height = U32.to_nat(U32.mod(U32.shrn(x,16n),20))
      +solid = U32.sub(U32.shln(1,height),1)
      Con{U32.and(solid,U32.shrn(x,7n)),columns(n,x)}

def from_columns(values: +List<U32>) -> G.Board:
  match values:
    case Con{a,Con{b,Con{c,Con{d,Con{e,Con{f,Con{g,Con{h,Con{i,Con{j,Nil{}}}}}}}}}}}:
      G.Board{a,b,c,d,e,f,g,h,i,j}
    case _: G.empty()

def normalize(+board: G.Board) -> G.Board:
  +mask = G.full_rows(board)
  Cells.filter_board(board,mask)

def board_panel(count: Nat, +seed: U32) -> IO(Unit):
  match count:
    case 0n: IO.pure(Unit,Unit{})
    case 1n+n:
      do IO<Unit>:
        Unit <- by_piece(normalize(from_columns(columns(10n,seed))),G.pieces())
        board_panel(n,next(seed))

def recognize_boards(boards: +List<G.Board>) -> IO(Unit):
  match boards:
    case Nil{}: IO.pure(Unit,Unit{})
    case Con{board,rest}:
      do IO<Unit>:
        Unit <- by_piece(board,G.pieces())
        recognize_boards(rest)

def main() -> IO(Unit):
  do IO<Unit>:
    Unit <- masks(128n,0)
    Unit <- recognize_boards([G.empty(), G.Board{0,262144,262144,262144,262144,262144,262144,262144,262144,262144},
      G.Board{0,1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575},
      G.Board{1048575,699050,349525,1048575,1048575,1048575,1048575,1048575,1048575,1048575}])
    board_panel(256n,8127723)
