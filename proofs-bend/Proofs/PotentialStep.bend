import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Placement.bend as P
import ../Tetris/Potential.bend as V
import ./Potential.bend as Potential
import ./PotentialLanding.bend as Landing
import ./PotentialCount.bend as Count
import ./Merge.bend as Merge
import ./Horizontal.bend as Horizontal
import ./Conservation.bend as Conservation

def merged(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  live: {G.is_lost(board) == False{} : Bool},
  valid: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  {Nat.is_le(V.value(board),Nat.add(V.value(G.merge(board,G.shape(piece,rotation),column)),4n)) == True{} : Bool}:
  +shape = G.shape(piece,rotation)
  +shift = P.landing_shift(G.read_window(column,board),shape)
  +sprite = P.sprite_board(shape,column,shift)
  %Equal.sym(G.Board,G.merge(board,shape,column),P.or_board(board,sprite),Merge.actual(board,shape,column)) :
    {Nat.is_le(V.value(board),Nat.add(V.value(_),4n)) == True{} : Bool}
  %Horizontal.actual(G.read_window(column,board),piece,rotation,column,valid) :
    {Nat.is_le(V.value(board),Nat.add(V.value(P.or_board(board,sprite)),_)) == True{} : Bool}
  Count.board_cost(board,sprite,Landing.actual(board,piece,rotation,column,live))

def finish_if(+before: G.Board, +board: G.Board, remaining: U32, lines: Nat, lost: Bool,
  bound: {Nat.is_le(V.value(before),Nat.add(V.value(board),4n)) == True{} : Bool}) ->
  V.PlayBound(before,G.finish_if(board,remaining,lines,lost)):
  match lost:
    case True{}: Unit{}
    case False{}: bound

def cleared_bound(+before: G.Board, +placed: G.Board, +after: G.Board,
  bound: {Nat.is_le(V.value(before),Nat.add(V.value(placed),4n)) == True{} : Bool},
  preserved: {V.value(after) == V.value(placed) : Nat}) ->
  {Nat.is_le(V.value(before),Nat.add(V.value(after),4n)) == True{} : Bool}:
  %Equal.sym(Nat,V.value(after),V.value(placed),preserved) :
    {Nat.is_le(V.value(before),Nat.add(_,4n)) == True{} : Bool}
  bound

def finish(+before: G.Board, +placed: G.Board, remaining: U32, cleared: G.Board & Nat,
  bound: {Nat.is_le(V.value(before),Nat.add(V.value(placed),4n)) == True{} : Bool},
  preserved: {V.cleared_value(cleared) == V.value(placed) : Nat}) ->
  V.PlayBound(before,G.finish(remaining,cleared)):
  match cleared:
    case (+board,lines):
      finish_if(before,board,remaining,lines,G.is_lost(board),cleared_bound(before,placed,board,bound,preserved))

def play_if(+board: G.Board, +remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, allowed: Bool,
  live: {G.is_lost(board) == False{} : Bool},
  aligned: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == allowed : Bool}) ->
  V.PlayBound(board,G.play_if(board,remaining,G.shape(piece,rotation),column,allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board,G.shape(piece,rotation),column)
      +mask = G.full_rows(placed)
      finish(board,placed,remaining,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),
        merged(board,piece,rotation,column,live,aligned),Potential.clearing(4n,placed,0n))

def play_live(+turn: G.Turn, +rotation: G.Rotation, +column: Nat,
  live: {G.is_lost(R.turn_board(turn)) == False{} : Bool}) ->
  V.PlayBound(R.turn_board(turn),G.play(turn,rotation,column)):
  match turn:
    case G.Turn{+board,+remaining,+piece}:
      %Equal.sym(G.Outcome,G.play_shape(board,remaining,G.shape(piece,rotation),column),
        G.play_if(board,remaining,G.shape(piece,rotation),column,Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation))))),
        Conservation.shape_bridge(board,remaining,G.shape(piece,rotation),column)) : V.PlayBound(board,_)
      play_if(board,remaining,piece,rotation,column,Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))),live,{==})

def play(+turn: G.Turn, rotation: G.Rotation, column: Nat, valid: R.BoardValid(R.turn_board(turn))) ->
  V.PlayBound(R.turn_board(turn),G.play(turn,rotation,column)):
  match valid:
    case (normalized,live): play_live(turn,rotation,column,live)
