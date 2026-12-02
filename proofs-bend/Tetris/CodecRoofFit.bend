# Last-drop exclusion using only sprite fit at a gapped ceiling.
import Base
import ./CodecReachability.bend as Scan
import ./CodecRoof.bend as Roof
import ./Game.bend as Game
import ./Placement.bend as Place
import ./Policy.bend as Policy
import ./Predecessor.bend as Actions

def fits(+window: Game.Window4,+shape: Game.Shape) -> Bool:
  +height = Game.height(Roof.left_lane(window))
  +shift = Nat.sub(Game.height(Roof.left_raw(shape)),height)
  Bool.and(Nat.is_lt(0n,height),Bool.and(Nat.is_le(shift,Place.empty_shift(shape)),
    Roof.window_ok(window,Place.sprite_window(shape,shift))))

def at_move(+query: Roof.Query,+move: Policy.AtlasMove) -> Bool:
  Roof.Query{board,piece} = query
  Policy.AtlasMove{rotation,origin} = move
  fits(Game.read_window(origin,board),Game.shape(piece,rotation))

def at_piece(+board: Game.Board,+piece: Game.Piece) -> Bool:
  Scan.any(~Policy.AtlasMove,~Roof.Query,~at_move,Roof.Query{board,piece},Actions.actions(piece))

def possible(board: Game.Board) -> Bool:
  Scan.any(~Game.Piece,~Game.Board,~at_piece,board,Game.pieces())

def excluded(+board: Game.Board) -> Bool:
  Bool.and(Roof.gapped(board),Bool.not(possible(board)))

# Only the occupied width reaches the final column of a candidate.
def end_window(width: Nat,window: Game.Window4) -> Game.Window4:
  match width window:
    case 1n Game.Window4{_,_,_,d}: Game.Window4{d,0,0,0}
    case 2n Game.Window4{_,_,c,d}: Game.Window4{c,d,0,0}
    case 3n Game.Window4{_,b,c,d}: Game.Window4{b,c,d,0}
    case _ _: window

def ending(+window: Game.Window4,+shape: Game.Shape) -> Bool:
  Game.Shape{_,_,_,_,width} = shape
  fits(end_window(width,window),shape)
