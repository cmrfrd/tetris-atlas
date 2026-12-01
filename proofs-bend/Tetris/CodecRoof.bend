# Necessary last-drop geometry for a board with separated ceiling runs.
import Base
import ./Cells.bend as Cells
import ./CodecReachability.bend as Scan
import ./Game.bend as Game
import ./Placement.bend as Place
import ./Policy.bend as Policy
import ./Predecessor.bend as Actions

def Tall(+minimum: Nat,columns: +List<U32>) -> Data:
  match columns:
    case Nil{}: Unit
    case Con{head,rest}: Sigma<&2,&2,{Nat.is_le(minimum,Game.height(head)) == True{} : Bool},_ => Tall(minimum,rest)>

def gapped(board: Game.Board) -> Bool:
  Bool.not(Cells.row_at_most_one_run(Cells.row_observation(board, 19n)))

def left_lane(window: Game.Window4) -> U32:
  Game.Window4{a, b, c, d} = window
  a

def left_raw(shape: Game.Shape) -> U32:
  Game.Shape{a, b, c, d, width} = shape
  Game.packed_cells(a)

def lane_ok(+child: U32, +lane: U32) -> Bool:
  Bool.or(U32.is_zero(lane), Bool.and(Nat.is_eq(Game.height(child), Game.height(lane)),
    U32.is_eq(U32.and(child, lane), lane)))

def window_ok(child: Game.Window4, sprite: Game.Window4) -> Bool:
  Game.Window4{a, b, c, d} = child
  Game.Window4{p, q, r, s} = sprite
  Bool.and(lane_ok(a, p), Bool.and(lane_ok(b, q), Bool.and(lane_ok(c, r), lane_ok(d, s))))

def erase_window(child: Game.Window4, sprite: Game.Window4) -> Game.Window4:
  Game.Window4{a, b, c, d} = child
  Game.Window4{p, q, r, s} = sprite
  Game.Window4{U32.and(a, U32.not(p)), U32.and(b, U32.not(q)),
    U32.and(c, U32.not(r)), U32.and(d, U32.not(s))}

def at_shift(+window: Game.Window4, +shape: Game.Shape, +shift: Nat) -> Bool:
  +sprite = Place.sprite_window(shape, shift)
  Bool.and(Nat.is_le(shift, Place.empty_shift(shape)), Bool.and(window_ok(window, sprite),
    Nat.is_eq(shift, Place.landing_shift(erase_window(window, sprite), shape))))

def candidate(+window: Game.Window4, +shape: Game.Shape) -> Bool:
  +height = Game.height(left_lane(window))
  Bool.and(Nat.is_lt(0n, height), at_shift(window, shape, Nat.sub(Game.height(left_raw(shape)), height)))

type Query is Data:
  Query{board: Game.Board, piece: Game.Piece}

def at_move(+query: Query, +move: Policy.AtlasMove) -> Bool:
  Query{board, piece} = query
  Policy.AtlasMove{rotation, origin} = move
  candidate(Game.read_window(origin, board), Game.shape(piece, rotation))

def at_piece(+board: Game.Board, +piece: Game.Piece) -> Bool:
  Scan.any(~Policy.AtlasMove, ~Query, ~at_move, Query{board, piece}, Actions.actions(piece))

def possible(board: Game.Board) -> Bool:
  Scan.any(~Game.Piece, ~Game.Board, ~at_piece, board, Game.pieces())

def excluded(+board: Game.Board) -> Bool:
  Bool.and(gapped(board), Bool.not(possible(board)))
