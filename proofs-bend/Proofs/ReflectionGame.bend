import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Reflection.bend as Reflection
import ../Tetris/Placement.bend as Placement
import ./Reflection.bend as ReflectionProof
import ./ReflectionBag.bend as Bag
import ./ReflectionPlacement.bend as Spatial

def state_involution(value: Game.State) -> {Reflection.state(Reflection.state(value)) == value : Game.State}:
  match value:
    case Game.State{+board, +remaining}:
      %Equal.sym(Game.Board, Reflection.board(Reflection.board(board)), board, ReflectionProof.board_involution(board)) :
        {Game.State{_, Reflection.mask(Reflection.mask(remaining))} == Game.State{board, remaining} : Game.State}
      %Equal.sym(U32, Reflection.mask(Reflection.mask(remaining)), remaining, Bag.mask_involution(remaining)) :
        {Game.State{board, _} == Game.State{board, remaining} : Game.State}
      {==}

def finish_if(+board: Game.Board, +remaining: U32, count: Nat, lost: Bool) ->
  {Reflection.remap_remaining(Game.finish_if(board, remaining, count, lost)) ==
    Game.finish_if(board, Reflection.mask(remaining), count, lost) : Game.Outcome}:
  match lost:
    case False{}: {==}
    case True{}: {==}

def finish(+remaining: U32, result: Game.Board & Nat) ->
  {Reflection.remap_remaining(Game.finish(remaining, result)) ==
    Game.finish(Reflection.mask(remaining), result) : Game.Outcome}:
  match result:
    case (+board, count): finish_if(board, remaining, count, Game.is_lost(board))

def play_if(board: Game.Board, +remaining: U32, shape: Game.Shape, x: Nat, valid: Bool) ->
  {Reflection.remap_remaining(Game.play_if(board, remaining, shape, x, valid)) ==
    Game.play_if(board, Reflection.mask(remaining), shape, x, valid) : Game.Outcome}:
  match valid:
    case False{}: {==}
    case True{}:
      +placed = Game.merge(board, shape, x)
      +mask = Game.full_rows(placed)
      finish(remaining, Game.clear(4n, mask, placed, 0n, U32.is_zero(mask)))

def play_remaining(board: Game.Board, +remaining: U32, shape: Game.Shape, +x: Nat) ->
  {Reflection.remap_remaining(Game.play_shape(board, remaining, shape, x)) ==
    Game.play_shape(board, Reflection.mask(remaining), shape, x) : Game.Outcome}:
  match shape:
    case Game.Shape{a, b, c, d, +width}:
      play_if(board, remaining, Game.Shape{a, b, c, d, width}, x, Nat.is_le(x, Nat.sub(10n, width)))

def current(turn: Game.Turn) -> Game.Piece:
  Game.Turn{board, remaining, piece} = turn
  piece

def play(+turn: Game.Turn, +rotation: Game.Rotation, +x: Nat,
  valid: Spatial.Fits(Game.shape(current(turn), rotation), x)) ->
  {Reflection.outcome(Game.play(turn, rotation, x)) ==
    Game.play(Reflection.turn(turn), Reflection.rotation(current(turn), rotation),
      Reflection.column(Placement.shape_width(Game.shape(current(turn), rotation)), x)) : Game.Outcome}:
  match turn:
    case Game.Turn{+board, +remaining, +piece}:
      +other = Game.shape(Reflection.piece(piece), Reflection.rotation(piece, rotation))
      +right = Reflection.column(Placement.shape_width(Game.shape(piece, rotation)), x)
      +before = Reflection.placement_outcome(Game.play(Game.Turn{board, remaining, piece}, rotation, x))
      +after = Game.play_shape(Reflection.board(board), remaining, other, right)
      %Equal.sym(Game.Outcome, before, after, Spatial.play(board, remaining, piece, rotation, x, valid)) :
        {Reflection.remap_remaining(_) ==
          Game.play_shape(Reflection.board(board), Reflection.mask(remaining), other, right) : Game.Outcome}
      play_remaining(Reflection.board(board), remaining, other, right)
