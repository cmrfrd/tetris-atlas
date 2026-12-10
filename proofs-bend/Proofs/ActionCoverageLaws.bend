import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T

# 19. Choice across horizons

def Success(+moves: +List<P.AtlasMove>, +turn: G.Turn, +after: G.State, +lines: Nat) -> Data:
  Sigma<&2, &2, P.AtlasMove, move => Sigma<&2, &2, C.ActionMember(move, moves),
    _ => {P.play_move(turn, move) == G.Played{after, lines} : G.Outcome}>>

# Guarantees: every successful hard drop has an exact representative in the reduced list.
law action_coverage_reduce:
  for +board: G.Board
  for +bag: U32
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for +after: G.State
  for +lines: Nat
  for +played: {G.play(G.Turn{board, bag, piece}, rotation, column) == G.Played{after, lines} : G.Outcome}
  Success(C.actions(piece), G.Turn{board, bag, piece}, after, lines)

# Guarantees: every reduced action belongs to the full rotation and column catalog.
law action_coverage_expand:
  for +piece: G.Piece
  for +move: P.AtlasMove
  for member: C.ActionMember(move, C.actions(piece))
  C.ActionMember(move, C.candidates())

# Guarantees: both action catalogs give the same existential answer for any successor predicate.
law action_coverage_replies:
  for ~D: Data
  for ~target: D -> G.State -> Bool
  for +context: D
  for +board: G.Board
  for +bag: U32
  for +piece: G.Piece
  {T.some_reply(T.replies(~D, ~target, C.candidates(), context, G.Turn{board, bag, piece})) ==
    T.some_reply(T.replies(~D, ~target, C.actions(piece), context, G.Turn{board, bag, piece})) : Bool}
