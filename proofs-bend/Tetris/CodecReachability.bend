import Base
import ./Equality.bend as E
import ./Game.bend as G
import ./InverseGrid.bend as Grid
import ./Occupancy.bend as Occupancy
import ./Policy.bend as P
import ./Predecessor.bend as Placements

def fits(cap: Nat, board: G.Board) -> Bool:
  Bool.not(U32.is_ne(U32.shrn(Occupancy.rows(board), cap), 0))

def parent_allowed(cap: Nat, +board: G.Board) -> Bool:
  Bool.and(fits(cap, board),
    Bool.and(U32.is_zero(G.full_rows(board)),
      Bool.and(Bool.not(G.is_lost(board)), Occupancy.packed(board))))

def matches(child: G.Board, outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{G.State{board, bag}, lines}: E.board_same(board, child)
    case _: False{}

def replay_if(child: G.Board, parent: G.Board, piece: G.Piece, move: P.AtlasMove, allowed: Bool) -> Bool:
  match allowed:
    case False{}: False{}
    case True{}: matches(child, P.play_move(G.Turn{parent, 0, piece}, move))

def any(~A: Data, ~D: Data, ~test: @+context: D -> @+value: A -> Bool, +context: D, values: +List<A>) -> Bool:
  match values:
    case Nil{}: False{}
    case Con{head, rest}: List.any.if(unit => any(~A, ~D, ~test, context, rest), test(context, head))

type Target is Data:
  Target{cap: Nat, child: G.Board}

type PieceQuery is Data:
  PieceQuery{target: Target, piece: G.Piece}

type MoveQuery is Data:
  MoveQuery{query: PieceQuery, move: P.AtlasMove}

def all_parents(+target: G.Board, +parent: G.Board) -> Bool:
  True{}

def pair_member(+left: G.Board, +right: G.Board, board: G.Board) -> Bool:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      Bool.or(E.board_same(G.Board{a, b, c, d, e, f, g, h, i, j}, left),
        E.board_same(G.Board{a, b, c, d, e, f, g, h, i, j}, right))

def escaping_parent(~excluded: G.Board -> Bool, +target: G.Board, +parent: G.Board) -> Bool:
  Bool.not(excluded(parent))

def keep_hit(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, child: G.Board, parent: G.Board, hit: Bool) -> Bool:
  match hit:
    case False{}: False{}
    case True{}: consider(child, parent)

def candidate(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +query: MoveQuery, +parent: G.Board) -> Bool:
  MoveQuery{PieceQuery{Target{cap, +child}, piece}, move} = query
  keep_hit(~consider, child, parent, replay_if(child, parent, piece, move, parent_allowed(cap, parent)))

def shift_has_parent(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +query: MoveQuery, +shift: Nat) -> Bool:
  MoveQuery{PieceQuery{Target{cap, child}, piece}, move} = query
  any(~G.Board, ~MoveQuery, ~candidate(~consider), query, Grid.parents(child, piece, move, shift))

def move_has_parent(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +query: PieceQuery, +move: P.AtlasMove) -> Bool:
  any(~Nat, ~MoveQuery, ~shift_has_parent(~consider), MoveQuery{query, move}, Grid.shifts())

def piece_has_parent(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +target: Target, +piece: G.Piece) -> Bool:
  any(~P.AtlasMove, ~PieceQuery, ~move_has_parent(~consider), PieceQuery{target, piece}, Placements.actions(piece))

def scan_where(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, cap: Nat, child: G.Board, pieces: +List<G.Piece>) -> Bool:
  any(~G.Piece, ~Target, ~piece_has_parent(~consider), Target{cap, child}, pieces)

# Ignore bag restrictions to test a superset of actual last drops.
def scan(cap: Nat, child: G.Board, pieces: +List<G.Piece>) -> Bool:
  scan_where(~all_parents, cap, child, pieces)
