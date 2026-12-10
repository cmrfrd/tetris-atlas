import Base
import ./Game.bend as G
import ./Equality.bend as Eq
import ./Policy.bend as P
import ./Placement.bend as Place
import ./Predecessor.bend as C
import ./Safety.bend as S
import ../Training/BoardEnvelope.bend as E
import ../Training/Metrics.bend as M

def when(~A: Data, condition: Bool, yes: Unit -> A, no: Unit -> A) -> A:
  match condition:
    case True{}: yes(Unit{})
    case False{}: no(Unit{})

def otherwise(~A: Data, value: Maybe<&2,A>, later: Unit -> Maybe<&2,A>) -> Maybe<&2,A>:
  match value:
    case None{}: later(Unit{})
    case Some{found}: Some{found}

def admitted(limits: E.Limits, +board: G.Board, remaining: U32) -> Bool:
  Bool.and(P.node_valid(G.State{board, remaining}), E.accepts(limits, M.surface(board)))

def admit_all(+limits: E.Limits, boards: +List<G.Board>, +remaining: U32) -> Bool:
  match boards:
    case Nil{}: True{}
    case Con{board, rest}: S.both(admitted(limits, board, remaining), _ => admit_all(limits, rest, remaining))

# The synchronized search shares both the landed sprite and the clear mask.
def rows(+board: G.Board, move: P.AtlasMove, piece: G.Piece) -> U32:
  P.AtlasMove{rotation, column} = move
  G.full_rows(G.merge(board, G.shape(piece, rotation), column))

def shift(board: G.Board, move: P.AtlasMove, piece: G.Piece) -> Nat:
  P.AtlasMove{rotation, +column} = move
  Place.landing_shift(G.read_window(column, board), G.shape(piece, rotation))

def prepend(next: G.Board, tails: Maybe<&2, +List<G.Board>>) -> Maybe<&2, +List<G.Board>>:
  match tails:
    case None{}: None{}
    case Some{more}: Some{Con{next, more}}

def keep_board(+limits: E.Limits, outcome: G.Outcome, later: G.Board -> Maybe<&2, +List<G.Board>>) -> Maybe<&2, +List<G.Board>>:
  match outcome:
    case G.Invalid{}: None{}
    case G.TopOut{}: None{}
    case G.Played{G.State{+board, remaining}, lines}:
      when(~Maybe<&2, +List<G.Board>>, admitted(limits, board, remaining), _ => later(board), _ => None{})

def play_all(+limits: E.Limits, boards: +List<G.Board>, +remaining: U32, +piece: G.Piece, +move: P.AtlasMove,
  +cleared: U32, +landing: Nat) -> Maybe<&2, +List<G.Board>>:
  match boards:
    case Nil{}: Some{[]}
    case Con{+board, rest}:
      when(~Maybe<&2, +List<G.Board>>, S.both(Nat.is_eq(shift(board, move, piece), landing),
        _ => U32.is_eq(rows(board, move, piece), cleared)),
        _ => keep_board(limits, P.play_move(G.Turn{board, remaining, piece}, move),
          next => prepend(next, play_all(limits, rest, remaining, piece, move, cleared, landing))),
        _ => None{})

def play(+limits: E.Limits, boards: +List<G.Board>, remaining: U32, +piece: G.Piece, +move: P.AtlasMove) -> Maybe<&2, +List<G.Board>>:
  match boards:
    case Nil{}: None{}
    case Con{+board, rest}: play_all(limits, Con{board, rest}, remaining, piece, move, rows(board, move, piece), shift(board, move, piece))

# Choice stores one shared action for a revealed piece before future draws.
type Plan is Data:
  Finish{}
  Replies{rows: +List<Reply>}

type Reply is Data:
  Reply{piece: G.Piece, move: P.AtlasMove, child: Plan}

type Clearing is Data:
  Synchronized{}
  Independent{}

type Choice is Data:
  Reveal{boards: +List<G.Board>, mask: U32, pieces: +List<G.Piece>}
  Place{boards: +List<G.Board>, before: U32, bag: U32, piece: G.Piece, actions: +List<P.AtlasMove>}

type Goal is Data:
  Survive{}
  Coalesce{}

def same_board(+board: G.Board, others: +List<G.Board>) -> Bool:
  match others:
    case Nil{}: True{}
    case Con{other, rest}: S.both(Eq.board_same(board, other), _ => same_board(board, rest))

def reached(goal: Goal, boards: +List<G.Board>) -> Bool:
  match goal boards:
    case _ Nil{}: False{}
    case Survive{} _: True{}
    case Coalesce{} Con{board, rest}: same_board(board, rest)

def finish(goal: Goal, boards: +List<G.Board>) -> Maybe<&2,Plan>:
  Bool.pick(Maybe<&2,Plan>, reached(goal, boards), Some{Finish{}}, None{})

def extend(~A: Data, ~B: Data, value: Maybe<&2,A>, map: A -> Maybe<&2,B>) -> Maybe<&2,B>:
  match value:
    case None{}: None{}
    case Some{found}: map(found)

def replies(plan: Plan) -> +List<Reply>:
  match plan:
    case Replies{rows}: rows
    case Finish{}: []

def played_turn(+limits: E.Limits, outcome: G.Outcome) -> Maybe<&2,G.Board>:
  match outcome:
    case G.Played{G.State{+board, bag}, lines}:
      Bool.pick(Maybe<&2,G.Board>, admitted(limits, board, bag), Some{board}, None{})
    case _: None{}

def step_after_draw(limits: E.Limits, move: P.AtlasMove, drawn: Maybe<&2,G.Turn>) -> Maybe<&2,G.Board>:
  match drawn:
    case Some{turn}: played_turn(limits, P.play_move(turn, move))
    case None{}: None{}

# Recompute each concrete transition using the actual draw and play, without
# consulting the producer's common-clear guard or its copied turn masks.
def replay_play(+limits: E.Limits, boards: +List<G.Board>, +mask: U32, +piece: G.Piece,
  +move: P.AtlasMove) -> Maybe<&2,+List<G.Board>>:
  match boards:
    case Nil{}: Some{[]}
    case Con{board, tail}:
      extend(~G.Board, ~+List<G.Board>, step_after_draw(limits, move, G.draw(G.State{board, mask}, piece)),
        next => prepend(next, replay_play(limits, tail, mask, piece, move)))

def advance(clearing: Clearing, limits: E.Limits, boards: +List<G.Board>, before: U32, bag: U32,
  piece: G.Piece, move: P.AtlasMove) -> Maybe<&2,+List<G.Board>>:
  match clearing:
    case Synchronized{}: play(limits, boards, bag, piece, move)
    case Independent{}: replay_play(limits, boards, before, piece, move)

def search(+fuel: Nat, +clearing: Clearing, +goal: Goal, +limits: E.Limits, +bags: Nat, tree: Choice) -> Maybe<&2,Plan>:
  match fuel tree:
    case 0n _: None{}
    case 1n+n Reveal{boards, mask, Nil{}}: Some{Replies{[]}}
    case 1n+n Reveal{+boards, +mask, Con{+piece, +rest}}:
      +bit = G.piece_mask(piece)
      when(~Maybe<&2,Plan>, U32.is_ne(U32.and(mask, bit), 0),
        _ => extend(~Plan, ~Plan,
          search(n, clearing, goal, limits, bags, Place{boards, mask, U32.and(mask, U32.not(bit)), piece, C.actions(piece)}),
          child => Maybe.map(&2, Plan, Plan, other => Replies{List.append(&2, Reply, replies(child), replies(other))},
            search(n, clearing, goal, limits, bags, Reveal{boards, mask, rest}))),
        _ => search(n, clearing, goal, limits, bags, Reveal{boards, mask, rest}))
    case 1n+n Place{boards, before, bag, piece, Nil{}}: None{}
    case 1n+n Place{+boards, +before, +bag, +piece, Con{+move, rest}}:
      otherwise(~Plan, extend(~+List<G.Board>, ~Plan, advance(clearing, limits, boards, before, bag, piece, move),
        +next => Maybe.map(&2, Plan, Plan, child => Replies{[Reply{piece, move, child}]},
          when(~Maybe<&2,Plan>, U32.is_zero(bag),
            _ => when(~Maybe<&2,Plan>, Nat.is_eq(bags, 1n), _ => finish(goal, next),
              _ => search(n, clearing, goal, limits, Nat.sub(bags, 1n), Reveal{next, 127, G.pieces()})),
            _ => search(n, clearing, goal, limits, bags, Reveal{next, bag, G.pieces()})))),
        _ => search(n, clearing, goal, limits, bags, Place{boards, before, bag, piece, rest}))

# Each bag contributes seven moves. Each move uses at most 40 placement
# candidates, seven reveal entries and an exhausted-sibling entry along a path.
def solve(clearing: Clearing, +goal: Goal, +limits: E.Limits, +bags: Nat, +boards: +List<G.Board>) -> Maybe<&2,Plan>:
  when(~Maybe<&2,Plan>, S.both(Nat.is_lt(0n, bags), _ => admit_all(limits, boards, 127)),
    _ => search(Nat.mul(350n,bags), clearing, goal, limits, bags, Reveal{boards, 127, G.pieces()}), _ => None{})

type Replay is Data:
  Node{tree: Plan, boards: +List<G.Board>, mask: U32}
  Edges{rows: +List<Reply>, boards: +List<G.Board>, mask: U32, expected: U32}
  Continue{tree: Plan, next: Maybe<&2,+List<G.Board>>, mask: U32}

def replay(+fuel: Nat, +goal: Goal, +limits: E.Limits, +bags: Nat, job: Replay) -> Bool:
  match fuel job:
    case 0n _: False{}
    case 1n+n Node{Finish{}, boards, +mask}:
      S.both(Bool.and(U32.is_zero(mask), Nat.is_eq(bags, 1n)), _ => reached(goal, boards))
    case 1n+n Node{+tree, +boards, +mask}:
      when(~Bool, U32.is_zero(mask),
        _ => S.both(Nat.is_lt(1n, bags), _ => replay(n, goal, limits, Nat.sub(bags, 1n), Node{tree, boards, 127})),
        _ => replay(n, goal, limits, bags, Edges{replies(tree), boards, mask, mask}))
    case 1n+n Edges{Nil{}, boards, mask, expected}: U32.is_zero(expected)
    case 1n+n Edges{Con{Reply{+piece, move, child}, rest}, +boards, +mask, +expected}:
      +bit = G.piece_mask(piece)
      S.both(U32.is_ne(U32.and(expected, bit), 0), _ => S.both(
        replay(n, goal, limits, bags, Continue{child, replay_play(limits, boards, mask, piece, move), U32.and(mask, U32.not(bit))}),
        _ => replay(n, goal, limits, bags, Edges{rest, boards, mask, U32.and(expected, U32.not(bit))})))
    case 1n+n Continue{tree, Some{next}, mask}: replay(n, goal, limits, bags, Node{tree, next, mask})
    case 1n+n Continue{tree, None{}, mask}: False{}

def verify(+goal: Goal, +limits: E.Limits, +bags: Nat, +boards: +List<G.Board>, tree: Plan) -> Bool:
  S.both(Bool.and(Nat.is_lt(0n,bags), admit_all(limits, boards, 127)),
    _ => replay(Nat.mul(80n,bags), goal, limits, bags, Node{tree, boards, 127}))
