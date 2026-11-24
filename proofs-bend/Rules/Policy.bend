import Base
import ../Tetris/Game.bend as G
import ./Equality.bend as E
import ./State.bend as R
import ./History.bend as H

type AtlasMove is Data:
  AtlasMove{rotation: G.Rotation, column: Nat}

type AtlasRule is Data:
  AtlasRule{turn: G.Turn, move: AtlasMove}

def turn_same(left: G.Turn, right: G.Turn) -> Bool:
  G.Turn{a, am, ap} = left
  G.Turn{b, bm, bp} = right
  Bool.and(Bool.and(E.board_same(a, b), E.column_same(am, bm)), E.column_same(G.piece_mask(ap), G.piece_mask(bp)))

def choose_if(move: AtlasMove, fallback: Unit -> AtlasMove, same: Bool) -> AtlasMove:
  match same:
    case True{}: move
    case False{}: fallback(Unit{})

# First matching visible turn; missing entries deliberately yield an invalid move.
def choose(policy: +List<AtlasRule>, +turn: G.Turn) -> AtlasMove:
  match policy:
    case Nil{}: AtlasMove{G.R0{}, 10n}
    case Con{AtlasRule{key, move}, tail}: choose_if(move, unit => choose(tail, turn), turn_same(turn, key))

def play_move(turn: G.Turn, move: AtlasMove) -> G.Outcome:
  match move:
    case AtlasMove{rotation, column}: G.play(turn, rotation, column)

def respond(policy: +List<AtlasRule>, +turn: G.Turn) -> G.Outcome:
  play_move(turn, choose(policy, turn))

def member_next(same: Bool, otherwise: Unit -> Bool) -> Bool:
  match same:
    case True{}: True{}
    case False{}: otherwise(Unit{})

def member(+state: G.State, nodes: +List<G.State>) -> Bool:
  match nodes:
    case Nil{}: False{}
    case Con{head, tail}: member_next(E.state_same(state, head), unit => member(state, tail))

def good_outcome(nodes: +List<G.State>, outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{state, lines}: member(state, nodes)

def good_draw(+policy: +List<AtlasRule>, +nodes: +List<G.State>, drawn: Maybe<&2, G.Turn>) -> Bool:
  match drawn:
    case None{}: True{}
    case Some{turn}: good_outcome(nodes, respond(policy, turn))

def predecessor(+policy: +List<AtlasRule>, +nodes: +List<G.State>, +state: G.State) -> Bool:
  Bool.and(good_draw(policy, nodes, G.draw(state, G.O{})), Bool.and(good_draw(policy, nodes, G.draw(state, G.I{})), Bool.and(good_draw(policy, nodes, G.draw(state, G.S{})), Bool.and(good_draw(policy, nodes, G.draw(state, G.Z{})), Bool.and(good_draw(policy, nodes, G.draw(state, G.T{})), Bool.and(good_draw(policy, nodes, G.draw(state, G.L{})), Bool.and(good_draw(policy, nodes, G.draw(state, G.J{})), True{})))))))

def node_valid(state: G.State) -> Bool:
  G.State{+board, remaining} = state
  Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(remaining, 7n))))

def entry_check(+policy: +List<AtlasRule>, +nodes: +List<G.State>, +state: G.State) -> Bool:
  Bool.and(node_valid(state), predecessor(policy, nodes, state))

def Admitted(state: G.State) -> Type:
  G.State{board, remaining} = state
  R.BoardValid(board) & R.BagValid(remaining)

def check_entries(+policy: +List<AtlasRule>, +nodes: +List<G.State>, todo: +List<G.State>) -> Bool:
  match todo:
    case Nil{}: True{}
    case Con{head, tail}: Bool.and(entry_check(policy, nodes, head), check_entries(policy, nodes, tail))

def closed_check(+policy: +List<AtlasRule>, +nodes: +List<G.State>) -> Bool:
  check_entries(policy, nodes, nodes)

def GoodOutcome(+nodes: +List<G.State>, outcome: G.Outcome) -> Data:
  match outcome:
    case G.Invalid{}: Empty
    case G.TopOut{}: Empty
    case G.Played{state, lines}: {member(state, nodes) == True{} : Bool}

def GoodDraw(+policy: +List<AtlasRule>, +nodes: +List<G.State>, drawn: Maybe<&2, G.Turn>) -> Data:
  match drawn:
    case None{}: Unit
    case Some{turn}: GoodOutcome(nodes, respond(policy, turn))

def Local(+policy: +List<AtlasRule>, +nodes: +List<G.State>, +state: G.State) -> Type:
  GoodDraw(policy, nodes, G.draw(state, G.O{})) &
  GoodDraw(policy, nodes, G.draw(state, G.I{})) &
  GoodDraw(policy, nodes, G.draw(state, G.S{})) &
  GoodDraw(policy, nodes, G.draw(state, G.Z{})) &
  GoodDraw(policy, nodes, G.draw(state, G.T{})) &
  GoodDraw(policy, nodes, G.draw(state, G.L{})) &
  GoodDraw(policy, nodes, G.draw(state, G.J{}))

def Member(+state: G.State, nodes: +List<G.State>) -> Data:
  match nodes:
    case Nil{}: Empty
    case Con{head, tail}: Either<&2, &2, {state == head : G.State}, Member(state, tail)>

def advance_draw(+policy: +List<AtlasRule>, drawn: Maybe<&2, G.Turn>) -> Maybe<&2, G.Outcome>:
  match drawn:
    case None{}: None{}
    case Some{turn}: Some{respond(policy, turn)}

def advance(policy: +List<AtlasRule>, state: G.State, piece: G.Piece) -> Maybe<&2, G.Outcome>:
  advance_draw(policy, G.draw(state, piece))

def resume(continuation: G.State -> Bool, step: Maybe<&2, G.Outcome>) -> Bool:
  match step:
    case None{}: True{}
    case Some{G.Invalid{}}: False{}
    case Some{G.TopOut{}}: False{}
    case Some{G.Played{state, lines}}: continuation(state)

# A rejected draw means the supplied prefix is not a legal environment sequence.
# The same fixed visible-turn lookup policy is used before every future draw.
def run(pieces: +List<G.Piece>, +policy: +List<AtlasRule>) -> G.State -> Bool:
  match pieces:
    case Nil{}: state => True{}
    case Con{+piece, +tail}: state => resume(run(tail, policy), advance(policy, state, piece))

def StepGood(nodes: +List<G.State>, step: Maybe<&2, G.Outcome>) -> Data:
  match step:
    case None{}: Unit
    case Some{outcome}: GoodOutcome(nodes, outcome)

# Successful trace certificates are reusable data: every field is an equality.
def Follows(records: +List<H.PlayRecord>, +policy: +List<AtlasRule>, +start: G.State, +end: G.State) -> Data:
  match records:
    case Nil{}: {start == end : G.State}
    case Con{H.PlayRecord{+piece, rotation, column, +next, +lines}, +tail}:
      Sigma<&2, &2, {advance(policy, start, piece) == Some{G.Played{next, lines}} : Maybe<&2, G.Outcome>}, _ =>
        Follows(tail, policy, next, end)>

type AtlasCycle<-policy: +List<AtlasRule>, -records: +List<H.PlayRecord>> is Data:
  AtlasCycle{cycle: Follows(records, policy, G.State{G.empty(), 0}, G.State{G.empty(), 0}),
    nonempty: {Nat.is_eq(H.plays(records), 0n) == False{} : Bool}}
