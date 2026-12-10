import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Reflection.bend as Reflection
import ../Tetris/Mirror.bend as M
import ../Tetris/BoundaryFamily.bend as F
import ./ReflectionBag.bend as Bag
import ./Mirror.bend as Laws

# 1. Mirrored boundary-family search

# Candidates commute with the mirror: the mirrored turn lists the mirrored moves, in order.
def Commutes(~cands: G.Turn -> +List<P.AtlasMove>) -> Type:
  @+turn: G.Turn -> {cands(M.turn(turn)) == M.moves(M.current(turn), cands(turn)) : +List<P.AtlasMove>}

# The family test does not tell a board from its mirror.
def Invariant(~mem: G.Board -> Bool) -> Type:
  @+board: G.Board -> {mem(M.board(board)) == mem(board) : Bool}

# Mirror every reached state of a goal and keep its shape.
def goal(value: F.Goal) -> F.Goal:
  match value:
    case F.Known{bit}: F.Known{bit}
    case F.Node{state}: F.Node{M.state(state)}
    case F.All{left, right}: F.All{goal(left), goal(right)}
    case F.Any{left, right}: F.Any{goal(left), goal(right)}

def outcome_goal(outcome: G.Outcome) ->
  {F.outcome_goal(M.outcome(outcome)) == goal(F.outcome_goal(outcome)) : F.Goal}:
  match outcome:
    case G.Invalid{}: {==}
    case G.TopOut{}: {==}
    case G.Played{G.State{board, remaining}, lines}: {==}

def reply_goal(+turn: G.Turn, moves: +List<P.AtlasMove>) ->
  {F.reply_goal(M.moves(M.current(turn), moves), M.turn(turn)) == goal(F.reply_goal(moves, turn)) : F.Goal}:
  match moves:
    case Nil{}: {==}
    case Con{+choice, +rest}:
      +played = P.play_move(turn, choice)
      %Equal.sym(G.Outcome, P.play_move(M.turn(turn), M.move(M.current(turn), choice)), M.outcome(played),
        Laws.play_mirror(turn, choice)) :
        {F.Any{F.outcome_goal(_), F.reply_goal(M.moves(M.current(turn), rest), M.turn(turn))} ==
          goal(F.reply_goal(Con{choice, rest}, turn)) : F.Goal}
      %Equal.sym(F.Goal, F.outcome_goal(M.outcome(played)), goal(F.outcome_goal(played)), outcome_goal(played)) :
        {F.Any{_, F.reply_goal(M.moves(M.current(turn), rest), M.turn(turn))} ==
          goal(F.reply_goal(Con{choice, rest}, turn)) : F.Goal}
      %Equal.sym(F.Goal, F.reply_goal(M.moves(M.current(turn), rest), M.turn(turn)), goal(F.reply_goal(rest, turn)),
        reply_goal(turn, rest)) :
        {F.Any{goal(F.outcome_goal(played)), _} == goal(F.reply_goal(Con{choice, rest}, turn)) : F.Goal}
      {==}

def draw_goal(~cands: G.Turn -> +List<P.AtlasMove>, ~commutes: Commutes(~cands), drawn: Maybe<&2, G.Turn>) ->
  {F.draw_goal(~cands, M.drawn(drawn)) == goal(F.draw_goal(~cands, drawn)) : F.Goal}:
  match drawn:
    case None{}: {==}
    case Some{+turn}:
      %Equal.sym(+List<P.AtlasMove>, cands(M.turn(turn)), M.moves(M.current(turn), cands(turn)), commutes(turn)) :
        {F.reply_goal(_, M.turn(turn)) == goal(F.reply_goal(cands(turn), turn)) : F.Goal}
      reply_goal(turn, cands(turn))

# Each draw from the mirrored state is the mirrored goal of the paired draw.
def piece_goal(~cands: G.Turn -> +List<P.AtlasMove>, ~commutes: Commutes(~cands), +state: G.State, +piece: G.Piece) ->
  {F.draw_goal(~cands, G.draw(M.state(state), M.piece(piece))) == goal(F.draw_goal(~cands, G.draw(state, piece))) : F.Goal}:
  %Equal.sym(Maybe<&2, G.Turn>, G.draw(M.state(state), M.piece(piece)), M.drawn(G.draw(state, piece)),
    Laws.draw_mirror(state, piece)) :
    {F.draw_goal(~cands, _) == goal(F.draw_goal(~cands, G.draw(state, piece))) : F.Goal}
  draw_goal(~cands, ~commutes, G.draw(state, piece))

def all7(+a: F.Goal, +b: F.Goal, +c: F.Goal, +d: F.Goal, +e: F.Goal, +f: F.Goal, +g: F.Goal) -> F.Goal:
  F.All{a, F.All{b, F.All{c, F.All{d, F.All{e, F.All{f, g}}}}}}

def all7_cong(+a: F.Goal, +b: F.Goal, +c: F.Goal, +d: F.Goal, +e: F.Goal, +f: F.Goal, +g: F.Goal,
  +p: F.Goal, +q: F.Goal, +r: F.Goal, +s: F.Goal, +t: F.Goal, +u: F.Goal, +v: F.Goal,
  ap: {a == p : F.Goal}, bq: {b == q : F.Goal}, cr: {c == r : F.Goal}, ds: {d == s : F.Goal},
  et: {e == t : F.Goal}, fu: {f == u : F.Goal}, gv: {g == v : F.Goal}) ->
  {all7(a, b, c, d, e, f, g) == all7(p, q, r, s, t, u, v) : F.Goal}:
  %Equal.sym(F.Goal, a, p, ap) : {all7(_, b, c, d, e, f, g) == all7(p, q, r, s, t, u, v) : F.Goal}
  %Equal.sym(F.Goal, b, q, bq) : {all7(p, _, c, d, e, f, g) == all7(p, q, r, s, t, u, v) : F.Goal}
  %Equal.sym(F.Goal, c, r, cr) : {all7(p, q, _, d, e, f, g) == all7(p, q, r, s, t, u, v) : F.Goal}
  %Equal.sym(F.Goal, d, s, ds) : {all7(p, q, r, _, e, f, g) == all7(p, q, r, s, t, u, v) : F.Goal}
  %Equal.sym(F.Goal, e, t, et) : {all7(p, q, r, s, _, f, g) == all7(p, q, r, s, t, u, v) : F.Goal}
  %Equal.sym(F.Goal, f, u, fu) : {all7(p, q, r, s, t, _, g) == all7(p, q, r, s, t, u, v) : F.Goal}
  %Equal.sym(F.Goal, g, v, gv) : {all7(p, q, r, s, t, u, _) == all7(p, q, r, s, t, u, v) : F.Goal}
  {==}

def draws(~cands: G.Turn -> +List<P.AtlasMove>, +state: G.State, +piece: G.Piece) -> F.Goal:
  goal(F.draw_goal(~cands, G.draw(state, piece)))

# The mirrored state expands to the mirrored draws with S/Z and L/J exchanged.
def expand(~cands: G.Turn -> +List<P.AtlasMove>, ~commutes: Commutes(~cands), +state: G.State) ->
  {F.expand(~cands, M.state(state)) ==
    all7(draws(~cands, state, G.O{}), draws(~cands, state, G.I{}), draws(~cands, state, G.Z{}),
      draws(~cands, state, G.S{}), draws(~cands, state, G.T{}), draws(~cands, state, G.J{}),
      draws(~cands, state, G.L{})) : F.Goal}:
  +mirrored = M.state(state)
  all7_cong(
    F.draw_goal(~cands, G.draw(mirrored, G.O{})), F.draw_goal(~cands, G.draw(mirrored, G.I{})),
    F.draw_goal(~cands, G.draw(mirrored, G.S{})), F.draw_goal(~cands, G.draw(mirrored, G.Z{})),
    F.draw_goal(~cands, G.draw(mirrored, G.T{})), F.draw_goal(~cands, G.draw(mirrored, G.L{})),
    F.draw_goal(~cands, G.draw(mirrored, G.J{})),
    draws(~cands, state, G.O{}), draws(~cands, state, G.I{}), draws(~cands, state, G.Z{}),
    draws(~cands, state, G.S{}), draws(~cands, state, G.T{}), draws(~cands, state, G.J{}),
    draws(~cands, state, G.L{}),
    piece_goal(~cands, ~commutes, state, G.O{}), piece_goal(~cands, ~commutes, state, G.I{}),
    piece_goal(~cands, ~commutes, state, G.Z{}), piece_goal(~cands, ~commutes, state, G.S{}),
    piece_goal(~cands, ~commutes, state, G.T{}), piece_goal(~cands, ~commutes, state, G.J{}),
    piece_goal(~cands, ~commutes, state, G.L{}))

# Order of conjuncts and congruence under the short-circuit connectives.
def both_cong(+x: Bool, +y: Bool, +p: Bool, +q: Bool, xy: {x == y : Bool}, pq: {p == q : Bool}) ->
  {F.both(x, unit => p) == F.both(y, unit => q) : Bool}:
  %Equal.sym(Bool, x, y, xy) : {F.both(_, unit => p) == F.both(y, unit => q) : Bool}
  Equal.cong(Bool, Bool, value => F.both(y, unit => value), p, q, pq)

def either_cong(+x: Bool, +y: Bool, +p: Bool, +q: Bool, xy: {x == y : Bool}, pq: {p == q : Bool}) ->
  {F.either(x, unit => p) == F.either(y, unit => q) : Bool}:
  %Equal.sym(Bool, x, y, xy) : {F.either(_, unit => p) == F.either(y, unit => q) : Bool}
  Equal.cong(Bool, Bool, value => F.either(y, unit => value), p, q, pq)

def both_comm(x: Bool, y: Bool) -> {F.both(x, unit => y) == F.both(y, unit => x) : Bool}:
  match x y:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def both_swap(x: Bool, y: Bool, rest: Bool) ->
  {F.both(x, unit => F.both(y, unit => rest)) == F.both(y, unit => F.both(x, unit => rest)) : Bool}:
  match x y:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def Same(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal) -> Data:
  {F.evaluate(~cands, ~mem, depth, left) == F.evaluate(~cands, ~mem, depth, right) : Bool}

# The evaluator matches depth first, so each unfolding splits on depth.
def all_cong(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat,
  +a: F.Goal, +b: F.Goal, +c: F.Goal, +d: F.Goal,
  ab: Same(~cands, ~mem, depth, a, b), cd: Same(~cands, ~mem, depth, c, d)) ->
  Same(~cands, ~mem, depth, F.All{a, c}, F.All{b, d}):
  match depth:
    case 0n:
      both_cong(F.evaluate(~cands, ~mem, 0n, a), F.evaluate(~cands, ~mem, 0n, b),
        F.evaluate(~cands, ~mem, 0n, c), F.evaluate(~cands, ~mem, 0n, d), ab, cd)
    case 1n+ +n:
      both_cong(F.evaluate(~cands, ~mem, 1n+n, a), F.evaluate(~cands, ~mem, 1n+n, b),
        F.evaluate(~cands, ~mem, 1n+n, c), F.evaluate(~cands, ~mem, 1n+n, d), ab, cd)

def any_cong(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat,
  +a: F.Goal, +b: F.Goal, +c: F.Goal, +d: F.Goal,
  ab: Same(~cands, ~mem, depth, a, b), cd: Same(~cands, ~mem, depth, c, d)) ->
  Same(~cands, ~mem, depth, F.Any{a, c}, F.Any{b, d}):
  match depth:
    case 0n:
      either_cong(F.evaluate(~cands, ~mem, 0n, a), F.evaluate(~cands, ~mem, 0n, b),
        F.evaluate(~cands, ~mem, 0n, c), F.evaluate(~cands, ~mem, 0n, d), ab, cd)
    case 1n+ +n:
      either_cong(F.evaluate(~cands, ~mem, 1n+n, a), F.evaluate(~cands, ~mem, 1n+n, b),
        F.evaluate(~cands, ~mem, 1n+n, c), F.evaluate(~cands, ~mem, 1n+n, d), ab, cd)

def all_tail(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat,
  +a: F.Goal, +c: F.Goal, +d: F.Goal, cd: Same(~cands, ~mem, depth, c, d)) ->
  Same(~cands, ~mem, depth, F.All{a, c}, F.All{a, d}):
  all_cong(~cands, ~mem, depth, a, a, c, d, {==}, cd)

def all_comm(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +a: F.Goal, +b: F.Goal) ->
  Same(~cands, ~mem, depth, F.All{a, b}, F.All{b, a}):
  match depth:
    case 0n: both_comm(F.evaluate(~cands, ~mem, 0n, a), F.evaluate(~cands, ~mem, 0n, b))
    case 1n+ +n: both_comm(F.evaluate(~cands, ~mem, 1n+n, a), F.evaluate(~cands, ~mem, 1n+n, b))

def all_swap(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +a: F.Goal, +b: F.Goal, +rest: F.Goal) ->
  Same(~cands, ~mem, depth, F.All{a, F.All{b, rest}}, F.All{b, F.All{a, rest}}):
  match depth:
    case 0n:
      both_swap(F.evaluate(~cands, ~mem, 0n, a), F.evaluate(~cands, ~mem, 0n, b), F.evaluate(~cands, ~mem, 0n, rest))
    case 1n+ +n:
      both_swap(F.evaluate(~cands, ~mem, 1n+n, a), F.evaluate(~cands, ~mem, 1n+n, b), F.evaluate(~cands, ~mem, 1n+n, rest))

# Putting S before Z and L before J again does not change the value.
def reorder(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat,
  +o: F.Goal, +i: F.Goal, +s: F.Goal, +z: F.Goal, +t: F.Goal, +l: F.Goal, +j: F.Goal) ->
  Same(~cands, ~mem, depth, all7(o, i, z, s, t, j, l), all7(o, i, s, z, t, l, j)):
  +middle = all7(o, i, s, z, t, j, l)
  Equal.trans(Bool, F.evaluate(~cands, ~mem, depth, all7(o, i, z, s, t, j, l)),
    F.evaluate(~cands, ~mem, depth, middle), F.evaluate(~cands, ~mem, depth, all7(o, i, s, z, t, l, j)),
    all_tail(~cands, ~mem, depth, o, F.All{i, F.All{z, F.All{s, F.All{t, F.All{j, l}}}}},
      F.All{i, F.All{s, F.All{z, F.All{t, F.All{j, l}}}}},
      all_tail(~cands, ~mem, depth, i, F.All{z, F.All{s, F.All{t, F.All{j, l}}}},
        F.All{s, F.All{z, F.All{t, F.All{j, l}}}},
        all_swap(~cands, ~mem, depth, z, s, F.All{t, F.All{j, l}}))),
    all_tail(~cands, ~mem, depth, o, F.All{i, F.All{s, F.All{z, F.All{t, F.All{j, l}}}}},
      F.All{i, F.All{s, F.All{z, F.All{t, F.All{l, j}}}}},
      all_tail(~cands, ~mem, depth, i, F.All{s, F.All{z, F.All{t, F.All{j, l}}}},
        F.All{s, F.All{z, F.All{t, F.All{l, j}}}},
        all_tail(~cands, ~mem, depth, s, F.All{z, F.All{t, F.All{j, l}}}, F.All{z, F.All{t, F.All{l, j}}},
          all_tail(~cands, ~mem, depth, z, F.All{t, F.All{j, l}}, F.All{t, F.All{l, j}},
            all_tail(~cands, ~mem, depth, t, F.All{j, l}, F.All{l, j},
              all_comm(~cands, ~mem, depth, j, l)))))))

def known(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +bit: Bool) ->
  Same(~cands, ~mem, depth, goal(F.Known{bit}), F.Known{bit}):
  match depth:
    case 0n: {==}
    case 1n+n: {==}

# A depth-zero leaf: valid, exhausted bag and family membership are all mirror-blind.
def landing(~mem: G.Board -> Bool, ~invariant: Invariant(~mem), +state: G.State) ->
  {F.landing(~mem, M.state(state)) == F.landing(~mem, state) : Bool}:
  match state:
    case G.State{+board, +bag}:
      %Equal.sym(Bool, P.node_valid(M.state(G.State{board, bag})), P.node_valid(G.State{board, bag}),
        Laws.valid_mirror(G.State{board, bag})) :
        {Bool.and(_, Bool.and(U32.is_zero(M.mask(bag)), mem(M.board(board)))) == F.landing(~mem, G.State{board, bag}) : Bool}
      %Bag.same_zero(bag) :
        {Bool.and(P.node_valid(G.State{board, bag}), Bool.and(_, mem(M.board(board)))) ==
          F.landing(~mem, G.State{board, bag}) : Bool}
      %Equal.sym(Bool, mem(M.board(board)), mem(board), invariant(board)) :
        {Bool.and(P.node_valid(G.State{board, bag}), Bool.and(U32.is_zero(bag), _)) ==
          F.landing(~mem, G.State{board, bag}) : Bool}
      {==}

# One level down: validity is mirror-blind and the expansion is a reordered mirror.
def node(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, ~commutes: Commutes(~cands),
  +depth: Nat, +state: G.State,
  below: Same(~cands, ~mem, depth, goal(F.expand(~cands, state)), F.expand(~cands, state))) ->
  Same(~cands, ~mem, 1n+depth, F.Node{M.state(state)}, F.Node{state}):
  +swapped = all7(draws(~cands, state, G.O{}), draws(~cands, state, G.I{}), draws(~cands, state, G.Z{}),
    draws(~cands, state, G.S{}), draws(~cands, state, G.T{}), draws(~cands, state, G.J{}),
    draws(~cands, state, G.L{}))
  +expanded = F.expand(~cands, M.state(state))
  step = Equal.cong(F.Goal, Bool, value => F.evaluate(~cands, ~mem, depth, value), expanded, swapped,
    expand(~cands, ~commutes, state))
  ordered = reorder(~cands, ~mem, depth, draws(~cands, state, G.O{}), draws(~cands, state, G.I{}),
    draws(~cands, state, G.S{}), draws(~cands, state, G.Z{}), draws(~cands, state, G.T{}),
    draws(~cands, state, G.L{}), draws(~cands, state, G.J{}))
  rest = Equal.trans(Bool, F.evaluate(~cands, ~mem, depth, expanded), F.evaluate(~cands, ~mem, depth, swapped),
    F.evaluate(~cands, ~mem, depth, F.expand(~cands, state)), step,
    Equal.trans(Bool, F.evaluate(~cands, ~mem, depth, swapped),
      F.evaluate(~cands, ~mem, depth, goal(F.expand(~cands, state))),
      F.evaluate(~cands, ~mem, depth, F.expand(~cands, state)), ordered, below))
  both_cong(P.node_valid(M.state(state)), P.node_valid(state),
    F.evaluate(~cands, ~mem, depth, expanded), F.evaluate(~cands, ~mem, depth, F.expand(~cands, state)),
    Laws.valid_mirror(state), rest)

def evaluate(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool,
  ~commutes: Commutes(~cands), ~invariant: Invariant(~mem), +depth: Nat, value: F.Goal) ->
  Same(~cands, ~mem, depth, goal(value), value):
  match depth value:
    case +n F.Known{bit}: known(~cands, ~mem, n, bit)
    case 0n F.Node{+state}: landing(~mem, ~invariant, state)
    case 1n+ +n F.Node{+state}:
      node(~cands, ~mem, ~commutes, n, state,
        evaluate(~cands, ~mem, ~commutes, ~invariant, n, F.expand(~cands, state)))
    case +n F.All{+left, +right}:
      all_cong(~cands, ~mem, n, goal(left), left, goal(right), right,
        evaluate(~cands, ~mem, ~commutes, ~invariant, n, left),
        evaluate(~cands, ~mem, ~commutes, ~invariant, n, right))
    case +n F.Any{+left, +right}:
      any_cong(~cands, ~mem, n, goal(left), left, goal(right), right,
        evaluate(~cands, ~mem, ~commutes, ~invariant, n, left),
        evaluate(~cands, ~mem, ~commutes, ~invariant, n, right))

# Guarantees: if the candidate lists commute with the mirror (in order) and the family test is mirror-blind, then a state wins at every depth exactly when its mirror does.
# Why it matters: a boundary family closed under the mirror needs one checked board per mirror pair.
law wins_mirror:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~mem: G.Board -> Bool
  for ~commutes: Commutes(~cands)
  for ~invariant: Invariant(~mem)
  for depth: Nat
  for s: G.State
  {F.wins(~cands, ~mem, depth, M.state(s)) == F.wins(~cands, ~mem, depth, s) : Bool}
def wins_mirror(cands, mem, commutes, invariant, depth, s):
  evaluate(~cands, ~mem, ~commutes, ~invariant, depth, F.Node{s})
