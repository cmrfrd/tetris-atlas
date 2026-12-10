import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as C
import ./Process.bend as T

# Explicit short-circuiting keeps the recursive query out of unneeded branches.
def either(first: Bool, rest: Unit -> Bool) -> Bool:
  match first:
    case True{}: True{}
    case False{}: rest(Unit{})

def both(first: Bool, rest: Unit -> Bool) -> Bool:
  match first:
    case True{}: rest(Unit{})
    case False{}: False{}

def draw_tree(drawn: Maybe<&2, G.Turn>, rest: T.Choice) -> T.Choice:
  match drawn:
    case None{}: rest
    case Some{G.Turn{+board, +mask, +piece}}:
      T.All{T.reply_choices(C.actions(piece), G.Turn{board, mask, piece}), rest}

def choices(pieces: +List<G.Piece>, +state: G.State) -> T.Choice:
  match pieces:
    case Nil{}: T.Known{True{}}
    case Con{piece, rest}: draw_tree(G.draw(state, piece), choices(rest, state))

def evaluate(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, tree: T.Choice, +context: D) -> Bool:
  match depth tree:
    case _ T.Known{bit}: bit
    case 0n T.Follow{state}: admit(context, state)
    case 1n+rest T.Follow{+state}:
      both(admit(context, state), unit => evaluate(~D, ~admit, rest, choices(G.pieces(), state), context))
    case +n T.All{left, right}:
      both(evaluate(~D, ~admit, n, left, context), unit => evaluate(~D, ~admit, n, right, context))
    case +n T.Any{left, right}:
      either(evaluate(~D, ~admit, n, left, context), unit => evaluate(~D, ~admit, n, right, context))

def survives(~D: Data, ~admit: D -> G.State -> Bool, depth: Nat, context: D, state: G.State) -> Bool:
  evaluate(~D, ~admit, depth, T.Follow{state}, context)

def move_survives(~D: Data, ~admit: D -> G.State -> Bool, depth: Nat, context: D, turn: G.Turn, move: P.AtlasMove) -> Bool:
  evaluate(~D, ~admit, depth, T.outcome_choice(P.play_move(turn, move)), context)

# A ceiling hit certifies the caller's finite horizon. Other results
# require replay through verify_turn to certify their exact upper bound.
type Selection is Data:
  NoMove{queries: Nat}
  Best{move: P.AtlasMove, future: Nat, ceiling_hit: Bool, queries: Nat}

def result_queries(selection: Selection) -> Nat:
  match selection:
    case NoMove{queries}: queries
    case Best{move, future, ceiling_hit, queries}: queries

def result_future(selection: Selection) -> Maybe<&2, Nat>:
  match selection:
    case NoMove{queries}: None{}
    case Best{move, future, ceiling_hit, queries}: Some{future}

def counted_if(passes: Bool, move: P.AtlasMove, queries: Nat, later: Unit -> Maybe<&2, P.AtlasMove> & Nat) ->
  Maybe<&2, P.AtlasMove> & Nat:
  match passes:
    case False{}: later(Unit{})
    case True{}: (Some{move}, queries)

def first_counted(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +ctx: D, +turn: G.Turn,
  moves: +List<P.AtlasMove>, +queries: Nat) -> Maybe<&2, P.AtlasMove> & Nat:
  match moves:
    case Nil{}: (None{}, queries)
    case Con{+move, rest}:
      counted_if(move_survives(~D, ~admit, depth, ctx, turn, move), move, 1n+queries,
        unit => first_counted(~D, ~admit, depth, ctx, turn, rest, 1n+queries))

def exact_result(found: Maybe<&2, P.AtlasMove> & Nat, +depth: Nat, ceiling: Nat, below: Nat -> Selection) -> Selection:
  (move, queries) = found
  match move:
    case None{}: below(queries)
    case Some{value}: Best{value, depth, Nat.is_eq(depth, ceiling), queries}

def exact_depth(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +ceiling: Nat, +ctx: D, +turn: G.Turn,
  +moves: +List<P.AtlasMove>, queries: Nat) -> Selection:
  match depth:
    case 0n:
      exact_result(first_counted(~D, ~admit, 0n, ctx, turn, moves, queries), 0n, ceiling, n => NoMove{n})
    case 1n+rest:
      exact_result(first_counted(~D, ~admit, 1n+rest, ctx, turn, moves, queries), 1n+rest, ceiling,
        n => exact_depth(~D, ~admit, rest, ceiling, ctx, turn, moves, n))

# Reference scans every candidate at each descending depth until one passes.
def exhaustive(~D: Data, ~admit: D -> G.State -> Bool, +ceiling: Nat, +ctx: D, +turn: G.Turn,
  +moves: +List<P.AtlasMove>) -> Selection:
  exact_depth(~D, ~admit, ceiling, ceiling, ctx, turn, moves, 0n)

# Probe the largest surviving horizon of the whole turn, sharing a cutoff
# across the alternatives. Prefer a hinted depth, then tighten only the
# unresolved side. A checked hint followed by its adjacent failed horizon
# settles the decision without finding the value of any individual rival.
def probe_result(found: Maybe<&2, P.AtlasMove> & Nat,
  higher: P.AtlasMove -> Nat -> Selection, lower: Nat -> Selection) -> Selection:
  (move, count) = found
  match move:
    case None{}: lower(count)
    case Some{value}: higher(value, count)

def choose_refinement(done: Bool, result: Selection, pending: Unit -> Selection) -> Selection:
  match done:
    case True{}: result
    case False{}: pending(Unit{})

def refine(~D: Data, ~admit: D -> G.State -> Bool, fuel: Nat, +ctx: D, +turn: G.Turn,
  +moves: +List<P.AtlasMove>, +ceiling: Nat, +lower: Nat, +upper: Nat, +move: P.AtlasMove, +queries: Nat) -> Selection:
  match fuel:
    case 0n: Best{move, lower, Nat.is_eq(lower, ceiling), queries}
    case 1n++rest:
      +mid = Nat.add(lower, Nat.div(Nat.add(Nat.sub(upper, lower), 1n), 2n))
      choose_refinement(Nat.is_eq(lower, upper), Best{move, lower, Nat.is_eq(lower, ceiling), queries},
        unit => probe_result(first_counted(~D, ~admit, mid, ctx, turn, moves, queries),
          better => count => refine(~D, ~admit, rest, ctx, turn, moves, ceiling, mid, upper, better, count),
          count => refine(~D, ~admit, rest, ctx, turn, moves, ceiling, lower, Nat.sub(mid, 1n), move, count)))

def prove_above_hint(~D: Data, ~admit: D -> G.State -> Bool, +ceiling: Nat, +ctx: D, +turn: G.Turn,
  +moves: +List<P.AtlasMove>, +hint: Nat, +move: P.AtlasMove, +queries: Nat) -> Selection:
  choose_refinement(Nat.is_eq(hint, ceiling), Best{move, hint, True{}, queries},
    unit => probe_result(first_counted(~D, ~admit, 1n+hint, ctx, turn, moves, queries),
      better => count => refine(~D, ~admit, ceiling, ctx, turn, moves, ceiling, 1n+hint, ceiling, better, count),
      count => Best{move, hint, False{}, count}))

def below_hint(~D: Data, ~admit: D -> G.State -> Bool, +hint: Nat, +ceiling: Nat, +ctx: D, +turn: G.Turn,
  +moves: +List<P.AtlasMove>, +queries: Nat) -> Selection:
  match hint:
    case 0n: NoMove{queries}
    case 1n+upper:
      probe_result(first_counted(~D, ~admit, 0n, ctx, turn, moves, queries),
        move => count => refine(~D, ~admit, upper, ctx, turn, moves, ceiling, 0n, upper, move, count),
        count => NoMove{count})

def bounded(~D: Data, ~admit: D -> G.State -> Bool, +ceiling: Nat, +guess: Nat, +ctx: D, +turn: G.Turn,
  +moves: +List<P.AtlasMove>) -> Selection:
  +hint = Nat.min(ceiling, guess)
  probe_result(first_counted(~D, ~admit, hint, ctx, turn, moves, 0n),
    move => count => prove_above_hint(~D, ~admit, ceiling, ctx, turn, moves, hint, move, count),
    count => below_hint(~D, ~admit, hint, ceiling, ctx, turn, moves, count))

# This verifier sees every root candidate. It checks a winning depth for the
# chosen move and a single failed depth for all competitors (including itself).
def no_reply_at(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +ctx: D, +turn: G.Turn,
  moves: +List<P.AtlasMove>) -> Bool:
  match moves:
    case Nil{}: True{}
    case Con{move, rest}:
      both(Bool.not(move_survives(~D, ~admit, depth, ctx, turn, move)),
        unit => no_reply_at(~D, ~admit, depth, ctx, turn, rest))

def verify_best(~D: Data, ~admit: D -> G.State -> Bool, +future: Nat, +ctx: D,
  +turn: G.Turn, move: P.AtlasMove, moves: +List<P.AtlasMove>) -> Bool:
  both(move_survives(~D, ~admit, future, ctx, turn, move),
    unit => no_reply_at(~D, ~admit, 1n+future, ctx, turn, moves))

def current(turn: G.Turn) -> G.Piece:
  G.Turn{board, mask, piece} = turn
  piece

def verify_turn(~D: Data, ~admit: D -> G.State -> Bool, +future: Nat, +ctx: D, +turn: G.Turn,
  move: P.AtlasMove) -> Bool:
  verify_best(~D, ~admit, future, ctx, turn, move, C.actions(current(turn)))
