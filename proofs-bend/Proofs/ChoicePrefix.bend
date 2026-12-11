import Base
import ../Tetris/Game.bend as G
import ../Tetris/Process.bend as T
import ../Tetris/Policy.bend as P
import ./Arithmetic.bend as A
import ./Equality.bend as E
import ./Policy.bend as Policy

# Shortening a finite horizon preserves every winning choice expression.

def known_evaluation(depth: Nat, bit: Bool) -> {T.evaluate(depth, T.Known{bit}) == bit : Bool}:
  match depth:
    case 0n: {==}
    case 1n+rest: {==}

def all_evaluation(+depth: Nat, +left: T.Choice, +right: T.Choice) ->
  {T.evaluate(depth, T.All{left, right}) == Bool.and(T.evaluate(depth, left), T.evaluate(depth, right)) : Bool}:
  match depth:
    case 0n: {==}
    case 1n+rest: {==}

def any_evaluation(+depth: Nat, +left: T.Choice, +right: T.Choice) ->
  {T.evaluate(depth, T.Any{left, right}) == Bool.or(T.evaluate(depth, left), T.evaluate(depth, right)) : Bool}:
  match depth:
    case 0n: {==}
    case 1n+rest: {==}

def truth_from_equal(+a: Bool, +b: Bool, equality: {a == b : Bool}, yes: {b == True{} : Bool}) ->
  {a == True{} : Bool}:
  Equal.trans(Bool, a, b, True{}, equality, yes)

def truth_to_equal(+a: Bool, +b: Bool, equality: {a == b : Bool}, yes: {a == True{} : Bool}) ->
  {b == True{} : Bool}:
  truth_from_equal(b, a, Equal.sym(Bool, a, b, equality), yes)

# Shortening a horizon preserves every true leaf or positive subexpression.

def or_right(+left: Bool, +right: Bool, yes: {right == True{} : Bool}) -> {Bool.or(left, right) == True{} : Bool}:
  match left:
    case False{}: yes
    case True{}: {==}

def or_left(+left: Bool, right: Bool, yes: {left == True{} : Bool}) -> {Bool.or(left, right) == True{} : Bool}:
  match left:
    case False{}: Empty.absurd({right == True{} : Bool}, A.false_true(yes))
    case True{}: {==}

def or_preserves(+a: Bool, +b: Bool, +c: Bool, +d: Bool,
  left: {a == True{} : Bool} -> {c == True{} : Bool}, right: {b == True{} : Bool} -> {d == True{} : Bool},
  live: {Bool.or(a, b) == True{} : Bool}) -> {Bool.or(c, d) == True{} : Bool}:
  match a:
    case False{}: or_right(c, d, right(live))
    case True{}: or_left(c, d, left({==}))

def evaluation_prefix(+shorter: Nat, +longer: Nat, +expression: T.Choice,
  +ordered: {Nat.is_le(shorter, longer) == True{} : Bool}, +live: {T.evaluate(longer, expression) == True{} : Bool}) ->
  {T.evaluate(shorter, expression) == True{} : Bool}:
  match shorter longer expression:
    case +s +l T.Known{+bit}:
      truth_from_equal(T.evaluate(s, T.Known{bit}), bit, known_evaluation(s, bit),
        truth_to_equal(T.evaluate(l, T.Known{bit}), bit, known_evaluation(l, bit), live))
    case 0n 0n T.Follow{state}: live
    case 0n 1n+l T.Follow{+state}:
      E.and_left(P.node_valid(state), T.evaluate(l, T.draw_choices(G.pieces(), state)), live)
    case 1n+s 0n T.Follow{+state}:
      Empty.absurd({T.evaluate(1n+s, T.Follow{state}) == True{} : Bool}, A.false_true(ordered))
    case 1n+s 1n+l T.Follow{+state}:
      +valid = P.node_valid(state)
      +choices = T.draw_choices(G.pieces(), state)
      +later = T.evaluate(l, choices)
      Policy.and_intro(valid, T.evaluate(s, choices), E.and_left(valid, later, live),
        evaluation_prefix(s, l, choices, ordered, E.and_right(valid, later, live)))
    case +s +l T.All{+head, +tail}:
      +a = T.evaluate(l, head)
      +b = T.evaluate(l, tail)
      +c = T.evaluate(s, head)
      +d = T.evaluate(s, tail)
      +both = truth_to_equal(T.evaluate(l, T.All{head, tail}), Bool.and(a, b), all_evaluation(l, head, tail), live)
      truth_from_equal(T.evaluate(s, T.All{head, tail}), Bool.and(c, d), all_evaluation(s, head, tail),
        Policy.and_intro(c, d, evaluation_prefix(s, l, head, ordered, E.and_left(a, b, both)),
          evaluation_prefix(s, l, tail, ordered, E.and_right(a, b, both))))
    case +s +l T.Any{+head, +tail}:
      +a = T.evaluate(l, head)
      +b = T.evaluate(l, tail)
      +c = T.evaluate(s, head)
      +d = T.evaluate(s, tail)
      truth_from_equal(T.evaluate(s, T.Any{head, tail}), Bool.or(c, d), any_evaluation(s, head, tail),
        or_preserves(a, b, c, d, yes => evaluation_prefix(s, l, head, ordered, yes),
          yes => evaluation_prefix(s, l, tail, ordered, yes),
          truth_to_equal(T.evaluate(l, T.Any{head, tail}), Bool.or(a, b), any_evaluation(l, head, tail), live)))
