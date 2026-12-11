import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ../Tetris/PhaseSearch.bend as Q
import ./PhaseSearchLaws.bend as Laws
import ./Safety.bend as H
import ./Choice.bend as Choice
import ./ChoicePrefix.bend as PrefixFacts
import ./Policy.bend as Policy
import ./Arithmetic.bend as A
import ./Equality.bend as E

def use_subset(+smaller: +List<G.State>, +larger: +List<G.State>, +state: G.State,
  +subset: Laws.Subset(smaller, larger), inside: P.Member(state, smaller)) ->
  {P.member(state, larger) == True{} : Bool}:
  match smaller:
    case Nil{}: Empty.absurd({P.member(state, larger) == True{} : Bool}, inside)
    case Con{+head, +rest}:
      match subset inside:
        case (first, tail) Inl{same}:
          PrefixFacts.truth_from_equal(P.member(state, larger), P.member(head, larger),
            Equal.cong(G.State, Bool, node => P.member(node, larger), state, head, same), first)
        case (first, tail) Inr{later}:
          use_subset(rest, larger, state, tail, later)

def member_flag(+smaller: +List<G.State>, +larger: +List<G.State>, +state: G.State, subset: Laws.Subset(smaller, larger),
  inside: {P.member(state, smaller) == True{} : Bool}) -> {P.member(state, larger) == True{} : Bool}:
  use_subset(smaller, larger, state, subset, Policy.member_sound(smaller, state, inside))

def known(~D: Data, ~admit: D -> G.State -> Bool, steps: Nat, bit: Bool, ctx: D, target: +List<G.State>) ->
  {Q.evaluate(~D, ~admit, steps, T.Known{bit}, ctx, target) == bit : Bool}:
  match steps:
    case 0n: {==}
    case 1n+rest: {==}

def all_value(~D: Data, ~admit: D -> G.State -> Bool, +steps: Nat, +left: T.Choice, +right: T.Choice, +ctx: D, +target: +List<G.State>) ->
  {Q.evaluate(~D, ~admit, steps, T.All{left, right}, ctx, target) ==
    S.both(Q.evaluate(~D, ~admit, steps, left, ctx, target), unit => Q.evaluate(~D, ~admit, steps, right, ctx, target)) : Bool}:
  match steps:
    case 0n: {==}
    case 1n+rest: {==}

def any_value(~D: Data, ~admit: D -> G.State -> Bool, +steps: Nat, +left: T.Choice, +right: T.Choice, +ctx: D, +target: +List<G.State>) ->
  {Q.evaluate(~D, ~admit, steps, T.Any{left, right}, ctx, target) ==
    S.either(Q.evaluate(~D, ~admit, steps, left, ctx, target), unit => Q.evaluate(~D, ~admit, steps, right, ctx, target)) : Bool}:
  match steps:
    case 0n: {==}
    case 1n+rest: {==}

def monotone(~D: Data, ~admit: D -> G.State -> Bool, +steps: Nat, tree: T.Choice, +ctx: D,
  +smaller: +List<G.State>, +larger: +List<G.State>, +subset: Laws.Subset(smaller, larger),
  +live: {Q.evaluate(~D, ~admit, steps, tree, ctx, smaller) == True{} : Bool}) ->
  {Q.evaluate(~D, ~admit, steps, tree, ctx, larger) == True{} : Bool}:
  match steps tree:
    case +n T.Known{+bit}:
      PrefixFacts.truth_from_equal(Q.evaluate(~D, ~admit, n, T.Known{bit}, ctx, larger), bit,
        known(~D, ~admit, n, bit, ctx, larger),
        PrefixFacts.truth_to_equal(Q.evaluate(~D, ~admit, n, T.Known{bit}, ctx, smaller), bit, known(~D, ~admit, n, bit, ctx, smaller), live))
    case 0n T.Follow{+state}:
      +ok = Q.allowed(~D, ~admit, ctx, state)
      +a = P.member(state, smaller)
      +b = P.member(state, larger)
      +proof = H.both_to_and(ok, a, live)
      H.both_from_and(ok, b, Policy.and_intro(ok, b, E.and_left(ok, a, proof),
        member_flag(smaller, larger, state, subset, E.and_right(ok, a, proof))))
    case 1n+n T.Follow{+state}:
      +tree = S.choices(G.pieces(), state)
      +ok = Q.allowed(~D, ~admit, ctx, state)
      +a = Q.evaluate(~D, ~admit, n, tree, ctx, smaller)
      +b = Q.evaluate(~D, ~admit, n, tree, ctx, larger)
      +proof = H.both_to_and(ok, a, live)
      H.both_from_and(ok, b, Policy.and_intro(ok, b, E.and_left(ok, a, proof),
        monotone(~D, ~admit, n, tree, ctx, smaller, larger, subset, E.and_right(ok, a, proof))))
    case +n T.All{+left, +right}:
      +a = Q.evaluate(~D, ~admit, n, left, ctx, smaller)
      +b = Q.evaluate(~D, ~admit, n, right, ctx, smaller)
      +c = Q.evaluate(~D, ~admit, n, left, ctx, larger)
      +d = Q.evaluate(~D, ~admit, n, right, ctx, larger)
      +proof = H.both_to_and(a, b, PrefixFacts.truth_to_equal(Q.evaluate(~D, ~admit, n, T.All{left, right}, ctx, smaller),
        S.both(a, unit => b), all_value(~D, ~admit, n, left, right, ctx, smaller), live))
      PrefixFacts.truth_from_equal(Q.evaluate(~D, ~admit, n, T.All{left, right}, ctx, larger), S.both(c, unit => d),
        all_value(~D, ~admit, n, left, right, ctx, larger),
        H.both_from_and(c, d, Policy.and_intro(c, d,
          monotone(~D, ~admit, n, left, ctx, smaller, larger, subset, E.and_left(a, b, proof)),
          monotone(~D, ~admit, n, right, ctx, smaller, larger, subset, E.and_right(a, b, proof)))))
    case +n T.Any{+left, +right}:
      +a = Q.evaluate(~D, ~admit, n, left, ctx, smaller)
      +b = Q.evaluate(~D, ~admit, n, right, ctx, smaller)
      +c = Q.evaluate(~D, ~admit, n, left, ctx, larger)
      +d = Q.evaluate(~D, ~admit, n, right, ctx, larger)
      PrefixFacts.truth_from_equal(Q.evaluate(~D, ~admit, n, T.Any{left, right}, ctx, larger), S.either(c, unit => d),
        any_value(~D, ~admit, n, left, right, ctx, larger),
        H.either_from_or(c, d, PrefixFacts.or_preserves(a, b, c, d,
          yes => monotone(~D, ~admit, n, left, ctx, smaller, larger, subset, yes),
          yes => monotone(~D, ~admit, n, right, ctx, smaller, larger, subset, yes),
          H.either_to_or(a, b, PrefixFacts.truth_to_equal(Q.evaluate(~D, ~admit, n, T.Any{left, right}, ctx, smaller),
            S.either(a, unit => b), any_value(~D, ~admit, n, left, right, ctx, smaller), live)))))

def keep_member(+state: G.State, +head: G.State, +tail: +List<G.State>, keep: Bool,
  found: P.Member(state, tail)) -> P.Member(state, List.filter.put(G.State, head, tail, keep)):
  match keep:
    case False{}: found
    case True{}: Inr{found}

def keep_first(+head: G.State, +tail: +List<G.State>, keep: Bool,
  yes: {keep == True{} : Bool}) -> P.Member(head, List.filter.put(G.State, head, tail, keep)):
  match keep:
    case False{}: Empty.absurd(P.Member(head, tail), A.false_true(yes))
    case True{}: Inl{{==}}

def in_filter(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +target: +List<G.State>,
  sources: +List<G.State>, +state: G.State, member: P.Member(state, sources),
  returns: {Q.returns(~D, ~admit, period, ctx, target, state) == True{} : Bool}) ->
  P.Member(state, Q.filter(~D, ~admit, period, ctx, target, sources)):
  match sources:
    case Nil{}: Empty.absurd(P.Member(state, []), member)
    case Con{+head, +rest}:
      match member:
        case Inl{+same}:
          %Equal.sym(G.State, state, head, same) : P.Member(_, Q.filter(~D, ~admit, period, ctx, target, Con{head, rest}))
          keep_first(head, Q.filter(~D, ~admit, period, ctx, target, rest),
            Q.returns(~D, ~admit, period, ctx, target, head),
            PrefixFacts.truth_from_equal(Q.returns(~D, ~admit, period, ctx, target, head),
              Q.returns(~D, ~admit, period, ctx, target, state),
              Equal.cong(G.State, Bool, node => Q.returns(~D, ~admit, period, ctx, target, node),
                head, state, Equal.sym(G.State, state, head, same)), returns))
        case Inr{later}:
          keep_member(state, head, Q.filter(~D, ~admit, period, ctx, target, rest),
            Q.returns(~D, ~admit, period, ctx, target, head),
            in_filter(~D, ~admit, period, ctx, target, rest, state, later, returns))

def preserve(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +family: +List<G.State>,
  +current: +List<G.State>, todo: +List<G.State>, +included: Laws.Subset(family, current),
  members: Laws.Subset(todo, current), closed: Laws.ReturnsTo(~D, ~admit, period, ctx, family, todo)) ->
  Laws.Subset(todo, Q.shrink(~D, ~admit, period, ctx, current)):
  match todo:
    case Nil{}: Unit{}
    case Con{+state, +tail}:
      (head, rest) = members
      (hit, later) = closed
      (Policy.member_complete(Q.shrink(~D, ~admit, period, ctx, current), state,
        in_filter(~D, ~admit, period, ctx, current, current, state, Policy.member_sound(current, state, head),
          monotone(~D, ~admit, period, T.Follow{state}, ctx, family, current, included, hit))),
        preserve(~D, ~admit, period, ctx, family, current, tail, included, rest, later))

def preserve_choice(~D: Data, ~admit: D -> G.State -> Bool, +family: +List<G.State>, +current: +List<G.State>,
  +next: +List<G.State>, unchanged: Bool, included: Laws.Subset(family, current),
  more: +List<G.State> -> Q.Search, rec: Unit -> Laws.Subset(family, Q.states(more(next)))) ->
  Laws.Subset(family, Q.states(Q.advance(current, next, unchanged, more))):
  match unchanged:
    case True{}: included
    case False{}: rec(Unit{})

def Laws.phase_search_preserves_closed(D, admit, period, ctx, fuel, family, catalog, closed, included):
  match fuel:
    case 0n: included
    case 1n+rest:
      +next = Q.shrink(~D, ~admit, period, ctx, catalog)
      preserve_choice(~D, ~admit, family, catalog, next,
        Nat.is_eq(Q.length(catalog), Q.length(next)), included,
        states => Q.iterate(~D, ~admit, rest, period, ctx, states),
        unit => Laws.phase_search_preserves_closed(~D, ~admit, period, ctx, rest, family, next, closed,
          preserve(~D, ~admit, period, ctx, family, catalog, family, included, included, closed)))

def eq_length(+a: Nat, +b: Nat, same: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+rest: Empty.absurd({0n == 1n+rest : Nat}, A.false_true(same))
    case 1n+rest 0n: Empty.absurd({1n+rest == 0n : Nat}, A.false_true(same))
    case 1n+a 1n+b: Equal.cong(Nat, Nat, n => 1n+n, a, b, eq_length(a, b, same))

def kept_length(+head: G.State, +cheap: +List<G.State>, +whole: +List<G.State>, keep: Bool,
  bound: {Nat.is_le(Q.length(cheap), Q.length(whole)) == True{} : Bool}) ->
  {Nat.is_le(Q.length(List.filter.put(G.State, head, cheap, keep)), 1n+Q.length(whole)) == True{} : Bool}:
  match keep:
    case True{}: bound
    case False{}: A.le_step(Q.length(cheap), Q.length(whole), bound)

def length_bound(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +target: +List<G.State>,
  sources: +List<G.State>) ->
  {Nat.is_le(Q.length(Q.filter(~D, ~admit, period, ctx, target, sources)), Q.length(sources)) == True{} : Bool}:
  match sources:
    case Nil{}: {==}
    case Con{+head, +rest}:
      kept_length(head, Q.filter(~D, ~admit, period, ctx, target, rest), rest,
        Q.returns(~D, ~admit, period, ctx, target, head), length_bound(~D, ~admit, period, ctx, target, rest))

def no_successor_bound(+n: Nat, gt: {Nat.is_le(1n+n, n) == True{} : Bool}) -> Empty:
  match n:
    case 0n: A.false_true(gt)
    case 1n+rest: no_successor_bound(rest, gt)

def impossible_drop(+n: Nat, +m: Nat, within: {Nat.is_le(m, n) == True{} : Bool}, eq: {1n+n == m : Nat}) -> Empty:
  no_successor_bound(n, A.le_left(m, 1n+n, n, Equal.sym(Nat, 1n+n, m, eq), within))

def all_kept(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +target: +List<G.State>,
  +head: G.State, +rest: +List<G.State>, keep: Bool,
  tested: {Q.returns(~D, ~admit, period, ctx, target, head) == keep : Bool},
  same: {1n+Q.length(rest) == Q.length(List.filter.put(G.State, head, Q.filter(~D, ~admit, period, ctx, target, rest), keep)) : Nat},
  recurse: {Q.length(rest) == Q.length(Q.filter(~D, ~admit, period, ctx, target, rest)) : Nat} ->
    Laws.ReturnsTo(~D, ~admit, period, ctx, target, rest)) ->
  Laws.ReturnsTo(~D, ~admit, period, ctx, target, Con{head, rest}):
  match keep:
    case False{}:
      Empty.absurd(Laws.ReturnsTo(~D, ~admit, period, ctx, target, Con{head, rest}),
        impossible_drop(Q.length(rest), Q.length(Q.filter(~D, ~admit, period, ctx, target, rest)),
          length_bound(~D, ~admit, period, ctx, target, rest), same))
    case True{}:
      (tested, recurse(Equal.cong(Nat, Nat, A.predecessor, 1n+Q.length(rest),
        1n+Q.length(Q.filter(~D, ~admit, period, ctx, target, rest)), same)))

def full_pass(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +target: +List<G.State>,
  sources: +List<G.State>, same: {Q.length(sources) == Q.length(Q.filter(~D, ~admit, period, ctx, target, sources)) : Nat}) ->
  Laws.ReturnsTo(~D, ~admit, period, ctx, target, sources):
  match sources:
    case Nil{}: Unit{}
    case Con{+head, +rest}:
      all_kept(~D, ~admit, period, ctx, target, head, rest, Q.returns(~D, ~admit, period, ctx, target, head), {==}, same,
        tail => full_pass(~D, ~admit, period, ctx, target, rest, tail))

def Laws.phase_search_equal_length_closed(D, admit, period, ctx, catalog, unchanged):
  full_pass(~D, ~admit, period, ctx, catalog, catalog,
    eq_length(Q.length(catalog), Q.length(Q.shrink(~D, ~admit, period, ctx, catalog)), unchanged))

def strict_length(+small: Nat, +large: Nat,
  bound: {Nat.is_le(small, large) == True{} : Bool},
  different: {Nat.is_eq(large, small) == False{} : Bool}) ->
  {Nat.is_le(1n+small, large) == True{} : Bool}:
  match small large:
    case 0n 0n: Equal.sym(Bool, True{}, False{}, different)
    case 0n 1n+rest: A.zero_le(rest)
    case 1n+rest 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(bound))
    case 1n+a 1n+b: strict_length(a, b, bound, different)

def stable_result(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +current: +List<G.State>,
  +next: +List<G.State>, stable: Bool, more: +List<G.State> -> Q.Search,
  eq: {Nat.is_eq(Q.length(current), Q.length(next)) == stable : Bool},
  yes: {Nat.is_eq(Q.length(current), Q.length(next)) == True{} : Bool} ->
    Laws.ReturnsTo(~D, ~admit, period, ctx, current, current),
  recurse: {Nat.is_eq(Q.length(current), Q.length(next)) == False{} : Bool} ->
    Laws.StableFamily(~D, ~admit, period, ctx, more(next))) ->
  Laws.StableFamily(~D, ~admit, period, ctx, Q.advance(current, next, stable, more)):
  match stable:
    case True{}: yes(eq)
    case False{}: recurse(eq)

def enough(~D: Data, ~admit: D -> G.State -> Bool, +fuel: Nat, +period: Nat, +ctx: D, +current: +List<G.State>,
  bound: {Nat.is_le(1n+Q.length(current), fuel) == True{} : Bool}) ->
  Laws.StableFamily(~D, ~admit, period, ctx, Q.iterate(~D, ~admit, fuel, period, ctx, current)):
  match fuel:
    case 0n: A.false_true(bound)
    case 1n+rest:
      +next = Q.shrink(~D, ~admit, period, ctx, current)
      stable_result(~D, ~admit, period, ctx, current, next, Nat.is_eq(Q.length(current), Q.length(next)),
        states => Q.iterate(~D, ~admit, rest, period, ctx, states), {==},
        yes => Laws.phase_search_equal_length_closed(~D, ~admit, period, ctx, current, yes),
        no => enough(~D, ~admit, rest, period, ctx, next, A.le_trans(1n+Q.length(next), Q.length(current), rest,
          strict_length(Q.length(next), Q.length(current), length_bound(~D, ~admit, period, ctx, current, current), no), bound)))

def Laws.phase_search_stabilizes(D, admit, period, ctx, catalog):
  enough(~D, ~admit, 1n+Q.length(catalog), period, ctx, catalog, A.le_refl(1n+Q.length(catalog)))

def include_head(+small: +List<G.State>, +whole: +List<G.State>, +head: G.State, proof: Laws.Subset(small, whole)) ->
  Laws.Subset(small, Con{head, whole}):
  match small:
    case Nil{}: Unit{}
    case Con{+state, +rest}:
      (first, later) = proof
      (Policy.member_complete(Con{head, whole}, state, Inr{Policy.member_sound(whole, state, first)}),
        include_head(rest, whole, head, later))

def reflexive(+states: +List<G.State>) -> Laws.Subset(states, states):
  match states:
    case Nil{}: Unit{}
    case Con{+head, +rest}:
      (Policy.member_complete(Con{head, rest}, head, Inl{{==}}), include_head(rest, rest, head, reflexive(rest)))

def compose(+small: +List<G.State>, +middle: +List<G.State>, +large: +List<G.State>,
  first: Laws.Subset(small, middle), +second: Laws.Subset(middle, large)) ->
  Laws.Subset(small, large):
  match small:
    case Nil{}: Unit{}
    case Con{+head, +rest}:
      (included, tail) = first
      (member_flag(middle, large, head, second, included), compose(rest, middle, large, tail, second))

def keep_subset(+head: G.State, +kept: +List<G.State>, +whole: +List<G.State>, keep: Bool,
  rest: Laws.Subset(kept, whole)) ->
  Laws.Subset(List.filter.put(G.State, head, kept, keep), Con{head, whole}):
  match keep:
    case False{}: include_head(kept, whole, head, rest)
    case True{}: (Policy.member_complete(Con{head, whole}, head, Inl{{==}}), include_head(kept, whole, head, rest))

def filter_subset(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +target: +List<G.State>,
  sources: +List<G.State>) ->
  Laws.Subset(Q.filter(~D, ~admit, period, ctx, target, sources), sources):
  match sources:
    case Nil{}: Unit{}
    case Con{+head, +tail}:
      keep_subset(head, Q.filter(~D, ~admit, period, ctx, target, tail), tail,
        Q.returns(~D, ~admit, period, ctx, target, head), filter_subset(~D, ~admit, period, ctx, target, tail))

def stay_choice(+current: +List<G.State>, +next: +List<G.State>, stable: Bool, more: +List<G.State> -> Q.Search,
  smaller: Laws.Subset(next, current), recurse: Unit -> Laws.Subset(Q.states(more(next)), next)) ->
  Laws.Subset(Q.states(Q.advance(current, next, stable, more)), current):
  match stable:
    case True{}: reflexive(current)
    case False{}: compose(Q.states(more(next)), next, current, recurse(Unit{}), smaller)

def Laws.phase_search_stays_in_catalog(D, admit, period, ctx, fuel, catalog):
  match fuel:
    case 0n: reflexive(catalog)
    case 1n+rest:
      +next = Q.shrink(~D, ~admit, period, ctx, catalog)
      stay_choice(catalog, next, Nat.is_eq(Q.length(catalog), Q.length(next)),
        states => Q.iterate(~D, ~admit, rest, period, ctx, states),
        filter_subset(~D, ~admit, period, ctx, catalog, catalog),
        unit => Laws.phase_search_stays_in_catalog(~D, ~admit, period, ctx, rest, next))

def contradiction_at_empty(+head: G.State, +catalog: +List<G.State>, inside: {P.member(head, catalog) == True{} : Bool},
  empty: {catalog == [] : +List<G.State>}) -> Empty:
  A.false_true(PrefixFacts.truth_to_equal(P.member(head, catalog), False{},
    Equal.cong(+List<G.State>, Bool, nodes => P.member(head, nodes), catalog, [], empty), inside))

def head_in_result(+head: G.State, +rest: +List<G.State>, +result: Q.Search,
  inside: Laws.Subset(Con{head, rest}, Q.states(result)), empty: {result == Q.Stable{[]} : Q.Search}) -> Empty:
  (found, tail) = inside
  contradiction_at_empty(head, Q.states(result), found,
    Equal.cong(Q.Search, +List<G.State>, Q.states, result, Q.Stable{[]}, empty))

def Laws.phase_search_empty_excludes(D, admit, period, ctx, head, rest, catalog, closed, included, empty):
  head_in_result(head, rest, Q.solve(~D, ~admit, period, ctx, catalog),
    Laws.phase_search_preserves_closed(~D, ~admit, period, ctx, 1n+Q.length(catalog), Con{head, rest}, catalog, closed, included), empty)

def Laws.phase_search_entry_refutation(D, admit, period, ctx, deadline, start, family, catalog, closed, included, no):
  +solved = Q.states(Q.solve(~D, ~admit, period, ctx, catalog))
  +outer = Q.returns(~D, ~admit, deadline, ctx, solved, start)
  +inner = Q.returns(~D, ~admit, deadline, ctx, family, start)
  Choice.false_later(outer, inner, no,
    yes => monotone(~D, ~admit, deadline, T.Follow{start}, ctx, family, solved,
      Laws.phase_search_preserves_closed(~D, ~admit, period, ctx, 1n+Q.length(catalog), family, catalog, closed, included), yes))

def Laws.handoff_subset_refutation(D, admit, steps, ctx, source, smaller, larger, included, failed):
  Choice.false_later(Q.returns(~D, ~admit, steps, ctx, larger, source),
    Q.returns(~D, ~admit, steps, ctx, smaller, source), failed,
    yes => monotone(~D, ~admit, steps, T.Follow{source}, ctx, smaller, larger, included, yes))
