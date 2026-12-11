import Base
import ../Tetris/Game.bend as G
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ./Arithmetic.bend as A
import ./ChoicePrefix.bend as ChoiceProof
import ./SafetySimulationLaws.bend as Laws
import ./Safety.bend as Horizon
import ./Policy.bend as Valid
import ./Equality.bend as E

def all_head(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +depth: Nat, +left: T.Choice, +right: T.Choice,
  live: {S.evaluate(~D, ~admit, depth, T.All{left, right}, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, left, ctx) == True{} : Bool}:
  +a = S.evaluate(~D, ~admit, depth, left, ctx)
  +b = S.evaluate(~D, ~admit, depth, right, ctx)
  E.and_left(a, b, Horizon.both_to_and(a, b, Horizon.eval_all_live(~D, ~admit, depth, left, right, ctx, live)))

def all_tail(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +depth: Nat, +left: T.Choice, +right: T.Choice,
  live: {S.evaluate(~D, ~admit, depth, T.All{left, right}, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, right, ctx) == True{} : Bool}:
  +a = S.evaluate(~D, ~admit, depth, left, ctx)
  +b = S.evaluate(~D, ~admit, depth, right, ctx)
  E.and_right(a, b, Horizon.both_to_and(a, b, Horizon.eval_all_live(~D, ~admit, depth, left, right, ctx, live)))

def all_intro(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +depth: Nat, +left: T.Choice, +right: T.Choice,
  first: {S.evaluate(~D, ~admit, depth, left, ctx) == True{} : Bool},
  second: {S.evaluate(~D, ~admit, depth, right, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, T.All{left, right}, ctx) == True{} : Bool}:
  +a = S.evaluate(~D, ~admit, depth, left, ctx)
  +b = S.evaluate(~D, ~admit, depth, right, ctx)
  Horizon.eval_all_live_back(~D, ~admit, depth, left, right, ctx, Horizon.both_from_and(a, b, Valid.and_intro(a, b, first, second)))

def any_head(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +depth: Nat, +left: T.Choice, +right: T.Choice,
  +live: {S.evaluate(~D, ~admit, depth, left, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, T.Any{left, right}, ctx) == True{} : Bool}:
  +a = S.evaluate(~D, ~admit, depth, left, ctx)
  +b = S.evaluate(~D, ~admit, depth, right, ctx)
  Horizon.eval_any_live_back(~D, ~admit, depth, left, right, ctx, Horizon.either_from_or(a, b, ChoiceProof.or_left(a, b, live)))

def any_tail(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +depth: Nat, +left: T.Choice, +right: T.Choice,
  live: {S.evaluate(~D, ~admit, depth, right, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, T.Any{left, right}, ctx) == True{} : Bool}:
  +a = S.evaluate(~D, ~admit, depth, left, ctx)
  +b = S.evaluate(~D, ~admit, depth, right, ctx)
  Horizon.eval_any_live_back(~D, ~admit, depth, left, right, ctx, Horizon.either_from_or(a, b, ChoiceProof.or_right(a, b, live)))

def any_elim(a: Bool, +b: Bool, +c: Bool, live: {Bool.or(a, b) == True{} : Bool},
  left: {a == True{} : Bool} -> {c == True{} : Bool}, right: {b == True{} : Bool} -> {c == True{} : Bool}) ->
  {c == True{} : Bool}:
  match a:
    case True{}: left({==})
    case False{}: right(live)

def step_checked(~D: Data, ~admit: D -> G.State -> Bool, ~related: G.State -> G.State -> Data,
  +depth: Nat, +left: T.Choice, +right: T.Choice, +ctx: D,
  package: Sigma<&2, &2, Laws.Derivation, proof => Laws.Lift(~related, proof, left, right)>,
  +live: {S.evaluate(~D, ~admit, depth, left, ctx) == True{} : Bool},
  recurse: @proof:Laws.Derivation -> Laws.Lift(~related, proof, left, right) ->
    {S.evaluate(~D, ~admit, depth, left, ctx) == True{} : Bool} ->
    {S.evaluate(~D, ~admit, depth, right, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, right, ctx) == True{} : Bool}:
  (proof, local) = package
  recurse(proof, local, live)

def step_tree(~D: Data, ~admit: D -> G.State -> Bool, ~related: G.State -> G.State -> Data,
  ~admission: Laws.Admission(~D, ~admit, ~related), ~step: Laws.Simulation(~related),
  +depth: Nat, derivation: Laws.Derivation, +left: T.Choice, +right: T.Choice, +ctx: D,
  lift: Laws.Lift(~related, derivation, left, right),
  +live: {S.evaluate(~D, ~admit, depth, left, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, right, ctx) == True{} : Bool}:
  match depth derivation left right:
    case +n Laws.FalseLeaf{} T.Known{+bit} r:
      Empty.absurd({S.evaluate(~D, ~admit, n, r, ctx) == True{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, bit, True{}, Equal.sym(Bool, bit, False{}, lift),
          ChoiceProof.truth_to_equal(S.evaluate(~D, ~admit, n, T.Known{bit}, ctx), bit,
            Horizon.known(~D, ~admit, n, bit, ctx), live))))
    case +n Laws.TrueLeaf{} T.Known{+a} T.Known{+b}:
      ChoiceProof.truth_from_equal(S.evaluate(~D, ~admit, n, T.Known{b}, ctx), b, Horizon.known(~D, ~admit, n, b, ctx),
        ChoiceProof.truth_to_equal(a, b, lift, ChoiceProof.truth_to_equal(
          S.evaluate(~D, ~admit, n, T.Known{a}, ctx), a, Horizon.known(~D, ~admit, n, a, ctx), live)))
    case 0n Laws.Follow{} T.Follow{+a} T.Follow{+b}:
      admission(ctx, a, b, lift, live)
    case 1n+n Laws.Follow{} T.Follow{+a} T.Follow{+b}:
      +retained = lift
      +old = admit(ctx, a)
      +new = admit(ctx, b)
      +old_tree = S.choices(G.pieces(), a)
      +new_tree = S.choices(G.pieces(), b)
      +future = S.evaluate(~D, ~admit, n, old_tree, ctx)
      +next = S.evaluate(~D, ~admit, n, new_tree, ctx)
      +passed = Horizon.both_to_and(old, future, live)
      Horizon.both_from_and(new, next, Valid.and_intro(new, next, admission(ctx, a, b, retained, E.and_left(old, future, passed)),
        step_checked(~D, ~admit, ~related, n, old_tree, new_tree, ctx, step(a, b, retained),
          E.and_right(old, future, passed), proof => local => yes =>
            step_tree(~D, ~admit, ~related, ~admission, ~step, n, proof, old_tree, new_tree, ctx, local, yes))))
    case +n Laws.Both{one, two} T.All{+a, +b} T.All{+c, +d}:
      (first, second) = lift
      all_intro(~D, ~admit, ctx, n, c, d,
        step_tree(~D, ~admit, ~related, ~admission, ~step, n, one, a, c, ctx, first, all_head(~D, ~admit, ctx, n, a, b, live)),
        step_tree(~D, ~admit, ~related, ~admission, ~step, n, two, b, d, ctx, second, all_tail(~D, ~admit, ctx, n, a, b, live)))
    case +n Laws.EitherReply{one, two} T.Any{+a, +b} +r:
      (first, second) = lift
      +x = S.evaluate(~D, ~admit, n, a, ctx)
      +y = S.evaluate(~D, ~admit, n, b, ctx)
      any_elim(x, y, S.evaluate(~D, ~admit, n, r, ctx),
        Horizon.either_to_or(x, y, Horizon.eval_any_live(~D, ~admit, n, a, b, ctx, live)),
        yes => step_tree(~D, ~admit, ~related, ~admission, ~step, n, one, a, r, ctx, first, yes),
        yes => step_tree(~D, ~admit, ~related, ~admission, ~step, n, two, b, r, ctx, second, yes))
    case +n Laws.PickFirst{proof} l T.Any{+a, +b}:
      any_head(~D, ~admit, ctx, n, a, b, step_tree(~D, ~admit, ~related, ~admission, ~step, n, proof, l, a, ctx, lift, live))
    case +n Laws.PickSecond{proof} l T.Any{+a, +b}:
      any_tail(~D, ~admit, ctx, n, a, b, step_tree(~D, ~admit, ~related, ~admission, ~step, n, proof, l, b, ctx, lift, live))
    case +n Laws.RequireFirst{proof} T.All{+a, +b} r:
      step_tree(~D, ~admit, ~related, ~admission, ~step, n, proof, a, r, ctx, lift, all_head(~D, ~admit, ctx, n, a, b, live))
    case +n Laws.RequireSecond{proof} T.All{+a, +b} r:
      step_tree(~D, ~admit, ~related, ~admission, ~step, n, proof, b, r, ctx, lift, all_tail(~D, ~admit, ctx, n, a, b, live))
    case +n Laws.FalseLeaf{} T.Follow{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.FalseLeaf{} T.All{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.FalseLeaf{} T.Any{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.TrueLeaf{} T.Follow{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.TrueLeaf{} T.All{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.TrueLeaf{} T.Any{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.TrueLeaf{} T.Known{_} T.Follow{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.TrueLeaf{} T.Known{_} T.All{_, _}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.TrueLeaf{} T.Known{_} T.Any{_, _}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Follow{} T.Known{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Follow{} T.All{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Follow{} T.Any{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Follow{} T.Follow{_} T.Known{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Follow{} T.Follow{_} T.All{_, _}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Follow{} T.Follow{_} T.Any{_, _}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Both{_, _} T.Known{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Both{_, _} T.Follow{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Both{_, _} T.Any{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Both{_, _} T.All{_, _} T.Known{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Both{_, _} T.All{_, _} T.Follow{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.Both{_, _} T.All{_, _} T.Any{_, _}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.EitherReply{_, _} T.Known{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.EitherReply{_, _} T.Follow{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.EitherReply{_, _} T.All{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.PickFirst{_} _ T.Known{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.PickFirst{_} _ T.Follow{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.PickFirst{_} _ T.All{_, _}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.PickSecond{_} _ T.Known{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.PickSecond{_} _ T.Follow{_}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.PickSecond{_} _ T.All{_, _}:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.RequireFirst{_} T.Known{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.RequireFirst{_} T.Follow{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.RequireFirst{_} T.Any{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.RequireSecond{_} T.Known{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.RequireSecond{_} T.Follow{_} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)
    case +n Laws.RequireSecond{_} T.Any{_, _} _:
      Empty.absurd({S.evaluate(~D, ~admit, n, right, ctx) == True{} : Bool}, lift)

def Laws.safety_simulation(D, admit, related, admission, step, context, worse, better, depth, pair, live):
  step_tree(~D, ~admit, ~related, ~admission, ~step, depth, Laws.Follow{}, T.Follow{worse}, T.Follow{better}, context, pair, live)

