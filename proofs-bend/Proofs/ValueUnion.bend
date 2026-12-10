# Union (append) composition of exact finite value supports.
#
# A `Value.Keys()` support is the score data: `score_keys(keys, turn)` is 1
# exactly on listed turns. Closure (`keys_closed`) and entry (`keys_entry`)
# are checked against that score with the deterministic first-passing
# selector `choose_key`. These laws show two certified supports compose by
# list append: the union score is the max (OR) of the parts, closure and
# entry lift componentwise, and the safety corollary keeps the
# score-derived moves of the union. Exact `Game.Turn` equality, bag refill,
# and first-passing selection are preserved because every step reuses the
# exact floor/continuation/selector definitions.
#
# Intersection is not claimed: at a shared turn, the two sides may rely on
# different passing moves, and one deterministic selector keeps only the
# first. A successor set inside both sides need not exist.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Predecessor.bend as Actions
import ./Value.bend as VP
import ./Equality.bend as E
import ./Policy.bend as Policy

# 15. Value functions and safety (union of exact supports)

# Guarantees: the union score is the max of the component scores.
# Why it matters: appending supports takes the OR of their exact-turn tests.
law value_union_score_append:
  for +left: V.Keys()
  for +right: V.Keys()
  for +turn: G.Turn
  {V.indicators(union(left, right), turn) == Nat.max(V.indicators(left, turn), V.indicators(right, turn)) : Nat}

# Guarantees: the union clears threshold one exactly when either part does.
# Why it matters: admission to the union is membership in either support.
law value_union_score_threshold:
  for +left: V.Keys()
  for +right: V.Keys()
  for +turn: G.Turn
  {Nat.is_le(1n, V.indicators(union(left, right), turn)) ==
    Bool.or(Nat.is_le(1n, V.indicators(left, turn)), Nat.is_le(1n, V.indicators(right, turn))) : Bool}

# Guarantees: closure of each support in itself gives closure of the union in the union.
# Why it matters: certified supports compose without rechecking the joint tree.
law value_union_closed:
  for +left: V.Keys()
  for +right: V.Keys()
  for closed_left: {V.keys_closed(left, left) == True{} : Bool}
  for closed_right: {V.keys_closed(right, right) == True{} : Bool}
  {V.keys_closed(union(left, right), union(left, right)) == True{} : Bool}

# Guarantees: entry from the left support enters the union.
# Why it matters: only one side must cover the actual initial draws.
law value_union_entry_left:
  for +left: V.Keys()
  for +right: V.Keys()
  for entry: {V.keys_entry(left) == True{} : Bool}
  {V.keys_entry(union(left, right)) == True{} : Bool}

# Guarantees: entry from the right support enters the union.
# Why it matters: the union keeps whichever side covers the initial draws.
law value_union_entry_right:
  for +left: V.Keys()
  for +right: V.Keys()
  for entry: {V.keys_entry(right) == True{} : Bool}
  {V.keys_entry(union(left, right)) == True{} : Bool}

# Guarantees: closed parts plus entry on either side survive every finite legal
# new-game prefix under the union score selector.
# Why it matters: modular certificates compose into one score-derived policy.
law value_union_verified_new_game:
  for +left: V.Keys()
  for +right: V.Keys()
  for +pieces: +List<G.Piece>
  for closed_left: {V.keys_closed(left, left) == True{} : Bool}
  for closed_right: {V.keys_closed(right, right) == True{} : Bool}
  for entry: Either<&2, &2, {V.keys_entry(left) == True{} : Bool}, {V.keys_entry(right) == True{} : Bool}>
  {V.run(~V.Keys(), ~V.choose_key, union(left, right), pieces)(G.init()) == True{} : Bool}

def union(+left: V.Keys(), +right: V.Keys()) -> V.Keys():
  List.append(&2, G.Turn, left, right)

def max_assoc(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.max(Nat.max(a, b), c) == Nat.max(a, Nat.max(b, c)) : Nat}:
  match a b c:
    case 0n b c: {==}
    case 1n+p 0n 0n: {==}
    case 1n+p 0n 1n+q: {==}
    case 1n+p 1n+q 0n: {==}
    case 1n+p 1n+q 1n+r:
      Equal.cong(Nat, Nat, value => 1n+value,
        Nat.max(Nat.max(p, q), r), Nat.max(p, Nat.max(q, r)), max_assoc(p, q, r))

def and_assoc(+a: Bool, +b: Bool, +c: Bool) ->
  {Bool.and(a, Bool.and(b, c)) == Bool.and(Bool.and(a, b), c) : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def indicators_append(+left: V.Keys(), +right: V.Keys(), +turn: G.Turn) ->
  {V.indicators(union(left, right), turn) == Nat.max(V.indicators(left, turn), V.indicators(right, turn)) : Nat}:
  match left:
    case Nil{}: {==}
    case Con{+key, +rest}:
      +tail = indicators_append(rest, right, turn)
      +exact = V.exact_turn(turn, key)
      +small = V.indicators(rest, turn)
      +big = V.indicators(right, turn)
      Equal.trans(Nat,
        Nat.max(exact, V.indicators(union(rest, right), turn)),
        Nat.max(exact, Nat.max(small, big)),
        Nat.max(Nat.max(exact, small), big),
        Equal.cong(Nat, Nat, value => Nat.max(exact, value),
          V.indicators(union(rest, right), turn), Nat.max(small, big), tail),
        Equal.sym(Nat, Nat.max(Nat.max(exact, small), big), Nat.max(exact, Nat.max(small, big)),
          max_assoc(exact, small, big)))

def union_threshold(+left: V.Keys(), +right: V.Keys(), +turn: G.Turn) ->
  {Nat.is_le(1n, V.indicators(union(left, right), turn)) ==
    Bool.or(Nat.is_le(1n, V.indicators(left, turn)), Nat.is_le(1n, V.indicators(right, turn))) : Bool}:
  +small = V.indicators(left, turn)
  +big = V.indicators(right, turn)
  Equal.trans(Bool, Nat.is_le(1n, V.indicators(union(left, right), turn)), Nat.is_le(1n, Nat.max(small, big)),
    Bool.or(Nat.is_le(1n, small), Nat.is_le(1n, big)),
    Equal.cong(Nat, Bool, value => Nat.is_le(1n, value), V.indicators(union(left, right), turn), Nat.max(small, big),
      indicators_append(left, right, turn)),
    VP.max_threshold(1n, small, big))

# The left support scores no higher than the union at every turn.
def score_union_left(+left: V.Keys(), +right: V.Keys(), +turn: G.Turn,
  proof: V.AtLeast(1n, V.indicators(left, turn))) ->
  V.AtLeast(1n, V.indicators(union(left, right), turn)):
  +small = V.indicators(left, turn)
  +big = V.indicators(right, turn)
  +flag = Equal.trans(Bool, Nat.is_le(1n, Nat.max(small, big)),
    Bool.or(Nat.is_le(1n, small), Nat.is_le(1n, big)), True{},
    VP.max_threshold(1n, small, big),
    VP.or_intro(Nat.is_le(1n, small), Nat.is_le(1n, big), Inl{proof}))
  Equal.trans(Bool, Nat.is_le(1n, V.indicators(union(left, right), turn)), Nat.is_le(1n, Nat.max(small, big)), True{},
    Equal.cong(Nat, Bool, value => Nat.is_le(1n, value), V.indicators(union(left, right), turn), Nat.max(small, big),
      indicators_append(left, right, turn)),
    flag)

# The right support scores no higher than the union at every turn.
def score_union_right(+left: V.Keys(), +right: V.Keys(), +turn: G.Turn,
  proof: V.AtLeast(1n, V.indicators(right, turn))) ->
  V.AtLeast(1n, V.indicators(union(left, right), turn)):
  +small = V.indicators(left, turn)
  +big = V.indicators(right, turn)
  +flag = Equal.trans(Bool, Nat.is_le(1n, Nat.max(small, big)),
    Bool.or(Nat.is_le(1n, small), Nat.is_le(1n, big)), True{},
    VP.max_threshold(1n, small, big),
    VP.or_intro(Nat.is_le(1n, small), Nat.is_le(1n, big), Inr{proof}))
  Equal.trans(Bool, Nat.is_le(1n, V.indicators(union(left, right), turn)), Nat.is_le(1n, Nat.max(small, big)), True{},
    Equal.cong(Nat, Bool, value => Nat.is_le(1n, value), V.indicators(union(left, right), turn), Nat.max(small, big),
      indicators_append(left, right, turn)),
    flag)

def draw_union_left(+left: V.Keys(), +right: V.Keys(), +drawn: Maybe<&2, G.Turn>,
  ok: V.DrawOK(V.score_keys(left), 1n, drawn)) ->
  V.DrawOK(V.score_keys(union(left, right)), 1n, drawn):
  match drawn:
    case None{}: ok
    case Some{+turn}: score_union_left(left, right, turn, ok)

def draw_union_right(+left: V.Keys(), +right: V.Keys(), +drawn: Maybe<&2, G.Turn>,
  ok: V.DrawOK(V.score_keys(right), 1n, drawn)) ->
  V.DrawOK(V.score_keys(union(left, right)), 1n, drawn):
  match drawn:
    case None{}: ok
    case Some{+turn}: score_union_right(left, right, turn, ok)

def floor_union_left(+left: V.Keys(), +right: V.Keys(), +pieces: +List<G.Piece>, +state: G.State,
  ok: V.FloorOK(V.score_keys(left), 1n, pieces, state)) ->
  V.FloorOK(V.score_keys(union(left, right)), 1n, pieces, state):
  match pieces:
    case Nil{}: ok
    case Con{+piece, +rest}:
      (first, later) = ok
      (draw_union_left(left, right, G.draw(state, piece), first),
       floor_union_left(left, right, rest, state, later))

def floor_union_right(+left: V.Keys(), +right: V.Keys(), +pieces: +List<G.Piece>, +state: G.State,
  ok: V.FloorOK(V.score_keys(right), 1n, pieces, state)) ->
  V.FloorOK(V.score_keys(union(left, right)), 1n, pieces, state):
  match pieces:
    case Nil{}: ok
    case Con{+piece, +rest}:
      (first, later) = ok
      (draw_union_right(left, right, G.draw(state, piece), first),
       floor_union_right(left, right, rest, state, later))

def outcome_union_left(+left: V.Keys(), +right: V.Keys(), +outcome: G.Outcome,
  ok: V.OutcomeOK(V.score_keys(left), 1n, outcome)) ->
  V.OutcomeOK(V.score_keys(union(left, right)), 1n, outcome):
  match outcome:
    case G.Invalid{}: ok
    case G.TopOut{}: ok
    case G.Played{+next, lines}:
      (valid, all) = ok
      (valid, floor_union_left(left, right, G.pieces(), next, all))

def outcome_union_right(+left: V.Keys(), +right: V.Keys(), +outcome: G.Outcome,
  ok: V.OutcomeOK(V.score_keys(right), 1n, outcome)) ->
  V.OutcomeOK(V.score_keys(union(left, right)), 1n, outcome):
  match outcome:
    case G.Invalid{}: ok
    case G.TopOut{}: ok
    case G.Played{+next, lines}:
      (valid, all) = ok
      (valid, floor_union_right(left, right, G.pieces(), next, all))

def move_union_left(+left: V.Keys(), +right: V.Keys(), +moves: +List<P.AtlasMove>, +turn: G.Turn,
  ok: V.HasPreservingMove(V.score_keys(left), 1n, moves, turn)) ->
  V.HasPreservingMove(V.score_keys(union(left, right)), 1n, moves, turn):
  match moves:
    case Nil{}: ok
    case Con{+move, +rest}:
      match ok:
        case Inl{first}: Inl{outcome_union_left(left, right, P.play_move(turn, move), first)}
        case Inr{later}: Inr{move_union_left(left, right, rest, turn, later)}

def move_union_right(+left: V.Keys(), +right: V.Keys(), +moves: +List<P.AtlasMove>, +turn: G.Turn,
  ok: V.HasPreservingMove(V.score_keys(right), 1n, moves, turn)) ->
  V.HasPreservingMove(V.score_keys(union(left, right)), 1n, moves, turn):
  match moves:
    case Nil{}: ok
    case Con{+move, +rest}:
      match ok:
        case Inl{first}: Inl{outcome_union_right(left, right, P.play_move(turn, move), first)}
        case Inr{later}: Inr{move_union_right(left, right, rest, turn, later)}

def continue_union_left(+left: V.Keys(), +right: V.Keys(), +turn: G.Turn,
  passing: V.AtLeast(1n, V.continuation(~V.Keys(), ~V.score_keys, left, 1n, turn))) ->
  V.AtLeast(1n, V.continuation(~V.Keys(), ~V.score_keys, union(left, right), 1n, turn)):
  match turn:
    case G.Turn{+board, +remaining, +piece}:
      +visible = {G.Turn{board, remaining, piece} : G.Turn}
      +moves = Actions.actions(piece)
      VP.best_complete(~V.Keys(), ~V.score_keys, union(left, right), 0n, moves, visible,
        move_union_left(left, right, moves, visible,
          VP.best_sound(~V.Keys(), ~V.score_keys, left, 0n, moves, visible, passing)))

def continue_union_right(+left: V.Keys(), +right: V.Keys(), +turn: G.Turn,
  passing: V.AtLeast(1n, V.continuation(~V.Keys(), ~V.score_keys, right, 1n, turn))) ->
  V.AtLeast(1n, V.continuation(~V.Keys(), ~V.score_keys, union(left, right), 1n, turn)):
  match turn:
    case G.Turn{+board, +remaining, +piece}:
      +visible = {G.Turn{board, remaining, piece} : G.Turn}
      +moves = Actions.actions(piece)
      VP.best_complete(~V.Keys(), ~V.score_keys, union(left, right), 0n, moves, visible,
        move_union_right(left, right, moves, visible,
          VP.best_sound(~V.Keys(), ~V.score_keys, right, 0n, moves, visible, passing)))

def check_left_cover(+left: V.Keys(), +right: V.Keys(), +todo: V.Keys(),
  +checked: {V.check_keys(~V.Keys(), ~V.key_can_continue, left, todo) == True{} : Bool}) ->
  {V.check_keys(~V.Keys(), ~V.key_can_continue, union(left, right), todo) == True{} : Bool}:
  match todo:
    case Nil{}: {==}
    case Con{+head, +rest}:
      +head_ok = E.and_left(V.key_can_continue(left, head),
        V.check_keys(~V.Keys(), ~V.key_can_continue, left, rest), checked)
      +tail_ok = E.and_right(V.key_can_continue(left, head),
        V.check_keys(~V.Keys(), ~V.key_can_continue, left, rest), checked)
      Policy.and_intro(V.key_can_continue(union(left, right), head),
        V.check_keys(~V.Keys(), ~V.key_can_continue, union(left, right), rest),
        continue_union_left(left, right, head, head_ok),
        check_left_cover(left, right, rest, tail_ok))

def check_right_cover(+left: V.Keys(), +right: V.Keys(), +todo: V.Keys(),
  +checked: {V.check_keys(~V.Keys(), ~V.key_can_continue, right, todo) == True{} : Bool}) ->
  {V.check_keys(~V.Keys(), ~V.key_can_continue, union(left, right), todo) == True{} : Bool}:
  match todo:
    case Nil{}: {==}
    case Con{+head, +rest}:
      +head_ok = E.and_left(V.key_can_continue(right, head),
        V.check_keys(~V.Keys(), ~V.key_can_continue, right, rest), checked)
      +tail_ok = E.and_right(V.key_can_continue(right, head),
        V.check_keys(~V.Keys(), ~V.key_can_continue, right, rest), checked)
      Policy.and_intro(V.key_can_continue(union(left, right), head),
        V.check_keys(~V.Keys(), ~V.key_can_continue, union(left, right), rest),
        continue_union_right(left, right, head, head_ok),
        check_right_cover(left, right, rest, tail_ok))

def check_keys_append(+context: V.Keys(), +left: V.Keys(), +right: V.Keys()) ->
  {V.check_keys(~V.Keys(), ~V.key_can_continue, context, union(left, right)) ==
    Bool.and(V.check_keys(~V.Keys(), ~V.key_can_continue, context, left),
      V.check_keys(~V.Keys(), ~V.key_can_continue, context, right)) : Bool}:
  match left:
    case Nil{}: {==}
    case Con{+head, +rest}:
      +tail = check_keys_append(context, rest, right)
      +acc = V.key_can_continue(context, head)
      +small = V.check_keys(~V.Keys(), ~V.key_can_continue, context, rest)
      +big = V.check_keys(~V.Keys(), ~V.key_can_continue, context, right)
      Equal.trans(Bool,
        Bool.and(acc, V.check_keys(~V.Keys(), ~V.key_can_continue, context, union(rest, right))),
        Bool.and(acc, Bool.and(small, big)),
        Bool.and(Bool.and(acc, small), big),
        Equal.cong(Bool, Bool, value => Bool.and(acc, value),
          V.check_keys(~V.Keys(), ~V.key_can_continue, context, union(rest, right)),
          Bool.and(small, big), tail),
        and_assoc(acc, small, big))

def entry_mono_left(+left: V.Keys(), +right: V.Keys(),
  entry: {V.keys_entry(left) == True{} : Bool}) ->
  {V.keys_entry(union(left, right)) == True{} : Bool}:
  VP.floor_complete(~V.Keys(), ~V.score_keys, union(left, right), 1n, G.pieces(), G.init(),
    floor_union_left(left, right, G.pieces(), G.init(),
      VP.floor_sound(~V.Keys(), ~V.score_keys, left, 1n, G.pieces(), G.init(), entry)))

def entry_mono_right(+left: V.Keys(), +right: V.Keys(),
  entry: {V.keys_entry(right) == True{} : Bool}) ->
  {V.keys_entry(union(left, right)) == True{} : Bool}:
  VP.floor_complete(~V.Keys(), ~V.score_keys, union(left, right), 1n, G.pieces(), G.init(),
    floor_union_right(left, right, G.pieces(), G.init(),
      VP.floor_sound(~V.Keys(), ~V.score_keys, right, 1n, G.pieces(), G.init(), entry)))

def union_closed_proof(+left: V.Keys(), +right: V.Keys(),
  closed_left: {V.keys_closed(left, left) == True{} : Bool},
  closed_right: {V.keys_closed(right, right) == True{} : Bool}) ->
  {V.keys_closed(union(left, right), union(left, right)) == True{} : Bool}:
  +on_left = check_left_cover(left, right, left, closed_left)
  +on_right = check_right_cover(left, right, right, closed_right)
  +both = V.check_keys(~V.Keys(), ~V.key_can_continue, union(left, right), left)
  +all = V.check_keys(~V.Keys(), ~V.key_can_continue, union(left, right), right)
  Equal.trans(Bool, V.keys_closed(union(left, right), union(left, right)),
    Bool.and(both, all), True{},
    check_keys_append(union(left, right), left, right),
    Policy.and_intro(both, all, on_left, on_right))

def union_new_game_run(+left: V.Keys(), +right: V.Keys(), +pieces: +List<G.Piece>,
  closed_left: {V.keys_closed(left, left) == True{} : Bool},
  closed_right: {V.keys_closed(right, right) == True{} : Bool},
  entry: Either<&2, &2, {V.keys_entry(left) == True{} : Bool}, {V.keys_entry(right) == True{} : Bool}>) ->
  {V.run(~V.Keys(), ~V.choose_key, union(left, right), pieces)(G.init()) == True{} : Bool}:
  match entry:
    case Inl{got}:
      +closed = union_closed_proof(left, right, closed_left, closed_right)
      +initial = G.init()
      VP.prefix(~V.Keys(), ~V.score_keys, ~V.choose_key, ~VP.KeysChecked, ~VP.keys_invariant,
        union(left, right), 1n, pieces, initial, ({==}, closed),
        (Policy.node_valid_sound(initial, {==}),
          VP.floor_sound(~V.Keys(), ~V.score_keys, union(left, right), 1n, G.pieces(), initial,
            entry_mono_left(left, right, got))))
    case Inr{got}:
      +closed = union_closed_proof(left, right, closed_left, closed_right)
      +initial = G.init()
      VP.prefix(~V.Keys(), ~V.score_keys, ~V.choose_key, ~VP.KeysChecked, ~VP.keys_invariant,
        union(left, right), 1n, pieces, initial, ({==}, closed),
        (Policy.node_valid_sound(initial, {==}),
          VP.floor_sound(~V.Keys(), ~V.score_keys, union(left, right), 1n, G.pieces(), initial,
            entry_mono_right(left, right, got))))

def value_union_score_append(left, right, turn):
  indicators_append(left, right, turn)

def value_union_score_threshold(left, right, turn):
  union_threshold(left, right, turn)

def value_union_closed(left, right, closed_left, closed_right):
  union_closed_proof(left, right, closed_left, closed_right)

def value_union_entry_left(left, right, entry):
  entry_mono_left(left, right, entry)

def value_union_entry_right(left, right, entry):
  entry_mono_right(left, right, entry)

def value_union_verified_new_game(left, right, pieces, closed_left, closed_right, entry):
  union_new_game_run(left, right, pieces, closed_left, closed_right, entry)
