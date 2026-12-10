import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as S
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/StrategyTable.bend as T
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./BoundaryFamily.bend as Family
import ./ReturnBranches.bend as Branches
import ./FastPlay.bend as FastPlay
import ../Tetris/FastPlay.bend as Fast

# 08. Online policies and entry
#
# A stored strategy table certifies the two Boolean premises of
# `boundary_family_plays_forever` with one flat pass: `T.check` plays each
# stored move once and looks its successor up. Soundness holds for every
# Table value, however it was built: a positive lookup ends in an exact state
# comparison against an entry that `T.entries` lists, and `T.check` covered
# that entry. The depth each key owes is computed (`T.owed`) and compared per
# edge. The check plays with `Fast.play`, and `fast_play_same` carries each
# verdict over to `G.play`. The check finds a state's reply once for all seven pieces; the one
# bag-mask fact needed is `drawn_key`: a drawn turn's key is the state it
# was drawn from.
#
# Cost note: `table` is a template parameter (it must be closed inside
# `~T.moves(table)`), and the checker re-checks every template instance with
# the concrete table substituted. Pass a def that returns a literal trie, as
# Examples/StrategyTable.bend does; a `T.from_list(...)` argument is rebuilt
# by conversions inside the instance and costs a full build each time.

# Connectives

def both_intro(first: Bool, rest: Unit -> Bool, left: {first == True{} : Bool},
  right: {rest(Unit{}) == True{} : Bool}) -> {F.both(first, rest) == True{} : Bool}:
  match first:
    case True{}: right
    case False{}: Empty.absurd({F.both(False{}, rest) == True{} : Bool}, A.false_true(left))

def either_intro(first: Bool, rest: Unit -> Bool, left: {first == True{} : Bool}) ->
  {F.either(first, rest) == True{} : Bool}:
  match first:
    case True{}: {==}
    case False{}: Empty.absurd({F.either(False{}, rest) == True{} : Bool}, A.false_true(left))

def known_true(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, depth: Nat) ->
  {F.evaluate(~cands, ~mem, depth, F.Known{True{}}) == True{} : Bool}:
  match depth:
    case 0n: {==}
    case 1n+n: {==}

def all_intro(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  won_left: {F.evaluate(~cands, ~mem, depth, left) == True{} : Bool},
  won_right: {F.evaluate(~cands, ~mem, depth, right) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, F.All{left, right}) == True{} : Bool}:
  match depth:
    case 0n:
      both_intro(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), won_left, won_right)
    case 1n+ +n:
      both_intro(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), won_left, won_right)

def any_intro(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +depth: Nat, +left: F.Goal, +right: F.Goal,
  won_left: {F.evaluate(~cands, ~mem, depth, left) == True{} : Bool}) ->
  {F.evaluate(~cands, ~mem, depth, F.Any{left, right}) == True{} : Bool}:
  match depth:
    case 0n:
      either_intro(F.evaluate(~cands, ~mem, 0n, left), unit => F.evaluate(~cands, ~mem, 0n, right), won_left)
    case 1n+ +n:
      either_intro(F.evaluate(~cands, ~mem, 1n+n, left), unit => F.evaluate(~cands, ~mem, 1n+n, right), won_left)

def same_sound(a: Nat, b: Nat, holds: {T.same(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+q: Empty.absurd({0n == 1n+q : Nat}, A.false_true(holds))
    case 1n+p 0n: Empty.absurd({1n+p == 0n : Nat}, A.false_true(holds))
    case 1n+ +p 1n+ +q:
      %same_sound(p, q, holds) : {1n+p == 1n+_ : Nat}
      {==}

# A positive lookup reaches a checked entry

def bucket_pick(~mem: G.Board -> Bool, +table: T.Table, +key: G.State, +reply: T.Reply,
  +tail: +List<T.Entry>, +rest: +List<T.Entry>, +state: G.State, same: Bool,
  aligned: {E.state_same(state, key) == same : Bool},
  found: {P.member_next(same, unit => T.bucket_has(state, tail)) == True{} : Bool},
  +all: {T.check_entries(~mem, table, Con{T.Entry{key, reply}, List.append(&2, T.Entry, tail, rest)}) == True{} : Bool},
  recurse: {T.bucket_has(state, tail) == True{} : Bool} ->
    {T.check_entries(~mem, table, List.append(&2, T.Entry, tail, rest)) == True{} : Bool} ->
    {T.check_state(~mem, table, state) == True{} : Bool}) ->
  {T.check_state(~mem, table, state) == True{} : Bool}:
  match same:
    case True{}:
      +equal = Equality.state_sound(state, key, aligned)
      %Equal.sym(G.State, state, key, equal) : {T.check_state(~mem, table, _) == True{} : Bool}
      Equality.and_left(T.check_state(~mem, table, key), T.check_entries(~mem, table, List.append(&2, T.Entry, tail, rest)), all)
    case False{}:
      recurse(found,
        Equality.and_right(T.check_state(~mem, table, key), T.check_entries(~mem, table, List.append(&2, T.Entry, tail, rest)), all))

def bucket_checked(~mem: G.Board -> Bool, +table: T.Table, +bucket: +List<T.Entry>, +rest: +List<T.Entry>,
  +state: G.State, found: {T.bucket_has(state, bucket) == True{} : Bool},
  all: {T.check_entries(~mem, table, List.append(&2, T.Entry, bucket, rest)) == True{} : Bool}) ->
  {T.check_state(~mem, table, state) == True{} : Bool}:
  match bucket:
    case Nil{}: Empty.absurd({T.check_state(~mem, table, state) == True{} : Bool}, A.false_true(found))
    case Con{head, +tail}:
      match head:
        case T.Entry{+key, +reply}:
          bucket_pick(~mem, table, key, reply, tail, rest, state, E.state_same(state, key), {==}, found, all,
            later => more => bucket_checked(~mem, table, tail, rest, state, later, more))

def bucket_skip(~mem: G.Board -> Bool, +table: T.Table, +bucket: +List<T.Entry>, +rest: +List<T.Entry>,
  all: {T.check_entries(~mem, table, List.append(&2, T.Entry, bucket, rest)) == True{} : Bool}) ->
  {T.check_entries(~mem, table, rest) == True{} : Bool}:
  match bucket:
    case Nil{}: all
    case Con{+head, +tail}:
      bucket_skip(~mem, table, tail, rest,
        Equality.and_right(T.check_state(~mem, table, T.entry_key(head)),
          T.check_entries(~mem, table, List.append(&2, T.Entry, tail, rest)), all))

def skip(~mem: G.Board -> Bool, +table: T.Table, +set: T.Table, +rest: +List<T.Entry>,
  all: {T.check_entries(~mem, table, T.entries_onto(set, rest)) == True{} : Bool}) ->
  {T.check_entries(~mem, table, rest) == True{} : Bool}:
  match set:
    case T.Vacant{}: all
    case T.Bucket{+bucket}: bucket_skip(~mem, table, bucket, rest, all)
    case T.Fork{+zero, +one}:
      skip(~mem, table, one, rest, skip(~mem, table, zero, T.entries_onto(one, rest), all))

def has_zero_checked(~mem: G.Board -> Bool, +table: T.Table, +set: T.Table, +state: G.State, +rest: +List<T.Entry>,
  found: {T.has_zero(set, state) == True{} : Bool},
  all: {T.check_entries(~mem, table, T.entries_onto(set, rest)) == True{} : Bool}) ->
  {T.check_state(~mem, table, state) == True{} : Bool}:
  match set:
    case T.Vacant{}: Empty.absurd({T.check_state(~mem, table, state) == True{} : Bool}, A.false_true(found))
    case T.Bucket{+bucket}: bucket_checked(~mem, table, bucket, rest, state, found, all)
    case T.Fork{+zero, +one}:
      has_zero_checked(~mem, table, zero, state, T.entries_onto(one, rest), found, all)

def has_w_checked(~mem: G.Board -> Bool, +table: T.Table, +set: T.Table, n: Nat, w: Word(n),
  +state: G.State, +rest: +List<T.Entry>,
  found: {T.has_w(set, n, w, state) == True{} : Bool},
  all: {T.check_entries(~mem, table, T.entries_onto(set, rest)) == True{} : Bool}) ->
  {T.check_state(~mem, table, state) == True{} : Bool}:
  match set:
    case T.Vacant{}: Empty.absurd({T.check_state(~mem, table, state) == True{} : Bool}, A.false_true(found))
    case T.Bucket{+bucket}: bucket_checked(~mem, table, bucket, rest, state, found, all)
    case T.Fork{+zero, +one}:
      match n:
        case 0n: has_zero_checked(~mem, table, zero, state, T.entries_onto(one, rest), found, all)
        case 1n+p:
          match w:
            case WCon{True{}, t}:
              has_w_checked(~mem, table, one, p, t, state, rest, found,
                skip(~mem, table, zero, T.entries_onto(one, rest), all))
            case WCon{False{}, t}:
              has_w_checked(~mem, table, zero, p, t, state, T.entries_onto(one, rest), found, all)

def hash_checked(~mem: G.Board -> Bool, +table: T.Table, h: U32, +state: G.State,
  checked: {T.check(~mem, table) == True{} : Bool},
  found: {T.has_hash(h, table, state) == True{} : Bool}) ->
  {T.check_state(~mem, table, state) == True{} : Bool}:
  match h:
    case U32{w}: has_w_checked(~mem, table, table, 32n, w, state, [], found, checked)

def has_checked(~mem: G.Board -> Bool, +table: T.Table, checked: {T.check(~mem, table) == True{} : Bool},
  +state: G.State, found: {T.has(table, state) == True{} : Bool}) ->
  {T.check_state(~mem, table, T.key(state)) == True{} : Bool}:
  hash_checked(~mem, table, T.hash(T.key(state)), T.key(state), checked, found)

# A drawn turn comes from its decision state
#
# The check finds a state's reply once and uses it for every piece, while
# `T.lookup` finds the reply under the drawn turn's key. The two keys are
# equal: drawing a piece clears its bit of the refilled mask, and
# `T.turn_key` sets it again. The word lemmas below show this bit by bit.

def keep_rest(n: Nat, +w: Word(n)) ->
  {Word.or(n, Word.and(n, w, Word.not(n, Word.zero(n))), Word.zero(n)) == w : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %keep_rest(p, t) :
                {WCon{True{}, Word.or(p, Word.and(p, t, Word.not(p, Word.zero(p))), Word.zero(p))} == WCon{True{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %keep_rest(p, t) :
                {WCon{False{}, Word.or(p, Word.and(p, t, Word.not(p, Word.zero(p))), Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
              {==}

def restore_word(n: Nat, k: Nat, +w: Word(n), set: {Fast.bit(n, k, w) == True{} : Bool}) ->
  {Word.or(n, Word.and(n, w, Word.not(n, FastPlay.single(n, k))), FastPlay.single(n, k)) == w : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match k:
        case 0n:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  %keep_rest(p, t) :
                    {WCon{True{}, Word.or(p, Word.and(p, t, Word.not(p, Word.zero(p))), Word.zero(p))} == WCon{True{}, _} : Word(1n+p)}
                  {==}
                case False{}:
                  Empty.absurd({Word.or(1n+p, Word.and(1n+p, WCon{False{}, t}, Word.not(1n+p, FastPlay.single(1n+p, 0n))), FastPlay.single(1n+p, 0n)) == WCon{False{}, t} : Word(1n+p)},
                    A.false_true(set))
        case 1n+ +j:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  %restore_word(p, j, t, set) :
                    {WCon{True{}, Word.or(p, Word.and(p, t, Word.not(p, FastPlay.single(p, j))), FastPlay.single(p, j))} == WCon{True{}, _} : Word(1n+p)}
                  {==}
                case False{}:
                  %restore_word(p, j, t, set) :
                    {WCon{False{}, Word.or(p, Word.and(p, t, Word.not(p, FastPlay.single(p, j))), FastPlay.single(p, j))} == WCon{False{}, _} : Word(1n+p)}
                  {==}

def masked_zero(+w: Word(32n), +k: Nat, cleared: {Word.and(32n, w, FastPlay.single(32n, k)) == Word.zero(32n) : Word(32n)},
  avail: {U32.is_ne(U32{Word.and(32n, w, FastPlay.single(32n, k))}, 0) == True{} : Bool}) ->
  {U32.is_ne(U32{Word.zero(32n)}, 0) == True{} : Bool}:
  %cleared : {U32.is_ne(U32{_}, 0) == True{} : Bool}
  avail

def restore_split(+w: Word(32n), +k: Nat, b: Bool, +aligned: {Fast.bit(32n, k, w) == b : Bool},
  avail: {U32.is_ne(U32{Word.and(32n, w, FastPlay.single(32n, k))}, 0) == True{} : Bool}) ->
  {U32{Word.or(32n, Word.and(32n, w, Word.not(32n, FastPlay.single(32n, k))), FastPlay.single(32n, k))} == U32{w} : U32}:
  match b:
    case True{}:
      %restore_word(32n, k, w, aligned) :
        {U32{Word.or(32n, Word.and(32n, w, Word.not(32n, FastPlay.single(32n, k))), FastPlay.single(32n, k))} == U32{_} : U32}
      {==}
    case False{}:
      Empty.absurd({U32{Word.or(32n, Word.and(32n, w, Word.not(32n, FastPlay.single(32n, k))), FastPlay.single(32n, k))} == U32{w} : U32},
        A.false_true(masked_zero(w, k, FastPlay.clear_word(32n, k, w, aligned), avail)))

def restore_at(+w: Word(32n), +k: Nat, avail: {U32.is_ne(U32{Word.and(32n, w, FastPlay.single(32n, k))}, 0) == True{} : Bool}) ->
  {U32{Word.or(32n, Word.and(32n, w, Word.not(32n, FastPlay.single(32n, k))), FastPlay.single(32n, k))} == U32{w} : U32}:
  restore_split(w, k, Fast.bit(32n, k, w), {==}, avail)

# An available piece's bit, cleared by the draw and set by `T.turn_key`, restores the mask.
def restore(+mask: U32, piece: G.Piece, avail: {U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0) == True{} : Bool}) ->
  {U32.or(U32.and(mask, U32.not(G.piece_mask(piece))), G.piece_mask(piece)) == mask : U32}:
  match mask:
    case U32{+w}:
      match piece:
        case G.O{}: restore_at(w, 0n, avail)
        case G.I{}: restore_at(w, 1n, avail)
        case G.S{}: restore_at(w, 2n, avail)
        case G.Z{}: restore_at(w, 3n, avail)
        case G.T{}: restore_at(w, 4n, avail)
        case G.L{}: restore_at(w, 5n, avail)
        case G.J{}: restore_at(w, 6n, avail)

# A drawn turn's key is the state it was drawn from.
def Drawn(key: G.State, drawn: Maybe<&2, G.Turn>) -> Type:
  match drawn:
    case None{}: Unit
    case Some{turn}: {T.turn_key(turn) == key : G.State}

def drawn_if(+board: G.Board, +mask: U32, +piece: G.Piece, allowed: Bool,
  +aligned: {U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0) == allowed : Bool}) ->
  Drawn(G.State{board, mask}, G.draw_if(board, mask, piece, allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}:
      %restore(mask, piece, aligned) :
        {G.State{board, U32.or(U32.and(mask, U32.not(G.piece_mask(piece))), G.piece_mask(piece))} == G.State{board, _} : G.State}
      {==}

# A refilled mask is not zero, so `G.available` reads it without refilling again.
def drawn_full(+board: G.Board, +mask: U32, +piece: G.Piece, +full: {U32.is_zero(mask) == False{} : Bool}) ->
  Drawn(G.State{board, mask}, G.draw_if(board, mask, piece, G.available(mask, piece))):
  %Equal.sym(Bool, U32.is_zero(mask), False{}, full) :
    Drawn(G.State{board, mask}, G.draw_if(board, mask, piece,
      U32.is_ne(U32.and(G.refill(mask, _), G.piece_mask(piece)), 0)))
  drawn_if(board, mask, piece, U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0), {==})

def drawn_at(+board: G.Board, +remaining: U32, +piece: G.Piece, zero: Bool,
  +aligned: {U32.is_zero(remaining) == zero : Bool}) ->
  Drawn(T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, piece)):
  match zero:
    case True{}:
      %Equal.sym(Bool, U32.is_zero(remaining), True{}, aligned) :
        Drawn(G.State{board, G.refill(remaining, _)},
          G.draw_if(board, G.refill(remaining, _), piece, G.available(G.refill(remaining, _), piece)))
      drawn_full(board, 127, piece, {==})
    case False{}:
      %Equal.sym(Bool, U32.is_zero(remaining), False{}, aligned) :
        Drawn(G.State{board, G.refill(remaining, _)},
          G.draw_if(board, G.refill(remaining, _), piece, G.available(G.refill(remaining, _), piece)))
      drawn_full(board, remaining, piece, aligned)

def drawn_key(+state: G.State, +piece: G.Piece) -> Drawn(T.key(state), G.draw(state, piece)):
  match state:
    case G.State{+board, +remaining}:
      drawn_at(board, remaining, piece, U32.is_zero(remaining), {==})

# A normalized key wins exactly where its state does

def refill_zero(~table: T.Table, ~mem: G.Board -> Bool, depth: Nat, +board: G.Board) ->
  {F.wins(~T.moves(table), ~mem, depth, G.State{board, 127}) == True{} : Bool} ->
  {F.wins(~T.moves(table), ~mem, depth, G.State{board, 0}) == True{} : Bool}:
  match depth:
    case 0n:
      won => Empty.absurd({F.wins(~T.moves(table), ~mem, 0n, G.State{board, 0}) == True{} : Bool},
        A.false_true(Equality.and_right(P.node_valid(G.State{board, 127}), F.settled(~mem, G.State{board, 127}), won)))
    case 1n+n: won => won

def transfer_at(~table: T.Table, ~mem: G.Board -> Bool, +depth: Nat, +board: G.Board, +remaining: U32, zero: Bool,
  +aligned: {U32.is_zero(remaining) == zero : Bool}) ->
  {F.wins(~T.moves(table), ~mem, depth, G.State{board, G.refill(remaining, U32.is_zero(remaining))}) == True{} : Bool} ->
  {F.wins(~T.moves(table), ~mem, depth, G.State{board, remaining}) == True{} : Bool}:
  match zero:
    case False{}:
      %Equal.sym(Bool, U32.is_zero(remaining), False{}, aligned) :
        {F.wins(~T.moves(table), ~mem, depth, G.State{board, G.refill(remaining, _)}) == True{} : Bool} ->
        {F.wins(~T.moves(table), ~mem, depth, G.State{board, remaining}) == True{} : Bool}
      won => won
    case True{}:
      +equal = Equality.column_sound(remaining, 0, aligned)
      %Equal.sym(Bool, U32.is_zero(remaining), True{}, aligned) :
        {F.wins(~T.moves(table), ~mem, depth, G.State{board, G.refill(remaining, _)}) == True{} : Bool} ->
        {F.wins(~T.moves(table), ~mem, depth, G.State{board, remaining}) == True{} : Bool}
      %Equal.sym(U32, remaining, 0, equal) :
        {F.wins(~T.moves(table), ~mem, depth, G.State{board, 127}) == True{} : Bool} ->
        {F.wins(~T.moves(table), ~mem, depth, G.State{board, _}) == True{} : Bool}
      refill_zero(~table, ~mem, depth, board)

def transfer(~table: T.Table, ~mem: G.Board -> Bool, +depth: Nat, +state: G.State,
  won: {F.wins(~T.moves(table), ~mem, depth, T.key(state)) == True{} : Bool}) ->
  {F.wins(~T.moves(table), ~mem, depth, state) == True{} : Bool}:
  match state:
    case G.State{+board, +remaining}:
      transfer_at(~table, ~mem, depth, board, remaining, U32.is_zero(remaining), {==}, won)

# One stored key wins the placements it owes

# A reached successor that is a stored key owing `left` placements wins them.
def Onward(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat) -> Type:
  @+next: G.State -> {T.has(table, next) == True{} : Bool} -> {T.owed(T.key(next)) == left : Nat} ->
    {F.wins(~T.moves(table), ~mem, left, next) == True{} : Bool}

def ended_win(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat, +next: G.State,
  +ok: {Bool.and(T.none_owed(left), F.landing(~mem, next)) == True{} : Bool}) ->
  {F.wins(~T.moves(table), ~mem, left, next) == True{} : Bool}:
  match left:
    case 0n: Equality.and_right(T.none_owed(0n), F.landing(~mem, next), ok)
    case 1n+ +n:
      Empty.absurd({F.wins(~T.moves(table), ~mem, 1n+n, next) == True{} : Bool},
        A.false_true(Equality.and_left(T.none_owed(1n+n), F.landing(~mem, next), ok)))

def follow_win(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat, ended: Bool, +next: G.State,
  +ok: {T.follow(~mem, table, left, ended, next) == True{} : Bool},
  onward: Onward(~table, ~mem, left)) ->
  {F.wins(~T.moves(table), ~mem, left, next) == True{} : Bool}:
  match ended:
    case True{}: ended_win(~table, ~mem, left, next, ok)
    case False{}:
      onward(next, Equality.and_left(T.has(table, next), T.same(T.owed(T.key(next)), left), ok),
        same_sound(T.owed(T.key(next)), left,
          Equality.and_right(T.has(table, next), T.same(T.owed(T.key(next)), left), ok)))

def outcome_win(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat, outcome: G.Outcome,
  ok: {T.outcome_ok(~mem, table, left, outcome) == True{} : Bool},
  onward: Onward(~table, ~mem, left)) ->
  {F.evaluate(~T.moves(table), ~mem, left, F.outcome_goal(outcome)) == True{} : Bool}:
  match outcome:
    case G.Invalid{}:
      Empty.absurd({F.evaluate(~T.moves(table), ~mem, left, F.Known{False{}}) == True{} : Bool}, A.false_true(ok))
    case G.TopOut{}:
      Empty.absurd({F.evaluate(~T.moves(table), ~mem, left, F.Known{False{}}) == True{} : Bool}, A.false_true(ok))
    case G.Played{+next, lines}:
      follow_win(~table, ~mem, left, T.exhausted(next), next, ok, onward)

def play_fast_same(turn: G.Turn, move: P.AtlasMove) -> {T.play_fast(turn, move) == P.play_move(turn, move) : G.Outcome}:
  match move:
    case P.AtlasMove{rotation, column}: FastPlay.fast_play_same(turn, rotation, column)

# The check plays with `Fast.play`; its verdict carries over to `G.play`.
def played_ok(~mem: G.Board -> Bool, +table: T.Table, +left: Nat, +turn: G.Turn, +move: P.AtlasMove,
  ok: {T.outcome_ok(~mem, table, left, T.play_fast(turn, move)) == True{} : Bool}) ->
  {T.outcome_ok(~mem, table, left, P.play_move(turn, move)) == True{} : Bool}:
  %play_fast_same(turn, move) : {T.outcome_ok(~mem, table, left, _) == True{} : Bool}
  ok

def reply_win(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat, list: +List<P.AtlasMove>, +turn: G.Turn,
  ok: {T.reply_ok(~mem, table, left, list, turn) == True{} : Bool},
  onward: Onward(~table, ~mem, left)) ->
  {F.evaluate(~T.moves(table), ~mem, left, F.reply_goal(list, turn)) == True{} : Bool}:
  match list:
    case Nil{}:
      Empty.absurd({F.evaluate(~T.moves(table), ~mem, left, F.Known{False{}}) == True{} : Bool}, A.false_true(ok))
    case Con{+move, +rest}:
      any_intro(~T.moves(table), ~mem, left, F.outcome_goal(P.play_move(turn, move)), F.reply_goal(rest, turn),
        outcome_win(~table, ~mem, left, P.play_move(turn, move), played_ok(~mem, table, left, turn, move, ok), onward))

def lookup_ok(~mem: G.Board -> Bool, +table: T.Table, +left: Nat, +key: G.State, +turn: G.Turn,
  same: {T.turn_key(turn) == key : G.State},
  ok: {T.reply_ok(~mem, table, left, T.pick(T.find(table, key), T.turn_piece(turn)), turn) == True{} : Bool}) ->
  {T.reply_ok(~mem, table, left, T.lookup(table, turn), turn) == True{} : Bool}:
  %Equal.sym(G.State, T.turn_key(turn), key, same) :
    {T.reply_ok(~mem, table, left, T.pick(T.find(table, _), T.turn_piece(turn)), turn) == True{} : Bool}
  ok

def draw_win(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat, +key: G.State, drawn: Maybe<&2, G.Turn>,
  same: Drawn(key, drawn),
  ok: {T.draw_ok(~mem, table, left, T.find(table, key), drawn) == True{} : Bool},
  onward: Onward(~table, ~mem, left)) ->
  {F.evaluate(~T.moves(table), ~mem, left, F.draw_goal(~T.moves(table), drawn)) == True{} : Bool}:
  match drawn:
    case None{}: known_true(~T.moves(table), ~mem, left)
    case Some{+turn}:
      reply_win(~table, ~mem, left, T.lookup(table, turn), turn, lookup_ok(~mem, table, left, key, turn, same, ok), onward)

# The check draws by bits (`Fast.draw`); `draw_same` carries its verdict to `G.draw`.
def took_ok(~mem: G.Board -> Bool, +table: T.Table, +left: Nat, +found: Maybe<&2, T.Reply>, +board: G.Board, +remaining: U32,
  +piece: G.Piece,
  ok: {T.draw_ok(~mem, table, left, found, Fast.draw(board, G.refill(remaining, U32.is_zero(remaining)), piece)) == True{} : Bool}) ->
  {T.draw_ok(~mem, table, left, found, G.draw(G.State{board, remaining}, piece)) == True{} : Bool}:
  %FastPlay.draw_same(board, remaining, piece) : {T.draw_ok(~mem, table, left, found, _) == True{} : Bool}
  ok

def expand_at(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat, +board: G.Board, +remaining: U32,
  +debt: {T.owed_ok(~mem, table, 1n+left, G.State{board, remaining}) == True{} : Bool},
  ro: Onward(~table, ~mem, left), ri: Onward(~table, ~mem, left), rs: Onward(~table, ~mem, left),
  rz: Onward(~table, ~mem, left), rt: Onward(~table, ~mem, left), rl: Onward(~table, ~mem, left),
  rj: Onward(~table, ~mem, left)) ->
  {F.evaluate(~T.moves(table), ~mem, left, F.expand(~T.moves(table), G.State{board, remaining})) == True{} : Bool}:
  +mask = G.refill(remaining, U32.is_zero(remaining))
  +found = T.find(table, T.key(G.State{board, remaining}))
  +co = T.draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.O{}))
  +ci = T.draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.I{}))
  +cs = T.draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.S{}))
  +cz = T.draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.Z{}))
  +ct = T.draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.T{}))
  +cl = T.draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.L{}))
  +cj = T.draw_ok(~mem, table, left, found, Fast.draw(board, mask, G.J{}))
  +go = F.draw_goal(~T.moves(table), G.draw(G.State{board, remaining}, G.O{}))
  +gi = F.draw_goal(~T.moves(table), G.draw(G.State{board, remaining}, G.I{}))
  +gs = F.draw_goal(~T.moves(table), G.draw(G.State{board, remaining}, G.S{}))
  +gz = F.draw_goal(~T.moves(table), G.draw(G.State{board, remaining}, G.Z{}))
  +gt = F.draw_goal(~T.moves(table), G.draw(G.State{board, remaining}, G.T{}))
  +gl = F.draw_goal(~T.moves(table), G.draw(G.State{board, remaining}, G.L{}))
  +gj = F.draw_goal(~T.moves(table), G.draw(G.State{board, remaining}, G.J{}))
  +d1 = Equality.and_right(co, Bool.and(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))))), debt)
  +d2 = Equality.and_right(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj)))), d1)
  +d3 = Equality.and_right(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))), d2)
  +d4 = Equality.and_right(cz, Bool.and(ct, Bool.and(cl, cj)), d3)
  +d5 = Equality.and_right(ct, Bool.and(cl, cj), d4)
  +d6 = Equality.and_right(cl, cj, d5)
  +wo = draw_win(~table, ~mem, left, T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, G.O{}), drawn_key(G.State{board, remaining}, G.O{}),
    took_ok(~mem, table, left, found, board, remaining, G.O{}, Equality.and_left(co, Bool.and(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))))), debt)), ro)
  +wi = draw_win(~table, ~mem, left, T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, G.I{}), drawn_key(G.State{board, remaining}, G.I{}),
    took_ok(~mem, table, left, found, board, remaining, G.I{}, Equality.and_left(ci, Bool.and(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj)))), d1)), ri)
  +ws = draw_win(~table, ~mem, left, T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, G.S{}), drawn_key(G.State{board, remaining}, G.S{}),
    took_ok(~mem, table, left, found, board, remaining, G.S{}, Equality.and_left(cs, Bool.and(cz, Bool.and(ct, Bool.and(cl, cj))), d2)), rs)
  +wz = draw_win(~table, ~mem, left, T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, G.Z{}), drawn_key(G.State{board, remaining}, G.Z{}),
    took_ok(~mem, table, left, found, board, remaining, G.Z{}, Equality.and_left(cz, Bool.and(ct, Bool.and(cl, cj)), d3)), rz)
  +wt = draw_win(~table, ~mem, left, T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, G.T{}), drawn_key(G.State{board, remaining}, G.T{}),
    took_ok(~mem, table, left, found, board, remaining, G.T{}, Equality.and_left(ct, Bool.and(cl, cj), d4)), rt)
  +wl = draw_win(~table, ~mem, left, T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, G.L{}), drawn_key(G.State{board, remaining}, G.L{}),
    took_ok(~mem, table, left, found, board, remaining, G.L{}, Equality.and_left(cl, cj, d5)), rl)
  +wj = draw_win(~table, ~mem, left, T.key(G.State{board, remaining}), G.draw(G.State{board, remaining}, G.J{}), drawn_key(G.State{board, remaining}, G.J{}),
    took_ok(~mem, table, left, found, board, remaining, G.J{}, d6), rj)
  all_intro(~T.moves(table), ~mem, left, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, wo,
    all_intro(~T.moves(table), ~mem, left, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, wi,
      all_intro(~T.moves(table), ~mem, left, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, ws,
        all_intro(~T.moves(table), ~mem, left, gz, F.All{gt, F.All{gl, gj}}, wz,
          all_intro(~T.moves(table), ~mem, left, gt, F.All{gl, gj}, wt,
            all_intro(~T.moves(table), ~mem, left, gl, gj, wl, wj))))))

def expand_win(~table: T.Table, ~mem: G.Board -> Bool, +left: Nat, +state: G.State,
  +debt: {T.owed_ok(~mem, table, 1n+left, state) == True{} : Bool},
  ro: Onward(~table, ~mem, left), ri: Onward(~table, ~mem, left), rs: Onward(~table, ~mem, left),
  rz: Onward(~table, ~mem, left), rt: Onward(~table, ~mem, left), rl: Onward(~table, ~mem, left),
  rj: Onward(~table, ~mem, left)) ->
  {F.evaluate(~T.moves(table), ~mem, left, F.expand(~T.moves(table), state)) == True{} : Bool}:
  match state:
    case G.State{+board, +remaining}: expand_at(~table, ~mem, left, board, remaining, debt, ro, ri, rs, rz, rt, rl, rj)

def retag(~mem: G.Board -> Bool, +table: T.Table, +state: G.State, +depth: Nat,
  eq: {T.owed(state) == depth : Nat},
  holds: {T.owed_ok(~mem, table, T.owed(state), state) == True{} : Bool}) ->
  {T.owed_ok(~mem, table, depth, state) == True{} : Bool}:
  %eq : {T.owed_ok(~mem, table, _, state) == True{} : Bool}
  holds

# Induction on the placements owed: a checked key owing `depth` wins `depth`.
# The check tests validity by bits (`Fast.valid`); `valid_same` carries it to `P.node_valid`.
def valid_ok(~mem: G.Board -> Bool, +table: T.Table, +state: G.State,
  ok: {T.check_state(~mem, table, state) == True{} : Bool}) ->
  {Bool.and(P.node_valid(state), T.owed_ok(~mem, table, T.owed(state), state)) == True{} : Bool}:
  %FastPlay.valid_same(state) : {Bool.and(_, T.owed_ok(~mem, table, T.owed(state), state)) == True{} : Bool}
  ok

def core(~table: T.Table, ~mem: G.Board -> Bool, depth: Nat, +state: G.State,
  +ok: {Bool.and(P.node_valid(state), T.owed_ok(~mem, table, T.owed(state), state)) == True{} : Bool},
  eq: {T.owed(state) == depth : Nat},
  +checked: {T.check(~mem, table) == True{} : Bool}) ->
  {F.wins(~T.moves(table), ~mem, depth, state) == True{} : Bool}:
  match depth:
    case 0n:
      Empty.absurd({F.wins(~T.moves(table), ~mem, 0n, state) == True{} : Bool},
        A.false_true(retag(~mem, table, state, 0n, eq,
          Equality.and_right(P.node_valid(state), T.owed_ok(~mem, table, T.owed(state), state), ok))))
    case 1n+ +left:
      both_intro(P.node_valid(state), unit => F.evaluate(~T.moves(table), ~mem, left, F.expand(~T.moves(table), state)),
        Equality.and_left(P.node_valid(state), T.owed_ok(~mem, table, T.owed(state), state), ok),
        expand_win(~table, ~mem, left, state,
          retag(~mem, table, state, 1n+left, eq,
            Equality.and_right(P.node_valid(state), T.owed_ok(~mem, table, T.owed(state), state), ok)),
          +next => found => owes => transfer(~table, ~mem, left, next,
            core(~table, ~mem, left, T.key(next),
              valid_ok(~mem, table, T.key(next), has_checked(~mem, table, checked, next, found)), owes, checked)),
          +next => found => owes => transfer(~table, ~mem, left, next,
            core(~table, ~mem, left, T.key(next),
              valid_ok(~mem, table, T.key(next), has_checked(~mem, table, checked, next, found)), owes, checked)),
          +next => found => owes => transfer(~table, ~mem, left, next,
            core(~table, ~mem, left, T.key(next),
              valid_ok(~mem, table, T.key(next), has_checked(~mem, table, checked, next, found)), owes, checked)),
          +next => found => owes => transfer(~table, ~mem, left, next,
            core(~table, ~mem, left, T.key(next),
              valid_ok(~mem, table, T.key(next), has_checked(~mem, table, checked, next, found)), owes, checked)),
          +next => found => owes => transfer(~table, ~mem, left, next,
            core(~table, ~mem, left, T.key(next),
              valid_ok(~mem, table, T.key(next), has_checked(~mem, table, checked, next, found)), owes, checked)),
          +next => found => owes => transfer(~table, ~mem, left, next,
            core(~table, ~mem, left, T.key(next),
              valid_ok(~mem, table, T.key(next), has_checked(~mem, table, checked, next, found)), owes, checked)),
          +next => found => owes => transfer(~table, ~mem, left, next,
            core(~table, ~mem, left, T.key(next),
              valid_ok(~mem, table, T.key(next), has_checked(~mem, table, checked, next, found)), owes, checked))))

# Public laws

# Guarantees: if a strategy table passes its flat check, every state whose normalized key is stored, and which owes `depth` placements, wins `depth` levels under the table's moves.
# Why it matters: one pass of one play per stored edge replaces a recursive bag-tree evaluation per board.
law table_wins:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +checked: {T.check(~mem, table) == True{} : Bool}
  for +depth: Nat
  for +state: G.State
  for found: {T.has(table, state) == True{} : Bool}
  for owes: {T.owed(T.key(state)) == depth : Nat}
  {F.wins(~T.moves(table), ~mem, depth, state) == True{} : Bool}

def table_wins(table, mem, checked, depth, state, found, owes):
  transfer(~table, ~mem, depth, state,
    core(~table, ~mem, depth, T.key(state),
      valid_ok(~mem, table, T.key(state), has_checked(~mem, table, checked, state, found)), owes, checked))

# Guarantees: a checked table that stores the new game's decision state wins the whole first bag from `G.init()` into the family.
# Why it matters: this discharges the `entry` premise of `boundary_family_plays_forever` by a flat table check.
law table_entry:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +checked: {T.check(~mem, table) == True{} : Bool}
  for start: {T.has(table, G.init()) == True{} : Bool}
  {F.wins(~T.moves(table), ~mem, 7n, G.init()) == True{} : Bool}

def table_entry(table, mem, checked, start):
  table_wins(~table, ~mem, checked, 7n, G.init(), start, {==})

def closed_from(~table: T.Table, ~mem: G.Board -> Bool, boards: +List<G.Board>,
  +checked: {T.check(~mem, table) == True{} : Bool},
  +rooted: {T.roots(table, boards) == True{} : Bool}) ->
  {F.closed(~T.moves(table), ~mem, boards) == True{} : Bool}:
  match boards:
    case Nil{}: {==}
    case Con{+board, +rest}:
      Logic.and_intro(F.wins(~T.moves(table), ~mem, 7n, G.State{board, 0}), F.closed(~T.moves(table), ~mem, rest),
        table_wins(~table, ~mem, checked, 7n, G.State{board, 0},
          Equality.and_left(T.has(table, G.State{board, 0}), T.roots(table, rest), rooted), {==}),
        closed_from(~table, ~mem, rest, checked,
          Equality.and_right(T.has(table, G.State{board, 0}), T.roots(table, rest), rooted)))

# Guarantees: a checked table that stores the exhausted-bag state of every listed board wins one whole bag from each of them into the family.
# Why it matters: this discharges the `closed` premise of `boundary_family_plays_forever` by a flat table check.
law table_closed:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +boards: +List<G.Board>
  for +checked: {T.check(~mem, table) == True{} : Bool}
  for rooted: {T.roots(table, boards) == True{} : Bool}
  {F.closed(~T.moves(table), ~mem, boards) == True{} : Bool}

def table_closed(table, mem, boards, checked, rooted):
  closed_from(~table, ~mem, boards, checked, rooted)

# Guarantees: two checked runs of entries combine into a checked run of their concatenation.
# Why it matters: a large table can be checked in several files and the parts joined into `T.check`.
law check_append:
  for ~mem: G.Board -> Bool
  for +table: T.Table
  for xs: +List<T.Entry>
  for +ys: +List<T.Entry>
  for +left: {T.check_entries(~mem, table, xs) == True{} : Bool}
  for right: {T.check_entries(~mem, table, ys) == True{} : Bool}
  {T.check_entries(~mem, table, List.append(&2, T.Entry, xs, ys)) == True{} : Bool}

def check_append(mem, table, xs, ys, left, right):
  match xs:
    case Nil{}: right
    case Con{+entry, +rest}:
      Logic.and_intro(T.check_state(~mem, table, T.entry_key(entry)),
        T.check_entries(~mem, table, List.append(&2, T.Entry, rest, ys)),
        Equality.and_left(T.check_state(~mem, table, T.entry_key(entry)), T.check_entries(~mem, table, rest), left),
        check_append(~mem, table, rest, ys,
          Equality.and_right(T.check_state(~mem, table, T.entry_key(entry)), T.check_entries(~mem, table, rest), left),
          right))

# Guarantees: if a table's entry list is the concatenation of two runs and both runs pass the check, the whole table passes `T.check`.
# Why it matters: the conclusion is stated as `T.check` itself, so a caller with a concrete table matches it syntactically instead of evaluating the whole check to compare it with a concatenation.
law check_split:
  for ~mem: G.Board -> Bool
  for +table: T.Table
  for xs: +List<T.Entry>
  for +ys: +List<T.Entry>
  for listed: {T.entries(table) == List.append(&2, T.Entry, xs, ys) : +List<T.Entry>}
  for +left: {T.check_entries(~mem, table, xs) == True{} : Bool}
  for right: {T.check_entries(~mem, table, ys) == True{} : Bool}
  {T.check(~mem, table) == True{} : Bool}

def check_split(mem, table, xs, ys, listed, left, right):
  %Equal.sym(+List<T.Entry>, T.entries(table), List.append(&2, T.Entry, xs, ys), listed) :
    {T.check_entries(~mem, table, _) == True{} : Bool}
  check_append(~mem, table, xs, ys, left, right)

# Guarantees: if the first `n` entries of a run pass the check and the run after them, named `rest`, passes too, the whole run passes.
# Why it matters: a table check too large for one kernel reduction is proven as a chain of short runs, each its own equation.
law check_take_drop:
  for ~mem: G.Board -> Bool
  for +table: T.Table
  for +list: +List<T.Entry>
  for +n: Nat
  for +rest: +List<T.Entry>
  for same: {List.drop(&2, T.Entry, list, n) == rest : +List<T.Entry>}
  for +head: {T.check_entries(~mem, table, List.take(&2, T.Entry, list, n)) == True{} : Bool}
  for tail: {T.check_entries(~mem, table, rest) == True{} : Bool}
  {T.check_entries(~mem, table, list) == True{} : Bool}

def check_take_drop(mem, table, list, n, rest, same, head, tail):
  match list n:
    case Nil{} _: {==}
    case Con{+entry, +more} 0n:
      %Equal.sym(+List<T.Entry>, Con{entry, more}, rest, same) : {T.check_entries(~mem, table, _) == True{} : Bool}
      tail
    case Con{+entry, +more} 1n+ +p:
      Logic.and_intro(T.check_state(~mem, table, T.entry_key(entry)), T.check_entries(~mem, table, more),
        Equality.and_left(T.check_state(~mem, table, T.entry_key(entry)),
          T.check_entries(~mem, table, List.take(&2, T.Entry, more, p)), head),
        check_take_drop(~mem, table, more, p, rest, same,
          Equality.and_right(T.check_state(~mem, table, T.entry_key(entry)),
            T.check_entries(~mem, table, List.take(&2, T.Entry, more, p)), head),
          tail))

# Guarantees: a checked strategy table that stores the new game and every listed boundary board, with a family test covered by the list, plays forever under every legal draw sequence.
# Why it matters: infinite play reduces to one flat table check, one Boolean root test and one entry lookup.
law table_family_plays_forever:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for ~boards: +List<G.Board>
  for ~covers: Family.Covers(~mem, ~boards)
  for +checked: {T.check(~mem, table) == True{} : Bool}
  for rooted: {T.roots(table, boards) == True{} : Bool}
  for start: {T.has(table, G.init()) == True{} : Bool}
  Branches.InfinitePlay()

def table_family_plays_forever(table, mem, boards, covers, checked, rooted, start):
  Family.boundary_family_plays_forever(~T.moves(table), ~mem, ~boards, ~covers,
    table_closed(~table, ~mem, boards, checked, rooted), table_entry(~table, ~mem, checked, start))

# A closed instance of the table reduction, at the empty table and family.
# It changes no law: `--verdict` reads each `~` hypothesis of a law as a
# constant of its type and needs one closed argument tuple that inhabits it,
# which a bend2 instance in the book supplies. It instantiates
# `table_family_plays_forever`.
def empty_table_instance(+checked: {T.check(~(board => F.listed([], board)), T.Vacant{}) == True{} : Bool},
  rooted: {T.roots(T.Vacant{}, []) == True{} : Bool}, start: {T.has(T.Vacant{}, G.init()) == True{} : Bool}) ->
  Branches.InfinitePlay():
  table_family_plays_forever(~T.Vacant{}, ~(board => F.listed([], board)), ~[], ~(+board => found => found),
    checked, rooted, start)
