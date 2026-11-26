import Base
import ../Examples/Process.bend as Examples
import ./ProcessLaws.bend as Laws
import ../Tetris/Process.bend as T
import ../Tetris/Game.bend as G
import ../Tetris/Predecessor.bend as C
import ../Tetris/Policy.bend as P
import ../Tetris/History.bend as H
import ../Tetris/State.bend as S
import ../Tetris/BagRun.bend as R
import ../Tetris/Cells.bend as Cells
import ./Arithmetic.bend as A
import ./Equality.bend as E
import ./Policy.bend as Policy
import ./BagCount.bend as BagCount
import ./FullClear.bend as FullClear
import ./MaskHistory.bend as MaskHistory
import ./Cycles.bend as Cycles

# Choice algebra

def combine(-op: Bool -> Bool -> Bool, +a: Bool, +b: Bool, +c: Bool, +d: Bool,
  first: {a == c : Bool}, second: {b == d : Bool}) -> {op(a, b) == op(c, d) : Bool}:
  %first : {op(a, b) == op(_, d) : Bool}
  %second : {op(a, b) == op(a, _) : Bool}
  {==}

def not_or(a: Bool, b: Bool) ->
  {Bool.and(Bool.not(a), Bool.not(b)) == Bool.not(Bool.or(a, b)) : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def not_and(a: Bool, b: Bool) ->
  {Bool.or(Bool.not(a), Bool.not(b)) == Bool.not(Bool.and(a, b)) : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def row_dual(+row: +List<Bool>) -> {T.all_replies_miss(row) == Bool.not(T.some_reply(row)) : Bool}:
  match row:
    case Nil{}: {==}
    case Con{+hit, +rest}:
      +some = T.some_reply(rest)
      Equal.trans(Bool, Bool.and(Bool.not(hit), T.all_replies_miss(rest)),
        Bool.and(Bool.not(hit), Bool.not(some)), Bool.not(Bool.or(hit, some)),
        combine(Bool.and, Bool.not(hit), T.all_replies_miss(rest), Bool.not(hit), Bool.not(some), {==}, row_dual(rest)),
        not_or(hit, some))

def Laws.process_choice_duality(rows):
  match rows:
    case Nil{}: {==}
    case Con{+row, +rest}:
      +some = T.some_reply(row)
      +safe_rest = T.can_stay(rest)
      Equal.trans(Bool, Bool.or(T.all_replies_miss(row), T.can_force_miss(rest)),
        Bool.or(Bool.not(some), Bool.not(safe_rest)), Bool.not(Bool.and(some, safe_rest)),
        combine(Bool.or, T.all_replies_miss(row), T.can_force_miss(rest), Bool.not(some), Bool.not(safe_rest),
          row_dual(row), Laws.process_choice_duality(rest)),
        not_and(some, safe_rest))

def or_after(bit: Bool, +remaining: Bool, accepted: {remaining == True{} : Bool}) ->
  {Bool.or(bit, remaining) == True{} : Bool}:
  match bit:
    case False{}: accepted
    case True{}: {==}

def some_includes(+before: Bool, +after: Bool, +rest: Bool, +more: Bool,
  head: Laws.BitIncludes(before, after), safe: {Bool.or(before, rest) == True{} : Bool},
  tail: {rest == True{} : Bool} -> {more == True{} : Bool}) ->
  {Bool.or(after, more) == True{} : Bool}:
  match before:
    case False{}: or_after(after, more, tail(safe))
    case True{}:
      %Equal.sym(Bool, after, True{}, head) : {Bool.or(_, more) == True{} : Bool}
      {==}

def row_monotone(+before: +List<Bool>, +after: +List<Bool>, included: Laws.RowIncludes(before, after),
  safe: {T.some_reply(before) == True{} : Bool}) -> {T.some_reply(after) == True{} : Bool}:
  match before after:
    case Nil{} Nil{}: safe
    case Nil{} Con{b, more}: Empty.absurd({T.some_reply(Con{b, more}) == True{} : Bool}, included)
    case Con{a, rest} Nil{}: Empty.absurd({False{} == True{} : Bool}, included)
    case Con{+a, +rest} Con{+b, +more}:
      (first, later) = included
      some_includes(a, b, T.some_reply(rest), T.some_reply(more), first, safe,
        ready => row_monotone(rest, more, later, ready))

def Laws.process_choice_monotone(before, after, included, safe):
  match before after:
    case Nil{} Nil{}: {==}
    case Nil{} Con{row, more}: Empty.absurd({T.can_stay(Con{row, more}) == True{} : Bool}, included)
    case Con{row, rest} Nil{}: {==}
    case Con{+a, +rest} Con{+b, +more}:
      (first, later) = included
      +previous = safe
      +x = T.some_reply(a)
      +y = T.can_stay(rest)
      Policy.and_intro(T.some_reply(b), T.can_stay(more),
        row_monotone(a, b, first, E.and_left(x, y, previous)),
        Laws.process_choice_monotone(rest, more, later, E.and_right(x, y, previous)))

# Agreement with the existing controllable predecessor

def same_reply(+nodes: +List<G.State>, +outcome: G.Outcome) ->
  {T.reaches(~List<&2, G.State>, ~T.in_family, nodes, outcome) == P.good_outcome(nodes, outcome) : Bool}:
  match outcome:
    case G.Invalid{}: {==}
    case G.TopOut{}: {==}
    case G.Played{next, lines}: {==}

def same_row(+moves: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn) ->
  {T.some_reply(T.replies(~List<&2, G.State>, ~T.in_family, moves, nodes, turn)) ==
    C.some_move(moves, nodes, turn) : Bool}:
  match moves:
    case Nil{}: {==}
    case Con{+move, +rest}:
      +outcome = P.play_move(turn, move)
      combine(Bool.or,
        T.reaches(~List<&2, G.State>, ~T.in_family, nodes, outcome),
        T.some_reply(T.replies(~List<&2, G.State>, ~T.in_family, rest, nodes, turn)),
        P.good_outcome(nodes, outcome), C.some_move(rest, nodes, turn),
        same_reply(nodes, outcome), same_row(rest, nodes, turn))

def listed_pre(pieces: +List<G.Piece>, +nodes: +List<G.State>, +state: G.State) -> Bool:
  match pieces:
    case Nil{}: True{}
    case Con{piece, rest}: Bool.and(C.draw_check(nodes, G.draw(state, piece)), listed_pre(rest, nodes, state))

def same_draw(+drawn: Maybe<&2, G.Turn>, +nodes: +List<G.State>, +rows: +List<+List<Bool>>, +rest: Bool,
  equal: {T.can_stay(rows) == rest : Bool}) ->
  {T.can_stay(T.add_draw(~List<&2, G.State>, ~T.in_family, nodes, drawn, rows)) ==
    Bool.and(C.draw_check(nodes, drawn), rest) : Bool}:
  match drawn:
    case None{}: equal
    case Some{+turn}:
      combine(Bool.and, T.some_reply(T.replies(~List<&2, G.State>, ~T.in_family, C.candidates(), nodes, turn)),
        T.can_stay(rows), C.some_move(C.candidates(), nodes, turn), rest, same_row(C.candidates(), nodes, turn), equal)

def table_exact(+pieces: +List<G.Piece>, +nodes: +List<G.State>, +state: G.State) ->
  {T.can_stay(T.table(~List<&2, G.State>, ~T.in_family, pieces, nodes, state)) == listed_pre(pieces, nodes, state) : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{piece, +rest}:
      same_draw(G.draw(state, piece), nodes, T.table(~List<&2, G.State>, ~T.in_family, rest, nodes, state),
        listed_pre(rest, nodes, state), table_exact(rest, nodes, state))

def Laws.process_table_cpre_exact(nodes, state):
  table_exact(G.pieces(), nodes, state)

# Bag-token conservation

def accepted_count(+start: U32, +piece: G.Piece, +after: U32,
  accepted: {G.draw(G.State{G.empty(), start}, piece) == Some{G.Turn{G.empty(), after, piece}} : Maybe<&2, G.Turn>}) ->
  {1n+Cells.column_count(after) == Cells.column_count(G.refill(start, U32.is_zero(start))) : Nat}:
  %accepted : S.DrawCount(G.refill(start, U32.is_zero(start)), _)
  BagCount.draw(G.State{G.empty(), start}, piece)

def advance_balance(+length: Nat, +remaining: Nat, +after: Nat, +effective: Nat, +refills: Nat,
  consumed: {1n+after == effective : Nat},
  tail: {Nat.add(length, remaining) == Nat.add(after, Nat.mul(refills, 7n)) : Nat}) ->
  {1n+Nat.add(length, remaining) == Nat.add(effective, Nat.mul(refills, 7n)) : Nat}:
  Equal.trans(Nat, 1n+Nat.add(length, remaining), 1n+Nat.add(after, Nat.mul(refills, 7n)),
    Nat.add(effective, Nat.mul(refills, 7n)),
    Equal.cong(Nat, Nat, count => 1n+count, Nat.add(length, remaining), Nat.add(after, Nat.mul(refills, 7n)), tail),
    Equal.cong(Nat, Nat, count => Nat.add(count, Nat.mul(refills, 7n)), 1n+after, effective, consumed))

def refill_balance(+length: Nat, +start: U32, +after: U32, +end: U32, +refills: Nat, +zero: Bool,
  aligned: {U32.is_zero(start) == zero : Bool},
  count: {1n+Cells.column_count(after) == Cells.column_count(G.refill(start, zero)) : Nat},
  tail: {Nat.add(length, Cells.column_count(end)) == Nat.add(Cells.column_count(after), Nat.mul(refills, 7n)) : Nat}) ->
  {1n+Nat.add(length, Cells.column_count(end)) ==
    Nat.add(Cells.column_count(start), Nat.mul(Nat.add(Cells.weight(zero), refills), 7n)) : Nat}:
  match zero:
    case False{}:
      advance_balance(length, Cells.column_count(end), Cells.column_count(after), Cells.column_count(start), refills, count, tail)
    case True{}:
      %Equal.sym(U32, start, 0, FullClear.zero_true(start, aligned)) :
        {1n+Nat.add(length, Cells.column_count(end)) == Nat.add(Cells.column_count(_), Nat.mul(1n+refills, 7n)) : Nat}
      advance_balance(length, Cells.column_count(end), Cells.column_count(after), 7n, refills, count, tail)

def Laws.process_bag_balance(records, start, end, trace):
  match records:
    case Nil{}:
      +count = Cells.column_count(start)
      Equal.trans(Nat, Cells.column_count(end), count, Nat.add(count, 0n),
        Equal.cong(U32, Nat, Cells.column_count, end, start, Equal.sym(U32, start, end, trace)),
        Equal.sym(Nat, Nat.add(count, 0n), count, A.add_zero(count)))
    case Con{H.BagDraw{+piece, +after}, +rest}:
      (accepted, tail) = trace
      refill_balance(H.length(rest), start, after, end, T.refills(rest, after), U32.is_zero(start), {==},
        accepted_count(start, piece, after, accepted), Laws.process_bag_balance(rest, after, end, tail))

# Exact cycles

def projected_length(+records: +List<H.PlayRecord>) ->
  {H.length(R.project(records)) == H.plays(records) : Nat}:
  match records:
    case Nil{}: {==}
    case Con{H.PlayRecord{piece, rotation, column, next, lines}, +rest}:
      Equal.cong(Nat, Nat, count => 1n+count, H.length(R.project(rest)), H.plays(rest), projected_length(rest))

# Success records contain reusable equality evidence. The recursive history
# is affine, so duplicate the evidence one transition at a time.
def duplicate_cons(-Step: Data, -Tail: Type, +step: Step, copies: Tail & Tail) ->
  (Step & Tail) & (Step & Tail):
  (first, second) = copies
  ((step, first), (step, second))

def duplicate_history(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  history: H.GameHistory(records, start, end)) ->
  H.GameHistory(records, start, end) & H.GameHistory(records, start, end):
  match records:
    case Nil{}:
      +at = {history : {start == end : G.State}}
      (at, at)
    case Con{H.PlayRecord{piece, rotation, column, +next, lines}, +rest}:
      (step, tail) = history
      duplicate_cons({S.play_draw(G.draw(start, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
        H.GameHistory(rest, next, end), step, duplicate_history(rest, next, end, tail))

def exact_bag_period(+records: +List<H.PlayRecord>, +state: G.State,
  history: H.GameHistory(records, state, state)) ->
  {H.plays(records) == Nat.mul(T.refills(R.project(records), S.state_bag(state)), 7n) : Nat}:
  +mask = S.state_bag(state)
  +remaining = Cells.column_count(mask)
  +trace_len = H.length(R.project(records))
  +seven = Nat.mul(T.refills(R.project(records), mask), 7n)
  +commute = A.add_comm(remaining, trace_len)
  +balance = Laws.process_bag_balance(R.project(records), mask, mask, MaskHistory.extract(records, state, state, history))
  Equal.trans(Nat, H.plays(records), trace_len, seven,
    Equal.sym(Nat, trace_len, H.plays(records), projected_length(records)),
    A.cancel_left(remaining, trace_len, seven,
      Equal.trans(Nat, Nat.add(remaining, trace_len), Nat.add(trace_len, remaining), Nat.add(remaining, seven), commute, balance)))

def five_more(+before: Nat, smaller: Exists(Nat, k => {before == Nat.mul(k, 5n) : Nat})) ->
  Exists(Nat, k => {5n+before == Nat.mul(k, 5n) : Nat}):
  (+k, count) = smaller
  (1n+k, Equal.cong(Nat, Nat, n => 5n+n, before, Nat.mul(k, 5n), count))

def zero_reject(+n: Nat, nonzero: {Nat.is_eq(n, 0n) == False{} : Bool}, eq: {n == 0n : Nat}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, Nat.is_eq(n, 0n), True{},
    Equal.sym(Bool, Nat.is_eq(n, 0n), False{}, nonzero),
    Equal.cong(Nat, Bool, value => Nat.is_eq(value, 0n), n, 0n, eq)))

def divisible_five(+n: Nat, zero: {A.mod_five(n) == 0n : Nat}) ->
  Exists(Nat, k => {n == Nat.mul(k, 5n) : Nat}):
  match n:
    case 0n: (0n, {==})
    case 1n: Empty.absurd(Exists(Nat, k => {1n == Nat.mul(k, 5n) : Nat}), zero_reject(1n, {==}, zero))
    case 2n: Empty.absurd(Exists(Nat, k => {2n == Nat.mul(k, 5n) : Nat}), zero_reject(2n, {==}, zero))
    case 3n: Empty.absurd(Exists(Nat, k => {3n == Nat.mul(k, 5n) : Nat}), zero_reject(3n, {==}, zero))
    case 4n: Empty.absurd(Exists(Nat, k => {4n == Nat.mul(k, 5n) : Nat}), zero_reject(4n, {==}, zero))
    case 5n+rest: five_more(rest, divisible_five(rest, zero))

def cycle_product(+plays: Nat, +refills: Nat, seven: {plays == Nat.mul(refills, 7n) : Nat},
  five: Exists(Nat, k => {refills == Nat.mul(k, 5n) : Nat})) ->
  Exists(Nat, k => {plays == Nat.mul(k, 35n) : Nat}):
  (+k, groups) = five
  (k, Equal.trans(Nat, plays, Nat.mul(refills, 7n), Nat.mul(k, 35n), seven,
    Equal.trans(Nat, Nat.mul(refills, 7n), Nat.mul(Nat.mul(k, 5n), 7n), Nat.mul(k, 35n),
      Equal.cong(Nat, Nat, count => Nat.mul(count, 7n), refills, Nat.mul(k, 5n), groups),
      Cycles.mul_assoc(k, 5n, 7n))))

def period_from_history(+records: +List<H.PlayRecord>, +state: G.State, initial: S.BoardValid(S.state_board(state)),
  copies: H.GameHistory(records, state, state) & H.GameHistory(records, state, state)) ->
  Exists(Nat, k => {H.plays(records) == Nat.mul(k, 35n) : Nat}):
  (for_bag, for_board) = copies
  +refills = T.refills(R.project(records), S.state_bag(state))
  +seven = exact_bag_period(records, state, for_bag)
  cycle_product(H.plays(records), refills, seven,
    divisible_five(refills, Cycles.actual(records, state, state, refills, initial, for_board, {==}, seven)))

def Laws.process_exact_cycle_multiple_35(records, state, initial, history):
  period_from_history(records, state, initial, duplicate_history(records, state, state, history))

# Composition of trace counts

def add_grade(+placed: Nat, +cleared: Nat, +next_placed: Nat, +next_cleared: Nat,
  +record_lines: Nat, +plays: Nat, +lines: Nat,
  tail: {placed == Nat.add(next_placed, plays) : Nat} & {cleared == Nat.add(next_cleared, lines) : Nat}) ->
  {1n+placed == Nat.add(1n+next_placed, plays) : Nat} &
  {Nat.add(record_lines, cleared) == Nat.add(Nat.add(record_lines, next_cleared), lines) : Nat}:
  (pieces, rows) = tail
  (Equal.cong(Nat, Nat, n => 1n+n, placed, Nat.add(next_placed, plays), pieces),
   Equal.trans(Nat, Nat.add(record_lines, cleared), Nat.add(record_lines, Nat.add(next_cleared, lines)),
     Nat.add(Nat.add(record_lines, next_cleared), lines),
     Equal.cong(Nat, Nat, n => Nat.add(record_lines, n), cleared, Nat.add(next_cleared, lines), rows),
     Equal.sym(Nat, Nat.add(Nat.add(record_lines, next_cleared), lines), Nat.add(record_lines, Nat.add(next_cleared, lines)),
       A.add_assoc(record_lines, next_cleared, lines))))

def Laws.process_trace_grade_adds(first, second):
  match first:
    case Nil{}: ({==}, {==})
    case Con{H.PlayRecord{piece, rotation, column, next, +lines}, +rest}:
      +joined = List.append(&2, H.PlayRecord, rest, second)
      add_grade(H.plays(joined), H.cleared(joined), H.plays(rest), H.cleared(rest), lines,
        H.plays(second), H.cleared(second), Laws.process_trace_grade_adds(rest, second))
