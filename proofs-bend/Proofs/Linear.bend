import Base
import ../Examples/LinearTail.bend as Tail
import ./LinearLaws.bend as Laws
import ../Tetris/Game.bend as G
import ../Tetris/Predecessor.bend as Candidates
import ../Tetris/Linear.bend as L
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./Addition.bend as Addition
import ./PotentialCount.bend as Count
import ./Policy.bend as Policy
import ./Value.bend as Value

def select_nat(left: Nat, right: Nat, keep: Bool) -> Nat:
  match keep:
    case False{}: right
    case True{}: left

def shift_selection(+left: Nat, +right: Nat, +keep: Bool) ->
  {select_nat(1n+left, 1n+right, keep) == 1n+select_nat(left, right, keep) : Nat}:
  match keep:
    case False{}: {==}
    case True{}: {==}

def selected_max(+left: Nat, +right: Nat) ->
  {select_nat(left, right, Nat.is_le(right, left)) == Nat.max(left, right) : Nat}:
  match left right:
    case 0n 0n: {==}
    case 0n 1n+r: {==}
    case 1n+l 0n: {==}
    case 1n+l 1n+r:
      +keep = Nat.is_le(r, l)
      Equal.trans(Nat, select_nat(1n+l, 1n+r, keep), 1n+select_nat(l, r, keep), 1n+Nat.max(l, r),
        shift_selection(l, r, keep),
        Equal.cong(Nat, Nat, value => 1n+value, select_nat(l, r, keep), Nat.max(l, r), selected_max(l, r)))

def max_zero(+points: Nat) -> {points == Nat.max(points, 0n) : Nat}:
  match points:
    case 0n: {==}
    case 1n+p: {==}

def projected_selection(+first: L.Rated, +second: L.Rated, +keep: Bool) ->
  {L.points(L.first_or_other(first, second, keep)) == select_nat(L.points(first), L.points(second), keep) : Nat}:
  match keep:
    case False{}: {==}
    case True{}: {==}

def tail_maximum(+first: L.Rated, +tail: Maybe<&2, L.Rated>) ->
  {L.points(L.pick_tail(first, tail)) == Nat.max(L.points(first), L.points_or_zero(tail)) : Nat}:
  match tail:
    case None{}: max_zero(L.points(first))
    case Some{+other}:
      +left = L.points(first)
      +right = L.points(other)
      +keep = Nat.is_le(right, left)
      Equal.trans(Nat, L.points(L.compare(first, other)), select_nat(left, right, keep), Nat.max(left, right),
        projected_selection(first, other, keep), selected_max(left, right))

def argmax_points(+rated: +List<L.Rated>) ->
  {L.points_or_zero(L.argmax(rated)) == L.maximum(rated) : Nat}:
  match rated:
    case Nil{}: {==}
    case Con{+first, +rest}:
      +winner = L.argmax(rest)
      +points = L.points(first)
      +collected = Nat.max(points, L.points_or_zero(winner))
      Equal.trans(Nat, L.points(L.pick_tail(first, winner)), collected, Nat.max(points, L.maximum(rest)),
        tail_maximum(first, winner),
        Equal.cong(Nat, Nat, value => Nat.max(points, value),
          L.points_or_zero(winner), L.maximum(rest), argmax_points(rest)))

def closed_move(+cert: L.Certificate, +turn: G.Turn, closed: {L.closed(cert) == True{} : Bool},
  inside: V.AtLeast(1n, L.key_score(cert, turn))) ->
  V.SafeOutcome(L.key_score(cert), 1n, P.play_move(turn, L.choose_cert(cert, turn))):
  +outcome = P.play_move(turn, L.choose_cert(cert, turn))
  +support = L.keys(cert)
  passed = Value.checked_key(~L.Certificate, ~L.keeps, support, cert, turn, closed, Value.key_member(support, turn, inside))
  Value.outcome_region(L.key_score(cert), 1n, outcome,
    Value.rating_sound(~L.Certificate, ~L.key_score, cert, 0n, outcome, passed))

def AtOne(cert: L.Certificate, level: Nat) -> Data:
  Sigma<&2, &2, {level == 1n : Nat}, _ => {L.closed(cert) == True{} : Bool}>

def invariant(+cert: L.Certificate, +level: Nat, +turn: G.Turn, checked: AtOne(cert, level),
  scored: V.AtLeast(level, L.key_score(cert, turn))) ->
  V.SafeOutcome(L.key_score(cert), level, P.play_move(turn, L.choose_cert(cert, turn))):
  (+same, closed) = checked
  %Equal.sym(Nat, level, 1n, same) : V.SafeOutcome(L.key_score(cert), _, P.play_move(turn, L.choose_cert(cert, turn)))
  closed_move(cert, turn, closed, A.le_left(level, 1n, L.key_score(cert, turn), same, scored))

def Laws.linear_complement_weight(bit, weight):
  match bit:
    case False{}: {==}
    case True{}: A.add_zero(weight)

def Laws.linear_argmax_score(candidates):
  argmax_points(candidates)

def Laws.linear_tie_keeps_first(first, second, points):
  %Equal.sym(Bool, Nat.is_le(points, points), True{}, A.le_refl(points)) :
    {L.first_or_other(L.Rated{first, points}, L.Rated{second, points}, _) == L.Rated{first, points} : L.Rated}
  {==}

def Laws.linear_closed_step(cert, turn, closed, inside):
  closed_move(cert, turn, closed, inside)

def Laws.linear_verified_new_game(cert, pieces, closed, entry):
  +init = G.init()
  Value.prefix(~L.Certificate, ~L.key_score, ~L.choose_cert, ~AtOne, ~invariant, cert, 1n, pieces, init, ({==}, closed),
    (Policy.node_valid_sound(init, {==}),
     Value.floor_sound(~L.Certificate, ~L.key_score, cert, 1n, G.pieces(), init, entry)))

# Affine ranking obstructions

def sum_same(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  first: {a == c : Nat}, second: {b == d : Nat}) ->
  {Nat.add(a, b) == Nat.add(c, d) : Nat}:
  %first : {Nat.add(a, b) == Nat.add(_, d) : Nat}
  %second : {Nat.add(a, b) == Nat.add(a, _) : Nat}
  {==}

def pair_score(expected: Bool, weight: Nat, a: Bool, b: Bool) -> Nat:
  +sign = expected
  +value = weight
  Nat.add(L.contribution(sign, a, value), L.contribution(sign, b, value))

def balanced_pair(+expected: Bool, +weight: Nat, +a: Bool, +b: Bool, +c: Bool, +d: Bool,
  same: Laws.EqualBitPairs(a, b, c, d)) ->
  {pair_score(expected, weight, a, b) == pair_score(expected, weight, c, d) : Nat}:
  match same:
    case Inl{(first, second)}:
      %first : {pair_score(expected, weight, a, b) == pair_score(expected, weight, _, d) : Nat}
      %second : {pair_score(expected, weight, a, b) == pair_score(expected, weight, a, _) : Nat}
      {==}
    case Inr{(first, second)}:
      %first : {pair_score(expected, weight, a, b) == pair_score(expected, weight, c, _) : Nat}
      %second : {pair_score(expected, weight, a, b) == pair_score(expected, weight, _, a) : Nat}
      A.add_comm(L.contribution(expected, a, weight), L.contribution(expected, b, weight))

def distribute(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +e: Nat, +f: Nat, +g: Nat, +h: Nat,
  heads: {Nat.add(a, b) == Nat.add(e, f) : Nat}, tails: {Nat.add(c, d) == Nat.add(g, h) : Nat}) ->
  {Nat.add(Nat.add(a, c), Nat.add(b, d)) == Nat.add(Nat.add(e, g), Nat.add(f, h)) : Nat}:
  +left = Nat.add(Nat.add(a, b), Nat.add(c, d))
  +right = Nat.add(Nat.add(e, f), Nat.add(g, h))
  +target = Nat.add(Nat.add(e, g), Nat.add(f, h))
  Equal.trans(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), left, target,
    Addition.regroup(a, c, b, d),
    Equal.trans(Nat, left, right, target,
      sum_same(Nat.add(a, b), Nat.add(c, d), Nat.add(e, f), Nat.add(g, h), heads, tails),
      Equal.sym(Nat, target, right, Addition.regroup(e, g, f, h))))

def balanced_dot(+terms: +List<L.Term>, +a: G.Board, +b: G.Board, +c: G.Board, +d: G.Board,
  balanced: Laws.TermsBalance(Laws.Diagonals{a, b, c, d}, terms)) ->
  {Nat.add(L.dot(a, terms), L.dot(b, terms)) == Nat.add(L.dot(c, terms), L.dot(d, terms)) : Nat}:
  match terms:
    case Nil{}: {==}
    case Con{L.Term{+column, +row, +expected, +weight}, +rest}:
      (cell, tail) = balanced
      +aa = L.occupancy(a, column, row)
      +bb = L.occupancy(b, column, row)
      +cc = L.occupancy(c, column, row)
      +dd = L.occupancy(d, column, row)
      distribute(L.contribution(expected, aa, weight), L.contribution(expected, bb, weight), L.dot(a, rest), L.dot(b, rest),
        L.contribution(expected, cc, weight), L.contribution(expected, dd, weight), L.dot(c, rest), L.dot(d, rest),
        balanced_pair(expected, weight, aa, bb, cc, dd, cell), balanced_dot(rest, a, b, c, d, tail))

def Laws.linear_balanced_diagonals(a, b, c, d, form, balanced):
  match form:
    case L.Affine{+bias, +terms}:
      distribute(bias, bias, L.dot(a, terms), L.dot(b, terms), bias, bias, L.dot(c, terms), L.dot(d, terms),
        {==}, balanced_dot(terms, a, b, c, d, balanced))

def successor_not_le_self(+n: Nat, impossible: V.AtLeast(1n+n, n)) -> Empty:
  match n:
    case 0n: A.false_true(impossible)
    case 1n+p: successor_not_le_self(p, impossible)

def contradictory_sums(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +e: Nat, +f: Nat, +g: Nat, +h: Nat,
  first: {Nat.add(a, b) == Nat.add(c, d) : Nat},
  second: {Nat.add(e, f) == Nat.add(g, h) : Nat},
  at_a: V.AtLeast(e, a), at_b: V.AtLeast(f, b),
  at_c: {Nat.is_lt(c, g) == True{} : Bool}, at_d: V.AtLeast(d, h)) -> Empty:
  +on_first = Count.add_both(e, a, f, b, at_a, at_b)
  +on_second = Count.add_both(1n+c, g, d, h, Value.lt_succ_le(c, g, at_c), at_d)
  +start = Nat.add(e, f)
  +mid = Nat.add(a, b)
  +end = Nat.add(g, h)
  +shifted = Equal.cong(Nat, Nat, n => 1n+n, mid, Nat.add(c, d), first)
  +upper = A.le_left(1n+Nat.add(c, d), 1n+mid, end, Equal.sym(Nat, 1n+mid, 1n+Nat.add(c, d), shifted), on_second)
  +cycle = A.le_trans(1n+start, 1n+mid, end, on_first, upper)
  successor_not_le_self(end, A.le_left(1n+start, 1n+end, end,
    Equal.cong(Nat, Nat, n => 1n+n, start, end, second), cycle))

def Laws.linear_opposite_diagonals_impossible(a, b, c, d, earlier, later, first_balanced, second_balanced, on_a, on_b, on_c, on_d):
  contradictory_sums(L.score(a, earlier), L.score(b, earlier), L.score(c, earlier), L.score(d, earlier),
    L.score(a, later), L.score(b, later), L.score(c, later), L.score(d, later),
    Laws.linear_balanced_diagonals(a, b, c, d, earlier, first_balanced),
    Laws.linear_balanced_diagonals(a, b, c, d, later, second_balanced),
    on_a, on_b, on_c, on_d)

def swapped_cell(+a: G.Board, +b: G.Board, +column: Nat, +row: Nat) ->
  Laws.CellBalance(Laws.Diagonals{a, b, Laws.first_column_from(b, a), Laws.first_column_from(a, b)}, column, row):
  match a b:
    case G.Board{a0, a1, a2, a3, a4, a5, a6, a7, a8, a9} G.Board{b0, b1, b2, b3, b4, b5, b6, b7, b8, b9}:
      match column:
        case 0n: Inr{({==}, {==})}
        case 1n: Inl{({==}, {==})}
        case 2n: Inl{({==}, {==})}
        case 3n: Inl{({==}, {==})}
        case 4n: Inl{({==}, {==})}
        case 5n: Inl{({==}, {==})}
        case 6n: Inl{({==}, {==})}
        case 7n: Inl{({==}, {==})}
        case 8n: Inl{({==}, {==})}
        case 9n: Inl{({==}, {==})}
        case 10n+rest: Inl{({==}, {==})}

def swapped_terms(terms: +List<L.Term>, +a: G.Board, +b: G.Board) ->
  Laws.TermsBalance(Laws.Diagonals{a, b, Laws.first_column_from(b, a), Laws.first_column_from(a, b)}, terms):
  match terms:
    case Nil{}: Unit{}
    case Con{L.Term{column, row, occupied, weight}, rest}:
      (swapped_cell(a, b, column, row), swapped_terms(rest, a, b))

def swapped_form(form: L.Affine, +a: G.Board, +b: G.Board) ->
  Laws.FormBalance(Laws.Diagonals{a, b, Laws.first_column_from(b, a), Laws.first_column_from(a, b)}, form):
  match form:
    case L.Affine{bias, terms}: swapped_terms(terms, a, b)

def Laws.linear_first_column_swap_impossible(a, b, earlier, later, on_a, on_b, on_c, on_d):
  Laws.linear_opposite_diagonals_impossible(a, b, Laws.first_column_from(b, a), Laws.first_column_from(a, b), earlier, later,
    swapped_form(earlier, a, b), swapped_form(later, a, b), on_a, on_b, on_c, on_d)

def forces_earlier(+board: G.Board, +wins: Bool,
  rejected: {Laws.tail_passes(board, False{}) == False{} : Bool},
  passed: {Laws.tail_passes(board, wins) == True{} : Bool}) ->
  {wins == True{} : Bool}:
  match wins:
    case True{}: {==}
    case False{}:
      Equal.trans(Bool, False{}, Laws.tail_passes(board, False{}), True{},
        Equal.sym(Bool, Laws.tail_passes(board, False{}), False{}, rejected), passed)

def forces_later(+board: G.Board, +wins: Bool,
  rejected: {Laws.tail_passes(board, True{}) == False{} : Bool},
  passed: {Laws.tail_passes(board, wins) == True{} : Bool}) ->
  {wins == False{} : Bool}:
  match wins:
    case False{}: {==}
    case True{}:
      Equal.trans(Bool, True{}, Laws.tail_passes(board, True{}), False{},
        Equal.sym(Bool, Laws.tail_passes(board, True{}), True{}, passed), rejected)

def strictly_above(+left: Nat, +right: Nat, rejected: {Nat.is_le(left, right) == False{} : Bool}) ->
  {Nat.is_lt(right, left) == True{} : Bool}:
  match left right:
    case 0n 0n: Equal.sym(Bool, True{}, False{}, rejected)
    case 0n 1n+p: Equal.sym(Bool, True{}, False{}, rejected)
    case 1n+p 0n: {==}
    case 1n+p 1n+q: strictly_above(p, q, rejected)

def Laws.linear_tail_affine_pair_impossible(earlier, later, a, b, c, d):
  +board_a = Tail.lower_front_original()
  +board_b = Tail.upper_front_original()
  +board_c = Tail.lower_front_swapped()
  +board_d = Tail.upper_front_swapped()
  +ea = L.score(board_a, earlier)
  +la = L.score(board_a, later)
  +eb = L.score(board_b, earlier)
  +lb = L.score(board_b, later)
  +ec = L.score(board_c, earlier)
  +lc = L.score(board_c, later)
  +ed = L.score(board_d, earlier)
  +ld = L.score(board_d, later)
  on_a = forces_earlier(board_a, Nat.is_le(la, ea), {==}, a)
  on_b = forces_earlier(board_b, Nat.is_le(lb, eb), {==}, b)
  on_c = strictly_above(lc, ec, forces_later(board_c, Nat.is_le(lc, ec), {==}, c))
  on_d = strictly_above(ld, ed, forces_later(board_d, Nat.is_le(ld, ed), {==}, d))
  Laws.linear_first_column_swap_impossible(board_a, board_b, earlier, later, on_a, on_b, on_c,
    A.le_trans(ed, 1n+ed, ld, A.le_step(ed, ed, A.le_refl(ed)), Value.lt_succ_le(ed, ld, on_d)))

def Laws.linear_markov_choice(contexts, left, right, same):
  +equal = Policy.turn_sound(left, right, same)
  (Equal.cong(G.Turn, P.AtlasMove, turn => L.choose(contexts, turn), left, right, equal),
   Equal.cong(G.Turn, G.Outcome, +turn => P.play_move(turn, L.choose(contexts, turn)), left, right, equal))

def Laws.linear_singleton_bank(board, form):
  +score = L.score(board, form)
  Equal.sym(Nat, score, Nat.max(score, 0n), max_zero(score))

def same_ratings(+moves: +List<P.AtlasMove>, +board: G.Board, +forms: +List<L.Affine>) ->
  {L.rate_with(~List<&2, L.Affine>, ~L.bank_score, moves, board, L.singleton_banks(forms)) ==
    L.rate_with(~L.Affine, ~L.affine_score, moves, board, forms) : +List<L.Rated>}:
  match moves:
    case Nil{}: {==}
    case Con{+move, +rest}:
      match forms:
        case Nil{}:
          Equal.cong(+List<L.Rated>, +List<L.Rated>, tail => Con{L.Rated{move, 0n}, tail},
            L.rate_with(~List<&2, L.Affine>, ~L.bank_score, rest, board, []),
            L.rate_with(~L.Affine, ~L.affine_score, rest, board, []),
            same_ratings(rest, board, []))
        case Con{+form, +more}:
          +points = L.score(board, form)
          +bank_tail = L.rate_with(~List<&2, L.Affine>, ~L.bank_score, rest, board, L.singleton_banks(more))
          +flat_tail = L.rate_with(~L.Affine, ~L.affine_score, rest, board, more)
          %max_zero(points) : {Con{L.Rated{move, _}, bank_tail} == Con{L.Rated{move, points}, flat_tail} : +List<L.Rated>}
          Equal.cong(+List<L.Rated>, +List<L.Rated>, tail => Con{L.Rated{move, points}, tail},
            bank_tail, flat_tail, same_ratings(rest, board, more))

def Laws.linear_singleton_banks_same_move(forms, turn):
  match turn:
    case G.Turn{+board, remaining, +piece}:
      +moves = Candidates.actions(piece)
      Equal.cong(+List<L.Rated>, P.AtlasMove, rated => L.move_from_rank(L.argmax(rated)),
        L.rate_with(~List<&2, L.Affine>, ~L.bank_score, moves, board, L.singleton_banks(forms)),
        L.rate_with(~L.Affine, ~L.affine_score, moves, board, forms),
        same_ratings(moves, board, forms))

def Laws.linear_banks_markov_choice(banks, left, right, same):
  Equal.cong(G.Turn, P.AtlasMove, turn => L.choose_banks(banks, turn), left, right, Policy.turn_sound(left, right, same))
