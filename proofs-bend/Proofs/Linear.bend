import Base
import ./LinearLaws.bend as Laws
import ../Tetris/Game.bend as G
import ../Tetris/Linear.bend as L
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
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
