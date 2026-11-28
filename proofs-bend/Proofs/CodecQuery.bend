import Base
import ../Tetris/BoardCodec.bend as C

def sum_exact(-a: Nat, -b: Nat, -c: Nat, -d: Nat, left: {a == c : Nat}, right: {b == d : Nat}) ->
  {Nat.add(a, b) == Nat.add(c, d) : Nat}:
  %left : {Nat.add(a, b) == Nat.add(_, d) : Nat}
  %right : {Nat.add(a, b) == Nat.add(a, _) : Nat}
  {==}

def shift_agrees(+a: Nat, +lhs: Maybe<&2, Nat>, b: Nat, rhs: Maybe<&2, Nat>,
  count: {a == b : Nat}, rank: {lhs == rhs : Maybe<&2, Nat>}) ->
  {C.offset(a, lhs) == C.offset(b, rhs) : Maybe<&2, Nat>}:
  %count : {C.offset(a, lhs) == C.offset(_, rhs) : Maybe<&2, Nat>}
  %rank : {C.offset(a, lhs) == C.offset(a, _) : Maybe<&2, Nat>}
  {==}

def branches_agree(+n: Nat, route: C.Route, -z1: Nat -> Maybe<&2, Word(n)>, -o1: Nat -> Maybe<&2, Word(n)>,
  -z2: Nat -> Maybe<&2, Word(n)>, -o2: Nat -> Maybe<&2, Word(n)>,
  same_zero: @+id: Nat -> {z1(id) == z2(id) : Maybe<&2, Word(n)>},
  same_one: @+id: Nat -> {o1(id) == o2(id) : Maybe<&2, Word(n)>}) ->
  {C.select_branch(n, route, z1, o1) == C.select_branch(n, route, z2, o2) : Maybe<&2, Word(1n+n)>}:
  match route:
    case C.GoZero{+id}:
      Equal.cong(Maybe<&2, Word(n)>, Maybe<&2, Word(1n+n)>, word => C.prepend(n, False{}, word),
        z1(id), z2(id), same_zero(id))
    case C.GoOne{+id}:
      Equal.cong(Maybe<&2, Word(n)>, Maybe<&2, Word(1n+n)>, word => C.prepend(n, True{}, word),
        o1(id), o2(id), same_one(id))
