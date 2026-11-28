import Base
import ./CodecCountingLaws.bend as Laws
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCounting.bend as F

def sum_exact(+a: Nat, +b: Nat, c: Nat, d: Nat, left: {a == c : Nat}, right: {b == d : Nat}) ->
  {Nat.add(a, b) == Nat.add(c, d) : Nat}:
  %left : {Nat.add(a, b) == Nat.add(_, d) : Nat}
  %right : {Nat.add(a, b) == Nat.add(a, _) : Nat}
  {==}

def Laws.codec_count_equation_exact(D, step, accept, count, leaf, fork, n, state):
  match n:
    case 0n: leaf(state)
    case 1n+k:
      +z = step(k, state, False{})
      +o = step(k, state, True{})
      +lz = count(k, z)
      +lo = count(k, o)
      +rz = C.count(k, F.expand(~D, ~step, ~accept, k, z))
      +ro = C.count(k, F.expand(~D, ~step, ~accept, k, o))
      Equal.trans(Nat, count(1n+k, state), Nat.add(lz, lo), Nat.add(rz, ro), fork(k, state),
        sum_exact(lz, lo, rz, ro,
          Laws.codec_count_equation_exact(~D, ~step, ~accept, ~count, ~leaf, ~fork, k, z),
          Laws.codec_count_equation_exact(~D, ~step, ~accept, ~count, ~leaf, ~fork, k, o)))

def shift_agrees(+a: Nat, +lhs: Maybe<&2, Nat>, b: Nat, rhs: Maybe<&2, Nat>,
  count: {a == b : Nat}, rank: {lhs == rhs : Maybe<&2, Nat>}) ->
  {C.offset(a, lhs) == C.offset(b, rhs) : Maybe<&2, Nat>}:
  %count : {C.offset(a, lhs) == C.offset(_, rhs) : Maybe<&2, Nat>}
  %rank : {C.offset(a, lhs) == C.offset(a, _) : Maybe<&2, Nat>}
  {==}

def Laws.codec_count_rank_exact(D, step, accept, count, exact, n, state, word):
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, tail}:
      Laws.codec_count_rank_exact(~D, ~step, ~accept, ~count, ~exact, k, step(k, state, False{}), tail)
    case 1n+k WCon{True{}, +tail}:
      +z = step(k, state, False{})
      +o = step(k, state, True{})
      shift_agrees(count(k, z), F.rank(~D, ~step, ~accept, ~count, k, o, tail),
        C.count(k, F.expand(~D, ~step, ~accept, k, z)), C.rank(k, F.expand(~D, ~step, ~accept, k, o), tail),
        exact(k, z), Laws.codec_count_rank_exact(~D, ~step, ~accept, ~count, ~exact, k, o, tail))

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

def Laws.codec_count_select_exact(D, step, accept, count, exact, n, state, id):
  match n:
    case 0n: {==}
    case 1n+k:
      +z = step(k, state, False{})
      +o = step(k, state, True{})
      +z_table = F.expand(~D, ~step, ~accept, k, z)
      +o_table = F.expand(~D, ~step, ~accept, k, o)
      +from = count(k, z)
      +to = C.count(k, z_table)
      Equal.trans(Maybe<&2, Word(1n+k)>,
        C.select_branch(k, C.route(from, id),
          i => F.select(~D, ~step, ~accept, ~count, k, z, i), i => F.select(~D, ~step, ~accept, ~count, k, o, i)),
        C.select_branch(k, C.route(to, id),
          i => F.select(~D, ~step, ~accept, ~count, k, z, i), i => F.select(~D, ~step, ~accept, ~count, k, o, i)),
        C.select_branch(k, C.route(to, id), i => C.select(k, z_table, i), i => C.select(k, o_table, i)),
        Equal.cong(Nat, Maybe<&2, Word(1n+k)>,
          mass => C.select_branch(k, C.route(mass, id),
            i => F.select(~D, ~step, ~accept, ~count, k, z, i), i => F.select(~D, ~step, ~accept, ~count, k, o, i)),
          from, to, exact(k, z)),
        branches_agree(k, C.route(to, id),
          i => F.select(~D, ~step, ~accept, ~count, k, z, i), i => F.select(~D, ~step, ~accept, ~count, k, o, i),
          i => C.select(k, z_table, i), i => C.select(k, o_table, i),
          +i => Laws.codec_count_select_exact(~D, ~step, ~accept, ~count, ~exact, k, z, i),
          +i => Laws.codec_count_select_exact(~D, ~step, ~accept, ~count, ~exact, k, o, i)))
