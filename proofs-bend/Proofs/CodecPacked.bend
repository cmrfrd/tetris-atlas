import Base
import ./Arithmetic.bend as N
import ../Tetris/BoardCodec.bend as C
import ./CodecPackedLaws.bend as Laws
import ../Tetris/CodecPacked.bend as P

def block(+quota: Nat, +tail: Nat, +done: Nat, +start: Nat) ->
  {Nat.divmod.go(Nat.add(1n+quota, tail), quota, done, start) ==
    Nat.divmod.go(tail, Nat.add(quota, start), 1n+done, 0n) : Nat & Nat}:
  match quota:
    case 0n: {==}
    case 1n+k:
      +used = Nat.add(k, 1n+start)
      +target = {1n+Nat.add(k, start) : Nat}
      Equal.trans(Nat & Nat, Nat.divmod.go(Nat.add(1n+k, tail), k, done, 1n+start),
        Nat.divmod.go(tail, used, 1n+done, 0n), Nat.divmod.go(tail, target, 1n+done, 0n),
        block(k, tail, done, 1n+start),
        Equal.cong(Nat, Nat & Nat, room => Nat.divmod.go(tail, room, 1n+done, 0n), used, target, N.add_succ(k, start)))

def aligned_block(+quota: Nat, +tail: Nat, +done: Nat) ->
  {Nat.divmod.go(Nat.add(1n+quota, tail), quota, done, 0n) == Nat.divmod.go(tail, quota, 1n+done, 0n) : Nat & Nat}:
  Equal.trans(Nat & Nat, Nat.divmod.go(Nat.add(1n+quota, tail), quota, done, 0n),
    Nat.divmod.go(tail, Nat.add(quota, 0n), 1n+done, 0n), Nat.divmod.go(tail, quota, 1n+done, 0n),
    block(quota, tail, done, 0n),
    Equal.cong(Nat, Nat & Nat, room => Nat.divmod.go(tail, room, 1n+done, 0n), Nat.add(quota, 0n), quota, N.add_zero(quota)))

def skip_blocks(+one: Nat, +quota: Nat, +zero: Nat, +done: Nat) ->
  {Nat.divmod.go(P.join_links(1n+quota, zero, one), quota, done, 0n) ==
    Nat.divmod.go(zero, quota, Nat.add(one, done), 0n) : Nat & Nat}:
  match one:
    case 0n: {==}
    case 1n+k:
      +base = {1n+quota : Nat}
      +old = Nat.mul(k, base)
      +input = P.join_links(base, zero, 1n+k)
      +tail = P.join_links(base, zero, k)
      +shifted = Nat.add(base, tail)
      +steps = Nat.add(k, 1n+done)
      Equal.trans(Nat & Nat,
        Nat.divmod.go(input, quota, done, 0n), Nat.divmod.go(shifted, quota, done, 0n),
        Nat.divmod.go(zero, quota, 1n+Nat.add(k, done), 0n),
        Equal.cong(Nat, Nat & Nat, x => Nat.divmod.go(x, quota, done, 0n), input, shifted, N.add_assoc(base, old, zero)),
        Equal.trans(Nat & Nat,
          Nat.divmod.go(shifted, quota, done, 0n), Nat.divmod.go(tail, quota, 1n+done, 0n),
          Nat.divmod.go(zero, quota, 1n+Nat.add(k, done), 0n),
          aligned_block(quota, tail, done),
          Equal.trans(Nat & Nat, Nat.divmod.go(tail, quota, 1n+done, 0n), Nat.divmod.go(zero, quota, steps, 0n),
            Nat.divmod.go(zero, quota, 1n+Nat.add(k, done), 0n),
            skip_blocks(k, quota, zero, 1n+done),
            Equal.cong(Nat, Nat & Nat, q => Nat.divmod.go(zero, quota, q, 0n),
              steps, 1n+Nat.add(k, done), N.add_succ(k, done)))))

def partial(+zero: Nat, +quota: Nat, +done: Nat, +start: Nat, fits: {Nat.is_le(zero, quota) == True{} : Bool}) ->
  {Nat.divmod.go(zero, quota, done, start) == (done, Nat.add(zero, start)) : Nat & Nat}:
  match zero quota:
    case 0n _: {==}
    case 1n+k 0n: Empty.absurd({Nat.divmod.go(1n+k, 0n, done, start) == (done, Nat.add(1n+k, start)) : Nat & Nat}, N.false_true(fits))
    case 1n+k 1n+q:
      Equal.trans(Nat & Nat, Nat.divmod.go(k, q, done, 1n+start), (done, Nat.add(k, 1n+start)), (done, 1n+Nat.add(k, start)),
        partial(k, q, done, 1n+start, fits),
        Equal.cong(Nat, Nat & Nat, remainder => (done, remainder), Nat.add(k, 1n+start), 1n+Nat.add(k, start), N.add_succ(k, start)))

def Laws.codec_packed_links_exact(quota, zero, one, fits):
  Equal.trans(Nat & Nat, Nat.divmod(P.join_links(1n+quota, zero, one), 1n+quota),
    Nat.divmod.go(zero, quota, Nat.add(one, 0n), 0n), (one, zero),
    skip_blocks(one, quota, zero, 0n),
    Equal.trans(Nat & Nat, Nat.divmod.go(zero, quota, Nat.add(one, 0n), 0n),
      (Nat.add(one, 0n), Nat.add(zero, 0n)), (one, zero), partial(zero, quota, Nat.add(one, 0n), 0n, fits),
      Equal.trans(Nat & Nat,
        (Nat.add(one, 0n), Nat.add(zero, 0n)), (one, Nat.add(zero, 0n)), (one, zero),
        Equal.cong(Nat, Nat & Nat, q => (q, Nat.add(zero, 0n)), Nat.add(one, 0n), one, N.add_zero(one)),
        Equal.cong(Nat, Nat & Nat, r => (one, r), Nat.add(zero, 0n), zero, N.add_zero(zero)))))

def zero_link(+zero: Nat, +one: Nat, fits: {Nat.is_le(zero, 16777215n) == True{} : Bool}) ->
  {Nat.mod(P.join_links(P.radix(), zero, one), P.radix()) == zero : Nat}:
  Equal.cong(Nat & Nat, Nat, Nat.mod.go, Nat.divmod(P.join_links(P.radix(), zero, one), P.radix()), (one, zero),
    Laws.codec_packed_links_exact(16777215n, zero, one, fits))

def one_link(+zero: Nat, +one: Nat, fits: {Nat.is_le(zero, 16777215n) == True{} : Bool}) ->
  {Nat.div(P.join_links(P.radix(), zero, one), P.radix()) == one : Nat}:
  Equal.cong(Nat & Nat, Nat, Nat.div.go, Nat.divmod(P.join_links(P.radix(), zero, one), P.radix()), (one, zero),
    Laws.codec_packed_links_exact(16777215n, zero, one, fits))

def Laws.codec_packed_rank_edge_exact(n, bit, tail, offset, array, zero_count, zero, one, next, fits):
  match bit:
    case False{}:
      %zero_link(zero, one, fits) :
        {next(Nat.mod(P.join_links(P.radix(), zero, one), P.radix()), offset, array, tail) ==
          next(_, offset, array, tail) : Array<P.Slot> & Maybe<&2, Nat>}
      {==}
    case True{}:
      %one_link(zero, one, fits) :
        {next(Nat.div(P.join_links(P.radix(), zero, one), P.radix()), Nat.add(offset, zero_count), array, tail) ==
          next(_, Nat.add(offset, zero_count), array, tail) : Array<P.Slot> & Maybe<&2, Nat>}
      {==}

def Laws.codec_packed_select_edge_exact(n, route, array, zero, one, next, fits):
  match route:
    case C.GoZero{+id}:
      %zero_link(zero, one, fits) :
        {P.prepend_result(n, False{}, next(Nat.mod(P.join_links(P.radix(), zero, one), P.radix()), id, array)) ==
          P.prepend_result(n, False{}, next(_, id, array)) : Array<P.Slot> & Maybe<&2, Word(1n+n)>}
      {==}
    case C.GoOne{+id}:
      %one_link(zero, one, fits) :
        {P.prepend_result(n, True{}, next(Nat.div(P.join_links(P.radix(), zero, one), P.radix()), id, array)) ==
          P.prepend_result(n, True{}, next(_, id, array)) : Array<P.Slot> & Maybe<&2, Word(1n+n)>}
      {==}

def add_left(+left: Nat, +a: Nat, +b: Nat, bound: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(left, a), Nat.add(left, b)) == True{} : Bool}:
  match left:
    case 0n: bound
    case 1n+k: add_left(k, a, b, bound)

def add_right(+a: Nat, +b: Nat, +right: Nat, bound: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a, right), Nat.add(b, right)) == True{} : Bool}:
  %N.add_comm(right, a) : {Nat.is_le(_, Nat.add(b, right)) == True{} : Bool}
  %N.add_comm(right, b) : {Nat.is_le(Nat.add(right, a), _) == True{} : Bool}
  add_left(right, a, b, bound)

def mul_right(+a: Nat, +b: Nat, +right: Nat, bound: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(a, right), Nat.mul(b, right)) == True{} : Bool}:
  match a b:
    case 0n _: N.zero_le(Nat.mul(b, right))
    case 1n+k 0n: Empty.absurd({Nat.is_le(Nat.mul(1n+k, right), 0n) == True{} : Bool}, N.false_true(bound))
    case 1n+k 1n+j: add_left(right, Nat.mul(k, right), Nat.mul(j, right), mul_right(k, j, right, bound))

def Laws.codec_packed_links_bound(quota, zero, one, z_fit, o_fit):
  +base = {1n+quota : Nat}
  +hi = Nat.mul(one, base)
  +max_hi = Nat.mul(quota, base)
  N.le_trans(Nat.add(hi, zero), Nat.add(max_hi, zero), Nat.add(max_hi, quota),
    add_right(hi, max_hi, zero, mul_right(one, quota, base, o_fit)), add_left(max_hi, zero, quota, z_fit))
