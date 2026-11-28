import Base
import ../Tetris/CodecZero.bend as Zero
import ./Arithmetic.bend as N
import ./CodecPacked.bend as P
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecWide.bend as Codec
import ./CodecWideLaws.bend as Laws
import ../Tetris/CodecWideCount.bend as W

def join(base: Nat, quotient: Nat, remainder: Nat) -> Nat:
  Nat.add(Nat.mul(quotient, base), remainder)

def collapse(base: Nat, pair: Nat & Nat) -> Nat:
  (quotient, remainder) = pair
  join(base, quotient, remainder)

def shift_unit(+prefix: Nat, +tail: Nat, +rest: Nat) ->
  {Nat.add(Nat.add(prefix, 1n+tail), rest) == Nat.add(Nat.add(prefix, tail), 1n+rest) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(prefix, 1n+tail), rest), Nat.add(prefix, Nat.add(1n+tail, rest)),
    N.add_assoc(prefix, 1n+tail, rest)) : {_ == Nat.add(Nat.add(prefix, tail), 1n+rest) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(prefix, tail), 1n+rest), Nat.add(prefix, Nat.add(tail, 1n+rest)),
    N.add_assoc(prefix, tail, 1n+rest)) : {Nat.add(prefix, 1n+Nat.add(tail, rest)) == _ : Nat}
  %Equal.sym(Nat, Nat.add(tail, 1n+rest), 1n+Nat.add(tail, rest), N.add_succ(tail, rest)) :
    {Nat.add(prefix, 1n+Nat.add(tail, rest)) == Nat.add(prefix, _) : Nat}
  {==}

def wrapped(+quota: Nat, +q: Nat, +r: Nat, +rest: Nat, bound: {r == quota : Nat}) ->
  {Nat.add(join(1n+quota, 1n+q, 0n), rest) == Nat.add(join(1n+quota, q, r), 1n+rest) : Nat}:
  +base = {1n+quota : Nat}
  +part = Nat.mul(q, base)
  %Equal.sym(Nat, r, quota, bound) : {Nat.add(join(base, 1n+q, 0n), rest) == Nat.add(Nat.add(part, _), 1n+rest) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(base, part), 0n), Nat.add(base, part), N.add_zero(Nat.add(base, part))) :
    {Nat.add(_, rest) == Nat.add(Nat.add(part, quota), 1n+rest) : Nat}
  %N.add_comm(part, base) : {Nat.add(_, rest) == Nat.add(Nat.add(part, quota), 1n+rest) : Nat}
  shift_unit(part, quota, rest)

def walk(+n: Nat, +room: Nat, +q: Nat, +r: Nat, +quota: Nat, +invariant: {Nat.add(room, r) == quota : Nat}) ->
  {collapse(1n+quota, Nat.divmod.go(n, room, q, r)) == Nat.add(join(1n+quota, q, r), n) : Nat}:
  match n room:
    case 0n _:
      +saved = join(1n+quota, q, r)
      Equal.sym(Nat, Nat.add(saved, 0n), saved, N.add_zero(saved))
    case 1n+k 0n:
      +base = {1n+quota : Nat}
      +reached = Nat.add(join(base, 1n+q, 0n), k)
      Equal.trans(Nat, collapse(base, Nat.divmod.go(k, r, 1n+q, 0n)), reached, Nat.add(join(base, q, r), 1n+k),
        walk(k, r, 1n+q, 0n, quota, Equal.trans(Nat, Nat.add(r, 0n), r, quota, N.add_zero(r), invariant)),
        wrapped(quota, q, r, k, invariant))
    case 1n+k 1n+room:
      +base = {1n+quota : Nat}
      +reached = Nat.add(join(base, q, 1n+r), k)
      Equal.trans(Nat, collapse(base, Nat.divmod.go(k, room, q, 1n+r)), reached, Nat.add(join(base, q, r), 1n+k),
        walk(k, room, q, 1n+r, quota,
          Equal.trans(Nat, Nat.add(room, 1n+r), 1n+Nat.add(room, r), quota, N.add_succ(room, r), invariant)),
        shift_unit(Nat.mul(q, base), r, k))

def division_exact(+quota: Nat, +value: Nat) ->
  {collapse(1n+quota, Nat.divmod(value, 1n+quota)) == value : Nat}:
  walk(value, quota, 0n, 0n, quota, N.add_zero(quota))

def regroup(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))),
    N.add_assoc(a, b, Nat.add(c, d))) : {_ == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, Nat.add(c, Nat.add(b, d))),
    N.add_assoc(a, c, Nat.add(b, d))) : {Nat.add(a, Nat.add(b, Nat.add(c, d))) == _ : Nat}
  %N.add_swap(b, c, d) : {Nat.add(a, Nat.add(b, Nat.add(c, d))) == Nat.add(a, _) : Nat}
  {==}

def mul_left_sum(+a: Nat, +b: Nat, +value: Nat) ->
  {Nat.mul(Nat.add(a, b), value) == Nat.add(Nat.mul(a, value), Nat.mul(b, value)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+k:
      +left = Nat.mul(k, value)
      +right = Nat.mul(b, value)
      %Equal.sym(Nat, Nat.add(Nat.add(value, left), right), Nat.add(value, Nat.add(left, right)), N.add_assoc(value, left, right)) :
        {Nat.add(value, Nat.mul(Nat.add(k, b), value)) == _ : Nat}
      Equal.cong(Nat, Nat, t => Nat.add(value, t), Nat.mul(Nat.add(k, b), value), Nat.add(left, right),
        mul_left_sum(k, b, value))

def mul_right_sum(+factor: Nat, +a: Nat, +b: Nat) ->
  {Nat.mul(factor, Nat.add(a, b)) == Nat.add(Nat.mul(factor, a), Nat.mul(factor, b)) : Nat}:
  match factor:
    case 0n: {==}
    case 1n+k:
      +left = Nat.mul(k, a)
      +right = Nat.mul(k, b)
      %Equal.sym(Nat, Nat.add(Nat.add(a, left), Nat.add(b, right)), Nat.add(Nat.add(a, b), Nat.add(left, right)),
        regroup(a, left, b, right)) : {Nat.add(Nat.add(a, b), Nat.mul(k, Nat.add(a, b))) == _ : Nat}
      Equal.cong(Nat, Nat, t => Nat.add(Nat.add(a, b), t), Nat.mul(k, Nat.add(a, b)), Nat.add(left, right),
        mul_right_sum(k, a, b))

def mul_assoc(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.mul(Nat.mul(a, b), c) == Nat.mul(a, Nat.mul(b, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+k:
      +outer = Nat.mul(b, c)
      +inner = Nat.mul(k, b)
      +left = Nat.mul(Nat.add(b, inner), c)
      +middle = Nat.add(outer, Nat.mul(inner, c))
      Equal.trans(Nat, left, middle, Nat.add(outer, Nat.mul(k, outer)), mul_left_sum(b, inner, c),
        Equal.cong(Nat, Nat, p => Nat.add(outer, p), Nat.mul(inner, c), Nat.mul(k, outer), mul_assoc(k, b, c)))

def carry_exact(+base: Nat, +high: Nat, pair: Nat & Nat) ->
  {W.value_at(base, W.carry(high, pair)) == Nat.add(Nat.mul(high, base), collapse(base, pair)) : Nat}:
  (+q, +r) = pair
  +hp = Nat.mul(high, base)
  +qp = Nat.mul(q, base)
  Equal.trans(Nat, Nat.add(Nat.mul(Nat.add(high, q), base), r), Nat.add(Nat.add(hp, qp), r),
    Nat.add(hp, Nat.add(qp, r)),
    Equal.cong(Nat, Nat, x => Nat.add(x, r), Nat.mul(Nat.add(high, q), base), Nat.add(hp, qp), mul_left_sum(high, q, base)),
    N.add_assoc(hp, qp, r))

def Laws.codec_wide_normalize_exact(quota, high, low):
  +base = {1n+quota : Nat}
  +folded = collapse(base, Nat.divmod(low, base))
  Equal.trans(Nat, W.value_at(base, W.normalized_at(base, high, low)), Nat.add(Nat.mul(high, base), folded), join(base, high, low),
    carry_exact(base, high, Nat.divmod(low, base)),
    Equal.cong(Nat, Nat, tail => Nat.add(Nat.mul(high, base), tail), folded, low, division_exact(quota, low)))

def Laws.codec_wide_add_exact(quota, a, b):
  W.Count{+ah, +al} = a
  W.Count{+bh, +bl} = b
  +base = {1n+quota : Nat}
  +hi = Nat.add(ah, bh)
  +lo = Nat.add(al, bl)
  +ap = Nat.mul(ah, base)
  +bp = Nat.mul(bh, base)
  Equal.trans(Nat, W.value_at(base, W.normalized_at(base, hi, lo)), join(base, hi, lo),
    Nat.add(Nat.add(ap, al), Nat.add(bp, bl)), Laws.codec_wide_normalize_exact(quota, hi, lo),
    Equal.trans(Nat, join(base, hi, lo), Nat.add(Nat.add(ap, bp), lo), Nat.add(Nat.add(ap, al), Nat.add(bp, bl)),
      Equal.cong(Nat, Nat, part => Nat.add(part, lo), Nat.mul(hi, base), Nat.add(ap, bp), mul_left_sum(ah, bh, base)),
      regroup(ap, bp, al, bl)))

def Laws.codec_wide_scale_exact(quota, factor, value):
  W.Count{+high, +low} = value
  +base = {1n+quota : Nat}
  +hi = Nat.mul(factor, high)
  +lo = Nat.mul(factor, low)
  +hp = Nat.mul(high, base)
  Equal.trans(Nat, W.value_at(base, W.normalized_at(base, hi, lo)), join(base, hi, lo),
    Nat.mul(factor, Nat.add(hp, low)), Laws.codec_wide_normalize_exact(quota, hi, lo),
    Equal.trans(Nat, join(base, hi, lo), Nat.add(Nat.mul(factor, hp), lo), Nat.mul(factor, Nat.add(hp, low)),
      Equal.cong(Nat, Nat, part => Nat.add(part, lo), Nat.mul(hi, base), Nat.mul(factor, hp), mul_assoc(factor, high, base)),
      Equal.sym(Nat, Nat.mul(factor, Nat.add(hp, low)), Nat.add(Nat.mul(factor, hp), lo), mul_right_sum(factor, hp, low))))

def not_less(+a: Nat, +b: Nat, order: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.is_lt(a, b) == False{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: Equal.sym(Bool, False{}, True{}, order)
    case 1n+p 0n: {==}
    case 1n+p 1n+q: not_less(p, q, order)

def sub_restore(+a: Nat, +b: Nat, order: {Nat.is_le(b, a) == True{} : Bool}) ->
  {Nat.add(Nat.sub(a, b), b) == a : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+q: Empty.absurd({Nat.add(0n, 1n+q) == 0n : Nat}, N.false_true(order))
    case 1n+p 0n: N.add_zero(1n+p)
    case 1n+p 1n+q:
      +part = Nat.sub(p, q)
      Equal.trans(Nat, Nat.add(part, 1n+q), 1n+Nat.add(part, q), 1n+p, N.add_succ(part, q),
        Equal.cong(Nat, Nat, n => 1n+n, Nat.add(part, q), p, sub_restore(p, q, order)))

def value_sum(+base: Nat, +ah: Nat, +al: Nat, +bh: Nat, +bl: Nat) ->
  {Nat.add(join(base, ah, al), join(base, bh, bl)) ==
    join(base, Nat.add(ah, bh), Nat.add(al, bl)) : Nat}:
  +ap = Nat.mul(ah, base)
  +bp = Nat.mul(bh, base)
  +lo = Nat.add(al, bl)
  Equal.trans(Nat, Nat.add(Nat.add(ap, al), Nat.add(bp, bl)), Nat.add(Nat.add(ap, bp), lo),
    join(base, Nat.add(ah, bh), lo), regroup(ap, al, bp, bl),
    Equal.cong(Nat, Nat, v => Nat.add(v, lo), Nat.add(ap, bp), Nat.mul(Nat.add(ah, bh), base),
      Equal.sym(Nat, Nat.mul(Nat.add(ah, bh), base), Nat.add(ap, bp), mul_left_sum(ah, bh, base))))

def join_congr(+base: Nat, +a: Nat, +b: Nat, +c: Nat, +d: Nat, hi: {a == b : Nat}, lo: {c == d : Nat}) ->
  {join(base, a, c) == join(base, b, d) : Nat}:
  %hi : {join(base, a, c) == join(base, _, d) : Nat}
  %lo : {join(base, a, c) == join(base, a, _) : Nat}
  {==}

def plain_restore(+base: Nat, +high: Nat, +low: Nat, +other_high: Nat, +other_low: Nat,
  high_fits: {Nat.is_le(other_high, high) == True{} : Bool},
  low_fits: {Nat.is_le(other_low, low) == True{} : Bool}) ->
  {Nat.add(join(base, Nat.sub(high, other_high), Nat.sub(low, other_low)), join(base, other_high, other_low)) ==
    join(base, high, low) : Nat}:
  +h = Nat.sub(high, other_high)
  +l = Nat.sub(low, other_low)
  Equal.trans(Nat, Nat.add(join(base, h, l), join(base, other_high, other_low)),
    join(base, Nat.add(h, other_high), Nat.add(l, other_low)), join(base, high, low),
    value_sum(base, h, l, other_high, other_low),
    join_congr(base, Nat.add(h, other_high), high, Nat.add(l, other_low), low,
      sub_restore(high, other_high, high_fits), sub_restore(low, other_low, low_fits)))

def Laws.codec_wide_difference_plain(quota, high, low, other_high, other_low, high_fits, low_fits):
  +base = {1n+quota : Nat}
  +remaining_hi = Nat.sub(high, other_high)
  +borrow = Nat.is_lt(low, other_low)
  %Equal.sym(Bool, borrow, False{}, not_less(low, other_low, low_fits)) :
    {Nat.add(W.value_at(base, W.subtract_limbs_at(base, remaining_hi, low, other_low, _)), join(base, other_high, other_low)) ==
      join(base, high, low) : Nat}
  plain_restore(base, high, low, other_high, other_low, high_fits, low_fits)

def le_append(+left: Nat, extra: Nat) -> {Nat.is_le(left, Nat.add(left, extra)) == True{} : Bool}:
  match left:
    case 0n: N.zero_le(extra)
    case 1n+k: le_append(k, extra)

def high_restored(+high: Nat, +other: Nat, +fits: {Nat.is_le(1n+other, high) == True{} : Bool}) ->
  {1n+Nat.add(Nat.sub(Nat.sub(high, other), 1n), other) == high : Nat}:
  +left = Nat.sub(high, other)
  +part = Nat.sub(left, 1n)
  +nonzero = N.le_sub(other, high, 1n, fits)
  Equal.trans(Nat, Nat.add(Nat.add(1n, part), other), Nat.add(left, other), high,
    Equal.cong(Nat, Nat, h => Nat.add(h, other), Nat.add(1n, part), left,
      Equal.trans(Nat, Nat.add(1n, part), Nat.add(part, 1n), left, N.add_comm(1n, part),
        sub_restore(left, 1n, nonzero))),
    sub_restore(high, other, N.le_trans(other, 1n+other, high, N.le_step(other, other, N.le_refl(other)), fits)))

def move_digit(+base: Nat, +high: Nat, +low: Nat) ->
  {join(base, high, Nat.add(base, low)) == join(base, 1n+high, low) : Nat}:
  +part = Nat.mul(high, base)
  Equal.trans(Nat, Nat.add(part, Nat.add(base, low)), Nat.add(Nat.add(part, base), low), Nat.add(Nat.add(base, part), low),
    Equal.sym(Nat, Nat.add(Nat.add(part, base), low), Nat.add(part, Nat.add(base, low)), N.add_assoc(part, base, low)),
    Equal.cong(Nat, Nat, p => Nat.add(p, low), Nat.add(part, base), Nat.add(base, part), N.add_comm(part, base)))

def borrow_restore(+quota: Nat, +high: Nat, +low: Nat, +other_high: Nat, +other_low: Nat,
  high_fits: {Nat.is_le(1n+other_high, high) == True{} : Bool},
  low_fits: {Nat.is_le(other_low, quota) == True{} : Bool}) ->
  {Nat.add(join(1n+quota, Nat.sub(Nat.sub(high, other_high), 1n), Nat.sub(Nat.add(1n+quota, low), other_low)),
    join(1n+quota, other_high, other_low)) == join(1n+quota, high, low) : Nat}:
  +base = {1n+quota : Nat}
  +h = Nat.sub(Nat.sub(high, other_high), 1n)
  +expanded = Nat.add(base, low)
  +l = Nat.sub(expanded, other_low)
  +combined = Nat.add(h, other_high)
  +space = N.le_trans(other_low, quota, expanded, low_fits, N.le_step(quota, Nat.add(quota, low), le_append(quota, low)))
  Equal.trans(Nat, Nat.add(join(base, h, l), join(base, other_high, other_low)),
    join(base, combined, Nat.add(l, other_low)), join(base, high, low),
    value_sum(base, h, l, other_high, other_low),
    Equal.trans(Nat, join(base, combined, Nat.add(l, other_low)), join(base, combined, expanded), join(base, high, low),
      Equal.cong(Nat, Nat, tail => join(base, combined, tail), Nat.add(l, other_low), expanded,
        sub_restore(expanded, other_low, space)),
      Equal.trans(Nat, join(base, combined, expanded), join(base, 1n+combined, low), join(base, high, low),
        move_digit(base, combined, low),
        Equal.cong(Nat, Nat, lead => join(base, lead, low), 1n+combined, high, high_restored(high, other_high, high_fits)))))

def Laws.codec_wide_difference_borrow(quota, high, low, other_high, other_low, high_fits, low_needs_borrow, low_canonical):
  +base = {1n+quota : Nat}
  +remaining_hi = Nat.sub(high, other_high)
  +borrow = Nat.is_lt(low, other_low)
  %Equal.sym(Bool, borrow, True{}, low_needs_borrow) :
    {Nat.add(W.value_at(base, W.subtract_limbs_at(base, remaining_hi, low, other_low, _)), join(base, other_high, other_low)) ==
      join(base, high, low) : Nat}
  borrow_restore(quota, high, low, other_high, other_low, high_fits, low_canonical)

def Laws.codec_wide_compile_geometry(columns, playable, rows, geometry):
  +key = {Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, 0n} : Catalog.Key}
  %Equal.sym(Bool, Catalog.valid(key), True{}, geometry) :
    {Laws.compiled(key, Codec.compile_valid(columns, rows, playable, 0n, Bool.and(_, Nat.is_eq(0n, 0n)))) == True{} : Bool}
  {==}

def mul_fixed(+factor: Nat, +a: Nat, +b: Nat, +fit: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(factor, a), Nat.mul(factor, b)) == True{} : Bool}:
  match factor:
    case 0n: {==}
    case 1n+k:
      +sa = Nat.mul(k, a)
      +sb = Nat.mul(k, b)
      N.le_trans(Nat.add(a, sa), Nat.add(b, sa), Nat.add(b, sb),
        P.add_right(a, b, sa, fit), P.add_left(b, sa, sb, mul_fixed(k, a, b, fit)))

def pow_base(+n: Nat, +a: Nat, +b: Nat, +fit: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(Nat.pow(a, n), Nat.pow(b, n)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k:
      +lo = Nat.pow(a, k)
      +hi = Nat.pow(b, k)
      N.le_trans(Nat.mul(a, lo), Nat.mul(b, lo), Nat.mul(b, hi),
        P.mul_right(a, b, lo, fit), mul_fixed(b, lo, hi, pow_base(k, a, b, fit)))

def exponent_step(+base: Nat, +power: Nat, positive: {Nat.is_le(1n, base) == True{} : Bool}) ->
  {Nat.is_le(Nat.pow(base, power), Nat.pow(base, 1n+power)) == True{} : Bool}:
  +here = Nat.pow(base, power)
  N.le_left(Nat.add(here, 0n), here, Nat.mul(base, here), N.add_zero(here), P.mul_right(1n, base, here, positive))

def pow_exponent(+a: Nat, +b: Nat, +base: Nat, +fit: {Nat.is_le(a, b) == True{} : Bool},
  +positive: {Nat.is_le(1n, base) == True{} : Bool}) ->
  {Nat.is_le(Nat.pow(base, a), Nat.pow(base, b)) == True{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k:
      N.le_trans(1n, Nat.pow(base, k), Nat.pow(base, 1n+k), pow_exponent(0n, k, base, N.zero_le(k), positive),
        exponent_step(base, k, positive))
    case 1n+k 0n:
      Empty.absurd({Nat.is_le(Nat.pow(base, 1n+k), 1n) == True{} : Bool}, N.false_true(fit))
    case 1n+k 1n+j:
      mul_fixed(base, Nat.pow(base, k), Nat.pow(base, j), pow_exponent(k, j, base, fit, positive))

def Laws.codec_wide_height_vectors_bound(columns, rows, width, height):
  +bound = N.le_trans(1n+rows, 29n, 32n, height, {==})
  N.le_trans(Nat.pow(1n+rows, columns), Nat.pow(32n, columns), Nat.pow(32n, 14n),
    pow_base(columns, 1n+rows, 32n, bound), pow_exponent(columns, 14n, 32n, width, {==}))

def le_right_term(+left: Nat, +right: Nat) -> {Nat.is_le(right, Nat.add(left, right)) == True{} : Bool}:
  match left:
    case 0n: N.le_refl(right)
    case 1n+k: N.le_step(right, Nat.add(k, right), le_right_term(k, right))

def remainder_room(+room: Nat, +used: Nat, +quota: Nat, relation: {Nat.add(room, used) == quota : Nat}) ->
  {Nat.is_le(used, quota) == True{} : Bool}:
  %relation : {Nat.is_le(used, _) == True{} : Bool}
  le_right_term(room, used)

def low_bound(+n: Nat, +room: Nat, +done: Nat, +used: Nat, +quota: Nat, invariant: {Nat.add(room, used) == quota : Nat}) ->
  {Nat.is_le(Nat.mod.go(Nat.divmod.go(n, room, done, used)), quota) == True{} : Bool}:
  match n room:
    case 0n _: remainder_room(room, used, quota, invariant)
    case 1n+k 0n:
      low_bound(k, used, 1n+done, 0n, quota, Equal.trans(Nat, Nat.add(used, 0n), used, quota, N.add_zero(used), invariant))
    case 1n+k 1n+q:
      low_bound(k, q, done, 1n+used, quota,
        Equal.trans(Nat, Nat.add(q, 1n+used), 1n+Nat.add(q, used), quota, N.add_succ(q, used), invariant))

def carry_low(base: Nat, pair: Nat & Nat) ->
  {Laws.low_limb(W.carry(base, pair)) == Nat.mod.go(pair) : Nat}:
  (q, r) = pair
  {==}

def Laws.codec_wide_normalize_low_canonical(quota, high, value):
  +base = {1n+quota : Nat}
  %Equal.sym(Nat, Laws.low_limb(W.normalized_at(base, high, value)), Nat.mod(value, base),
    carry_low(high, Nat.divmod(value, base))) : {Nat.is_le(_, quota) == True{} : Bool}
  low_bound(value, quota, 0n, 0n, quota, N.add_zero(quota))

def Laws.codec_wide_from_native_exact(quota, number):
  Laws.codec_wide_normalize_exact(quota, 0n, number)

def Laws.codec_wide_to_native_exact(quota, high, low, high_ok, low_ok):
  +base = {1n+quota : Nat}
  +value = W.value_at(base, W.Count{high, low})
  %Equal.sym(Bool, Nat.is_lt(high, 256n), True{}, high_ok) :
    {W.narrow_if(base, high, low, Bool.and(_, Nat.is_lt(low, base))) == Some{value} : Maybe<&2, Nat>}
  %Equal.sym(Bool, Nat.is_lt(low, base), True{}, low_ok) :
    {W.narrow_if(base, high, low, Bool.and(True{}, _)) == Some{value} : Maybe<&2, Nat>}
  {==}
