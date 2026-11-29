import Base
import ../Examples/RunCodecRowSweepWide.bend as Native
import ./Arithmetic.bend as N
import ./CodecWide.bend as Wide
import ./CodecConvolution.bend as Conv
import ./CodecDigitsLaws.bend as Laws
import ../Tetris/CodecDigits.bend as Digits

def single_value(+base: Nat, +low: Nat) -> {Laws.value(base, Digits.single(low)) == low : Nat}:
  match low:
    case 0n: {==}
    case 1n+k: {==}

def digit_value(+base: Nat, +low: Nat, +upper: Digits.Number) ->
  {Laws.value(base, Digits.digit(low, upper)) == Wide.join(base, Laws.value(base, upper), low) : Nat}:
  match low upper:
    case 0n Digits.NumberZero{}: {==}
    case 0n Digits.NumberDigit{lower, top}: {==}
    case 1n+k _: {==}

def join_exact(+base: Nat, +above: Nat, +carry: Nat, +low: Nat, +top: Digits.Number,
  exact: {Laws.value(base, top) == Nat.add(above, carry) : Nat}) ->
  {Laws.value(base, Digits.digit(low, top)) ==
    Nat.add(Nat.mul(above, base), Wide.join(base, carry, low)) : Nat}:
  +head = Nat.mul(above, base)
  +tail = Nat.mul(carry, base)
  +u = Laws.value(base, top)
  +sum = Nat.add(above, carry)
  +produce = Wide.join(base, u, low)
  +replaced = Wide.join(base, sum, low)
  Equal.trans(Nat, Laws.value(base, Digits.digit(low, top)), produce, Nat.add(head, Nat.add(tail, low)),
    digit_value(base, low, top),
    Equal.trans(Nat, produce, replaced, Nat.add(head, Nat.add(tail, low)),
      Equal.cong(Nat, Nat, upper => Wide.join(base, upper, low), u, sum, exact),
      Equal.trans(Nat, replaced, Nat.add(Nat.add(head, tail), low), Nat.add(head, Nat.add(tail, low)),
        Equal.cong(Nat, Nat, x => Nat.add(x, low), Nat.mul(sum, base), Nat.add(head, tail), Wide.mul_left_sum(above, carry, base)),
        N.add_assoc(head, tail, low))))

def link_parts(+base: Nat, +above: Nat, parts: Nat & Nat, next: Nat -> Digits.Number,
  exact: @+carry: Nat -> {Laws.value(base, next(carry)) == Nat.add(above, carry) : Nat}) ->
  {Laws.value(base, Digits.link(parts, next)) ==
    Nat.add(Nat.mul(above, base), Wide.collapse(base, parts)) : Nat}:
  (+carry, low) = parts
  join_exact(base, above, carry, low, next(carry), exact(carry))

def link_exact(+quota: Nat, +limb: Nat, +above: Nat, next: Nat -> Digits.Number,
  exact: @+carry: Nat -> {Laws.value(1n+quota, next(carry)) == Nat.add(above, carry) : Nat}) ->
  {Laws.value(1n+quota, Digits.link(Nat.divmod(limb, 1n+quota), next)) == Nat.add(Nat.mul(above, 1n+quota), limb) : Nat}:
  +base = {1n+quota : Nat}
  %Wide.division_exact(quota, limb) :
    {Laws.value(base, Digits.link(Nat.divmod(limb, base), next)) == Nat.add(Nat.mul(above, base), _) : Nat}
  link_parts(base, above, Nat.divmod(limb, base), next, exact)

def reorder_add(+base: Nat, +a: Nat, +b: Nat, +x: Nat, +y: Nat, +carry: Nat) ->
  {Nat.add(Nat.mul(Nat.add(a, b), base), Nat.add(Nat.add(x, y), carry)) ==
    Nat.add(Nat.add(Wide.join(base, a, x), Wide.join(base, b, y)), carry) : Nat}:
  +left = Nat.mul(a, base)
  +right = Nat.mul(b, base)
  +lo = Nat.add(x, y)
  +hi = Nat.add(left, right)
  +want = Nat.add(Nat.add(left, x), Nat.add(right, y))
  +combined = Nat.mul(Nat.add(a, b), base)
  Equal.trans(Nat, Nat.add(combined, Nat.add(lo, carry)), Nat.add(hi, Nat.add(lo, carry)), Nat.add(want, carry),
    Equal.cong(Nat, Nat, v => Nat.add(v, Nat.add(lo, carry)), combined, hi, Wide.mul_left_sum(a, b, base)),
    Equal.trans(Nat, Nat.add(hi, Nat.add(lo, carry)), Nat.add(Nat.add(hi, lo), carry), Nat.add(want, carry),
      Equal.sym(Nat, Nat.add(Nat.add(hi, lo), carry), Nat.add(hi, Nat.add(lo, carry)), N.add_assoc(hi, lo, carry)),
      Equal.cong(Nat, Nat, v => Nat.add(v, carry), Nat.add(hi, lo), want, N.regroup(left, right, x, y))))

def add_exact(+quota: Nat, +left: Digits.Number, +right: Digits.Number, +carry: Nat) ->
  {Laws.value(1n+quota, Digits.add_carry(1n+quota, left, right, carry)) ==
    Nat.add(Nat.add(Laws.value(1n+quota, left), Laws.value(1n+quota, right)), carry) : Nat}:
  match left right:
    case Digits.NumberZero{} Digits.NumberZero{}: single_value(1n+quota, carry)
    case Digits.NumberZero{} Digits.NumberDigit{+low, +upper}:
      +base = {1n+quota : Nat}
      +top = Laws.value(base, upper)
      +limb = Nat.add(low, carry)
      +weight = Nat.mul(top, base)
      go : Nat -> Digits.Number = c => Digits.add_carry(base, Digits.NumberZero{}, upper, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(weight, limb),
        Nat.add(Nat.add(weight, low), carry),
        link_exact(quota, limb, top, go, +c => add_exact(quota, Digits.NumberZero{}, upper, c)),
        Equal.sym(Nat, Nat.add(Nat.add(weight, low), carry), Nat.add(weight, limb), N.add_assoc(weight, low, carry)))
    case Digits.NumberDigit{+low, +upper} Digits.NumberZero{}:
      +base = {1n+quota : Nat}
      +top = Laws.value(base, upper)
      +both = Nat.add(top, 0n)
      +weight = Nat.mul(both, base)
      +limb = Nat.add(low, carry)
      go : Nat -> Digits.Number = c => Digits.add_carry(base, upper, Digits.NumberZero{}, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(weight, limb),
        Nat.add(Nat.add(Wide.join(base, top, low), 0n), carry),
        link_exact(quota, limb, both, go, +c => add_exact(quota, upper, Digits.NumberZero{}, c)),
        Equal.trans(Nat, Nat.add(weight, limb), Nat.add(weight, Nat.add(Nat.add(low, 0n), carry)),
          Nat.add(Nat.add(Wide.join(base, top, low), 0n), carry),
          Equal.cong(Nat, Nat, x => Nat.add(weight, Nat.add(x, carry)), low, Nat.add(low, 0n),
            Equal.sym(Nat, Nat.add(low, 0n), low, N.add_zero(low))),
          reorder_add(base, top, 0n, low, 0n, carry)))
    case Digits.NumberDigit{+a, +left} Digits.NumberDigit{+b, +right}:
      +base = {1n+quota : Nat}
      +x = Laws.value(base, left)
      +y = Laws.value(base, right)
      +top = Nat.add(x, y)
      +limb = Nat.add(Nat.add(a, b), carry)
      go : Nat -> Digits.Number = c => Digits.add_carry(base, left, right, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(Nat.mul(top, base), limb),
        Nat.add(Nat.add(Wide.join(base, x, a), Wide.join(base, y, b)), carry),
        link_exact(quota, limb, top, go, +c => add_exact(quota, left, right, c)),
        reorder_add(base, x, y, a, b, carry))

def Laws.codec_digits_add_exact(quota, left, right):
  match left right:
    case Digits.NumberZero{} Digits.NumberZero{}: {==}
    case Digits.NumberZero{} Digits.NumberDigit{low, high}: {==}
    case Digits.NumberDigit{+low, +high} Digits.NumberZero{}:
      +value = Laws.value(1n+quota, Digits.NumberDigit{low, high})
      Equal.sym(Nat, Nat.add(value, 0n), value, N.add_zero(value))
    case Digits.NumberDigit{+x, +a} Digits.NumberDigit{+y, +b}:
      +base = {1n+quota : Nat}
      +left = {Digits.NumberDigit{x, a} : Digits.Number}
      +right = {Digits.NumberDigit{y, b} : Digits.Number}
      +sum = Nat.add(Laws.value(base, left), Laws.value(base, right))
      Equal.trans(Nat, Laws.value(base, Digits.add_at(base, left, right)), Nat.add(sum, 0n), sum,
        add_exact(quota, left, right, 0n), N.add_zero(sum))

def reorder_scale(+base: Nat, +factor: Nat, +top: Nat, +low: Nat, +carry: Nat) ->
  {Nat.add(Nat.mul(Nat.mul(factor, top), base), Nat.add(Nat.mul(factor, low), carry)) ==
    Nat.add(Nat.mul(factor, Wide.join(base, top, low)), carry) : Nat}:
  +a = Nat.mul(Nat.mul(factor, top), base)
  +x = Nat.mul(factor, Nat.mul(top, base))
  +y = Nat.mul(factor, low)
  +want = Nat.mul(factor, Wide.join(base, top, low))
  Equal.trans(Nat, Nat.add(a, Nat.add(y, carry)), Nat.add(x, Nat.add(y, carry)), Nat.add(want, carry),
    Equal.cong(Nat, Nat, t => Nat.add(t, Nat.add(y, carry)), a, x, Wide.mul_assoc(factor, top, base)),
    Equal.trans(Nat, Nat.add(x, Nat.add(y, carry)), Nat.add(Nat.add(x, y), carry), Nat.add(want, carry),
      Equal.sym(Nat, Nat.add(Nat.add(x, y), carry), Nat.add(x, Nat.add(y, carry)), N.add_assoc(x, y, carry)),
      Equal.cong(Nat, Nat, t => Nat.add(t, carry), Nat.add(x, y), want,
        Equal.sym(Nat, want, Nat.add(x, y), Wide.mul_right_sum(factor, Nat.mul(top, base), low)))))

def scale_exact(+quota: Nat, +factor: Nat, +value: Digits.Number, +carry: Nat) ->
  {Laws.value(1n+quota, Digits.scale_carry(1n+quota, factor, value, carry)) ==
    Nat.add(Nat.mul(factor, Laws.value(1n+quota, value)), carry) : Nat}:
  match value:
    case Digits.NumberZero{}:
      %Equal.sym(Nat, Nat.mul(factor, 0n), 0n, Conv.mul_zero(factor)) : {Laws.value(1n+quota, Digits.single(carry)) == Nat.add(_, carry) : Nat}
      single_value(1n+quota, carry)
    case Digits.NumberDigit{+low, +above}:
      +base = {1n+quota : Nat}
      +top = Laws.value(base, above)
      +scaled = Nat.mul(factor, top)
      +limb = Nat.add(Nat.mul(factor, low), carry)
      go : Nat -> Digits.Number = c => Digits.scale_carry(base, factor, above, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(Nat.mul(scaled, base), limb),
        Nat.add(Nat.mul(factor, Wide.join(base, top, low)), carry),
        link_exact(quota, limb, scaled, go, +c => scale_exact(quota, factor, above, c)),
        reorder_scale(base, factor, top, low, carry))

def Laws.codec_digits_scale_exact(quota, factor, number):
  match factor:
    case 0n: {==}
    case 1n:
      +value = Laws.value(1n+quota, number)
      Equal.sym(Nat, Nat.add(value, 0n), value, N.add_zero(value))
    case 2n++k:
      +base = {1n+quota : Nat}
      +scaled = Nat.mul(2n+k, Laws.value(base, number))
      Equal.trans(Nat, Laws.value(base, Digits.scale_at(base, 2n+k, number)), Nat.add(scaled, 0n), scaled,
        scale_exact(quota, 2n+k, number, 0n), N.add_zero(scaled))


def lifted_pair(+base: Nat, parts: Nat & Nat) ->
  {Laws.value(base, Digits.lift_pair(parts)) == Wide.collapse(base, parts) : Nat}:
  (+high, +low) = parts
  +top = Laws.value(base, Digits.single(high))
  Equal.trans(Nat, Laws.value(base, Digits.digit(low, Digits.single(high))), Wide.join(base, top, low), Wide.join(base, high, low),
    digit_value(base, low, Digits.single(high)),
    Equal.cong(Nat, Nat, v => Wide.join(base, v, low), top, high, single_value(base, high)))

def Laws.codec_digits_lift_exact(quota, scalar):
  +base = {1n+quota : Nat}
  Equal.trans(Nat, Laws.value(base, Digits.from_nat_at(base, scalar)), Wide.collapse(base, Nat.divmod(scalar, base)), scalar,
    lifted_pair(base, Nat.divmod(scalar, base)), Wide.division_exact(quota, scalar))
