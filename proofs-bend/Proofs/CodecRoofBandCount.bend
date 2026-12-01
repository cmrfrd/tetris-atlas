import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitsLaws.bend as Numbers
import ./CodecFactorOrder.bend as Factor
import ./CodecRoofBandCountLaws.bend as Laws
import ./CodecRoofCount.bend as CountProofs
import ./CodecWide.bend as Wide

def subtract_partition(+cells: Nat, +holes: Nat) -> {Nat.sub(Nat.add(cells, holes), cells) == holes : Nat}:
  Equal.trans(Nat, Nat.sub(Nat.add(cells, holes), cells), Nat.sub(Nat.add(holes, cells), cells), holes,
    Equal.cong(Nat, Nat, sum => Nat.sub(sum, cells), Nat.add(cells, holes), Nat.add(holes, cells), A.add_comm(cells, holes)),
    A.subtract_added(holes, cells))

def Laws.codec_roof_band_holes_add(upper_area, lower_area, upper_cells, lower_cells, upper, lower):
  +cells = Nat.add(upper_cells, lower_cells)
  +up = Nat.sub(upper_area, upper_cells)
  +down = Nat.sub(lower_area, lower_cells)
  +holes = Nat.add(up, down)
  +part_up = Nat.add(upper_cells, up)
  +part_down = Nat.add(lower_cells, down)
  +parts = Nat.add(part_up, part_down)
  +area = Nat.add(upper_area, lower_area)
  +both = Equal.trans(Nat, parts, Nat.add(upper_area, part_down), area,
    Equal.cong(Nat, Nat, u => Nat.add(u, part_down), part_up, upper_area, A.sub_partition(upper_area, upper_cells, upper)),
    Equal.cong(Nat, Nat, d => Nat.add(upper_area, d), part_down, lower_area, A.sub_partition(lower_area, lower_cells, lower)))
  +combined = Equal.trans(Nat, area, parts, Nat.add(cells, holes), Equal.sym(Nat, parts, area, both),
    CountProofs.paired(upper_cells, up, lower_cells, down))
  Equal.trans(Nat, Nat.sub(area, cells), Nat.sub(Nat.add(cells, holes), cells), holes,
    Equal.cong(Nat, Nat, a => Nat.sub(a, cells), area, Nat.add(cells, holes), combined), subtract_partition(cells, holes))

def cap_debit(+upper: Nat, +lower: Nat, +cap: Nat) ->
  {Bool.and(Nat.is_le(upper, cap), Nat.is_le(lower, Nat.sub(cap, upper))) == Nat.is_le(Nat.add(upper, lower), cap) : Bool}:
  match upper cap:
    case 0n cap:
      Equal.trans(Bool, Bool.and(Nat.is_le(0n, cap), Nat.is_le(lower, Nat.sub(cap, 0n))), Nat.is_le(lower, Nat.sub(cap, 0n)), Nat.is_le(lower, cap),
        Equal.cong(Bool, Bool, fits => Bool.and(fits, Nat.is_le(lower, Nat.sub(cap, 0n))), Nat.is_le(0n, cap), True{}, A.zero_le(cap)),
        Equal.cong(Nat, Bool, limit => Nat.is_le(lower, limit), Nat.sub(cap, 0n), cap, A.sub_zero(cap)))
    case 1n+u 0n: {==}
    case 1n+u 1n+k: cap_debit(u, lower, k)

def conjunction(+a: Bool, +b: Bool, c: Bool) -> {Bool.and(a, Bool.and(b, c)) == Bool.and(Bool.and(a, b), c) : Bool}:
  match a b:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def cutoff_equiv(+area: Nat, +spent: Nat, +left: Nat) ->
  {Nat.is_le(Nat.sub(area, spent), left) == Nat.is_le(Nat.sub(area, left), spent) : Bool}:
  +from = Nat.is_le(Nat.sub(area, spent), left)
  +to = Nat.is_le(Nat.sub(area, left), spent)
  +s = Nat.add(spent, left)
  +t = Nat.add(left, spent)
  Equal.trans(Bool, from, Nat.is_le(area, s), to, CountProofs.sub_budget(area, spent, left),
    Equal.trans(Bool, Nat.is_le(area, s), Nat.is_le(area, t), to,
      Equal.cong(Nat, Bool, n => Nat.is_le(area, n), s, t, A.add_comm(spent, left)),
      Equal.sym(Bool, to, Nat.is_le(area, t), CountProofs.sub_budget(area, left, spent))))

def Laws.codec_roof_band_budget_exact(lower_area, upper_holes, lower_cells, upper_cells, cap, modulus):
  +remaining = Nat.sub(cap, upper_holes)
  +need = Band.required_lower(lower_area, cap, upper_holes)
  +holes = Nat.sub(lower_area, lower_cells)
  +fits = Nat.is_le(upper_holes, cap)
  +enough = Nat.is_le(need, lower_cells)
  +available = Nat.is_le(holes, remaining)
  +total = Nat.is_le(Nat.add(upper_holes, holes), cap)
  +residue = Nat.is_eq(Nat.mod(Nat.add(upper_cells, lower_cells), modulus), 0n)
  Equal.trans(Bool, Laws.split_accept(lower_area, upper_holes, lower_cells, upper_cells, cap, modulus),
    Bool.and(Bool.and(fits, enough), residue), Bool.and(total, residue), conjunction(fits, enough, residue),
    Equal.cong(Bool, Bool, yes => Bool.and(yes, residue), Bool.and(fits, enough), total,
      Equal.trans(Bool, Bool.and(fits, enough), Bool.and(fits, available), total,
        Equal.cong(Bool, Bool, yes => Bool.and(fits, yes), enough, available, cutoff_equiv(lower_area, remaining, lower_cells)),
        cap_debit(upper_holes, holes, cap))))

def weighted_value(+lower: Nat, +upper: Nat, +factor: Nat, +value: Digits.Number) ->
  {Numbers.value(Digits.radix_at(upper, lower), Digits.scale_weight_at(lower, upper, factor, value)) ==
    Nat.mul(factor, Numbers.value(Digits.radix_at(upper, lower), value)) : Nat}:
  +base = Digits.radix_at(upper, lower)
  +quota = Nat.add(lower, Nat.mul(upper, 1n+lower))
  +scaled = Digits.scale_at(base, factor, value)
  Equal.trans(Nat, Numbers.value(base, Digits.scale_weight_at(lower, upper, factor, value)), Numbers.value(base, scaled), Nat.mul(factor, Numbers.value(base, value)),
    Equal.cong(Digits.Number, Nat, n => Numbers.value(base, n), Digits.scale_weight_at(lower, upper, factor, value), scaled,
      Numbers.codec_digits_scale_weight_exact(lower, upper, factor, value)),
    Numbers.codec_digits_scale_exact(quota, factor, value))

def product_terms(+top: Nat, +low: Nat, +right: Nat, +base: Nat) ->
  {Nat.add(Nat.mul(low, right), Nat.mul(Nat.mul(top, right), base)) == Nat.mul(Nat.add(Nat.mul(top, base), low), right) : Nat}:
  +high = Nat.mul(Nat.mul(top, base), right)
  +tail = Nat.mul(low, right)
  +other = Nat.mul(Nat.mul(top, right), base)
  +right_to_left = Equal.trans(Nat, other, Nat.mul(top, Nat.mul(right, base)), high,
    Wide.mul_assoc(top, right, base),
    Equal.trans(Nat, Nat.mul(top, Nat.mul(right, base)), Nat.mul(top, Nat.mul(base, right)), high,
      Equal.cong(Nat, Nat, n => Nat.mul(top, n), Nat.mul(right, base), Nat.mul(base, right), Factor.mul_comm(right, base)),
      Equal.sym(Nat, high, Nat.mul(top, Nat.mul(base, right)), Wide.mul_assoc(top, base, right))))
  Equal.trans(Nat, Nat.add(tail, other), Nat.add(high, tail), Nat.mul(Nat.add(Nat.mul(top, base), low), right),
    Equal.trans(Nat, Nat.add(tail, other), Nat.add(tail, high), Nat.add(high, tail),
      Equal.cong(Nat, Nat, n => Nat.add(tail, n), other, high, right_to_left), A.add_comm(tail, high)),
    Equal.sym(Nat, Nat.mul(Nat.add(Nat.mul(top, base), low), right), Nat.add(high, tail), Wide.mul_left_sum(Nat.mul(top, base), low, right)))

def quotient_value(+lower: Nat, +upper: Nat, +size: Nat, +factor: Nat, +number: Digits.Number, quotient: Nat, +low: Nat,
  next: Nat -> Digits.Number, correct: @+q: Nat -> {Numbers.value(Digits.radix_at(upper, lower), next(q)) ==
    Nat.mul(q, Numbers.value(Digits.radix_at(upper, lower), number)) : Nat},
  expands: {Wide.join(size, quotient, low) == factor : Nat}) ->
  {Numbers.value(Digits.radix_at(upper, lower), Band.scale_chunk_parts(lower, upper, size, quotient, low, number, next)) ==
    Nat.mul(factor, Numbers.value(Digits.radix_at(upper, lower), number)) : Nat}:
  match quotient:
    case 0n:
      +base = Digits.radix_at(upper, lower)
      +value = Numbers.value(base, number)
      Equal.trans(Nat, Numbers.value(base, Digits.scale_weight_at(lower, upper, low, number)), Nat.mul(low, value), Nat.mul(factor, value),
        weighted_value(lower, upper, low, number), Equal.cong(Nat, Nat, n => Nat.mul(n, value), low, factor, expands))
    case 1n++q:
      +quotient : Nat = 1n+q
      +base = Digits.radix_at(upper, lower)
      +quota = Nat.add(lower, Nat.mul(upper, 1n+lower))
      +value = Numbers.value(base, number)
      +high = next(quotient)
      +left = Digits.scale_weight_at(lower, upper, low, number)
      +right = Digits.scale_weight_at(lower, upper, size, high)
      +a = Numbers.value(base, left)
      +b = Numbers.value(base, right)
      +low_mass = Nat.mul(low, value)
      +high_mass = Nat.mul(quotient, value)
      +recovered = Nat.add(Nat.mul(quotient, size), low)
      +want = Nat.mul(factor, value)
      +scale_high = Equal.trans(Nat, b, Nat.mul(size, Numbers.value(base, high)), Nat.mul(high_mass, size),
        weighted_value(lower, upper, size, high), Equal.trans(Nat, Nat.mul(size, Numbers.value(base, high)),
          Nat.mul(size, high_mass), Nat.mul(high_mass, size),
          Equal.cong(Nat, Nat, m => Nat.mul(size, m), Numbers.value(base, high), high_mass, correct(quotient)),
          Factor.mul_comm(size, high_mass)))
      Equal.trans(Nat, Numbers.value(base, Digits.add_at(base, left, right)), Nat.add(a, b), want,
        Numbers.codec_digits_add_exact(quota, left, right),
        Equal.trans(Nat, Nat.add(a, b), Nat.add(low_mass, Nat.mul(high_mass, size)), want,
          Equal.trans(Nat, Nat.add(a, b), Nat.add(low_mass, b), Nat.add(low_mass, Nat.mul(high_mass, size)),
            Equal.cong(Nat, Nat, m => Nat.add(m, b), a, low_mass, weighted_value(lower, upper, low, number)),
            Equal.cong(Nat, Nat, m => Nat.add(low_mass, m), b, Nat.mul(high_mass, size), scale_high)),
          Equal.trans(Nat, Nat.add(low_mass, Nat.mul(high_mass, size)), Nat.mul(recovered, value), want,
            product_terms(quotient, low, value, size), Equal.cong(Nat, Nat, n => Nat.mul(n, value), recovered, factor, expands))))

def chunk_value(+lower: Nat, +upper: Nat, +size: Nat, +factor: Nat, +number: Digits.Number, parts: Nat & Nat,
  next: Nat -> Digits.Number, correct: @+q: Nat -> {Numbers.value(Digits.radix_at(upper, lower), next(q)) ==
    Nat.mul(q, Numbers.value(Digits.radix_at(upper, lower), number)) : Nat},
  expands: {Wide.collapse(size, parts) == factor : Nat}) ->
  {Numbers.value(Digits.radix_at(upper, lower), Band.scale_chunk(lower, upper, size, parts, number, next)) ==
    Nat.mul(factor, Numbers.value(Digits.radix_at(upper, lower), number)) : Nat}:
  (quotient, low) = parts
  quotient_value(lower, upper, size, factor, number, quotient, low, next, correct, expands)

def limb_value(+lower: Nat, +upper: Nat, +chunk_quota: Nat, +chunks: Nat, +factor: Nat, +number: Digits.Number) ->
  {Numbers.value(Digits.radix_at(upper, lower), Band.scale_limb_at(lower, upper, chunk_quota, chunks, factor, number)) ==
    Nat.mul(factor, Numbers.value(Digits.radix_at(upper, lower), number)) : Nat}:
  match chunks:
    case 0n: weighted_value(lower, upper, factor, number)
    case 1n+k:
      chunk_value(lower, upper, 1n+chunk_quota, factor, number, Nat.divmod(factor, 1n+chunk_quota),
        q => Band.scale_limb_at(lower, upper, chunk_quota, k, q, number),
        +q => limb_value(lower, upper, chunk_quota, k, q, number), Wide.division_exact(chunk_quota, factor))

def product_value(+lower: Nat, +upper: Nat, left: Digits.Number, +right: Digits.Number) ->
  {Numbers.value(Digits.radix_at(upper, lower), Band.product_at(lower, upper, left, right)) ==
    Nat.mul(Numbers.value(Digits.radix_at(upper, lower), left), Numbers.value(Digits.radix_at(upper, lower), right)) : Nat}:
  match left:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{+low, +high}:
      +base = Digits.radix_at(upper, lower)
      +quota = Nat.add(lower, Nat.mul(upper, 1n+lower))
      +a = Numbers.value(base, high)
      +b = Numbers.value(base, right)
      +scaled = Band.scale_limb_at(lower, upper, 2047n, 3n, low, right)
      +above = Band.product_at(lower, upper, high, right)
      +shifted = Digits.digit(0n, above)
      %Equal.sym(Nat, Numbers.value(base, Digits.add_at(base, scaled, shifted)), Nat.add(Numbers.value(base, scaled), Numbers.value(base, shifted)),
        Numbers.codec_digits_add_exact(quota, scaled, shifted)) : {_ == Nat.mul(Numbers.value(base, Digits.NumberDigit{low, high}), b) : Nat}
      %Equal.sym(Nat, Numbers.value(base, scaled), Nat.mul(low, b), limb_value(lower, upper, 2047n, 3n, low, right)) :
        {Nat.add(_, Numbers.value(base, shifted)) == Nat.mul(Numbers.value(base, Digits.NumberDigit{low, high}), b) : Nat}
      %Equal.sym(Nat, Numbers.value(base, shifted), Nat.add(Nat.mul(Numbers.value(base, above), base), 0n),
        DigitProofs.digit_value(base, 0n, above)) :
        {Nat.add(Nat.mul(low, b), _) == Nat.mul(Numbers.value(base, Digits.NumberDigit{low, high}), b) : Nat}
      +lifted = Nat.mul(Numbers.value(base, above), base)
      %Equal.sym(Nat, Nat.add(lifted, 0n), lifted, A.add_zero(lifted)) :
        {Nat.add(Nat.mul(low, b), _) == Nat.mul(Numbers.value(base, Digits.NumberDigit{low, high}), b) : Nat}
      %Equal.sym(Nat, Numbers.value(base, above), Nat.mul(a, b), product_value(lower, upper, high, right)) :
        {Nat.add(Nat.mul(low, b), Nat.mul(_, base)) == Nat.mul(Numbers.value(base, Digits.NumberDigit{low, high}), b) : Nat}
      product_terms(a, low, b, base)


def Laws.codec_roof_band_product_exact(lower, upper):
  left => right => product_value(lower, upper, left, right)

def Laws.codec_roof_band_product_fixed_exact():
  Laws.codec_roof_band_product_exact(Digits.lower_quota(), Digits.upper_quota())

def accumulate_value(+lower: Nat,+upper: Nat,prior: Digits.Number,+a: Digits.Number,+b: Digits.Number) ->
  {Numbers.value(Digits.radix_at(upper,lower),Band.accumulate_at(lower,upper,prior,a,b)) ==
    Nat.add(Numbers.value(Digits.radix_at(upper,lower),prior),
      Nat.mul(Numbers.value(Digits.radix_at(upper,lower),a),Numbers.value(Digits.radix_at(upper,lower),b))) : Nat}:
  match prior:
    case Digits.NumberZero{}: product_value(lower,upper,a,b)
    case Digits.NumberDigit{+low,+high}:
      +prior : Digits.Number = Digits.NumberDigit{low,high}
      +base = Digits.radix_at(upper,lower)
      +product = Band.product_at(lower,upper,a,b)
      +before = Numbers.value(base,product)
      +after = Nat.mul(Numbers.value(base,a),Numbers.value(base,b))
      +saved = Numbers.value(base,prior)
      Equal.trans(Nat,Numbers.value(base,Band.accumulate_at(lower,upper,prior,a,b)),Nat.add(saved,before),Nat.add(saved,after),
        Numbers.codec_digits_add_exact(Nat.add(lower,Nat.mul(upper,1n+lower)),prior,product),
        Equal.cong(Nat,Nat,n => Nat.add(saved,n),before,after,product_value(lower,upper,a,b)))

def Laws.codec_roof_band_accumulate_factored_exact(lower,upper):
  prior => a => b => accumulate_value(lower,upper,prior,a,b)

def Laws.codec_roof_band_accumulate_fixed_exact():
  Laws.codec_roof_band_accumulate_factored_exact(Digits.lower_quota(),Digits.upper_quota())

def deposit_value(+lower: Nat,+upper: Nat,pass: Bool,+prior: Digits.Number,+amount: Digits.Number) ->
  {Numbers.value(Digits.radix_at(upper,lower),Count.finish_one_at(pass,lower,upper,amount,prior)) ==
    Nat.add(Numbers.value(Digits.radix_at(upper,lower),prior),
      Bool.pick(Nat,pass,Numbers.value(Digits.radix_at(upper,lower),amount),0n)) : Nat}:
  match pass:
    case False{}:
      +saved = Numbers.value(Digits.radix_at(upper,lower),prior)
      Equal.sym(Nat,Nat.add(saved,0n),saved,A.add_zero(saved))
    case True{}: Numbers.codec_digits_add_exact(Nat.add(lower,Nat.mul(upper,1n+lower)),prior,amount)

def Laws.codec_roof_band_deposit_factored_exact(lower,upper):
  pass => prior => amount => deposit_value(lower,upper,pass,prior,amount)

def Laws.codec_roof_band_deposit_fixed_exact():
  Laws.codec_roof_band_deposit_factored_exact(Digits.lower_quota(),Digits.upper_quota())
