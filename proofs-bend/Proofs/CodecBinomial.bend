import Base
import ./Arithmetic.bend as N
import ./CodecQuery.bend as Q
import ./CodecFactorOrder.bend as Order
import ./CodecWide.bend as Wide
import ./CodecPackedLaws.bend as Packed
import ./CodecBinomialLaws.bend as Laws
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCounting.bend as Count
import ../Tetris/CodecFactors.bend as P

def suffix_pascal(+spare: Nat, +picked: Nat) ->
  {Laws.suffix_weight(1n+spare, 1n+picked) ==
    Nat.add(Laws.suffix_weight(1n+spare, picked), Laws.suffix_weight(spare, 1n+picked)) : Nat}:
  match spare:
    case 0n: {==}
    case 1n++k:
      +a = Laws.choices(picked, 2n+k)
      +b = Laws.choices(1n+picked, 1n+k)
      +x = Laws.suffix_weight(1n+k, 1n+picked)
      +y = Laws.suffix_weight(k, 2n+picked)
      Equal.trans(Nat, Nat.add(Nat.add(a, b), Laws.suffix_weight(1n+k, 2n+picked)),
        Nat.add(Nat.add(a, b), Nat.add(x, y)), Nat.add(Nat.add(a, x), Nat.add(b, y)),
        Equal.cong(Nat, Nat, wt => Nat.add(Nat.add(a, b), wt), Laws.suffix_weight(1n+k, 2n+picked), Nat.add(x, y),
          suffix_pascal(k, 1n+picked)), N.regroup(a, b, x, y))

def total_doubles(+free: Nat) ->
  {Laws.suffix_weight(1n+free, 0n) ==
    Nat.add(Laws.suffix_weight(free, 0n), Laws.suffix_weight(free, 0n)) : Nat}:
  match free:
    case 0n: {==}
    case 1n++k:
      +head = Laws.suffix_weight(1n+k, 0n)
      +tail = Laws.suffix_weight(k, 1n)
      Equal.trans(Nat, 1n+Laws.suffix_weight(1n+k, 1n), 1n+Nat.add(head, tail), Nat.add(head, 1n+tail),
        Equal.cong(Nat, Nat, v => 1n+v, Laws.suffix_weight(1n+k, 1n), Nat.add(head, tail), suffix_pascal(k, 0n)),
        Equal.sym(Nat, Nat.add(head, 1n+tail), 1n+Nat.add(head, tail), N.add_succ(head, tail)))

def Laws.codec_binomial_total_exact(free):
  match free:
    case 0n: {==}
    case 1n++k:
      +sum = Laws.suffix_weight(k, 0n)
      +power = Nat.pow(2n, k)
      +exact = Laws.codec_binomial_total_exact(k)
      Equal.trans(Nat, Laws.suffix_weight(1n+k, 0n), Nat.add(sum, sum), Nat.pow(2n, 1n+k), total_doubles(k),
        Q.sum_exact(sum, sum, power, Nat.add(power, 0n), exact,
          Equal.trans(Nat, sum, power, Nat.add(power, 0n), exact, Equal.sym(Nat, Nat.add(power, 0n), power, N.add_zero(power)))))

def grow_one(+picked: Nat, +spare: Nat) -> {Nat.is_le(Laws.choices(picked, spare), Laws.choices(picked, 1n+spare)) == True{} : Bool}:
  match picked:
    case 0n: {==}
    case 1n++k: Wide.le_right_term(Laws.choices(k, 1n+spare), Laws.choices(1n+k, spare))

def grow_spare(+extra: Nat, +picked: Nat, +spare: Nat) ->
  {Nat.is_le(Laws.choices(picked, spare), Laws.choices(picked, Nat.add(extra, spare))) == True{} : Bool}:
  match extra:
    case 0n: N.le_refl(Laws.choices(picked, spare))
    case 1n++k:
      +middle = Nat.add(k, spare)
      N.le_trans(Laws.choices(picked, spare), Laws.choices(picked, middle), Laws.choices(picked, 1n+middle),
        grow_spare(k, picked, spare), grow_one(picked, middle))

def rebuild_spare(+smaller: Nat, +larger: Nat, fits: {Nat.is_le(smaller, larger) == True{} : Bool}) ->
  {Nat.add(Nat.sub(larger, smaller), smaller) == larger : Nat}:
  match smaller larger:
    case 0n 0n: {==}
    case 0n 1n+k: N.add_zero(1n+k)
    case 1n+k 0n: Empty.absurd({Nat.add(Nat.sub(0n, 1n+k), 1n+k) == 0n : Nat}, N.false_true(fits))
    case 1n++k 1n++n:
      +gap = Nat.sub(n, k)
      Equal.trans(Nat, Nat.add(gap, 1n+k), 1n+Nat.add(gap, k), 1n+n, N.add_succ(gap, k),
        Equal.cong(Nat, Nat, total => 1n+total, Nat.add(gap, k), n, rebuild_spare(k, n, fits)))

def wider_coefficient(+picked: Nat, +smaller: Nat, +larger: Nat, fits: {Nat.is_le(smaller, larger) == True{} : Bool}) ->
  {Nat.is_le(Laws.choices(picked, smaller), Laws.choices(picked, larger)) == True{} : Bool}:
  +extra = Nat.sub(larger, smaller)
  N.le_right(Laws.choices(picked, smaller), Laws.choices(picked, Nat.add(extra, smaller)), Laws.choices(picked, larger),
    Equal.cong(Nat, Nat, rest => Laws.choices(picked, rest), Nat.add(extra, smaller), larger, rebuild_spare(smaller, larger, fits)),
    grow_spare(extra, picked, smaller))

def largest_diagonal(+picked: Nat, fits: {Nat.is_le(picked, 13n) == True{} : Bool}) ->
  {Nat.is_le(Laws.choices(picked, Nat.sub(13n, picked)), 1716n) == True{} : Bool}:
  match picked:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n+k: Empty.absurd({Nat.is_le(Laws.choices(14n+k, Nat.sub(13n, 14n+k)), 1716n) == True{} : Bool}, N.false_true(fits))

def Laws.codec_binomial_catalog_factor_bounded(picked, spare, width_ok):
  +remaining = Nat.sub(13n, picked)
  +possible = Nat.add(picked, spare)
  +width_ok_flipped = N.le_left(possible, Nat.add(spare, picked), 13n, N.add_comm(picked, spare), width_ok)
  N.le_trans(Laws.choices(picked, spare), Laws.choices(picked, remaining), 1716n,
    wider_coefficient(picked, spare, remaining, N.le_sub(picked, 13n, spare, width_ok_flipped)),
    largest_diagonal(picked, N.le_trans(picked, Nat.add(spare, picked), 13n, Wide.le_right_term(spare, picked), width_ok_flipped)))

def Laws.codec_binomial_catalog_factor_attained():
  {==}

def overflow_table(+n: Nat) -> Board.Table<n>:
  Count.expand(~Laws.HoleChoice, ~Laws.pick_step, ~Laws.pick_done, n, Laws.PickOverflow{})

def overflow_language(+n: Nat, +word: Word(n)) -> {Board.accepted(n, overflow_table(n), word) == False{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, tail}: overflow_language(k, tail)
    case 1n+k WCon{True{}, tail}: overflow_language(k, tail)

def Laws.codec_binomial_choice_language(length, holes, word):
  match length holes word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+h WNil{}: {==}
    case 1n+k 0n WCon{False{}, tail}: overflow_language(k, tail)
    case 1n+k 1n+h WCon{False{}, tail}: Laws.codec_binomial_choice_language(k, h, tail)
    case 1n+k 0n WCon{True{}, tail}: Laws.codec_binomial_choice_language(k, 0n, tail)
    case 1n+k 1n+h WCon{True{}, tail}: Laws.codec_binomial_choice_language(k, 1n+h, tail)

def overflow_count(+n: Nat) -> {Board.count(n, overflow_table(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k:
      +mass = Board.count(k, overflow_table(k))
      Q.sum_exact(mass, mass, 0n, 0n, overflow_count(k), overflow_count(k))

def choice_mass(n: Nat, holes: Nat) -> Nat:
  Board.count(n, Laws.choice_table(n, holes))

def full_count(+n: Nat) -> {choice_mass(n, 0n) == 1n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k:
      Q.sum_exact(Board.count(k, overflow_table(k)), choice_mass(k, 0n), 0n, 1n, overflow_count(k), full_count(k))

def too_many(+n: Nat, +holes: Nat, +exceeds: {Nat.is_le(1n+n, holes) == True{} : Bool}) ->
  {choice_mass(n, holes) == 0n : Nat}:
  match n holes:
    case k 0n: Empty.absurd({choice_mass(k, 0n) == 0n : Nat}, N.false_true(exceeds))
    case 0n 1n+h: {==}
    case 1n++k 1n++h:
      Q.sum_exact(choice_mass(k, h), choice_mass(k, 1n+h), 0n, 0n, too_many(k, h, exceeds),
        too_many(k, 1n+h, N.le_step(1n+k, h, exceeds)))

def zero_spare(picked: Nat) -> {Laws.choices(picked, 0n) == 1n : Nat}:
  match picked:
    case 0n: {==}
    case 1n+k: {==}

def Laws.codec_binomial_choice_count(picked, spare):
  match picked spare:
    case 0n s: full_count(s)
    case 1n++k 0n:
      +n = Nat.add(k, 0n)
      +exceeds = N.le_left(1n+k, 1n+n, 1n+k,
        Equal.cong(Nat, Nat, x => 1n+x, k, n, Equal.sym(Nat, n, k, N.add_zero(k))), N.le_refl(1n+k))
      Q.sum_exact(choice_mass(n, k), choice_mass(n, 1n+k), 1n, 0n,
        Equal.trans(Nat, choice_mass(n, k), Laws.choices(k, 0n), 1n,
          Laws.codec_binomial_choice_count(k, 0n), zero_spare(k)), too_many(n, 1n+k, exceeds))
    case 1n++k 1n++s:
      +n = Nat.add(k, 1n+s)
      +m = {1n+Nat.add(k, s) : Nat}
      Q.sum_exact(choice_mass(n, k), choice_mass(n, 1n+k), Laws.choices(k, 1n+s), Laws.choices(1n+k, s),
        Laws.codec_binomial_choice_count(k, 1n+s),
        Equal.trans(Nat, choice_mass(n, 1n+k), choice_mass(m, 1n+k), Laws.choices(1n+k, s),
          Equal.cong(Nat, Nat, x => choice_mass(x, 1n+k), n, m, N.add_succ(k, s)),
          Laws.codec_binomial_choice_count(1n+k, s)))

def one_picked(+spare: Nat) -> {Laws.choices(1n, spare) == 1n+spare : Nat}:
  match spare:
    case 0n: {==}
    case 1n++s: Equal.cong(Nat, Nat, x => 1n+x, Laws.choices(1n, s), 1n+s, one_picked(s))

def one_spare(+picked: Nat) -> {Laws.choices(picked, 1n) == 1n+picked : Nat}:
  match picked:
    case 0n: {==}
    case 1n++k:
      %Equal.sym(Nat, Laws.choices(k, 1n), 1n+k, one_spare(k)) : {Nat.add(_, 1n) == 2n+k : Nat}
      %Equal.sym(Nat, Nat.add(k, 1n), 1n+Nat.add(k, 0n), N.add_succ(k, 0n)) : {1n+_ == 2n+k : Nat}
      Equal.cong(Nat, Nat, x => 2n+x, Nat.add(k, 0n), k, N.add_zero(k))

def scale_sum(+step: Nat, +common: Nat, +adjacent: Nat, +other: Nat,
  next: {Nat.mul(1n+step, adjacent) == Nat.mul(other, common) : Nat}) ->
  {Nat.mul(1n+step, Nat.add(common, adjacent)) ==
    Nat.add(common, Nat.add(Nat.mul(step, common), Nat.mul(other, common))) : Nat}:
  %Equal.sym(Nat, Nat.mul(1n+step, Nat.add(common, adjacent)),
    Nat.add(Nat.mul(1n+step, common), Nat.mul(1n+step, adjacent)), Wide.mul_right_sum(1n+step, common, adjacent)) :
    {_ == Nat.add(common, Nat.add(Nat.mul(step, common), Nat.mul(other, common))) : Nat}
  %Equal.sym(Nat, Nat.mul(1n+step, adjacent), Nat.mul(other, common), next) :
    {Nat.add(Nat.mul(1n+step, common), _) == Nat.add(common, Nat.add(Nat.mul(step, common), Nat.mul(other, common))) : Nat}
  N.add_assoc(common, Nat.mul(step, common), Nat.mul(other, common))

def pascal_ratio(+picked: Nat, +spare: Nat) ->
  {Nat.mul(1n+picked, Laws.choices(1n+picked, spare)) == Nat.mul(1n+spare, Laws.choices(picked, 1n+spare)) : Nat}:
  match picked spare:
    case 0n 0n: {==}
    case 0n 1n++s:
      +x = Laws.choices(1n, 1n+s)
      Equal.trans(Nat, Nat.add(x, 0n), 2n+s, Nat.mul(2n+s, 1n),
        Equal.trans(Nat, Nat.add(x, 0n), x, 2n+s, N.add_zero(x), one_picked(1n+s)),
        Equal.sym(Nat, Nat.mul(2n+s, 1n), 2n+s, Order.mul_one(2n+s)))
    case 1n++k 0n:
      +x = Laws.choices(1n+k, 1n)
      Equal.trans(Nat, Nat.mul(2n+k, 1n), 2n+k, Nat.add(x, 0n), Order.mul_one(2n+k),
        Equal.sym(Nat, Nat.add(x, 0n), 2n+k,
          Equal.trans(Nat, Nat.add(x, 0n), x, 2n+k, N.add_zero(x), one_spare(1n+k))))
    case 1n++k 1n++s:
      +b = Laws.choices(1n+k, 1n+s)
      +a = Laws.choices(k, 2n+s)
      +c = Laws.choices(2n+k, s)
      +u = Nat.mul(1n+k, b)
      +v = Nat.mul(1n+s, b)
      +right = Nat.mul(2n+s, Nat.add(a, b))
      +swapped = Nat.mul(2n+s, Nat.add(b, a))
      +normal = Nat.add(b, Nat.add(u, v))
      +commuted = Nat.add(b, Nat.add(v, u))
      left_scaled = scale_sum(1n+k, b, c, 1n+s, pascal_ratio(1n+k, s))
      right_scaled = scale_sum(1n+s, b, a, 1n+k, Equal.sym(Nat, u, Nat.mul(2n+s, a), pascal_ratio(k, 1n+s)))
      swap_sum = Equal.cong(Nat, Nat, x => Nat.mul(2n+s, x), Nat.add(a, b), Nat.add(b, a), N.add_comm(a, b))
      swap_products = Equal.cong(Nat, Nat, x => Nat.add(b, x), Nat.add(v, u), Nat.add(u, v), N.add_comm(v, u))
      right_normal = Equal.trans(Nat, right, swapped, normal, swap_sum,
        Equal.trans(Nat, swapped, commuted, normal, right_scaled, swap_products))
      Equal.trans(Nat, Nat.mul(2n+k, Nat.add(b, c)), normal, right, left_scaled,
        Equal.sym(Nat, right, normal, right_normal))

def Laws.codec_binomial_step_exact(picked, spare):
  +a = Laws.choices(picked, 1n+spare)
  +b = Laws.choices(1n+picked, spare)
  +num = Nat.mul(b, 1n+picked)
  +m = {1n+picked : Nat}
  %Equal.sym(Nat, Nat.mul(a, 1n+spare), Nat.mul(1n+spare, a), Order.mul_comm(a, 1n+spare)) :
    {Nat.divmod(_, m) == (b, 0n) : Nat & Nat}
  %pascal_ratio(picked, spare) : {Nat.divmod(_, m) == (b, 0n) : Nat & Nat}
  %Equal.sym(Nat, Nat.mul(m, b), num, Order.mul_comm(m, b)) : {Nat.divmod(_, m) == (b, 0n) : Nat & Nat}
  %N.add_zero(num) : {Nat.divmod(_, m) == (b, 0n) : Nat & Nat}
  Packed.codec_packed_links_exact(picked, 0n, b, N.zero_le(picked))

def sub_shared_left(+used: Nat, +spare: Nat) -> {Nat.sub(Nat.add(used, spare), used) == spare : Nat}:
  match used:
    case 0n: Order.sub_zero(spare)
    case 1n+k: sub_shared_left(k, spare)

def next_terms(+left: Nat, +picked: Nat, +spare: Nat, +height: Nat, +modulus: Nat, +holes: Nat,
  prior: +List<P.Term>, choose: Nat, exact: {choose == Laws.choices(1n+picked, spare) : Nat},
  rest: {P.binomial_terms(left, 1n+Nat.add(picked, spare), height, modulus, 1n+picked, holes, Laws.choices(1n+picked, spare), prior) ==
    Laws.weighted_fillings(left, 1n+picked, spare, height, modulus, holes, prior) : +List<P.Term>}) ->
  {P.binomial_terms(left, Nat.add(picked, 1n+spare), height, modulus, 1n+picked, holes, choose, prior) ==
    Laws.weighted_fillings(left, 1n+picked, spare, height, modulus, holes, prior) : +List<P.Term>}:
  %Equal.sym(Nat, choose, Laws.choices(1n+picked, spare), exact) :
    {P.binomial_terms(left, Nat.add(picked, 1n+spare), height, modulus, 1n+picked, holes, _, prior) ==
      Laws.weighted_fillings(left, 1n+picked, spare, height, modulus, holes, prior) : +List<P.Term>}
  %Equal.sym(Nat, Nat.add(picked, 1n+spare), 1n+Nat.add(picked, spare), N.add_succ(picked, spare)) :
    {P.binomial_terms(left, _, height, modulus, 1n+picked, holes, Laws.choices(1n+picked, spare), prior) ==
      Laws.weighted_fillings(left, 1n+picked, spare, height, modulus, holes, prior) : +List<P.Term>}
  rest

def Laws.codec_factored_binomial_terms_exact(left, picked, spare, height, modulus, holes, prior, within):
  match left spare:
    case 0n s: {==}
    case 1n+k 0n:
      Empty.absurd({P.binomial_terms(1n+k, Nat.add(picked, 0n), height, modulus, picked, holes,
        Laws.choices(picked, 0n), prior) == Laws.weighted_fillings(1n+k, picked, 0n, height, modulus, holes, prior) : +List<P.Term>},
        N.false_true(within))
    case 1n++k 1n++s:
      +choose = Laws.choices(picked, 1n+s)
      +remaining = Nat.sub(Nat.add(picked, 1n+s), picked)
      +next = Nat.div(Nat.mul(choose, remaining), 1n+picked)
      +term = {P.Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choose} : P.Term}
      next_terms(k, picked, s, height, modulus, 1n+holes, Con{term, prior}, next,
        Equal.trans(Nat, next, Nat.div(Nat.mul(choose, 1n+s), 1n+picked), Laws.choices(1n+picked, s),
          Equal.cong(Nat, Nat, x => Nat.div(Nat.mul(choose, x), 1n+picked), remaining, 1n+s, sub_shared_left(picked, 1n+s)),
          Equal.cong(Nat & Nat, Nat, Nat.div.go, Nat.divmod(Nat.mul(choose, 1n+s), 1n+picked),
            (Laws.choices(1n+picked, s), 0n), Laws.codec_binomial_step_exact(picked, s))),
        Laws.codec_factored_binomial_terms_exact(k, 1n+picked, s, height, modulus, 1n+holes, Con{term, prior}, within))

def Laws.codec_factored_written_binomial_terms_exact(free, holes, cap, height, modulus, prior):
  Laws.codec_factored_binomial_terms_exact(Nat.min(free, Nat.sub(cap, holes)), 0n, free, height, modulus, holes, prior,
    N.min_le_l(free, Nat.sub(cap, holes)))
