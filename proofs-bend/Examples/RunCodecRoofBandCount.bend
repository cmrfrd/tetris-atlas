import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./RunCodecRoofCount.bend as Reference

def accepted_top(+columns: +List<U32>, stats: Catalog.BoardStats) -> Bool:
  Catalog.Stats{common, occupied, _, _} = stats
  Bool.and(List.all(&2, U32, column => U32.is_ne(column, 0), columns),
    Bool.and(U32.is_zero(common), U32.is_eq(occupied, 3)))

def top_words(stats: Catalog.BoardStats, fits: Bool, tail: +List<Band.Upper>) -> +List<Band.Upper>:
  match stats fits:
    case Catalog.Stats{_, _, cells, holes} True{}: Con{Band.Upper{holes, cells, Digits.single(1n)}, tail}
    case _ _: tail

def upper_choices(left: Nat, +tail: +List<Band.Upper>) -> +List<Band.Upper>:
  match left:
    case 0n: tail
    case 1n++k:
      +word = U32.from_nat(1n+k)
      +top : +List<U32> = [U32.and(word, 3), U32.and(U32.shrn(word, 2n), 3), U32.and(U32.shrn(word, 4n), 3), U32.shrn(word, 6n)]
      +stats = Catalog.measure(top)
      top_words(stats, accepted_top(top, stats), upper_choices(k, tail))

def high(columns: +List<U32>) -> +List<U32>:
  match columns:
    case Nil{}: []
    case Con{column, rest}: Con{U32.shrn(column, 2n), high(rest)}

def accepts_prefix(columns: +List<U32>, fixed: +List<Count.Fixed>) -> Bool:
  match columns fixed:
    case Nil{} Nil{}: True{}
    case Con{+b, bs} Con{Count.Fixed{+ones, zeros}, fs}:
      Bool.and(U32.is_eq(U32.and(b, ones), ones), Bool.and(U32.is_zero(U32.and(b, zeros)), accepts_prefix(bs, fs)))
    case _ _: False{}

def brute_check(+key: Catalog.Key, +columns: +List<U32>, fixed: +List<Count.Fixed>) -> Bool:
  Catalog.CodecKey{Catalog.Dimensions{width, native}, rows, cap} = key
  +upper = high(columns)
  Bool.and(accepted_top(upper, Catalog.measure(upper)),
    Bool.and(accepts_prefix(columns, fixed), Catalog.accepts_stats(width, cap, Catalog.measure(columns))))

def brute(n: Nat, +key: Catalog.Key, +fixed: +List<Count.Fixed>) -> Nat:
  match n:
    case 0n: 0n
    case 1n++k: Reference.add_if(brute_check(key, Reference.small_columns(U32.from_nat(k)), fixed), brute(k, key, fixed))

def observed(name: String, expected: String, result: Band.Cache & Digits.Number) -> IO(Unit):
  (_, mass) = result
  Reference.check(name, Digits.show(mass), expected)

def check_small(name: String, expected: String, cache: Maybe<&1, Band.Cache>) -> IO(Unit):
  match cache:
    case None{}: IO.die(Unit, 1, "Small prefix was rejected")
    case Some{plan}: observed(name, expected, Band.sum(upper_choices(255n, []), plan, Digits.NumberZero{}))

def small(+name: String, +cap: Nat, +ones: U32, +zeros: U32) -> IO(Unit):
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{4n, 20n}, 4n, cap}
  +free : Count.Fixed = Count.Fixed{0, 0}
  +fixed : +List<Count.Fixed> = [Count.Fixed{ones, zeros}, free, free, free]
  check_small(name, Nat.show(brute(65536n, key, fixed)), Band.build(key, 2n, fixed))

def free_columns(left: Nat) -> +List<Count.Fixed>:
  match left:
    case 0n: []
    case 1n+k: Con{Count.Fixed{0, 0}, free_columns(k)}

def check_mass(name: String, expected: String, result: Band.Cache & Digits.Number,
  next: Band.Cache -> IO(Unit)) -> IO(Unit):
  (cache, mass) = result
  do IO<Unit>:
    Reference.check(name, Digits.show(mass), expected)
    next(cache)

def wide(cache: Maybe<&1, Band.Cache>) -> IO(Unit):
  match cache:
    case None{}: IO.die(Unit, 1, "Wide prefix was rejected")
    case Some{plan}:
      check_mass("wide_even", "618191458499539400316643917192328406", Band.weight(plan, 17n, 22n), p =>
        check_mass("wide_odd", "604191443003037855448569655280800560", Band.weight(p, 17n, 23n), q =>
          observed("wide_over_budget", "0", Band.weight(q, 86n, 22n))))

def rejected(cache: Maybe<&1, Band.Cache>) -> IO(Unit):
  match cache:
    case None{}: IO.print("clashing_prefix=rejected")
    case Some{_}: IO.die(Unit, 1, "Clashing prefix was accepted")

def main() -> IO(Unit):
  +full : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 85n}
  +limb : Nat = Nat.sub(Digits.radix(), 1n)
  +two : Digits.Number = Digits.NumberDigit{limb, Digits.single(limb)}
  +three : Digits.Number = Digits.NumberDigit{limb, two}
  do IO<Unit>:
    small("small_mass", 10n, 0, 0)
    small("small_bit_zero", 10n, 0, 2)
    small("small_bit_one", 10n, 2, 0)
    small("small_tight_holes", 3n, 0, 0)
    wide(Band.build(full, 12n, free_columns(10n)))
    rejected(Band.build(full, 12n, Con{Count.Fixed{1, 1}, free_columns(9n)}))
    Reference.check("wide_product", Digits.show(Band.product(two, three)), "49039857307708443467464508720380607572519455183129804801")
