# The row-sweep constructor for the entire catalog. The transfer is shared
# with the scalar backend. Only count arithmetic and ID routing differ.
import Base
import ./BoardCodec.bend as Codec
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecResidual.bend as Residual
import ./CodecRowSweep.bend as Sweep

def count_using(base: Nat, scalar: Bool, rules: Residual.Rules, remaining: Nat, state: Residual.State) -> Digits.Number:
  match scalar:
    case True{}: Digits.from_nat_at(base, Sweep.count(rules, remaining, state))
    case False{}:
      Sweep.count_with(~Digits.Number, ~Digits.add, ~Digits.scale_weight, ~Digits.scale_weight, ~Digits.is_zero, ~Digits.from_nat,
        rules, remaining, state)

def count_short(base: Nat, short: Bool, +rules: Residual.Rules, +remaining: Nat, +state: Residual.State) -> Digits.Number:
  match short:
    case True{}: Digits.single(Residual.mass(remaining, rules, state))
    case False{}: count_using(base, Nat.is_le(remaining, 47n), rules, remaining, state)

def count_at(base: Nat, +rules: Residual.Rules, +remaining: Nat, state: Residual.State) -> Digits.Number:
  match state:
    case Residual.Rejected{}: Digits.NumberZero{}
    case Residual.Live{common, occupied, current, left, residue}:
      count_short(base, Nat.is_le(remaining, 4n), rules, remaining, Residual.Live{common, occupied, current, left, residue})

def count(rules: Residual.Rules, remaining: Nat, state: Residual.State) -> Digits.Number:
  count_at(Digits.radix_at(Digits.upper_quota(), Digits.lower_quota()), rules, remaining, state)

def mass_at(base: Nat, remaining: Nat, cursor: Sweep.Cursor) -> Digits.Number:
  Sweep.Cursor{rules, state} = cursor
  count_at(base, rules, remaining, state)

def mass(remaining: Nat, cursor: Sweep.Cursor) -> Digits.Number:
  Sweep.Cursor{rules, state} = cursor
  count(rules, remaining, state)

def leaf_rank(valid: Bool) -> Maybe<&2, Digits.Number>:
  match valid:
    case False{}: None{}
    case True{}: Some{Digits.NumberZero{}}

def offset_at(base: Nat, weight: Digits.Number, rank: Maybe<&2, Digits.Number>) -> Maybe<&2, Digits.Number>:
  match rank:
    case None{}: None{}
    case Some{id}: Some{Digits.add_at(base, weight, id)}

# Pass the radix to the counter as a value so the same walk can be proved at a symbolic radix.
def rank_using(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, +cursor: Sweep.Cursor, word: Word(n)) ->
  Maybe<&2, Digits.Number>:
  match n word:
    case 0n WNil{}: leaf_rank(Sweep.accepts(cursor))
    case 1n+k WCon{False{}, tail}: rank_using(~weight, base, k, Sweep.step(k, cursor, False{}), tail)
    case 1n++k WCon{True{}, tail}:
      offset_at(base, weight(base, k, Sweep.step(k, cursor, False{})), rank_using(~weight, base, k, Sweep.step(k, cursor, True{}), tail))

def rank_at(~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, +cursor: Sweep.Cursor, word: Word(n)) -> Maybe<&2, Digits.Number>:
  rank_using(~(_ => weight), base, n, cursor, word)

def rank(+n: Nat, cursor: Sweep.Cursor, word: Word(n)) -> Maybe<&2, Digits.Number>:
  rank_using(~mass_at, Digits.radix_at(Digits.upper_quota(), Digits.lower_quota()), n, cursor, word)

def leaf_select(inside: Bool) -> Maybe<&2, Word(0n)>:
  match inside:
    case False{}: None{}
    case True{}: Some{WNil{}}

def branch_at(-n: Nat, base: Nat, inside_left: Bool, id: Digits.Number, left: Digits.Number,
  zero: Digits.Number -> Maybe<&2, Word(n)>, one: Digits.Number -> Maybe<&2, Word(n)>) -> Maybe<&2, Word(1n+n)>:
  match inside_left:
    case True{}: Codec.prepend(n, False{}, zero(id))
    case False{}: Codec.prepend(n, True{}, one(Digits.subtract_at(base, id, left, 0n)))

def choose_at(-n: Nat, base: Nat, +id: Digits.Number, +left: Digits.Number,
  zero: Digits.Number -> Maybe<&2, Word(n)>, one: Digits.Number -> Maybe<&2, Word(n)>) -> Maybe<&2, Word(1n+n)>:
  branch_at(n, base, Digits.lt(id, left), id, left, zero, one)

def choose(-n: Nat, id: Digits.Number, left: Digits.Number,
  zero: Digits.Number -> Maybe<&2, Word(n)>, one: Digits.Number -> Maybe<&2, Word(n)>) -> Maybe<&2, Word(1n+n)>:
  choose_at(n, Digits.radix(), id, left, zero, one)

def select_using(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, +cursor: Sweep.Cursor, id: Digits.Number) -> Maybe<&2, Word(n)>:
  match n:
    case 0n: leaf_select(Bool.and(Digits.is_zero(id), Sweep.accepts(cursor)))
    case 1n++k:
      +zero = Sweep.step(k, cursor, False{})
      choose_at(k, base, id, weight(base, k, zero),
        i => select_using(~weight, base, k, zero, i), i => select_using(~weight, base, k, Sweep.step(k, cursor, True{}), i))

def select_at(~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat, +cursor: Sweep.Cursor, id: Digits.Number) -> Maybe<&2, Word(n)>:
  select_using(~(_ => weight), base, n, cursor, id)

def select(+n: Nat, cursor: Sweep.Cursor, id: Digits.Number) -> Maybe<&2, Word(n)>:
  select_using(~mass_at, Digits.radix_at(Digits.upper_quota(), Digits.lower_quota()), n, cursor, id)

type Codec<-key: Catalog.Key> is Data:
  WidePlan{initial: Sweep.Cursor, size: Digits.Number}

def compile_if_at(base: Nat, +key: Catalog.Key, valid: Bool) -> Maybe<&2, Codec<key>>:
  match valid:
    case False{}: None{}
    case True{}:
      +initial = {Sweep.Cursor{Residual.rules(key), Residual.initial(key)} : Sweep.Cursor}
      Some{WidePlan{initial, mass_at(base, Catalog.width(key), initial)}}

def compile_at(base: Nat, +key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  compile_if_at(base, key, Catalog.valid(key))

def compile(key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  compile_at(Digits.radix(), key)

def capacity(-key: Catalog.Key, codec: Codec<key>) -> Digits.Number:
  WidePlan{initial, size} = codec
  size

def encode_at(+base: Nat, key: Catalog.Key, codec: Codec<key>, word: Catalog.Board(key)) -> Maybe<&2, Digits.Number>:
  WidePlan{initial, size} = codec
  rank_using(~mass_at, base, Catalog.width(key), initial, word)

def encode(key: Catalog.Key, codec: Codec<key>, word: Catalog.Board(key)) -> Maybe<&2, Digits.Number>:
  encode_at(Digits.radix(), key, codec, word)

def decode_if_at(+base: Nat, +n: Nat, cursor: Sweep.Cursor, id: Digits.Number, allowed: Bool) -> Maybe<&2, Word(n)>:
  match allowed:
    case False{}: None{}
    case True{}: select_using(~mass_at, base, n, cursor, id)

def decode_at(+base: Nat, key: Catalog.Key, codec: Codec<key>, +id: Digits.Number) -> Maybe<&2, Catalog.Board(key)>:
  WidePlan{initial, size} = codec
  decode_if_at(base, Catalog.width(key), initial, id, Digits.contains_at(base, id, size))

def decode(key: Catalog.Key, codec: Codec<key>, id: Digits.Number) -> Maybe<&2, Catalog.Board(key)>:
  decode_at(Digits.radix(), key, codec, id)
