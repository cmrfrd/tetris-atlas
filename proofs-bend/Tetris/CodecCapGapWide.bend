# Rank and selection with an explicit full-height cap exclusion format.
import Base
import ./CodecCapGap.bend as Gap
import ./CodecCatalog.bend as Catalog
import ./CodecCapPrefix.bend as Prefix
import ./CodecDigits.bend as Digits
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

def initial() -> Gap.Cursor:
  Gap.Across{10n, Gap.NeedBoth{}}

def removed_count(cursor: Gap.Cursor) -> Nat:
  Gap.cursor_count(3n, 16n, cursor)

def advance(cursor: Gap.Cursor, bit: Bool) -> Gap.Cursor:
  Gap.step(3n, 16n, cursor, bit)

type BucketCursor is Data:
  Buckets{at16: Prefix.Cursor, at17: Prefix.Cursor, at18: Prefix.Cursor}

def family_start() -> BucketCursor:
  Buckets{Prefix.start(20n, 16n, 10n), Prefix.start(20n, 17n, 10n), Prefix.start(20n, 18n, 10n)}

def family_mass(cursor: BucketCursor) -> Nat:
  Buckets{a, b, c} = cursor
  Nat.add(Prefix.mass(a), Nat.add(Prefix.mass(b), Prefix.mass(c)))

def family_step(cursor: BucketCursor, +bit: Bool) -> BucketCursor:
  Buckets{a, b, c} = cursor
  Buckets{Prefix.step(a, bit), Prefix.step(b, bit), Prefix.step(c, bit)}

def split_family_step(cursor: BucketCursor, +bit: Bool) -> BucketCursor:
  Buckets{a, b, c} = cursor
  Buckets{Prefix.split_step(a, bit), Prefix.split_step(b, bit), Prefix.split_step(c, bit)}

type MixedCursor is Data:
  Mixed{original: BucketCursor, split: BucketCursor}

def mixed_start() -> MixedCursor:
  Mixed{family_start(), family_start()}

def mixed_step(cursor: MixedCursor, +bit: Bool) -> MixedCursor:
  Mixed{original, split} = cursor
  Mixed{family_step(original, bit), split_family_step(split, bit)}

def mixed_mass(cursor: MixedCursor) -> Nat:
  Mixed{original, split} = cursor
  Nat.add(family_mass(original), family_mass(split))

def subtract_count_at(+base: Nat, id: Digits.Number, count: Nat) -> Digits.Number:
  match count:
    case 0n: id
    case 1n+n: Digits.subtract_at(base, id, Digits.from_nat_at(base, 1n+n), 0n)

def subtract_count(id: Digits.Number, count: Nat) -> Digits.Number:
  subtract_count_at(Digits.radix(), id, count)

type Earlier is Data:
  Excluded{}
  Before{count: Nat}

def add_before(mass: Nat, result: Earlier) -> Earlier:
  match result:
    case Excluded{}: Excluded{}
    case Before{lower}: Before{Nat.add(mass, lower)}

def earlier_with(~D: Data, ~step: D -> Bool -> D, ~mass: D -> Nat,
  +n: Nat, +cursor: D, removed: Nat, word: Word(n)) -> Earlier:
  match n removed word:
    case _ 0n _: Before{0n}
    case 0n 1n+k WNil{}: Excluded{}
    case 1n++k 1n+r WCon{False{}, tail}:
      +zero = step(cursor, False{})
      earlier_with(~D, ~step, ~mass, k, zero, mass(zero), tail)
    case 1n++k 1n++r WCon{True{}, tail}:
      +left = mass(step(cursor, False{}))
      add_before(left, earlier_with(~D, ~step, ~mass, k, step(cursor, True{}), Nat.sub(1n+r, left), tail))

def earlier(+n: Nat, cursor: Gap.Cursor, removed: Nat, word: Word(n)) -> Earlier:
  earlier_with(~Gap.Cursor, ~advance, ~removed_count, n, cursor, removed, word)

def correct_at(base: Nat, skipped: Nat, rank: Maybe<&2, Digits.Number>) -> Maybe<&2, Digits.Number>:
  match rank:
    case None{}: None{}
    case Some{id}: Some{subtract_count_at(base, id, skipped)}

def apply_correction_at(earlier: Earlier, base: Nat, rank: Unit -> Maybe<&2, Digits.Number>) -> Maybe<&2, Digits.Number>:
  match earlier:
    case Excluded{}: None{}
    case Before{skipped}: correct_at(base, skipped, rank(Unit{}))

def select_with_using(~D: Data, ~step: D -> Bool -> D, ~mass: D -> Nat,
  ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat,
  +n: Nat, +structural: Sweep.Cursor, +pattern: D, removed: Nat, id: Digits.Number) ->
  Maybe<&2, Word(n)>:
  match n removed:
    case m 0n: Wide.select_using(~weight, base, m, structural, id)
    case 0n 1n+r: None{}
    case 1n++k 1n++r:
      +zero = Sweep.step(k, structural, False{})
      +zero_pattern = step(pattern, False{})
      +left = mass(zero_pattern)
      Wide.choose_at(k, base, id, subtract_count_at(base, weight(base, k, zero), left),
        i => select_with_using(~D, ~step, ~mass, ~weight, base, k, zero, zero_pattern, left, i),
        i => select_with_using(~D, ~step, ~mass, ~weight, base, k, Sweep.step(k, structural, True{}), step(pattern, True{}), Nat.sub(1n+r, left), i))

def select_with(~D: Data, ~step: D -> Bool -> D, ~mass: D -> Nat,
  +base: Nat, +n: Nat, structural: Sweep.Cursor, pattern: D, removed: Nat, id: Digits.Number) -> Maybe<&2, Word(n)>:
  select_with_using(~D, ~step, ~mass, ~Wide.mass_at, base, n, structural, pattern, removed, id)

type Format is Data:
  AuditedGap{}
  CountedFamily{}
  MixedFamily{}

def excluded_at_root(format: Format) -> Nat:
  match format:
    case AuditedGap{}: removed_count(initial())
    case CountedFamily{}: family_mass(family_start())
    case MixedFamily{}: mixed_mass(mixed_start())

type Codec<-key: Catalog.Key> is Data:
  Structural{base: Wide.Codec<key>}
  Filtered{base: Wide.Codec<key>, size: Digits.Number, format: Format, excluded: Nat}

def family_applies(key: Catalog.Key) -> Bool:
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 2n+k}: True{}
    case _: False{}

def prepare_if_at(radix: Nat, +key: Catalog.Key, +base: Wide.Codec<key>, format: Format, removed: Unit -> Nat, applies: Bool) -> Codec<key>:
  match applies:
    case False{}: Structural{base}
    case True{}:
      +excluded = removed(Unit{})
      Filtered{base, subtract_count_at(radix, Wide.capacity(key, base), excluded), format, excluded}

def prepare_format_at(radix: Nat, +key: Catalog.Key, base: Maybe<&2, Wide.Codec<key>>, format: Format, removed: Unit -> Nat) -> Maybe<&2, Codec<key>>:
  match base:
    case None{}: None{}
    case Some{plan}: Some{prepare_if_at(radix, key, plan, format, removed, family_applies(key))}

def prepare_format(+key: Catalog.Key, base: Maybe<&2, Wide.Codec<key>>, +format: Format) -> Maybe<&2, Codec<key>>:
  prepare_format_at(Digits.radix(), key, base, format, _ => excluded_at_root(format))

def compile_format_at(+radix: Nat, +key: Catalog.Key, format: Format, removed: Unit -> Nat) -> Maybe<&2, Codec<key>>:
  prepare_format_at(radix, key, Wide.compile_at(radix, key), format, removed)

def prepare(+key: Catalog.Key, base: Maybe<&2, Wide.Codec<key>>) -> Maybe<&2, Codec<key>>:
  prepare_format(key, base, AuditedGap{})

def compile(key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  compile_format_at(Digits.radix(), key, AuditedGap{}, _ => removed_count(initial()))

def prepare_family(+key: Catalog.Key, base: Maybe<&2, Wide.Codec<key>>) -> Maybe<&2, Codec<key>>:
  prepare_format(key, base, CountedFamily{})

def compile_family(key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  compile_format_at(Digits.radix(), key, CountedFamily{}, _ => family_mass(family_start()))

def prepare_mixed(+key: Catalog.Key, base: Maybe<&2, Wide.Codec<key>>) -> Maybe<&2, Codec<key>>:
  prepare_format(key, base, MixedFamily{})

def compile_mixed(key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  compile_format_at(Digits.radix(), key, MixedFamily{}, _ => mixed_mass(mixed_start()))

def capacity(key: Catalog.Key, codec: Codec<key>) -> Digits.Number:
  match codec:
    case Structural{base}: Wide.capacity(key, base)
    case Filtered{base, size, format, excluded}: size

def earlier_format(+n: Nat, format: Format, excluded: Nat, word: Word(n)) -> Earlier:
  match format:
    case AuditedGap{}: earlier(n, initial(), excluded, word)
    case CountedFamily{}:
      earlier_with(~BucketCursor, ~cursor => bit => family_step(cursor, bit), ~family_mass, n, family_start(), excluded, word)
    case MixedFamily{}:
      earlier_with(~MixedCursor, ~cursor => bit => mixed_step(cursor, bit), ~mixed_mass, n, mixed_start(), excluded, word)

def encode_at(+radix: Nat, +key: Catalog.Key, codec: Codec<key>, +word: Catalog.Board(key)) -> Maybe<&2, Digits.Number>:
  match codec:
    case Structural{base}: Wide.encode_at(radix, key, base, word)
    case Filtered{base, size, format, excluded}:
      apply_correction_at(earlier_format(Catalog.width(key), format, excluded, word), radix,
        _ => Wide.encode_at(radix, key, base, word))

def encode(+key: Catalog.Key, codec: Codec<key>, word: Catalog.Board(key)) -> Maybe<&2, Digits.Number>:
  encode_at(Digits.radix(), key, codec, word)

def select_if_at(allowed: Bool, +base: Nat, +n: Nat, cursor: Sweep.Cursor, format: Format, excluded: Nat, id: Digits.Number) -> Maybe<&2, Word(n)>:
  match allowed:
    case False{}: None{}
    case True{}:
      match format:
        case AuditedGap{}:
          select_with(~Gap.Cursor, ~advance, ~removed_count, base, n, cursor, initial(), excluded, id)
        case CountedFamily{}:
          select_with(~BucketCursor, ~cursor => bit => family_step(cursor, bit), ~family_mass, base, n, cursor, family_start(), excluded, id)
        case MixedFamily{}:
          select_with(~MixedCursor, ~cursor => bit => mixed_step(cursor, bit), ~mixed_mass, base, n, cursor, mixed_start(), excluded, id)

def decode_at(+radix: Nat, +key: Catalog.Key, codec: Codec<key>, +id: Digits.Number) -> Maybe<&2, Catalog.Board(key)>:
  match codec:
    case Structural{base}: Wide.decode_at(radix, key, base, id)
    case Filtered{Wide.WidePlan{start, old_size}, size, format, excluded}:
      select_if_at(Digits.contains_at(radix, id, size), radix, Catalog.width(key), start, format, excluded, id)

def decode(+key: Catalog.Key, codec: Codec<key>, id: Digits.Number) -> Maybe<&2, Catalog.Board(key)>:
  decode_at(Digits.radix(), key, codec, id)
