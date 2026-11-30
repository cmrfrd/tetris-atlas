# Rank and selection with the full-height two-column gap family removed.
import Base
import ./CodecCapGap.bend as Gap
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecResidual.bend as Residual
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide

def initial() -> Gap.Cursor:
  Gap.Across{10n, Gap.NeedBoth{}}

def removed_count(cursor: Gap.Cursor) -> Nat:
  Gap.cursor_count(3n, 16n, cursor)

def advance(cursor: Gap.Cursor, bit: Bool) -> Gap.Cursor:
  Gap.step(3n, 16n, cursor, bit)

def subtract_count(id: Digits.Number, count: Nat) -> Digits.Number:
  match count:
    case 0n: id
    case 1n+n: Digits.subtract(id, Digits.from_nat(1n+n), 0n)

type Earlier is Data:
  Excluded{}
  Before{count: Nat}

def add_before(mass: Nat, result: Earlier) -> Earlier:
  match result:
    case Excluded{}: Excluded{}
    case Before{lower}: Before{Nat.add(mass, lower)}

def earlier(+n: Nat, +cursor: Gap.Cursor, removed: Nat, word: Word(n)) -> Earlier:
  match n removed word:
    case _ 0n _: Before{0n}
    case 0n 1n+k WNil{}: Excluded{}
    case 1n++k 1n+r WCon{False{}, tail}:
      +zero = advance(cursor, False{})
      earlier(k, zero, removed_count(zero), tail)
    case 1n++k 1n++r WCon{True{}, tail}:
      +left = removed_count(advance(cursor, False{}))
      add_before(left, earlier(k, advance(cursor, True{}), Nat.sub(1n+r, left), tail))

def correct(rank: Maybe<&2, Digits.Number>, skipped: Nat) -> Maybe<&2, Digits.Number>:
  match rank:
    case None{}: None{}
    case Some{id}: Some{subtract_count(id, skipped)}

def rank_with_gap(+key: Catalog.Key, plan: Wide.Codec<key>, word: Catalog.Board(key), correction: Earlier) ->
  Maybe<&2, Digits.Number>:
  match correction:
    case Excluded{}: None{}
    case Before{skipped}: correct(Wide.encode(key, plan, word), skipped)

def select(+n: Nat, +structural: Sweep.Cursor, +pattern: Gap.Cursor, removed: Nat, id: Digits.Number) ->
  Maybe<&2, Word(n)>:
  match n removed:
    case m 0n: Wide.select(m, structural, id)
    case 0n 1n+r: None{}
    case 1n++k 1n++r:
      +zero = Sweep.step(k, structural, False{})
      +zero_pattern = advance(pattern, False{})
      +left = removed_count(zero_pattern)
      Wide.choose(k, id, subtract_count(Wide.mass(k, zero), left),
        i => select(k, zero, zero_pattern, left, i),
        i => select(k, Sweep.step(k, structural, True{}), advance(pattern, True{}), Nat.sub(1n+r, left), i))

type Codec<-key: Catalog.Key> is Data:
  Structural{base: Wide.Codec<key>}
  Filtered{base: Wide.Codec<key>, size: Digits.Number}

def family_applies(key: Catalog.Key) -> Bool:
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 2n+k}: True{}
    case _: False{}

def prepare_if(+key: Catalog.Key, +base: Wide.Codec<key>, applies: Bool) -> Codec<key>:
  match applies:
    case False{}: Structural{base}
    case True{}: Filtered{base, subtract_count(Wide.capacity(key, base), removed_count(initial()))}

def prepare(+key: Catalog.Key, base: Maybe<&2, Wide.Codec<key>>) -> Maybe<&2, Codec<key>>:
  match base:
    case None{}: None{}
    case Some{plan}: Some{prepare_if(key, plan, family_applies(key))}

def compile(+key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  prepare(key, Wide.compile(key))

def capacity(key: Catalog.Key, codec: Codec<key>) -> Digits.Number:
  match codec:
    case Structural{base}: Wide.capacity(key, base)
    case Filtered{base, size}: size

def encode(+key: Catalog.Key, codec: Codec<key>, +word: Catalog.Board(key)) -> Maybe<&2, Digits.Number>:
  match codec:
    case Structural{base}: Wide.encode(key, base, word)
    case Filtered{base, size}:
      rank_with_gap(key, base, word, earlier(Catalog.width(key), initial(), removed_count(initial()), word))

def select_if(+n: Nat, cursor: Sweep.Cursor, id: Digits.Number, allowed: Bool) -> Maybe<&2, Word(n)>:
  match allowed:
    case False{}: None{}
    case True{}: select(n, cursor, initial(), removed_count(initial()), id)

def decode(+key: Catalog.Key, codec: Codec<key>, +id: Digits.Number) -> Maybe<&2, Catalog.Board(key)>:
  match codec:
    case Structural{base}: Wide.decode(key, base, id)
    case Filtered{Wide.WidePlan{start, old_size}, size}:
      select_if(Catalog.width(key), start, id, Bool.and(Digits.canonical(id), Digits.lt(id, size)))
