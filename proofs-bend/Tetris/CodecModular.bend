# Count-only codec for solid columns, an empty column, and an occupied-cell
# modulus of one, two, or four. A query visits one height per column.
import Base
import ./BoardCodec.bend as C
import ./CodecCatalog.bend as Catalog

type Bins is Data:
  One{a: Nat}
  Two{a: Nat, b: Nat}
  Four{a: Nat, b: Nat, c: Nat, d: Nat}

type Counts is Data:
  Counts{free: Bins, need_empty: Bins}

def modulus(bins: Bins) -> Nat:
  match bins:
    case One{a}: 1n
    case Two{a, b}: 2n
    case Four{a, b, c, d}: 4n

def lookup(bins: Bins, residue: Nat) -> Nat:
  match bins residue:
    case One{a} _: a
    case Two{a, b} 0n: a
    case Two{a, b} _: b
    case Four{a, b, c, d} 0n: a
    case Four{a, b, c, d} 1n: b
    case Four{a, b, c, d} 2n: c
    case Four{a, b, c, d} _: d

# The completion masses for heights 1..m appear in this order.
def positive(bins: Bins, residue: Nat) -> Bins:
  match bins residue:
    case One{a} _: One{a}
    case Two{a, b} 0n: Two{b, a}
    case Two{a, b} _: Two{a, b}
    case Four{a, b, c, d} 0n: Four{d, c, b, a}
    case Four{a, b, c, d} 1n: Four{a, d, c, b}
    case Four{a, b, c, d} 2n: Four{b, a, d, c}
    case Four{a, b, c, d} _: Four{c, b, a, d}

def rotate(bins: Bins) -> Bins:
  match bins:
    case One{a}: One{a}
    case Two{a, b}: Two{b, a}
    case Four{a, b, c, d}: Four{b, c, d, a}

def total(bins: Bins) -> Nat:
  match bins:
    case One{a}: a
    case Two{a, b}: Nat.add(a, b)
    case Four{a, b, c, d}: Nat.add(a, Nat.add(b, Nat.add(c, d)))

def prefix(bins: Bins, tail: Nat) -> Nat:
  match bins tail:
    case _ 0n: 0n
    case One{a} _: a
    case Two{a, b} 1n: a
    case Two{a, b} _: Nat.add(a, b)
    case Four{a, b, c, d} 1n: a
    case Four{a, b, c, d} 2n: Nat.add(a, b)
    case Four{a, b, c, d} _: Nat.add(a, Nat.add(b, c))

def grouped(+bins: Bins, split: Nat & Nat) -> Nat:
  (cycles, tail) = split
  Nat.add(Nat.mul(cycles, total(bins)), prefix(bins, tail))

def positive_count(rows: Nat, +bins: Bins) -> Nat:
  grouped(bins, Nat.divmod(rows, modulus(bins)))

def with_empty(modes: Counts, need: Bool) -> Bins:
  match modes need:
    case Counts{free, empty} False{}: free
    case Counts{free, empty} True{}: empty

def column_count(rows: Nat, +prior: Counts, +residue: Nat, need: Bool) -> Nat:
  Nat.add(lookup(with_empty(prior, False{}), residue), positive_count(rows, positive(with_empty(prior, need), residue)))

def next_bins(+rows: Nat, +prior: Counts, shape: Bins, +need: Bool) -> Bins:
  match shape:
    case One{a}: One{column_count(rows, prior, 0n, need)}
    case Two{a, b}: Two{column_count(rows, prior, 0n, need), column_count(rows, prior, 1n, need)}
    case Four{a, b, c, d}: Four{column_count(rows, prior, 0n, need), column_count(rows, prior, 1n, need),
      column_count(rows, prior, 2n, need), column_count(rows, prior, 3n, need)}

def add_column(+rows: Nat, +prior: Counts) -> Counts:
  +shape = with_empty(prior, False{})
  Counts{next_bins(rows, prior, shape, False{}), next_bins(rows, prior, shape, True{})}

def terminal(m: Nat) -> Counts:
  match m:
    case 4n: Counts{Four{1n, 0n, 0n, 0n}, Four{0n, 0n, 0n, 0n}}
    case 2n: Counts{Two{1n, 0n}, Two{0n, 0n}}
    case _: Counts{One{1n}, One{0n}}

type Layer<-columns: Nat> is Data:
  Layer{counts: Counts, lower: Suffixes(columns)}

def Suffixes(columns: Nat) -> Data:
  match columns:
    case 0n: Counts
    case 1n+c: Layer<c>

def counts(+columns: Nat, suffixes: Suffixes(columns)) -> Counts:
  match columns suffixes:
    case 0n value: value
    case 1n+k Layer{value, lower}: value

def extend(+columns: Nat, rows: Nat, +lower: Suffixes(columns)) -> Suffixes(1n+columns):
  Layer{add_column(rows, counts(columns, lower)), lower}

def build_suffixes(+columns: Nat, +rows: Nat, start: Counts) -> Suffixes(columns):
  match columns:
    case 0n: start
    case 1n+c: extend(c, rows, build_suffixes(c, rows, start))

type Codec<-columns: Nat, -rows: Nat> is Data:
  Codec{mod: Nat, top: Suffixes(columns)}

def build(+columns: Nat, +rows: Nat) -> Codec<columns, rows>:
  +mod = Catalog.cell_modulus(Nat.mod(columns, 4n))
  Codec{mod, build_suffixes(columns, rows, terminal(mod))}

def size(+columns: Nat, -rows: Nat, codec: Codec<columns, rows>) -> Nat:
  Codec{mod, top} = codec
  lookup(with_empty(counts(columns, top), True{}), 0n)

def after_height(+m: Nat, residue: Nat, height: Nat) -> Nat:
  Nat.mod(Nat.sub(Nat.add(residue, m), Nat.mod(height, m)), m)

def terminal_accept(residue: Nat, need: Bool) -> Bool:
  match residue need:
    case 0n False{}: True{}
    case _ _: False{}

type Read<-n: Nat> is Data:
  Read{height: Nat, rest: Word(n)}

def read_ones(+rows: Nat, -n: Nat, height: Nat, word: Word(Nat.add(rows, n))) -> Maybe<&2, Read<n>>:
  match rows word:
    case 0n rest: Some{Read{height, rest}}
    case 1n+r WCon{True{}, rest}: read_ones(r, n, height, rest)
    case 1n+r WCon{False{}, rest}: None{}

def read_height(+rows: Nat, -n: Nat, word: Word(Nat.add(rows, n))) -> Maybe<&2, Read<n>>:
  match rows word:
    case 0n rest: Some{Read{0n, rest}}
    case 1n+r WCon{False{}, rest}: read_height(r, n, rest)
    case 1n+r WCon{True{}, rest}: read_ones(r, n, 1n+r, rest)

def rank_column(+n: Nat, +m: Nat, +residue: Nat, +need: Bool, prior: Counts,
  column: Maybe<&2, Read<n>>, next: Nat -> Bool -> Word(n) -> Maybe<&2, Nat>) -> Maybe<&2, Nat>:
  match column:
    case None{}: None{}
    case Some{Read{0n, rest}}: next(residue, False{}, rest)
    case Some{Read{1n++h, rest}}:
      C.offset(column_count(h, prior, residue, need), next(after_height(m, residue, 1n+h), need, rest))

def rank_into(+columns: Nat, +rows: Nat, +m: Nat, residue: Nat, need: Bool, suffixes: Suffixes(columns),
  word: Word(Nat.mul(columns, rows))) -> Maybe<&2, Nat>:
  match columns suffixes:
    case 0n value: C.leaf_rank(terminal_accept(residue, need))
    case 1n+c Layer{value, +lower}:
      +n = Nat.mul(c, rows)
      rank_column(n, m, residue, need, counts(c, lower), read_height(rows, n, word),
        rem => empty => rest => rank_into(c, rows, m, rem, empty, lower, rest))

def rank(+columns: Nat, +rows: Nat, codec: Codec<columns, rows>, word: Word(Nat.mul(columns, rows))) -> Maybe<&2, Nat>:
  Codec{mod, top} = codec
  rank_into(columns, rows, mod, 0n, True{}, top, word)

type Choice is Data:
  Choice{height: Nat, index: Nat}

def choose_in_cycle(fuel: Nat, bins: Bins, +height: Nat, route: C.Route) -> Maybe<&2, Choice>:
  match fuel route:
    case 0n _: None{}
    case 1n+k C.GoZero{id}: Some{Choice{height, id}}
    case 1n+k C.GoOne{id}:
      +next = rotate(bins)
      choose_in_cycle(k, next, 1n+height, C.route(lookup(next, 0n), id))

def choose_cycle(+bins: Bins, split: Nat & Nat) -> Maybe<&2, Choice>:
  (cycles, offset) = split
  +m = modulus(bins)
  choose_in_cycle(m, bins, 1n+Nat.mul(cycles, m), C.route(lookup(bins, 0n), offset))

def choose_positive(bins: Bins, id: Nat, weight: Nat) -> Maybe<&2, Choice>:
  match weight:
    case 0n: None{}
    case 1n+w: choose_cycle(bins, Nat.divmod(id, 1n+w))

def choose_after_zero(prior: Counts, residue: Nat, need: Bool, route: C.Route) -> Maybe<&2, Choice>:
  match route:
    case C.GoZero{id}: Some{Choice{0n, id}}
    case C.GoOne{id}:
      +bins = positive(with_empty(prior, need), residue)
      choose_positive(bins, id, total(bins))

def choose_column(+prior: Counts, +residue: Nat, need: Bool, id: Nat) -> Maybe<&2, Choice>:
  choose_after_zero(prior, residue, need, C.route(lookup(with_empty(prior, False{}), residue), id))

def emit(+rows: Nat, -n: Nat, +height: Nat, tail: Word(n)) -> Word(Nat.add(rows, n)):
  match rows:
    case 0n: tail
    case 1n+r: WCon{Nat.is_le(1n+r, height), emit(r, n, height, tail)}

def emit_result(+rows: Nat, -n: Nat, height: Nat, decoded: Maybe<&2, Word(n)>) -> Maybe<&2, Word(Nat.add(rows, n))>:
  match decoded:
    case None{}: None{}
    case Some{tail}: Some{emit(rows, n, height, tail)}

def select_height(+rows: Nat, -n: Nat, m: Nat, residue: Nat, need: Bool, +height: Nat, index: Nat, inside: Bool,
  next: Nat -> Bool -> Nat -> Maybe<&2, Word(n)>) -> Maybe<&2, Word(Nat.add(rows, n))>:
  match inside:
    case False{}: None{}
    case True{}: emit_result(rows, n, height, next(after_height(m, residue, height), need, index))

def select_column(+rows: Nat, -n: Nat, m: Nat, residue: Nat, need: Bool, choice: Maybe<&2, Choice>,
  next: Nat -> Bool -> Nat -> Maybe<&2, Word(n)>) -> Maybe<&2, Word(Nat.add(rows, n))>:
  match choice:
    case None{}: None{}
    case Some{Choice{0n, index}}: emit_result(rows, n, 0n, next(residue, False{}, index))
    case Some{Choice{1n++h, index}}:
      select_height(rows, n, m, residue, need, 1n+h, index, Nat.is_le(1n+h, rows), next)

def select_into(+columns: Nat, +rows: Nat, +m: Nat, +residue: Nat, +need: Bool, suffixes: Suffixes(columns),
  id: Nat) -> Maybe<&2, Word(Nat.mul(columns, rows))>:
  match columns suffixes:
    case 0n value: C.leaf_select(terminal_accept(residue, need), id)
    case 1n+c Layer{value, +lower}:
      +n = Nat.mul(c, rows)
      select_column(rows, n, m, residue, need, choose_column(counts(c, lower), residue, need, id),
        rem => empty => local => select_into(c, rows, m, rem, empty, lower, local))

def select_if(+columns: Nat, +rows: Nat, codec: Codec<columns, rows>, id: Nat, inside: Bool) ->
  Maybe<&2, Word(Nat.mul(columns, rows))>:
  match codec inside:
    case Codec{mod, top} False{}: None{}
    case Codec{mod, top} True{}: select_into(columns, rows, mod, 0n, True{}, top, id)

def select(+columns: Nat, +rows: Nat, +codec: Codec<columns, rows>, +id: Nat) -> Maybe<&2, Word(Nat.mul(columns, rows))>:
  select_if(columns, rows, codec, id, Nat.is_lt(id, size(columns, rows, codec)))

# Divide the remaining limit by each factor so the fit check never
# constructs a product beyond the native Nat range.
def power_fits(columns: Nat, +factor: Nat, limit: Nat) -> Bool:
  match columns:
    case 0n: Nat.is_lt(0n, limit)
    case 1n+c: power_fits(c, factor, Nat.div(limit, factor))

def ForKey(key: Catalog.Key) -> Data:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Codec<columns, rows>

def compile_if(+columns: Nat, +rows: Nat, fits: Bool) -> Maybe<&2, Codec<columns, rows>>:
  match fits:
    case True{}: Some{build(columns, rows)}
    case False{}: None{}

def compile_valid(+columns: Nat, +rows: Nat, valid: Bool) -> Maybe<&2, Codec<columns, rows>>:
  match valid:
    case False{}: None{}
    case True{}: compile_if(columns, rows, power_fits(columns, 1n+rows, Nat.mul(16777215n, 16777217n)))

def compile_raw(+key: Catalog.Key) -> Maybe<&2, ForKey(key)>:
  Catalog.CodecKey{Catalog.Dimensions{+columns, +playable}, +rows, +holes} = key
  compile_valid(columns, rows, Bool.and(Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes}), Nat.is_eq(holes, 0n)))

type Compiled<-key: Catalog.Key> is Data:
  Bound{codec: ForKey(key)}

def bind(-key: Catalog.Key, raw: Maybe<&2, ForKey(key)>) -> Maybe<&2, Compiled<key>>:
  match raw:
    case None{}: None{}
    case Some{codec}: Some{Bound{codec}}

def compile(+key: Catalog.Key) -> Maybe<&2, Compiled<key>>:
  bind(key, compile_raw(key))

def capacity(+key: Catalog.Key, compiled: Compiled<key>) -> Nat:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Bound{codec} = compiled
  size(columns, rows, codec)

def encode(+key: Catalog.Key, compiled: Compiled<key>, board: Catalog.Board(key)) -> Maybe<&2, Nat>:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Bound{codec} = compiled
  rank(columns, rows, codec, board)

def decode(+key: Catalog.Key, compiled: Compiled<key>, id: Nat) -> Maybe<&2, Catalog.Board(key)>:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Bound{codec} = compiled
  select(columns, rows, codec, id)
