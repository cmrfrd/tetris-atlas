# Zero-hole count provider for even occupancy. Instead of a tree it keeps
# four completion counts per column boundary. Each pair of positive heights
# contributes one even and one odd choice.
import Base
import ./CodecCounting.bend as F
import ./CodecHoleFree.bend as H

type Counts is Data:
  Counts{even: Nat, odd: Nat, even_need_empty: Nat, odd_need_empty: Nat}

def terminal_counts() -> Counts:
  Counts{1n, 0n, 0n, 0n}

def lookup(available: Counts, odd: Bool, need_empty: Bool) -> Nat:
  match available odd need_empty:
    case Counts{e, o, ne, no} False{} False{}: e
    case Counts{e, o, ne, no} True{} False{}: o
    case Counts{e, o, ne, no} False{} True{}: ne
    case Counts{e, o, ne, no} True{} True{}: no

def odd_tail(extra: Nat, zero: Nat, odd: Nat) -> Nat:
  match extra:
    case 0n: zero
    case 1n+r: Nat.add(odd, zero)

def height_mass(split: Nat & Nat, zero: Nat, even: Nat, +odd: Nat) -> Nat:
  (pairs, extra) = split
  unpaired = odd_tail(extra, zero, odd)
  Nat.add(Nat.mul(pairs, Nat.add(even, odd)), unpaired)

def height_sum(rows: Nat, zero: Nat, even: Nat, odd: Nat) -> Nat:
  height_mass(Nat.divmod(rows, 2n), zero, even, odd)

def column_count(rows: Nat, +prior: Counts, +odd: Bool, +need_empty: Bool) -> Nat:
  height_sum(rows, lookup(prior, odd, False{}), lookup(prior, odd, need_empty), lookup(prior, Bool.not(odd), need_empty))

def add_column(+rows: Nat, +prior: Counts) -> Counts:
  Counts{column_count(rows, prior, False{}, False{}), column_count(rows, prior, True{}, False{}),
    column_count(rows, prior, False{}, True{}), column_count(rows, prior, True{}, True{})}

# Build the four root weights with one count profile per step and no suffix chain.
def count_only(+columns: Nat, +rows: Nat) -> Counts:
  match columns:
    case 0n: terminal_counts()
    case 1n+c: add_column(rows, count_only(c, rows))

type Suffixes is Data:
  End{}
  Layer{count: Counts, earlier: Suffixes}

def counts(suffixes: Suffixes) -> Counts:
  match suffixes:
    case End{}: terminal_counts()
    case Layer{count, earlier}: count

def extend(rows: Nat, +earlier: Suffixes) -> Suffixes:
  Layer{add_column(rows, counts(earlier)), earlier}

def build(columns: Nat, +rows: Nat) -> Suffixes:
  match columns:
    case 0n: End{}
    case 1n+c: extend(rows, build(c, rows))

type Cursor is Data:
  Reject{}
  Finished{odd: Bool, need_empty: Bool}
  Column{cap: Nat, left: Nat, lower: Suffixes, odd: Bool, need_empty: Bool, forced: Bool}

def enter(+cap: Nat, suffixes: Suffixes, odd: Bool, need_empty: Bool) -> Cursor:
  match cap suffixes:
    case _ End{}: Finished{odd, need_empty}
    case 0n Layer{value, lower}: Finished{odd, False{}}
    case 1n+r Layer{value, lower}: Column{1n+r, 1n+r, lower, odd, need_empty, False{}}

def initial(columns: Nat, +rows: Nat) -> Cursor:
  enter(rows, build(columns, rows), False{}, True{})

def advance(cap: Nat, left: Nat, lower: Suffixes, odd: Bool, need_empty: Bool, forced: Bool) -> Cursor:
  match left:
    case 0n: enter(cap, lower, odd, need_empty)
    case 1n+r: Column{cap, 1n+r, lower, odd, need_empty, forced}

def zero(cap: Nat, left: Nat, lower: Suffixes, odd: Bool, need: Bool) -> Cursor:
  match left:
    case 0n: enter(cap, lower, odd, False{})
    case 1n+r: Column{cap, 1n+r, lower, odd, need, False{}}

def odd_rows(rows: Nat) -> Bool:
  Nat.is_lt(0n, Nat.mod(rows, 2n))

def first_one(cap: Nat, +left: Nat, lower: Suffixes, odd: Bool, need: Bool) -> Cursor:
  advance(cap, left, lower, H.flip(odd, odd_rows(1n+left)), need, True{})

def step(remaining: Nat, state: Cursor, bit: Bool) -> Cursor:
  match state bit:
    case Reject{} _: Reject{}
    case Finished{odd, need} _: Reject{}
    case Column{cap, 0n, lower, odd, need, forced} _: Reject{}
    case Column{cap, 1n+r, lower, odd, need, True{}} False{}: Reject{}
    case Column{cap, 1n+r, lower, odd, need, True{}} True{}:
      advance(cap, r, lower, odd, need, True{})
    case Column{cap, 1n+r, lower, odd, need, False{}} True{}:
      first_one(cap, r, lower, odd, need)
    case Column{cap, 1n+r, lower, odd, need, False{}} False{}:
      zero(cap, r, lower, odd, need)

def accepts(state: Cursor) -> Bool:
  match state:
    case Finished{odd, need}: Bool.and(Bool.not(odd), Bool.not(need))
    case _: False{}

def count(remaining: Nat, state: Cursor) -> Nat:
  match state:
    case Reject{}: 0n
    case Finished{odd, need}: lookup(terminal_counts(), odd, need)
    case Column{cap, left, lower, odd, need, True{}}: lookup(counts(lower), odd, need)
    case Column{cap, left, lower, odd, need, False{}}: column_count(left, counts(lower), odd, need)

def rank(n: Nat, state: Cursor, word: Word(n)) -> Maybe<&2, Nat>:
  F.rank(~Cursor, ~step, ~accepts, ~count, n, state, word)

def select(n: Nat, state: Cursor, index: Nat) -> Maybe<&2, Word(n)>:
  F.select(~Cursor, ~step, ~accepts, ~count, n, state, index)
