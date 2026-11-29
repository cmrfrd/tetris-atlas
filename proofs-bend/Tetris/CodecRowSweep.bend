# Count column-major suffixes by scanning their rows from top to bottom.
# Untouched columns are interchangeable for counting. Keep the started
# column count, the first column's status, the holes spent and cell residue.
import Base
import ./BoardCodec.bend as Board
import ./CodecCatalog.bend as Catalog
import ./CodecCounting.bend as Count
import ./CodecFactored.bend as Factored
import ./CodecResidual.bend as Residual
import ./CodecFactors.bend as Factors
import ./CodecPacked.bend as Packed
import ./CodecFreeRows.bend as Free

type Bounds is Data:
  Limits{suffix: Nat, cap: Nat, modulus: Nat}

type State is Data:
  State{active: Nat, first: Bool, holes: Nat, residue: Nat}

def groups(+suffix: Nat) -> Nat:
  Nat.mul(1n+suffix, 2n)

def size(bounds: Bounds) -> Nat:
  Limits{suffix, cap, modulus} = bounds
  Nat.mul(groups(suffix), Nat.mul(1n+cap, modulus))

def slot(bounds: Bounds, state: State) -> Nat:
  Limits{suffix, cap, modulus} = bounds
  State{active, first, holes, residue} = state
  group = Packed.join_links(2n, Free.flag(first), active)
  Packed.join_links(modulus, residue, Packed.join_links(1n+cap, holes, group))

def address(bounds: Bounds, state: State) -> U32:
  U32.from_nat(slot(bounds, state))

def read_bit(bit: Nat) -> Bool:
  Nat.is_eq(bit, 1n)

def recover_group(holes: Nat, residue: Nat, group: Nat & Nat) -> State:
  (active, first) = group
  State{active, read_bit(first), holes, residue}

def recover_holes(residue: Nat, parts: Nat & Nat) -> State:
  (group, holes) = parts
  recover_group(holes, residue, Nat.divmod(group, 2n))

def recover(+cap: Nat, parts: Nat & Nat) -> State:
  (base, residue) = parts
  recover_holes(residue, Nat.divmod(base, 1n+cap))

def sum_at(~D: Data, ~add: D -> D -> D, index: U32, mass: D, entry: Array<D> & D) -> Array<D>:
  (table, saved) = entry
  Array.set(D, table, index, add(saved, mass))

def add_mass(~D: Data, ~add: D -> D -> D, +index: U32, mass: D, target: Array<D>) -> Array<D>:
  sum_at(~D, ~add, index, mass, Array.get(D, target, index))

type Change<-D: Data> is Data:
  Change{active: Nat, occupied: Nat, holes: Nat, ways: D}

def land(~D: Data, ~add: D -> D -> D, allowed: Bool, +bounds: Bounds, active: Nat, first: Bool, holes: Nat, cells: Nat, residue: Nat,
  mass: D, target: Array<D>) -> Array<D>:
  match allowed:
    case False{}: target
    case True{}:
      Limits{suffix, cap, modulus} = bounds
      add_mass(~D, ~add, address(bounds, State{active, first, holes, Nat.mod(Nat.add(residue, cells), modulus)}), mass, target)

def transfer(~D: Data, ~add: D -> D -> D, allowed: Bool, +bounds: Bounds, row: Free.Row, state: State, change: Change<D>,
  +fill_first: Bool, target: Array<D>) -> Array<D>:
  match allowed:
    case False{}: target
    case True{}:
      Limits{suffix, cap, modulus} = bounds
      Free.Row{allow_zero, allow_one, full, seen, above} = row
      State{+active, +first, holes, residue} = state
      Change{next, cells, debit, ways} = change
      +spent = Nat.add(Nat.add(holes, debit), Free.flag(Bool.and(first, Bool.not(fill_first))))
      +occupied = Nat.add(cells, Free.flag(fill_first))
      seen_above = Bool.or(above, Bool.or(first, Nat.is_lt(0n, active)))
      fits = Bool.and(Nat.is_le(spent, cap), Free.allows_row(1n+suffix, occupied, full, seen, seen_above))
      land(~D, ~add, fits, bounds, next, Bool.or(first, fill_first), spent, occupied, residue, ways, target)

def transfer_first(~D: Data, ~add: D -> D -> D, +bounds: Bounds, +row: Free.Row, +state: State, +change: Change<D>, target: Array<D>) -> Array<D>:
  Free.Row{zero, one, full, seen, above} = row
  after_zero = transfer(~D, ~add, zero, bounds, row, state, change, False{}, target)
  transfer(~D, ~add, one, bounds, row, state, change, True{}, after_zero)

# Choose how many of the not-yet-started columns receive their first cell.
def start_columns(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D,
  left: Nat, +opened: Nat, +weight: Nat, +kept: Nat, +dropped: Nat, +mass: D,
  +bounds: Bounds, +row: Free.Row, +state: State, target: Array<D>) -> Array<D>:
  match left:
    case 0n:
      State{active, first, holes, residue} = state
      transfer_first(~D, ~add, bounds, row, state, Change{Nat.add(active, opened), Nat.add(kept, opened), dropped,
        scale(weight, mass)}, target)
    case 1n++k:
      State{active, first, holes, residue} = state
      written = transfer_first(~D, ~add, bounds, row, state,
        Change{Nat.add(active, opened), Nat.add(kept, opened), dropped, scale(weight, mass)}, target)
      start_columns(~D, ~add, ~scale, k, 1n+opened, Factors.next_choose(weight, 1n+k, opened), kept, dropped, mass, bounds, row, state, written)

# Choose holes among the already-started columns, through the available cap.
def use_columns(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D,
  left: Nat, +dropped: Nat, +weight: Nat, +mass: D,
  +bounds: Bounds, +row: Free.Row, +state: State, target: Array<D>) -> Array<D>:
  match left:
    case 0n:
      Limits{suffix, cap, modulus} = bounds
      State{+active, first, holes, residue} = state
      start_columns(~D, ~add, ~scale, Nat.sub(suffix, active), 0n, 1n, Nat.sub(active, dropped), dropped, scale(weight, mass),
        bounds, row, state, target)
    case 1n+k:
      Limits{suffix, cap, modulus} = bounds
      State{+active, first, holes, residue} = state
      +kept = Nat.sub(active, dropped)
      written = start_columns(~D, ~add, ~scale, Nat.sub(suffix, active), 0n, 1n, kept, dropped, scale(weight, mass),
        bounds, row, state, target)
      use_columns(~D, ~add, ~scale, k, 1n+dropped, Factors.next_choose(weight, kept, dropped), mass, bounds, row, state, written)

def room(cap: Nat, state: State) -> Nat:
  State{active, first, holes, residue} = state
  Nat.min(active, Nat.sub(cap, holes))

def distribute(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D,
  empty: Bool, mass: D, index: Nat, +bounds: Bounds, row: Free.Row, target: Array<D>) -> Array<D>:
  match empty:
    case True{}: target
    case False{}:
      Limits{suffix, +cap, modulus} = bounds
      +state = recover(cap, Nat.divmod(index, modulus))
      use_columns(~D, ~add, ~scale, room(cap, state), 0n, 1n, mass, bounds, row, state, target)

def distribute_source(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~is_zero: D -> Bool,
  index: Nat, bounds: Bounds, row: Free.Row, entry: Array<D> & D, target: Array<D>) ->
  Array<D> & Array<D>:
  (rest, +mass) = entry
  (rest, distribute(~D, ~add, ~scale, is_zero(mass), mass, index, bounds, row, target))

def advance(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~is_zero: D -> Bool,
  left: Nat, +index: Nat, +bounds: Bounds, +row: Free.Row, layers: Array<D> & Array<D>) -> Array<D>:
  match left:
    case 0n:
      (source, target) = layers
      target
    case 1n+k:
      (source, target) = layers
      next = distribute_source(~D, ~add, ~scale, ~is_zero, index, bounds, row,
        Array.get(D, source, U32.from_nat(index)), target)
      advance(~D, ~add, ~scale, ~is_zero, k, 1n+index, bounds, row, next)

def scan(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~is_zero: D -> Bool, ~lift: Nat -> D,
  rows: Nat, +bounds: Bounds, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  source: Array<D>) -> Array<D>:
  match rows:
    case 0n: source
    case 1n++k:
      +slots = size(bounds)
      next = advance(~D, ~add, ~scale, ~is_zero, slots, 0n, bounds, Free.row_masks(k, ones, zeros, common, occupied),
        (source, Array.new(D, Packed.slot_depth(slots), lift(0n))))
      scan(~D, ~add, ~scale, ~is_zero, ~lift, k, bounds, ones, zeros, common, occupied, next)

def total(~D: Data, ~add: D -> D -> D, left: Nat, +stride: Nat, +index: Nat, entry: Array<D> & D, acc: D) -> D:
  match left:
    case 0n:
      (rest, value) = entry
      add(acc, value)
    case 1n+k:
      (rest, value) = entry
      +next = Nat.add(index, stride)
      total(~D, ~add, k, stride, next, Array.get(D, rest, U32.from_nat(next)), add(acc, value))

def finish(~D: Data, ~add: D -> D -> D, +bounds: Bounds, +need: Nat, table: Array<D>, zero: D) -> D:
  Limits{suffix, cap, modulus} = bounds
  total(~D, ~add, Nat.sub(Nat.mul(groups(suffix), 1n+cap), 1n), modulus, need, Array.get(D, table, U32.from_nat(need)), zero)

def count_rows(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~free_scale: Nat -> D -> D, ~is_zero: D -> Bool, ~lift: Nat -> D,
  constrained: Bool, rows: Nat, +bounds: Bounds, need: Nat, ones: U32, zeros: U32, common: U32, occupied: U32) -> D:
  match constrained:
    case False{}:
      Limits{suffix, cap, modulus} = bounds
      Free.count(~D, ~add, ~free_scale, ~lift, rows, suffix, modulus, need, ones, zeros, common, occupied)
    case True{}:
      initial = Array.set(D, Array.new(D, Packed.slot_depth(size(bounds)), lift(0n)), 0, lift(1n))
      finish(~D, ~add, bounds, need, scan(~D, ~add, ~scale, ~is_zero, ~lift, rows, bounds, ones, zeros, common, occupied, initial), lift(0n))

def tracks_holes(rows: Nat, suffix: Nat, cap: Nat) -> Bool:
  Nat.is_lt(cap, Nat.mul(1n+suffix, Nat.sub(rows, 1n)))

def column_pending_empty(open: Nat) -> Nat:
  match open:
    case 0n: 0n
    case 1n+k: k

def column_pending(+open: Nat, started: Bool) -> Nat:
  match started:
    case True{}: open
    case False{}: column_pending_empty(open)

def pending_holes(rows: Nat, suffix: Nat, open: Nat, started: Bool) -> Nat:
  Nat.add(column_pending(open, started), Nat.mul(suffix, Nat.sub(rows, 1n)))

def tracks_pending_holes(rows: Nat, suffix: Nat, open: Nat, started: Bool, left: Nat) -> Bool:
  Nat.is_lt(left, pending_holes(rows, suffix, open, started))

def count_prefix(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~free_scale: Nat -> D -> D, ~is_zero: D -> Bool, ~lift: Nat -> D,
  +rows: Nat, open: Nat, started: Bool, left: Nat, prefix: Factored.Prefix) -> D:
  Factored.TailFactors{+modulus, +suffix, +cap, need, ones, zeros, common, occupied, cache} = prefix
  # The restored rectangle bound and the unread-cell bound each suffice.
  constrained = Bool.and(tracks_holes(rows, suffix, cap), tracks_pending_holes(rows, suffix, open, started, left))
  count_rows(~D, ~add, ~scale, ~free_scale, ~is_zero, ~lift, constrained,
    rows, Limits{suffix, cap, modulus}, need, ones, zeros, common, occupied)

def live_count(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~free_scale: Nat -> D -> D, ~is_zero: D -> Bool, ~lift: Nat -> D,
  suffix_and_offset: Nat & Nat, +rules: Residual.Rules, common: U32, occupied: U32,
  +current: U32, +left: U32, residue: U32) -> D:
  (suffix, +offset) = suffix_and_offset
  Residual.Rules{+rows, modulus} = rules
  count_prefix(~D, ~add, ~scale, ~free_scale, ~is_zero, ~lift, rows, 1n+offset, U32.is_ne(current, 0), U32.to_nat(left),
    Factored.prefix_factors(rows, U32.to_nat(modulus), suffix, 1n+offset, common, occupied, current, left, residue, Factors.OnDemand{}))

def count_with(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~free_scale: Nat -> D -> D, ~is_zero: D -> Bool, ~lift: Nat -> D,
  rules: Residual.Rules, remaining: Nat, state: Residual.State) -> D:
  match rules remaining state:
    case Residual.Rules{rows, modulus} _ Residual.Rejected{}: lift(0n)
    case Residual.Rules{rows, modulus} 0n live: lift(Board.size(Residual.accepts(live)))
    case Residual.Rules{+rows, +modulus} 1n++k Residual.Live{common, occupied, current, left, residue}:
      live_count(~D, ~add, ~scale, ~free_scale, ~is_zero, ~lift, Residual.split_remaining(rows, k),
        Residual.Rules{rows, modulus}, common, occupied, current, left, residue)

def scalar(value: Nat) -> Nat:
  value

def scalar_zero(value: Nat) -> Bool:
  Nat.is_eq(value, 0n)

def scalar_add(left: Nat, right: Nat) -> Nat:
  Nat.add(left, right)

def scalar_scale(factor: Nat, value: Nat) -> Nat:
  Nat.mul(factor, value)

def count(rules: Residual.Rules, remaining: Nat, state: Residual.State) -> Nat:
  count_with(~Nat, ~scalar_add, ~scalar_scale, ~scalar_scale, ~scalar_zero, ~scalar, rules, remaining, state)

type Cursor is Data:
  Cursor{rules: Residual.Rules, state: Residual.State}

def step(remaining: Nat, cursor: Cursor, bit: Bool) -> Cursor:
  Cursor{+rules, state} = cursor
  Cursor{rules, Residual.step(rules, remaining, state, bit)}

def accepts(cursor: Cursor) -> Bool:
  Cursor{rules, state} = cursor
  Residual.accepts(state)

def mass(remaining: Nat, cursor: Cursor) -> Nat:
  Cursor{rules, state} = cursor
  count(rules, remaining, state)

type Codec<-key: Catalog.Key> is Data:
  Plan{initial: Cursor, capacity: Nat}

def within_native(+key: Catalog.Key) -> Bool:
  Bool.and(Catalog.valid(key), Nat.is_le(Catalog.width(key), 47n))

def compile_if(+key: Catalog.Key, allowed: Bool) -> Maybe<&2, Codec<key>>:
  match allowed:
    case False{}: None{}
    case True{}:
      +initial = {Cursor{Residual.rules(key), Residual.initial(key)} : Cursor}
      Some{Plan{initial, mass(Catalog.width(key), initial)}}

def compile(+key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  compile_if(key, within_native(key))

def capacity(-key: Catalog.Key, codec: Codec<key>) -> Nat:
  Plan{initial, total} = codec
  total

def encode(key: Catalog.Key, codec: Codec<key>, word: Catalog.Board(key)) -> Maybe<&2, Nat>:
  Plan{initial, total} = codec
  Count.rank(~Cursor, ~step, ~accepts, ~mass, Catalog.width(key), initial, word)

def decode_if(+n: Nat, initial: Cursor, id: Nat, fits: Bool) -> Maybe<&2, Word(n)>:
  match fits:
    case False{}: None{}
    case True{}: Count.select(~Cursor, ~step, ~accepts, ~mass, n, initial, id)

def decode(key: Catalog.Key, codec: Codec<key>, +id: Nat) -> Maybe<&2, Catalog.Board(key)>:
  Plan{initial, total} = codec
  decode_if(Catalog.width(key), initial, id, Nat.is_lt(id, total))
