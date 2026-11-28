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

type Bounds is Data:
  Limits{suffix: Nat, cap: Nat, modulus: Nat}

type Row is Data:
  Row{
    allow_zero: Bool, allow_one: Bool,
    completed_full: Bool, completed_occupied: Bool, completed_above: Bool
  }

def allows_row(+width: Nat, +occupied: Nat, full: Bool, seen_here: Bool, seen_above: Bool) -> Bool:
  Bool.and(Bool.not(Bool.and(full, Nat.is_eq(occupied, width))),
    Bool.or(Bool.or(seen_here, Nat.is_lt(0n, occupied)), Bool.not(seen_above)))

def row_masks(+row: Nat, ones: U32, zeros: U32, common: U32, +occupied: U32) -> Row:
  +bit = U32.shln(1, row)
  Row{U32.is_zero(U32.and(ones, bit)), U32.is_zero(U32.and(zeros, bit)),
    U32.is_ne(U32.and(common, bit), 0), U32.is_ne(U32.and(occupied, bit), 0),
    U32.is_ne(U32.shrn(occupied, 1n+row), 0)}

def flag(bit: Bool) -> Nat:
  match bit:
    case False{}: 0n
    case True{}: 1n

type State is Data:
  State{active: Nat, first: Bool, holes: Nat, residue: Nat}

def groups(+suffix: Nat) -> Nat:
  Nat.mul(2n, 1n+suffix)

def size(bounds: Bounds) -> Nat:
  Limits{suffix, cap, modulus} = bounds
  Nat.mul(groups(suffix), Nat.mul(1n+cap, modulus))

def address(bounds: Bounds, state: State) -> U32:
  Limits{suffix, cap, modulus} = bounds
  State{active, first, holes, residue} = state
  group = Nat.add(Nat.mul(2n, active), flag(first))
  U32.from_nat(Nat.add(Nat.mul(Nat.add(Nat.mul(group, 1n+cap), holes), modulus), residue))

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

def sum_at(index: U32, mass: Nat, entry: Array<Nat> & Nat) -> Array<Nat>:
  (table, saved) = entry
  Array.set(Nat, table, index, Nat.add(saved, mass))

def add_mass(+index: U32, mass: Nat, target: Array<Nat>) -> Array<Nat>:
  sum_at(index, mass, Array.get(Nat, target, index))

type Change is Data:
  Change{active: Nat, occupied: Nat, holes: Nat, ways: Nat}

def land(allowed: Bool, +bounds: Bounds, active: Nat, first: Bool, holes: Nat, cells: Nat, residue: Nat,
  mass: Nat, target: Array<Nat>) -> Array<Nat>:
  match allowed:
    case False{}: target
    case True{}:
      Limits{suffix, cap, modulus} = bounds
      add_mass(address(bounds, State{active, first, holes, Nat.mod(Nat.add(residue, cells), modulus)}), mass, target)

def transfer(allowed: Bool, +bounds: Bounds, row: Row, state: State, change: Change,
  +fill_first: Bool, target: Array<Nat>) -> Array<Nat>:
  match allowed:
    case False{}: target
    case True{}:
      Limits{suffix, cap, modulus} = bounds
      Row{allow_zero, allow_one, full, seen, above} = row
      State{+active, +first, holes, residue} = state
      Change{next, cells, debit, ways} = change
      +spent = Nat.add(Nat.add(holes, debit), flag(Bool.and(first, Bool.not(fill_first))))
      +occupied = Nat.add(cells, flag(fill_first))
      seen_above = Bool.or(above, Bool.or(first, Nat.is_lt(0n, active)))
      fits = Bool.and(Nat.is_le(spent, cap), allows_row(1n+suffix, occupied, full, seen, seen_above))
      land(fits, bounds, next, Bool.or(first, fill_first), spent, occupied, residue, ways, target)

def transfer_first(+bounds: Bounds, +row: Row, +state: State, +change: Change, target: Array<Nat>) -> Array<Nat>:
  Row{zero, one, full, seen, above} = row
  after_zero = transfer(zero, bounds, row, state, change, False{}, target)
  transfer(one, bounds, row, state, change, True{}, after_zero)

# Choose how many of the not-yet-started columns receive their first cell.
def start_columns(left: Nat, +opened: Nat, +weight: Nat, +kept: Nat, +dropped: Nat, +mass: Nat,
  +bounds: Bounds, +row: Row, +state: State, target: Array<Nat>) -> Array<Nat>:
  match left:
    case 0n:
      State{active, first, holes, residue} = state
      transfer_first(bounds, row, state, Change{Nat.add(active, opened), Nat.add(kept, opened), dropped,
        Nat.mul(weight, mass)}, target)
    case 1n++k:
      State{active, first, holes, residue} = state
      written = transfer_first(bounds, row, state,
        Change{Nat.add(active, opened), Nat.add(kept, opened), dropped, Nat.mul(weight, mass)}, target)
      start_columns(k, 1n+opened, Factors.next_choose(weight, 1n+k, opened), kept, dropped, mass, bounds, row, state, written)

# Choose holes among the already-started columns, through the available cap.
def use_columns(left: Nat, +dropped: Nat, +weight: Nat, +mass: Nat,
  +bounds: Bounds, +row: Row, +state: State, target: Array<Nat>) -> Array<Nat>:
  match left:
    case 0n:
      Limits{suffix, cap, modulus} = bounds
      State{+active, first, holes, residue} = state
      start_columns(Nat.sub(suffix, active), 0n, 1n, Nat.sub(active, dropped), dropped, Nat.mul(weight, mass),
        bounds, row, state, target)
    case 1n+k:
      Limits{suffix, cap, modulus} = bounds
      State{+active, first, holes, residue} = state
      +kept = Nat.sub(active, dropped)
      written = start_columns(Nat.sub(suffix, active), 0n, 1n, kept, dropped, Nat.mul(weight, mass),
        bounds, row, state, target)
      use_columns(k, 1n+dropped, Factors.next_choose(weight, kept, dropped), mass, bounds, row, state, written)

def room(cap: Nat, state: State) -> Nat:
  State{active, first, holes, residue} = state
  Nat.min(active, Nat.sub(cap, holes))

def distribute(+mass: Nat, index: Nat, +bounds: Bounds, row: Row, target: Array<Nat>) -> Array<Nat>:
  match mass:
    case 0n: target
    case 1n+k:
      Limits{suffix, +cap, modulus} = bounds
      +state = recover(cap, Nat.divmod(index, modulus))
      use_columns(room(cap, state), 0n, 1n, 1n+k, bounds, row, state, target)

def distribute_source(index: Nat, bounds: Bounds, row: Row, entry: Array<Nat> & Nat, target: Array<Nat>) ->
  Array<Nat> & Array<Nat>:
  (rest, mass) = entry
  (rest, distribute(mass, index, bounds, row, target))

def advance(left: Nat, +index: Nat, +bounds: Bounds, +row: Row, layers: Array<Nat> & Array<Nat>) -> Array<Nat>:
  match left:
    case 0n:
      (source, target) = layers
      target
    case 1n+k:
      (source, target) = layers
      advance(k, 1n+index, bounds, row, distribute_source(index, bounds, row, Array.get(Nat, source, U32.from_nat(index)), target))

def scan(rows: Nat, +bounds: Bounds, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  source: Array<Nat>) -> Array<Nat>:
  match rows:
    case 0n: source
    case 1n++k:
      +slots = size(bounds)
      next = advance(slots, 0n, bounds, row_masks(k, ones, zeros, common, occupied),
        (source, Array.new(Nat, Packed.slot_depth(slots), 0n)))
      scan(k, bounds, ones, zeros, common, occupied, next)

def total(left: Nat, +stride: Nat, +index: Nat, entry: Array<Nat> & Nat, acc: Nat) -> Nat:
  match left:
    case 0n:
      (rest, value) = entry
      Nat.add(acc, value)
    case 1n+k:
      (rest, value) = entry
      +next = Nat.add(index, stride)
      total(k, stride, next, Array.get(Nat, rest, U32.from_nat(next)), Nat.add(acc, value))

def finish(+bounds: Bounds, +need: Nat, table: Array<Nat>) -> Nat:
  Limits{suffix, cap, modulus} = bounds
  total(Nat.sub(Nat.mul(groups(suffix), 1n+cap), 1n), modulus, need, Array.get(Nat, table, U32.from_nat(need)), 0n)

def count_prefix(rows: Nat, prefix: Factored.Prefix) -> Nat:
  Factored.TailFactors{+modulus, +suffix, +cap, need, ones, zeros, common, occupied, cache} = prefix
  +bounds = {Limits{suffix, cap, modulus} : Bounds}
  initial = Array.set(Nat, Array.new(Nat, Packed.slot_depth(size(bounds)), 0n), 0, 1n)
  finish(bounds, need, scan(rows, bounds, ones, zeros, common, occupied, initial))

def live_count(suffix_and_offset: Nat & Nat, +rules: Residual.Rules, common: U32, occupied: U32,
  current: U32, left: U32, residue: U32) -> Nat:
  (suffix, offset) = suffix_and_offset
  Residual.Rules{+rows, modulus} = rules
  count_prefix(rows, Factored.prefix_factors(rows, U32.to_nat(modulus), suffix, 1n+offset, common, occupied,
    current, left, residue, Factors.OnDemand{}))

def count(rules: Residual.Rules, remaining: Nat, state: Residual.State) -> Nat:
  match rules remaining state:
    case Residual.Rules{rows, modulus} _ Residual.Rejected{}: 0n
    case Residual.Rules{rows, modulus} 0n live: Board.size(Residual.accepts(live))
    case Residual.Rules{+rows, +modulus} 1n++k Residual.Live{common, occupied, current, left, residue}:
      live_count(Nat.divmod(k, rows), Residual.Rules{rows, modulus}, common, occupied, current, left, residue)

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
