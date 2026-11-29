# Streaming structural rules for the column-major, top-first board language.
# The remaining word length identifies the current cell inside its column.
import Base
import ./BoardCodec.bend as C
import ./Solid.bend as Solid
import ./CodecCatalog.bend as Catalog

type Rules is Data:
  Rules{rows: Nat, modulus: U32}

type State is Data:
  Rejected{}
  Live{common: U32, occupied: U32, current: U32, holes_left: U32, residue: U32}

def rules(key: Catalog.Key) -> Rules:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Rules{rows, U32.from_nat(Catalog.cell_modulus(Nat.mod(columns, 4n)))}

def initial(key: Catalog.Key) -> State:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, +rows, holes} = key
  Live{U32.sub(U32.shln(1, rows), 1), 0, 0, U32.from_nat(Nat.min(holes, Nat.mul(columns, rows))), 0}

def complete_column(close: Bool, common: U32, occupied: U32, +current: U32, left: U32, residue: U32) -> State:
  match close:
    case False{}: Live{common, occupied, current, left, residue}
    case True{}: Live{U32.and(common, current), U32.or(occupied, current), 0, left, residue}

def inc_residue(wrapped: Bool, next: U32) -> U32:
  match wrapped:
    case False{}: next
    case True{}: 0

def one_residue(+residue: U32, modulus: U32) -> U32:
  +next = U32.add(residue, 1)
  inc_residue(U32.is_eq(next, modulus), next)

def append_cell(bit: Bool, column: U32) -> U32:
  match bit:
    case False{}: U32.shln(column, 1n)
    case True{}: U32.or(U32.shln(column, 1n), 1)

def place_zero(hole: Bool, budget_empty: Bool, close: Bool, common: U32, occupied: U32,
  current: U32, left: U32, residue: U32) -> State:
  match hole budget_empty:
    case False{} _: complete_column(close, common, occupied, append_cell(False{}, current), left, residue)
    case True{} True{}: Rejected{}
    case True{} False{}: complete_column(close, common, occupied, append_cell(False{}, current), U32.sub(left, 1), residue)

# Split the cells after the current cell into untouched columns and
# unread cells in its column. The count queries also include the current cell.
def split_remaining(rows: Nat, after_cell: Nat) -> Nat & Nat:
  Nat.divmod(after_cell, rows)

def previous_cell(quota: Nat, suffix: Nat, after: Nat) -> Nat & Nat:
  match after:
    case 0n: (Nat.sub(suffix, 1n), quota)
    case 1n+k: (suffix, k)

# Move the split of a positive length back by one cell.
def previous_split(quota: Nat, parts: Nat & Nat) -> Nat & Nat:
  (suffix, after) = parts
  previous_cell(quota, suffix, after)

def closes_column(rows: Nat, after_cell: Nat) -> Bool:
  Nat.is_eq(Nat.mod(after_cell, rows), 0n)

def step(rules: Rules, remaining: Nat, state: State, bit: Bool) -> State:
  match rules state bit:
    case Rules{rows, modulus} Rejected{} _: Rejected{}
    case Rules{rows, modulus} Live{common, occupied, +current, +left, residue} False{}:
      place_zero(U32.is_ne(current, 0), U32.is_zero(left), closes_column(rows, remaining),
        common, occupied, current, left, residue)
    case Rules{rows, modulus} Live{common, occupied, current, left, residue} True{}:
      complete_column(closes_column(rows, remaining), common, occupied,
        append_cell(True{}, current), left, one_residue(residue, modulus))

def accepts(state: State) -> Bool:
  match state:
    case Rejected{}: False{}
    case Live{common, occupied, current, left, residue}:
      Bool.and(U32.is_zero(common), Bool.and(Solid.column_prefix(occupied), U32.is_zero(residue)))

def rejected(+n: Nat) -> C.Table<n>:
  match n:
    case 0n: C.leaf(False{})
    case 1n+k:
      +suffix = rejected(k)
      C.fork(k, suffix, suffix)

def reference(+n: Nat, +rules: Rules, +state: State) -> C.Table<n>:
  match n state:
    case 0n current: C.leaf(accepts(current))
    case 1n+k Rejected{}: rejected(1n+k)
    case 1n+k Live{a, b, c, d, e}:
      +live = {Live{a, b, c, d, e} : State}
      C.fork(k, reference(k, rules, step(rules, k, live, False{})), reference(k, rules, step(rules, k, live, True{})))

# The scalar count specification prunes rejection without building a tree.
def mass(+n: Nat, +rules: Rules, +state: State) -> Nat:
  match n state:
    case _ Rejected{}: 0n
    case 0n current: C.size(accepts(current))
    case 1n+k Live{a, b, c, d, e}:
      +live = {Live{a, b, c, d, e} : State}
      Nat.add(mass(k, rules, step(rules, k, live, False{})), mass(k, rules, step(rules, k, live, True{})))

def evaluate(+n: Nat, +rules: Rules, state: State, word: Word(n)) -> Bool:
  match n word:
    case 0n WNil{}: accepts(state)
    case 1n+k WCon{bit, tail}: evaluate(k, rules, step(rules, k, state, bit), tail)
