import Base
import ./CodecFactorOrderLaws.bend as Position
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecWide.bend as Division
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Game.bend as Game

# 42. Streaming prefix charges

# Guarantees: the suffix counters recover the full column count and the cells still unread after the current cell.
# Why it matters: prefix reconstruction needs one plus the latter value for the unfinished column mask.
law codec_residual_split_remaining_exact:
  for +quota: Nat
  for +suffix: Nat
  for +after: Nat
  for fits: {Nat.is_le(after, quota) == True{} : Bool}
  {Residual.split_remaining(1n+quota, Nat.add(Nat.mul(suffix, 1n+quota), after)) == (suffix, after) : Nat & Nat}

# Guarantees: every remaining length reconstructs exactly from the executable split.
# Why it matters: the split represents the same length even for empty suffixes and exact column multiples.
law codec_residual_split_reconstructs:
  for +quota: Nat
  for +length: Nat
  {Division.collapse(1n+quota, Residual.split_remaining(1n+quota, length)) == length : Nat}

# Guarantees: every executable split leaves fewer than one column of unread cells.
# Why it matters: one plus the returned offset always lies within the height of the current column.
law codec_residual_split_offset_fits:
  for +quota: Nat
  for +length: Nat
  {Nat.is_le(Nat.mod.go(Residual.split_remaining(1n+quota, length)), quota) == True{} : Bool}

def catalog_suffix(key: Catalog.Key, after_cell: Nat) -> Nat:
  Catalog.CodecKey{game, rows, holes} = key
  Nat.div.go(Residual.split_remaining(rows, after_cell))

# Guarantees: any nonempty query within a valid catalog board has at most thirteen complete untouched columns.
# Why it matters: the current cell already occupies one column of a board at most fourteen columns wide.
law codec_residual_catalog_suffix_bounded:
  for +key: Catalog.Key
  for +after_cell: Nat
  for valid: {Catalog.valid(key) == True{} : Bool}
  for fits: {Nat.is_le(1n+after_cell, Catalog.width(key)) == True{} : Bool}
  {Nat.is_le(catalog_suffix(key, after_cell), 13n) == True{} : Bool}

# Guarantees: decrementing a positive length's column split gives exactly the split of the shortened length.
# Why it matters: a codec cursor can update its column position as it consumes a cell.
law codec_residual_previous_split_exact:
  for +quota: Nat
  for +length: Nat
  {Residual.split_remaining(1n+quota, length) ==
    Position.previous_split(quota, Residual.split_remaining(1n+quota, 1n+length)) : Nat & Nat}

# Guarantees: the streaming transition closes a column exactly when its current cell is the last cell of that column.
# Why it matters: the completion updates can use the same geometry as the suffix counters.
law codec_residual_closes_column_exact:
  for +quota: Nat
  for +suffix: Nat
  for +after: Nat
  for fits: {Nat.is_le(after, quota) == True{} : Bool}
  {Residual.closes_column(1n+quota, Nat.add(Nat.mul(suffix, 1n+quota), after)) == Nat.is_eq(after, 0n) : Bool}

def debit(started: Bool, bit: Bool) -> Nat:
  Cells.weight(Bool.and(started, Bool.not(bit)))

def pack_prefix(+n: Nat, start: U32, prefix: Word(n)) -> U32:
  match n prefix:
    case 0n WNil{}: start
    case 1n+k WCon{bit, tail}: pack_prefix(k, Residual.append_cell(bit, start), tail)

# Read topmost cells first, so a zero is charged only after an occupied cell.
def prefix_debit(+n: Nat, +started: Bool, prefix: Word(n)) -> Nat:
  match n prefix:
    case 0n WNil{}: 0n
    case 1n+k WCon{+bit, tail}:
      Nat.add(debit(started, bit), prefix_debit(k, Bool.or(bit, started), tail))

# Guarantees: every continuation of the first unfinished column spends at most its unread-cell bound.
# Why it matters: a column with no cells placed must use at least one unread cell as its top before it can incur any holes.
law codec_column_pending_holes_bounded:
  for +open: Nat
  for +started: Bool
  for +tail: Word(open)
  {Nat.is_le(prefix_debit(open, started, tail), Sweep.column_pending(open, started)) == True{} : Bool}

# Guarantees: an already started column can spend its entire unread-cell bound.
# Why it matters: each unread cell can be a hole below an occupied cell.
law codec_column_started_bound_attained:
  for +open: Nat
  {prefix_debit(open, True{}, Word.zero(open)) == Sweep.column_pending(open, True{}) : Nat}

# Guarantees: a nonempty continuation of an unstarted column can spend its entire unread-cell bound.
# Why it matters: placing its top cell first makes every later unread cell a hole.
law codec_column_empty_bound_attained:
  for +after_top: Nat
  {prefix_debit(1n+after_top, False{}, WCon{True{}, Word.zero(after_top)}) ==
    Sweep.column_pending(1n+after_top, False{}) : Nat}

# Guarantees: the unread-cell cutoff disables tracking exactly when the residual budget covers its bound.
# Why it matters: the shortcut activates at equality, including a last unread cell in a column that has not started.
law codec_sweep_pending_cutoff_exact:
  for +rows: Nat
  for +suffix: Nat
  for +open: Nat
  for +started: Bool
  for +left: Nat
  {Sweep.tracks_pending_holes(rows, suffix, open, started, left) ==
    Bool.not(Nat.is_le(Sweep.pending_holes(rows, suffix, open, started), left)) : Bool}

# Guarantees: if the unread-cell cutoff disables tracking, every first-column continuation and untouched suffix together fit the residual budget.
# Why it matters: the counter can erase hole tracking on this path without discarding an allowed completion or admitting a hole-budget violation.
law codec_sweep_pending_completion_budget:
  for +rows: Nat
  for +suffix: Nat
  for +open: Nat
  for +started: Bool
  for +left: Nat
  for +tail: Word(open)
  for +bits: +List<Bool>
  for untracked: {Sweep.tracks_pending_holes(rows, suffix, open, started, left) == False{} : Bool}
  {Nat.is_le(Nat.add(prefix_debit(open, started, tail), Bound.board_holes(suffix, rows, bits)), left) == True{} : Bool}

# Guarantees: a bit enters the lowest slot and the old column shifts upward by one whenever it fits.
# Why it matters: the packed word scanned by the codec is the same prefix read in top-first order.
law codec_residual_append_bits_exact:
  for +bit: Bool
  for +lower: Word(31n)
  {Residual.append_cell(bit, U32{Word.shr.pad(31n, lower)}) == U32{WCon{bit, lower}} : U32}

# Guarantees: appending a bit without overflow keeps exactly the prior holes plus the stream debit.
# Why it matters: an appended zero below a filled cell costs one hole, and a leading zero costs none.
law codec_residual_append_charge_exact:
  for +bit: Bool
  for +current: U32
  for fits: {Nat.is_le(Game.height(current), 31n) == True{} : Bool}
  {Bound.packed_holes(Residual.append_cell(bit, current)) ==
    Nat.add(debit(U32.is_ne(current, 0), bit), Bound.packed_holes(current)) : Nat}

# Guarantees: a fit-for-width top-first prefix has exactly the same hole count after packing as the stream charged.
# Why it matters: the count is valid for the partial column reconstructed from any such prefix.
law codec_residual_prefix_charge_history:
  for +n: Nat
  for +start: U32
  for +prefix: Word(n)
  for +fits: {Nat.is_le(Nat.add(Game.height(start), n), 32n) == True{} : Bool}
  {Bound.packed_holes(pack_prefix(n, start, prefix)) ==
    Nat.add(prefix_debit(n, U32.is_ne(start, 0), prefix), Bound.packed_holes(start)) : Nat}

# Guarantees: restoring the packed charge of a prefix started from an empty column restores the exact stream charge.
# Why it matters: the row sieve can compare completed columns against the original budget before the first partial column.
law codec_restored_prefix_charge_exact:
  for +n: Nat
  for +prefix: Word(n)
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +open: Nat
  for +common: U32
  for +occupied: U32
  for +left: U32
  for +residue: U32
  for fits: {Nat.is_le(n, 32n) == True{} : Bool}
  {Bound.restored_cap(Factored.prefix_factors(rows, modulus, suffix, open, common, occupied,
    pack_prefix(n, 0, prefix), left, residue, Factors.OnDemand{})) ==
    Nat.add(U32.to_nat(left), prefix_debit(n, False{}, prefix)) : Nat}

def budget_reading(state: Residual.State) -> Maybe<&2, Nat>:
  match state:
    case Residual.Rejected{}: None{}
    case Residual.Live{common, occupied, current, left, residue}: Some{U32.to_nat(left)}

def pay_if(fits: Bool, charge: Nat, left: Nat) -> Maybe<&2, Nat>:
  match fits:
    case False{}: None{}
    case True{}: Some{Nat.sub(left, charge)}

def pay(+charge: Nat, +left: Nat) -> Maybe<&2, Nat>:
  pay_if(Nat.is_le(charge, left), charge, left)

# Guarantees: the residual transition spends the measured zero-or-one charge or returns a rejection if it cannot be paid.
# Why it matters: the packed prefix charge agrees with the real budget arithmetic on both open and completed columns.
law codec_residual_step_budget_exact:
  for +rows: Nat
  for +modulus: U32
  for +remaining: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for +bit: Bool
  {budget_reading(Residual.step(Residual.Rules{rows, modulus}, remaining,
      Residual.Live{common, occupied, current, left, residue}, bit)) ==
    pay(debit(U32.is_ne(current, 0), bit), U32.to_nat(left)) : Maybe<&2, Nat>}

def restored_reading(state: Residual.State) -> Maybe<&2, Nat>:
  match state:
    case Residual.Rejected{}: None{}
    case Residual.Live{common, occupied, current, left, residue}:
      Some{Nat.add(U32.to_nat(left), Bound.packed_holes(current))}

def carry_budget(close: Bool, budget_at_start: Nat, paid: Maybe<&2, Nat>) -> Maybe<&2, Nat>:
  match close paid:
    case _ None{}: None{}
    case True{} Some{left}: Some{left}
    case False{} Some{left}: Some{budget_at_start}

# Guarantees: a live open column keeps its original restored budget, and closing it starts with the paid balance.
# Why it matters: spending a hole and restoring the new packed charge cancel until the column closes.
law codec_residual_restored_budget_step_exact:
  for +rows: Nat
  for +modulus: U32
  for +remaining: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for +bit: Bool
  for fits: {Nat.is_le(Game.height(current), 31n) == True{} : Bool}
  {restored_reading(Residual.step(Residual.Rules{rows, modulus}, remaining,
      Residual.Live{common, occupied, current, left, residue}, bit)) ==
    carry_budget(Nat.is_eq(Nat.mod(remaining, rows), 0n), Nat.add(U32.to_nat(left), Bound.packed_holes(current)),
      pay(debit(U32.is_ne(current, 0), bit), U32.to_nat(left))) : Maybe<&2, Nat>}

type PackedColumns is Data:
  PackedColumns{common: U32, occupied: U32, current: U32}

def packed_reading(state: Residual.State) -> Maybe<&2, PackedColumns>:
  match state:
    case Residual.Rejected{}: None{}
    case Residual.Live{common, occupied, current, left, residue}: Some{PackedColumns{common, occupied, current}}

def after_column(close: Bool, common: U32, occupied: U32, +appended: U32, paid: Maybe<&2, Nat>) ->
  Maybe<&2, PackedColumns>:
  match close paid:
    case _ None{}: None{}
    case False{} Some{left}: Some{PackedColumns{common, occupied, appended}}
    case True{} Some{left}: Some{PackedColumns{U32.and(common, appended), U32.or(occupied, appended), 0}}

# Guarantees: a payable step appends to the current column, or folds that column into both row masks and clears the current word.
# Why it matters: the scan receives exact completed-column masks, and the next column starts empty.
law codec_residual_step_columns_exact:
  for +rows: Nat
  for +modulus: U32
  for +remaining: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for +bit: Bool
  {packed_reading(Residual.step(Residual.Rules{rows, modulus}, remaining,
      Residual.Live{common, occupied, current, left, residue}, bit)) ==
    after_column(Nat.is_eq(Nat.mod(remaining, rows), 0n), common, occupied, Residual.append_cell(bit, current),
      pay(debit(U32.is_ne(current, 0), bit), U32.to_nat(left))) : Maybe<&2, PackedColumns>}
