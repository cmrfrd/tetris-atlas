import Base
import ../Tetris/BagRun.bend as Bag
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Process.bend as Trace
import ../Tetris/State.bend as S
import ./Arithmetic.bend as A
import ./Cycles.bend as Cycles
import ./GameHistory.bend as History
import ./MaskHistory.bend as Masks
import ./Process.bend as Process
import ./ProcessLaws.bend as ProcessLaws

# 18. Tetris as a controlled process

def exhausted_refills(+records: +List<H.PlayRecord>) -> Nat:
  Trace.refills(Bag.project(records), 0)

def exhausted_placements(+records: +List<H.PlayRecord>, +before: G.Board, +after: G.Board,
  path: H.GameHistory(records, G.State{before, 0}, G.State{after, 0})) ->
  {H.plays(records) == Nat.mul(exhausted_refills(records), 7n) : Nat}:
  +length = H.length(Bag.project(records))
  +pieces = Nat.mul(exhausted_refills(records), 7n)
  +balance = ProcessLaws.process_bag_balance(Bag.project(records), 0, 0,
    Masks.extract(records, G.State{before, 0}, G.State{after, 0}, path))
  Equal.trans(Nat, H.plays(records), length, pieces,
    Equal.sym(Nat, length, H.plays(records), Process.projected_length(records)),
    Equal.trans(Nat, length, Nat.add(length, 0n), pieces,
      Equal.sym(Nat, Nat.add(length, 0n), length, A.add_zero(length)), balance))

def exhausted_cells(+records: +List<H.PlayRecord>, +before: G.Board, +after: G.Board,
  same: {Cells.total(after) == Cells.total(before) : Nat},
  result: S.BoardValid(after) &
    {Nat.add(Cells.total(after), Nat.mul(H.cleared(records), 10n)) ==
      Nat.add(Cells.total(before), Nat.mul(H.plays(records), 4n)) : Nat}) ->
  {Nat.mul(H.cleared(records), 10n) == Nat.mul(H.plays(records), 4n) : Nat}:
  (valid, balance) = result
  Cycles.cancel_cells(Cells.total(before), Cells.total(after), H.cleared(records), H.plays(records), same, balance)

def cleared_count_injective(+a: Nat, +b: Nat,
  equal: {Nat.mul(a, 10n) == Nat.mul(b, 10n) : Nat}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+y:
      Empty.absurd({0n == 1n+y : Nat}, A.false_true(Equal.cong(Nat, Bool,
        n => Nat.is_lt(0n, n), 0n, Nat.mul(1n+y, 10n), equal)))
    case 1n+x 0n:
      Empty.absurd({1n+x == 0n : Nat}, A.false_true(Equal.cong(Nat, Bool, n => Nat.is_eq(n, 0n),
        Nat.mul(1n+x, 10n), 0n, equal)))
    case 1n+x 1n+y:
      Equal.cong(Nat, Nat, n => 1n+n, x, y,
        cleared_count_injective(x, y, A.cancel_left(10n, Nat.mul(x, 10n), Nat.mul(y, 10n), equal)))

def period_grades(+records: +List<H.PlayRecord>,
  balance: {Nat.mul(H.cleared(records), 10n) == Nat.mul(H.plays(records), 4n) : Nat},
  periods: Exists(Nat, {k => {H.plays(records) == Nat.mul(k, 35n) : Nat} : @-k: Nat -> Type})) ->
  Exists(Nat, {k => {H.plays(records) == Nat.mul(k, 35n) : Nat} &
    {H.cleared(records) == Nat.mul(k, 14n) : Nat} : @-k: Nat -> Type}):
  (+k, proof) = periods
  +plays = {proof : {H.plays(records) == Nat.mul(k, 35n) : Nat}}
  +cells = Nat.mul(k, 140n)
  +added = Equal.trans(Nat, Nat.mul(H.plays(records), 4n), Nat.mul(Nat.mul(k, 35n), 4n), cells,
    Equal.cong(Nat, Nat, n => Nat.mul(n, 4n), H.plays(records), Nat.mul(k, 35n), plays),
    Cycles.mul_assoc(k, 35n, 4n))
  +cleared_cells = Nat.mul(Nat.mul(k, 14n), 10n)
  +target = Equal.trans(Nat, Nat.mul(H.plays(records), 4n), cells, cleared_cells,
    added, Equal.sym(Nat, cleared_cells, cells, Cycles.mul_assoc(k, 14n, 10n)))
  +exact = Equal.trans(Nat, Nat.mul(H.cleared(records), 10n), Nat.mul(H.plays(records), 4n),
    cleared_cells, balance, target)
  (k, (plays, cleared_count_injective(H.cleared(records), Nat.mul(k, 14n), exact)))

def derive_period(+records: +List<H.PlayRecord>, +before: G.Board, +after: G.Board,
  initial: S.BoardValid(before), same: {Cells.total(after) == Cells.total(before) : Nat},
  copies: H.GameHistory(records, G.State{before, 0}, G.State{after, 0}) &
    H.GameHistory(records, G.State{before, 0}, G.State{after, 0})) ->
  Exists(Nat, {k => {H.plays(records) == Nat.mul(k, 35n) : Nat} &
    {H.cleared(records) == Nat.mul(k, 14n) : Nat} : @-k: Nat -> Type}):
  (for_bag, for_board) = copies
  +refills = exhausted_refills(records)
  +plays = exhausted_placements(records, before, after, for_bag)
  +cells = exhausted_cells(records, before, after, same,
    History.result(records, G.State{before, 0}, G.State{after, 0}, initial, for_board))
  +balance = Equal.trans(Nat, Nat.mul(H.cleared(records), 10n), Nat.mul(H.plays(records), 4n),
    Nat.mul(Nat.mul(refills, 7n), 4n), cells,
    Equal.cong(Nat, Nat, n => Nat.mul(n, 4n), H.plays(records), Nat.mul(refills, 7n), plays))
  period_grades(records, cells, Process.cycle_product(H.plays(records), refills, plays,
    Process.divisible_five(refills, Cycles.bag_constraint(H.cleared(records), refills, balance))))

# Guarantees: an exact successful history between exhausted bags at equal board population consists of whole five-bag periods and clears fourteen rows per period.
# Why it matters: even switching between distinct boards with the same cell count cannot shorten a return between those bank members.
law equal_area_boundary_return_period:
  for +records: +List<H.PlayRecord>
  for +before: G.Board
  for +after: G.Board
  for initial: S.BoardValid(before)
  for same: {Cells.total(after) == Cells.total(before) : Nat}
  for path: H.GameHistory(records, G.State{before, 0}, G.State{after, 0})
  exs periods: Nat
  {H.plays(records) == Nat.mul(periods, 35n) : Nat} &
    {H.cleared(records) == Nat.mul(periods, 14n) : Nat}
def equal_area_boundary_return_period(records, before, after, initial, same, path):
  derive_period(records, before, after, initial, same,
    Process.duplicate_history(records, G.State{before, 0}, G.State{after, 0}, path))

def period_minimum(+periods: Nat, positive: {Nat.is_lt(0n, Nat.mul(periods, 35n)) == True{} : Bool}) ->
  {Nat.is_le(35n, Nat.mul(periods, 35n)) == True{} : Bool}:
  match periods:
    case 0n:
      Empty.absurd({Nat.is_le(35n, 0n) == True{} : Bool}, A.false_true(positive))
    case 1n+k: A.zero_le(Nat.mul(k, 35n))

def minimum_positive_period(+records: +List<H.PlayRecord>,
  positive: {Nat.is_lt(0n, H.plays(records)) == True{} : Bool},
  certificate: Exists(Nat, {k => {H.plays(records) == Nat.mul(k, 35n) : Nat} &
    {H.cleared(records) == Nat.mul(k, 14n) : Nat} : @-k: Nat -> Type})) ->
  {Nat.is_le(35n, H.plays(records)) == True{} : Bool}:
  (+periods, (proof, clears)) = certificate
  +plays = {proof : {H.plays(records) == Nat.mul(periods, 35n) : Nat}}
  +reverse = Equal.sym(Nat, H.plays(records), Nat.mul(periods, 35n), plays)
  %reverse : {Nat.is_le(35n, _) == True{} : Bool}
  period_minimum(periods, Equal.trans(Bool, Nat.is_lt(0n, Nat.mul(periods, 35n)), Nat.is_lt(0n, H.plays(records)), True{},
    Equal.cong(Nat, Bool, n => Nat.is_lt(0n, n), Nat.mul(periods, 35n), H.plays(records),
      reverse), positive))

# Guarantees: any positive-length path between equal-population exhausted boundaries consumes at least 35 placements.
# Why it matters: a bank made solely of these boards cannot have a one-, two-, three-, or four-bag return.
law equal_area_boundary_return_minimum:
  for +records: +List<H.PlayRecord>
  for +before: G.Board
  for +after: G.Board
  for initial: S.BoardValid(before)
  for same: {Cells.total(after) == Cells.total(before) : Nat}
  for path: H.GameHistory(records, G.State{before, 0}, G.State{after, 0})
  for positive: {Nat.is_lt(0n, H.plays(records)) == True{} : Bool}
  {Nat.is_le(35n, H.plays(records)) == True{} : Bool}
def equal_area_boundary_return_minimum(records, before, after, initial, same, path, positive):
  minimum_positive_period(records, positive, equal_area_boundary_return_period(records, before, after, initial, same, path))
