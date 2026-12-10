import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as History
import ../Tetris/Solid.bend as Solid
import ../Proofs/Arithmetic.bend as Arithmetic
import ../Proofs/BagSurvival.bend as Bags
import ../Proofs/BagSurvivalLaws.bend as BagLaws
import ../Tetris/Policy.bend as P
import ../Tetris/PhaseSearch.bend as Q
import ../Tetris/Safety.bend as S
import ../Tetris/SafetySuffix.bend as F
import ../Tetris/Potential.bend as B
import ../Tetris/State.bend as R
import ../Training/BoardEnvelope.bend as E
import ../Training/Metrics.bend as M
import ../Proofs/HandoffBudget.bend as HandoffProof
import ../Proofs/HandoffBudgetLaws.bend as Handoff
import ../Proofs/SafetySuffix.bend as SuffixProof
import ../Proofs/SafetySuffixLaws.bend as Suffix
import ./Choice.bend as Shaft

def alive(unit: Unit, state: G.State) -> Bool:
  P.node_valid(state)

def reject_all(unit: Unit, state: G.State) -> Bool:
  False{}

def witness() -> +List<G.Piece>:
  [G.I{}, G.O{}]

law suffix_rejects_legal_two_draw_trap:
  {F.possible(~Unit, ~alive, witness(), Unit{}, Shaft.shaft_before_refill()) == False{} : Bool} &
  {S.survives(~Unit, ~alive, 2n, Unit{}, Shaft.shaft_before_refill()) == False{} : Bool}
def suffix_rejects_legal_two_draw_trap():
  ({==}, Suffix.safety_fixed_suffix_upper_bound(~Unit, ~alive, witness(), Unit{}, Shaft.shaft_before_refill(), {==}))

law suffix_inconclusive_when_first_draw_is_absent:
  {F.possible(~Unit, ~alive, [G.O{}], Unit{}, Shaft.shaft_before_refill()) == True{} : Bool}
def suffix_inconclusive_when_first_draw_is_absent():
  {==}

def admit_all(unit: Unit, state: G.State) -> Bool:
  True{}

def admit_any_bag() -> BagLaws.BoardAdmits(~Unit, ~admit_all):
  unit => board => small => large => admitted => admitted

law bag_subset_transfers_last_draw:
  {S.survives(~Unit, ~admit_all, 1n, Unit{}, G.State{G.empty(), 2}) == True{} : Bool}
def bag_subset_transfers_last_draw():
  BagLaws.bag_subset_survival(~Unit, ~admit_all, ~admit_any_bag(), 1n, Unit{}, G.empty(),
    2, 3, {==}, {==}, {==})

# A live residue-eight fixture with two holes and tall overhangs. It is a
# synthetic phase-envelope member. The law needs no reachability premise.
def residue_eight() -> G.Board:
  G.Board{62, 30, 3, 1, 1, 1, 1, 1, 1, 1}

law synthetic_handoff_budget:
  {Nat.mod(R.board_cells(residue_eight()), 10n) == 8n : Nat} &
  {E.accepts(E.Bounded{6n, 2n}, M.surface(residue_eight())) == True{} : Bool} &
  {P.node_valid(G.State{residue_eight(), 0}) == True{} : Bool} &
  {Nat.is_lt(28n, B.value(residue_eight())) == True{} : Bool}
def synthetic_handoff_budget():
  ({==}, {==}, {==}, {==})

law phase_stable_zero_period:
  {Q.solve(~Unit, ~alive, 0n, Unit{}, [G.init()]) == Q.Stable{[G.init()]} : Q.Search}
def phase_stable_zero_period():
  {==}

law phase_eliminates_rejected_family:
  {Q.solve_35(~Unit, ~reject_all, Unit{}, [G.init()]) == Q.Stable{[]} : Q.Search}
def phase_eliminates_rejected_family():
  {==}

law phase_fuel_exhaustion_is_pending:
  {Q.iterate(~Unit, ~alive, 0n, 35n, Unit{}, [G.init()]) == Q.Pending{[G.init()]} : Q.Search}
def phase_fuel_exhaustion_is_pending():
  {==}

# A horizontal I fills the four-cell gap and reaches the second entry.
# The second entry has no return to either entry after the bag refills.
def one_step_source() -> G.State:
  G.State{G.Board{0, 0, 0, 0, 1, 1, 1, 1, 1, 1}, 2}

def one_step_catalog() -> +List<G.State>:
  [one_step_source(), G.State{G.empty(), 0}]

law phase_elimination_rechecks_after_loss:
  {Q.iterate(~Unit, ~alive, 1n, 1n, Unit{}, one_step_catalog()) == Q.Pending{[one_step_source()]} : Q.Search} &
  {Q.solve(~Unit, ~alive, 1n, Unit{}, one_step_catalog()) == Q.Stable{[]} : Q.Search}
def phase_elimination_rechecks_after_loss():
  ({==}, {==})

def one_row(unit: Unit, +state: G.State) -> Bool:
  Bool.and(P.node_valid(state), E.accepts(E.Bounded{1n, 0n}, M.surface(R.state_board(state))))

# The only settled one-row board with occupancy zero mod ten is empty.
# Keep both raw encodings of its fresh bag as separate catalog entries.
def one_row_phase_zero() -> +List<G.State>:
  [G.init(), G.State{G.empty(), 0}]

law one_row_phase_zero_is_empty:
  {Q.solve_35(~Unit, ~(unit => state => one_row(unit, state)), Unit{}, one_row_phase_zero()) == Q.Stable{[]} : Q.Search}
def one_row_phase_zero_is_empty():
  {==}

def impossible_budget(bound: {Nat.is_le(B.value(residue_eight()), 28n) == True{} : Bool}) -> Empty:
  Arithmetic.false_true(bound)

# Every valid seven-drop history from this particular board must finish
# with a positive deficit. The destination may have any shape or bag.
law synthetic_residue_eight_requires_dirty_destination:
  for +records: +List<History.PlayRecord>
  for +end: G.State
  for length: {History.plays(records) == 7n : Nat}
  for history: History.GameHistory(records, G.State{residue_eight(), 0}, end)
  for clean: {Solid.columns(R.state_board(end)) == True{} : Bool}
  Empty

def synthetic_residue_eight_requires_dirty_destination(records, end, length, history, clean):
  impossible_budget(Handoff.clean_bag_handoff_budget(G.State{residue_eight(), 0}, end, records,
    ({==}, {==}), history, length, clean))
