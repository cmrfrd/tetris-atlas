import Base
import ../Tetris/Game.bend as G
import ../Tetris/Occupancy.bend as BoardRows
import ../Tetris/Cells.bend as Cells
import ../Tetris/State.bend as State
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Safety.bend as S
import ../Tetris/PhasePolicy.bend as Phase
import ../Tetris/PolicyEntry.bend as Entry
import ../Tetris/PolicyShards.bend as Shards
import ./PolicyShards.bend as Fixture
import ../Proofs/SafetyLaws.bend as SafetyLaws
import ../Proofs/Safety.bend as SafetyProof

def one_row(unit: Unit, +state: G.State) -> Bool:
  G.State{board, bag} = state
  U32.is_zero(U32.shrn(BoardRows.rows(board), 1n))

def opening() -> G.Turn:
  G.Turn{G.empty(), 125, G.I{}}

def horizontal() -> P.AtlasMove:
  P.AtlasMove{G.R0{}, 0n}

def vertical() -> P.AtlasMove:
  P.AtlasMove{G.R90{}, 0n}

# A distinct arena for a cheap, exhaustive certificate control: only
# settled boards within one row count as playable.
law checked_best_accepts_horizontal_i:
  {S.verify_turn(~Unit, ~(u => state => one_row(u, state)), 0n, Unit{}, opening(), horizontal()) == True{} : Bool}
def checked_best_accepts_horizontal_i():
  {==}

law checked_best_rejects_disallowed_move_and_depth:
  {S.verify_turn(~Unit, ~(u => state => one_row(u, state)), 0n, Unit{}, opening(), vertical()) == False{} : Bool} &
  {S.verify_turn(~Unit, ~(u => state => one_row(u, state)), 1n, Unit{}, opening(), horizontal()) == False{} : Bool}
def checked_best_rejects_disallowed_move_and_depth():
  ({==}, {==})

law bounded_opening_agrees_with_reference:
  {S.result_future(S.bounded(~Unit, ~(u => state => one_row(u, state)), 2n, 1n, Unit{}, opening(), C.actions(G.I{}))) ==
    S.result_future(S.exhaustive(~Unit, ~(u => state => one_row(u, state)), 2n, Unit{}, opening(), C.actions(G.I{}))) : Maybe<&2, Nat>}
def bounded_opening_agrees_with_reference():
  {==}

def bad_link() -> Phase.Cycle:
  Phase.Cycle{[Fixture.start()], [Fixture.source_shard()], Entry.Safe{}}

# This shard passes with the ordinary entry fixture's target. Closing it
# against its own source must fail on the last transition.
law phase_rejects_wrong_wrap_target:
  {Shards.check_shards([Fixture.source_shard()], [Fixture.target()]) == True{} : Bool} &
  {Phase.check(bad_link()) == False{} : Bool}
def phase_rejects_wrong_wrap_target():
  ({==}, {==})

def pad(n: Nat) -> Entry.Plan:
  match n:
    case 0n: Entry.Safe{}
    case 1n+rest: Entry.Level{[], [], pad(rest)}

def structural_cycle(n: Nat) -> Phase.Cycle:
  Phase.Cycle{[], [], pad(n)}

# Empty structure can have the right period but cannot certify play.
law phase_requires_nonempty_anchor:
  {Phase.length(Phase.start(structural_cycle(34n))) == 35n : Nat} &
  {Phase.length(Phase.start(structural_cycle(33n))) == 34n : Nat} &
  {Phase.check_35(structural_cycle(34n)) == False{} : Bool}
def phase_requires_nonempty_anchor():
  ({==}, {==}, {==})


# The sparse board has one cell in row 18 of every column except
# the last. Every O overlaps a column of height 19.
def sparse_ceiling() -> G.State:
  G.State{G.Board{262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 0}, 1}

# The shaft in sparse_ceiling is one column wide. The eight added
# ceiling cells in columns 2 through 9 allow O at columns 0 and 1
# to clear row 19. Row 18 still has its gap in column 9.
def clearable_ceiling() -> G.State:
  G.State{G.Board{262144, 262144, 786432, 786432, 786432, 786432, 786432, 786432, 786432, 524288}, 1}

def cells_included(first: +List<U32>, second: +List<U32>) -> Bool:
  match first second:
    case Nil{} Nil{}: True{}
    case Con{+a, rest} Con{b, tail}: Bool.and(U32.is_eq(U32.and(a, b), a), cells_included(rest, tail))
    case _ _: False{}

def occupied_subset(first: G.State, second: G.State) -> Bool:
  cells_included(Cells.columns(State.state_board(first)), Cells.columns(State.state_board(second)))

law more_cells_can_help:
  {occupied_subset(sparse_ceiling(), clearable_ceiling()) == True{} : Bool} &
  {P.node_valid(sparse_ceiling()) == True{} : Bool} &
  {P.node_valid(clearable_ceiling()) == True{} : Bool} &
  {S.survives(~Unit, ~(u => P.node_valid), 1n, Unit{}, sparse_ceiling()) == False{} : Bool} &
  {S.survives(~Unit, ~(u => P.node_valid), 1n, Unit{}, clearable_ceiling()) == True{} : Bool}
def more_cells_can_help():
  ({==}, {==}, {==}, {==}, {==})

law more_cells_can_hurt:
  {occupied_subset(G.State{G.empty(), 1}, sparse_ceiling()) == True{} : Bool} &
  {S.survives(~Unit, ~(u => P.node_valid), 1n, Unit{}, G.State{G.empty(), 1}) == True{} : Bool} &
  {S.survives(~Unit, ~(u => P.node_valid), 1n, Unit{}, sparse_ceiling()) == False{} : Bool}
def more_cells_can_hurt():
  ({==}, {==}, {==})

# This one-way comparison covers every horizon despite using only the
# zero-step witnesses and the poorer state's one-step refutation.
law clearable_ceiling_dominates_sparse_ceiling:
  for +depth: Nat
  for survives: {S.survives(~Unit, ~(u => P.node_valid), depth, Unit{}, sparse_ceiling()) == True{} : Bool}
  {S.survives(~Unit, ~(u => P.node_valid), depth, Unit{}, clearable_ceiling()) == True{} : Bool}
def clearable_ceiling_dominates_sparse_ceiling(depth, survives):
  SafetyLaws.safety_dominates(~Unit, ~(u => P.node_valid), Unit{}, clearable_ceiling(), sparse_ceiling(),
    0n, 0n, depth, {==}, {==}, {==}, survives)
