import Base
import ../Tetris/Game.bend as Game
import ../Tetris/State.bend as State
import ../Tetris/Cells.bend as Cells
import ../Tetris/History.bend as History
import ../Tetris/BagRun.bend as BagRun
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/Process.bend as Process

# 18. Tetris as a controlled process

def BitIncludes(smaller: Bool, larger: Bool) -> Data:
  match smaller:
    case False{}: Unit
    case True{}: {larger == True{} : Bool}

def RowIncludes(before: +List<Bool>, after: +List<Bool>) -> Data:
  match before after:
    case Nil{} Nil{}: Unit
    case Con{a, rest} Con{b, more}:
      Sigma<&2, &2, BitIncludes(a, b), _ => RowIncludes(rest, more)>
    case _ _: Empty

def TableIncludes(before: +List<+List<Bool>>, after: +List<+List<Bool>>) -> Data:
  match before after:
    case Nil{} Nil{}: Unit
    case Con{a, rest} Con{b, more}:
      Sigma<&2, &2, RowIncludes(a, b), _ => TableIncludes(rest, more)>
    case _ _: Empty

# Guarantees: every draw has a successful reply exactly when no draw blocks every reply.
# Why it matters: the game separates the universal draw choice from the existential placement choice.
law process_choice_duality:
  for +rows: +List<+List<Bool>>
  {Process.can_force_miss(rows) == Bool.not(Process.can_stay(rows)) : Bool}

# Guarantees: enlarging the set of successful replies while keeping the same draw and placement positions preserves the player's one-step guarantee.
# Why it matters: the controllable predecessor is monotone under target inclusion.
law process_choice_monotone:
  for +before: +List<+List<Bool>>
  for +after: +List<+List<Bool>>
  for included: TableIncludes(before, after)
  for safe: {Process.can_stay(before) == True{} : Bool}
  {Process.can_stay(after) == True{} : Bool}

# Guarantees: evaluating the one-turn table against a supplied target state list agrees exactly with the existing controllable predecessor.
# Why it matters: the mathematical relation uses the same draw, hard drop, clearing, top-out and state identity as the engine.
law process_table_cpre_exact:
  for +nodes: +List<Game.State>
  for +state: Game.State
  {Process.can_stay(Process.table(~List<&2, Game.State>, ~Process.in_family, Game.pieces(), nodes, state)) ==
    Predecessor.cpre(nodes, state) : Bool}

# Guarantees: accepted draws plus the remaining token count equal the initial token count plus seven per refill.
# Why it matters: the bag is a separate conservation law linked to actual draw transitions.
law process_bag_balance:
  for +records: +List<History.BagDraw>
  for +start: U32
  for +end: U32
  for trace: BagRun.Run(records, start, end)
  {Nat.add(History.length(records), Cells.column_count(end)) ==
    Nat.add(Cells.column_count(start), Nat.mul(Process.refills(records, start), 7n)) : Nat}

# Guarantees: every successful return to the exact same complete state takes a multiple of 35 placements.
# Why it matters: exact cycles anywhere inside a bag inherit both the board and bag clocks.
law process_exact_cycle_multiple_35:
  for +records: +List<History.PlayRecord>
  for +state: Game.State
  for initial: State.BoardValid(State.state_board(state))
  for history: History.GameHistory(records, state, state)
  exs cycles: Nat
  {History.plays(records) == Nat.mul(cycles, 35n) : Nat}

# Guarantees: composing traces adds their placement counts and cleared-line counts.
# Why it matters: the two observations are additive along composed successful histories.
law process_trace_grade_adds:
  for +first: +List<History.PlayRecord>
  for +second: +List<History.PlayRecord>
  {History.plays(List.append(&2, History.PlayRecord, first, second)) ==
    Nat.add(History.plays(first), History.plays(second)) : Nat} &
  {History.cleared(List.append(&2, History.PlayRecord, first, second)) ==
    Nat.add(History.cleared(first), History.cleared(second)) : Nat}
