import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/State.bend as State
import ../Tetris/Potential.bend as P
import ../Tetris/Solid.bend as Solid

# 10. Potential and budgets

# Guarantees: every successful seven-move handoff to a clean board starts with at most 28 missing cells in its overhang rows.
# Why it matters: the same geometric cutoff excludes an entire family of starts for every clean phase-six destination and every piece order.
law clean_bag_handoff_budget:
  for +start: G.State
  for +end: G.State
  for +records: +List<H.PlayRecord>
  for valid: State.BoardValid(State.state_board(start))
  for history: H.GameHistory(records, start, end)
  for seven: {H.plays(records) == 7n : Nat}
  for clean: {Solid.columns(State.state_board(end)) == True{} : Bool}
  {Nat.is_le(P.value(State.state_board(start)), 28n) == True{} : Bool}

# Guarantees: on any valid seven-move route, the endpoint must retain any deficit that cannot be paid by the bag.
# Why it matters: the same arithmetic bounds dirty destinations instead of imposing clean columns.
law bag_handoff_retained_deficit:
  for +start: G.State
  for +end: G.State
  for +records: +List<H.PlayRecord>
  for valid: State.BoardValid(State.state_board(start))
  for history: H.GameHistory(records, start, end)
  for seven: {H.plays(records) == 7n : Nat}
  {Nat.is_le(Nat.sub(P.value(State.state_board(start)), 28n), P.value(State.state_board(end))) == True{} : Bool}
