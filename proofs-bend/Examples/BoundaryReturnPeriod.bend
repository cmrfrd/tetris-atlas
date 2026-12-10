import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/State.bend as S
import ../Tetris/OpeningBoundary.bend as Boundary
import ../Proofs/BoundaryReturnPeriod.bend as Period

def opening_board(z_first: Bool) -> G.Board:
  match z_first:
    case True{}: S.state_board(Boundary.z_first())
    case False{}: S.state_board(Boundary.t_first())

def opening_valid(z_first: Bool) -> S.BoardValid(opening_board(z_first)):
  match z_first:
    case True{}: ({==}, {==})
    case False{}: ({==}, {==})

def opening_cells(z_first: Bool) -> {Cells.total(opening_board(z_first)) == 18n : Nat}:
  match z_first:
    case True{}: {==}
    case False{}: {==}

# 18. Tetris as a controlled process

# Guarantees: any successful path from either opening endpoint to either endpoint has length divisible by 35 and clears fourteen rows per 35 placements.
# Why it matters: cross-endpoint handoffs obey the same minimum period as exact state cycles.
law opening_endpoint_return_period:
  for +records: +List<H.PlayRecord>
  for +from_z: Bool
  for +to_z: Bool
  for path: H.GameHistory(records, G.State{opening_board(from_z), 0}, G.State{opening_board(to_z), 0})
  exs periods: Nat
  {H.plays(records) == Nat.mul(periods, 35n) : Nat} &
    {H.cleared(records) == Nat.mul(periods, 14n) : Nat}
def opening_endpoint_return_period(records, from_z, to_z, path):
  Period.equal_area_boundary_return_period(records, opening_board(from_z), opening_board(to_z), opening_valid(from_z),
    Equal.trans(Nat, Cells.total(opening_board(to_z)), 18n, Cells.total(opening_board(from_z)),
      opening_cells(to_z), Equal.sym(Nat, Cells.total(opening_board(from_z)), 18n, opening_cells(from_z))), path)

# Guarantees: a nonempty path between any pair of opening endpoints takes at least 35 placements.
# Why it matters: a return bank confined to these two endpoints cannot renew in fewer than five bags.
law opening_endpoint_return_minimum:
  for +records: +List<H.PlayRecord>
  for +from_z: Bool
  for +to_z: Bool
  for path: H.GameHistory(records, G.State{opening_board(from_z), 0}, G.State{opening_board(to_z), 0})
  for positive: {Nat.is_lt(0n, H.plays(records)) == True{} : Bool}
  {Nat.is_le(35n, H.plays(records)) == True{} : Bool}
def opening_endpoint_return_minimum(records, from_z, to_z, path, positive):
  Period.minimum_positive_period(records, positive, opening_endpoint_return_period(records, from_z, to_z, path))
