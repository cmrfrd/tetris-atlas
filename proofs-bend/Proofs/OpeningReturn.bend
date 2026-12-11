import Base
import ../Tetris/OpeningBoundary.bend as Boundary
import ../Tetris/Return.bend as R
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# BagOpening.first_bag_entry supplies entry. Checking the reduction by itself
# requires no evaluation of the first-bag tree.
# Guarantees: the checked first-bag entry and positive return trees from its two exact endpoints give infinite play. The trees may have different lengths.
law opening_two_returns_suffice:
  for entry: Branches.Entry(R.Atlas{[Boundary.z_first(),Boundary.t_first()]})
  for z_return: Branches.Responses(Boundary.z_first(),R.Atlas{Boundary.states()})
  for t_return: Branches.Responses(Boundary.t_first(),R.Atlas{Boundary.states()})
  Branches.InfinitePlay()
def opening_two_returns_suffice(entry,z_return,t_return):
  Branches.from_renewals(Boundary.states(),(z_return,t_return,Unit{}),entry)
