import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Return.bend as Return
import ../Tetris/OpeningBoundary.bend as Boundary
import ./BagOpening.bend as Opening
import ./ReturnBranches.bend as Branches
import ./ReturnGraft.bend as Graft

# The two first-bag endpoints may enter the same bank at different times.
# Only the states actually chosen for that bank need recurring returns.
def core() -> +List<Game.State>:
  ?TODO

def target() -> Return.ReturnTarget:
  Return.Atlas{core()}

def from_z_first() -> Graft.Checked(Boundary.z_first(),target()):
  ?TODO

def from_t_first() -> Graft.Checked(Boundary.t_first(),target()):
  ?TODO

def renewals() -> Branches.Renewals(core(),target()):
  ?TODO

def continue_opening(+prefix: Return.ReturnTree,
  checked: {Return.check(prefix,Opening.target(),Game.init()) == True{} : Bool}) ->
  Graft.Checked(Game.init(),target()):
  Graft.compose_pair_entry(prefix,Game.init(),Boundary.z_first(),Boundary.t_first(),
    target(),checked,from_z_first(),from_t_first())

def entry(opening: Branches.Entry(Opening.target())) -> Graft.Checked(Game.init(),target()):
  (+prefix,checked) = opening
  continue_opening(prefix,checked)

def from_entry(witness: Graft.Checked(Game.init(),target())) -> Branches.InfinitePlay():
  (+tree,checked) = witness
  Branches.from_renewals(core(),renewals(),(tree,checked))

# Guarantees: the same online strategy survives every finite legal prefix.
# Why it matters: a loss from the actual new game would have a finite prefix.
law infinite_play_from_empty:
  Branches.InfinitePlay()
def infinite_play_from_empty():
  from_entry(entry(Opening.first_bag_entry()))
