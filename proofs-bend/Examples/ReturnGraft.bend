import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Proofs/ReturnGraft.bend as Graft

def start() -> G.State:
  G.State{G.empty(), 3}

def after_o() -> G.State:
  G.State{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 2}

def after_i() -> G.State:
  G.State{G.Board{0, 0, 0, 0, 1, 1, 1, 1, 0, 0}, 1}

def finish() -> G.State:
  G.State{G.Board{3, 3, 0, 0, 1, 1, 1, 1, 0, 0}, 0}

def middle() -> R.ReturnTarget:
  R.Atlas{[after_o(), after_i()]}

def goal() -> R.ReturnTarget:
  R.Atlas{[finish()]}

def unused() -> R.ReturnEdge:
  R.ReturnEdge{P.AtlasMove{G.R0{}, 10n}, G.init(), R.Finish{}}

def opening(o: R.ReturnTree, i: R.ReturnTree) -> R.ReturnTree:
  R.Respond{R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, after_o(), o},
    R.ReturnEdge{P.AtlasMove{G.R0{}, 4n}, after_i(), i}, unused(), unused(), unused(), unused(), unused()}

def play_o(+next: G.State) -> R.ReturnTree:
  R.Respond{R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, next, R.Finish{}},
    unused(), unused(), unused(), unused(), unused(), unused()}

def play_i() -> R.ReturnTree:
  R.Respond{unused(), R.ReturnEdge{P.AtlasMove{G.R0{}, 4n}, finish(), R.Finish{}},
    unused(), unused(), unused(), unused(), unused()}

# Guarantees: the same prefix checks with evidence attached to its individual leaves.
# Why it matters: equivalent middle states need not force a prescribed handoff.
law compose_independent_leaves:
  Graft.Checked(start(), goal())
def compose_independent_leaves():
  Graft.compose_entry(opening(R.Finish{}, R.Finish{}), middle(), start(), goal(), {==},
    ((play_i(), {==}), (play_o(finish()), {==}), Unit{}, Unit{}, Unit{}, Unit{}, Unit{}))

# Guarantees: changing just the second reply's bag mask causes the checker to reject the tree.
# Why it matters: a continuation must preserve the whole successor, even on the same board.
law reject_wrong_remaining_mask:
  {R.check(opening(play_i(), play_o(G.State{R.state_board(finish()), 1})), goal(), start()) == False{} : Bool}
def reject_wrong_remaining_mask():
  {==}

# Guarantees: the explicit two-waypoint witnesses compose into the same finite entry.
# Why it matters: the caller can supply two checked trees directly.
law compose_two_waypoints:
  Graft.Checked(start(), goal())
def compose_two_waypoints():
  Graft.compose_pair_entry(opening(R.Finish{}, R.Finish{}), start(), after_o(), after_i(), goal(), {==},
    (play_i(), {==}), (play_o(finish()), {==}))

def checked_tree(+state: G.State, +target: R.ReturnTarget, entry: Graft.Checked(state, target)) -> R.ReturnTree:
  (tree, accepted) = entry
  tree

# Guarantees: the composed tree retains the two original root replies and plugs in both handoffs.
# Why it matters: it preserves the chosen prefix instead of synthesizing a new opening.
law compose_preserves_the_prefix:
  {checked_tree(start(), goal(), compose_two_waypoints()) ==
    opening(play_i(), play_o(finish())) : R.ReturnTree}
def compose_preserves_the_prefix():
  {==}
