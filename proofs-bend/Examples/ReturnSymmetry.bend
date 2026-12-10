import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Reflection.bend as Mirror
import ../Tetris/Return.bend as R
import ../Tetris/ReturnBank.bend as Bank
import ../Tetris/OpeningBoundary.bend as Opening
import ../Proofs/Policy.bend as Policy
import ../Proofs/ReturnSymmetry.bend as Returns

# Guarantees: the two actual first-bag endpoints are distinct, and neither mirror
# is an endpoint in the two-state opening family.
law opening_family_missing_mirrors:
  {P.member(Opening.z_first(),[Opening.t_first()]) == False{} : Bool} &
  {R.target(R.Atlas{[Opening.z_first(),Opening.t_first()]},Mirror.state(Opening.z_first())) == False{} : Bool} &
  {R.target(R.Atlas{[Opening.z_first(),Opening.t_first()]},Mirror.state(Opening.t_first())) == False{} : Bool}
def opening_family_missing_mirrors():
  ({==},{==},{==})

def target_state() -> G.State:
  G.State{G.empty(),0}

def goal() -> R.ReturnTarget:
  R.Atlas{[target_state()]}

def preserve_singleton(+state: G.State, member: P.Member(state,[target_state()])) ->
  {R.target(goal(),Mirror.state(state)) == True{} : Bool}:
  match member:
    case Inl{same}:
      %Equal.sym(G.State,state,target_state(),same) : {R.target(goal(),Mirror.state(_)) == True{} : Bool}
      {==}
    case Inr{impossible}:
      Empty.absurd({R.target(goal(),Mirror.state(state)) == True{} : Bool},impossible)

def symmetric() -> Returns.Symmetric(goal()):
  state => member => preserve_singleton(state,Policy.member_sound([target_state()],state,member))

def left_gap() -> G.State:
  G.State{G.Board{0,0,0,0,1,1,1,1,1,1},2}

def unused() -> R.ReturnEdge:
  R.ReturnEdge{P.AtlasMove{G.R0{},0n},target_state(),R.Finish{}}

def one_drop() -> R.ReturnTree:
  R.Respond{unused(),unused(),unused(),unused(),unused(),unused(),unused()}

# Guarantees: from the mirrored right gap the transferred one-drop renewal passes replay.
law right_gap_reuses_left_gap:
  exs reflected: R.ReturnTree
  {Bank.check_row(reflected,goal(),Mirror.state(left_gap())) == True{} : Bool}
def right_gap_reuses_left_gap():
  Returns.reflect_renewal(~goal(),~symmetric(),one_drop(),left_gap(),{==})

# Guarantees: retaining the original placement on the mirrored board fails replay.
# The successful transfer must reflect the placement as well as the state.
law original_move_fails_at_right_gap:
  {Bank.check_row(one_drop(),goal(),Mirror.state(left_gap())) == False{} : Bool}
def original_move_fails_at_right_gap():
  {==}
