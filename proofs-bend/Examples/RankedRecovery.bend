import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Proofs/Policy.bend as Member
import ../Proofs/RecoveryRank.bend as Recovery
import ../Proofs/RecoveryRankLaws.bend as Laws
import ../Tetris/Process.bend as T
import ../Tetris/RecoveryRank.bend as R

def alive(unit: Unit, state: G.State) -> Bool:
  P.node_valid(state)

def source() -> G.State:
  G.State{G.Board{0,0,0,0,1,1,1,1,1,1},2}

def target() -> G.State:
  G.State{G.empty(),0}

def empty_boundary(unit: Unit, state: G.State) -> Bool:
  P.member(state,[target()])

law recovery_rejects_a_premature_boundary:
  {R.reaches(~Unit,~alive,~empty_boundary,0n,T.Follow{source()},Unit{}) == False{} : Bool}
def recovery_rejects_a_premature_boundary():
  {==}

def marked(unit: Unit, state: G.State) -> Bool:
  P.member(state,[source(),target()])

def rank(unit: Unit, state: G.State) -> Nat:
  Bool.pick(Nat,empty_boundary(unit,state),0n,1n)

def source_rows() -> Laws.RecoveryRows(~Unit, ~rank, ~marked, Unit{},1n,source(),G.pieces()):
  (Unit{}, (P.AtlasMove{G.R0{},0n}, (Inl{{==}}, ({==},{==}))), Unit{}, Unit{}, Unit{}, Unit{}, Unit{}, Unit{})

def CertificateAt(+state: G.State) -> Type:
  {alive(Unit{},state) == True{} : Bool} &
  Either<&1,&1,{empty_boundary(Unit{},state) == True{} : Bool},
    {Nat.is_lt(0n,rank(Unit{},state)) == True{} : Bool} &
    Laws.RecoveryRows(~Unit, ~rank, ~marked,Unit{},rank(Unit{},state),state,G.pieces())>

def transport(+state: G.State, +other: G.State, same: {state == other : G.State},
  proof: CertificateAt(other)) -> CertificateAt(state):
  %Equal.sym(G.State,state,other,same) : CertificateAt(_)
  proof

def local(+state: G.State, witness: P.Member(state,[source(),target()])) -> CertificateAt(state):
  match witness:
    case Inl{same}: transport(state,source(),same,({==},Inr{({==},source_rows())}))
    case Inr{rest}:
      match rest:
        case Inl{same}: transport(state,target(),same,({==},Inl{{==}}))
        case Inr{missing}: Empty.absurd(CertificateAt(state),missing)

def certificate(+unit: Unit, +state: G.State, member: {marked(unit,state) == True{} : Bool}) ->
  {alive(unit,state) == True{} : Bool} &
  Either<&1,&1,{empty_boundary(unit,state) == True{} : Bool},
    {Nat.is_lt(0n,rank(unit,state)) == True{} : Bool} &
    Laws.RecoveryRows(~Unit, ~rank, ~marked,unit,rank(unit,state),state,G.pieces())>:
  match unit:
    case Unit{}: local(state,Member.member_sound([source(),target()],state,member))

law local_recovery_certificate:
  Laws.Recovery(~Unit,~alive,~empty_boundary,~rank,~marked)
def local_recovery_certificate():
  certificate

law ranked_fixture_reaches_target:
  {R.reaches(~Unit,~alive,~empty_boundary,1n,T.Follow{source()},Unit{}) == True{} : Bool}
def ranked_fixture_reaches_target():
  {==}

law at_target_without_a_renewal:
  {R.reaches(~Unit,~alive,~empty_boundary,0n,T.Follow{target()},Unit{}) == True{} : Bool} &
  {R.returns(~Unit,~alive,~empty_boundary,0n,Unit{},target()) == False{} : Bool}
def at_target_without_a_renewal():
  ({==},{==})
