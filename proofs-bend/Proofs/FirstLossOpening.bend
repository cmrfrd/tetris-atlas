# 18. First-loss coefficients across the opening bag
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/OpeningBoundary.bend as Opening
import ./FirstLossPopulation.bend as Pop
import ./FirstLossWords.bend as W
import ./Arithmetic.bend as A
import ./FirstLossSafety.bend as Safety

# Read the two rows of a physical certificate by their named population;
# the proof of rows is a short list equality even for a large opening.
def read_pair(~C: Data, ~v: C -> G.State -> Nat, +c: C, +groups: +List<Pop.Group>, +w: Nat, +t: G.State, +z: G.State,
  rows: {groups == [Pop.Group{t,w},Pop.Group{z,w}] : +List<Pop.Group>}) ->
  {Pop.observe(~C,~v,c,groups) == Nat.mul(w,Nat.add(v(c,t),v(c,z))) : Nat}:
  %Equal.sym(+List<Pop.Group>,groups,[Pop.Group{t,w},Pop.Group{z,w}],rows) :
    {Pop.observe(~C,~v,c,_) == Nat.mul(w,Nat.add(v(c,t),v(c,z))) : Nat}
  +a = v(c,t)
  +b = v(c,z)
  Equal.trans(Nat,Nat.add(Nat.mul(w,a),Nat.add(Nat.mul(w,b),0n)),Nat.add(Nat.mul(w,a),Nat.mul(w,b)),
    Nat.mul(w,Nat.add(a,b)),Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(w,a),k),Nat.add(Nat.mul(w,b),0n),
      Nat.mul(w,b),A.add_zero(Nat.mul(w,b))),
    Equal.sym(Nat,Nat.mul(w,Nat.add(a,b)),Nat.add(Nat.mul(w,a),Nat.mul(w,b)),Pop.scale_sum(w,a,b)))

# Separate the physical seven-draw calculation from observations that may
# depend on an arbitrary continuation policy or unbounded horizon.
def transfer_at(~C: Data, ~v: C -> G.State -> Nat, +c: C, +d: Nat, +w: Nat, +start: G.State, +t: G.State, +z: G.State,
  settled: {Pop.after(~Unit,~Opening.choose,Unit{},d,[Pop.Group{start,1n}]) == [Pop.Group{t,w},Pop.Group{z,w}] : +List<Pop.Group>}) ->
  {Pop.paths(~Unit,~Opening.choose,~C,~v,Unit{},c,d,G.pieces(),start) ==
    Nat.mul(w,Nat.add(v(c,t),v(c,z))) : Nat}:
  +x = v(c,t)
  +y = v(c,z)
  +count = Pop.paths(~Unit,~Opening.choose,~C,~v,Unit{},c,d,G.pieces(),start)
  +groups = Pop.after(~Unit,~Opening.choose,Unit{},d,[Pop.Group{start,1n}])
  %Equal.sym(Nat,count,Pop.observe(~C,~v,c,groups),Pop.from_one(~Unit,~Opening.choose,~C,~v,Unit{},c,d,start)) :
    {_ == Nat.mul(w,Nat.add(x,y)) : Nat}
  %Equal.sym(+List<Pop.Group>,groups,[Pop.Group{t,w},Pop.Group{z,w}],settled) : {Pop.observe(~C,~v,c,_) == Nat.mul(w,Nat.add(x,y)) : Nat}
  read_pair(~C,~v,c,[Pop.Group{t,w},Pop.Group{z,w}],w,t,z,{==})

type Tail<D: Data> is Data:
  Tail{policy: D, offset: Nat}

def losses(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, tail: Tail<D>, x: G.State) -> Nat:
  Tail{ctx,j} = tail
  W.mass(~D,~choose,ctx,j,G.pieces(),x)

# Guarantees: for any opening depth, two equally frequent endpoints give an exact factorization of every later first-loss count under an arbitrary continuation policy.
law first_loss_opening_transfer:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +j: Nat
  for +d: Nat
  for +w: Nat
  for +start: G.State
  for +t: G.State
  for +z: G.State
  for settled: {Pop.after(~Unit,~Opening.choose,Unit{},d,[Pop.Group{start,1n}]) == [Pop.Group{t,w},Pop.Group{z,w}] : +List<Pop.Group>}
  {Pop.paths(~Unit,~Opening.choose,~Tail<D>,~(u => x => losses(~D,~choose,u,x)),Unit{},Tail{ctx,j},d,G.pieces(),start) ==
    Nat.mul(w,Nat.add(W.mass(~D,~choose,ctx,j,G.pieces(),t),W.mass(~D,~choose,ctx,j,G.pieces(),z))) : Nat}
def first_loss_opening_transfer(D,choose,ctx,j,d,w,start,t,z,settled):
  transfer_at(~Tail<D>,~(u => x => losses(~D,~choose,u,x)),Tail{ctx,j},d,w,start,t,z,settled)

# Positive multiplicity makes this an equivalence at each offset. A single
# losing word at either reached state cannot disappear in the total.
def split_zero(+w: Nat, +a: Nat, +b: Nat, zero: {Nat.mul(1n+w,Nat.add(a,b)) == 0n : Nat}) ->
  {a == 0n : Nat} & {b == 0n : Nat}:
  +sum = Nat.add(a,b)
  +none = Safety.left_zero(sum,Nat.mul(w,sum),zero)
  (Safety.left_zero(a,b,none),Safety.right_zero(a,b,none))

def both_zero(+w: Nat, +a: Nat, +b: Nat, left: {a == 0n : Nat}, right: {b == 0n : Nat}) ->
  {Nat.mul(1n+w,Nat.add(a,b)) == 0n : Nat}:
  %Equal.sym(Nat,a,0n,left) : {Nat.mul(1n+w,Nat.add(_,b)) == 0n : Nat}
  %Equal.sym(Nat,b,0n,right) : {Nat.mul(1n+w,_) == 0n : Nat}
  Pop.scale_zero(1n+w)

def zero_pair(+w: Nat, +a: Nat, +b: Nat, +count: Nat,
  +exact: {count == Nat.mul(1n+w,Nat.add(a,b)) : Nat}) ->
  ({count == 0n : Nat} -> {a == 0n : Nat} & {b == 0n : Nat}) &
  ({a == 0n : Nat} -> {b == 0n : Nat} -> {count == 0n : Nat}):
  (zero => split_zero(w,a,b,Equal.trans(Nat,Nat.mul(1n+w,Nat.add(a,b)),count,0n,
     Equal.sym(Nat,count,Nat.mul(1n+w,Nat.add(a,b)),exact),zero)),
   left => right => Equal.trans(Nat,count,Nat.mul(1n+w,Nat.add(a,b)),0n,exact,
     both_zero(w,a,b,left,right)))

def iff_at(+count: Nat,+a: Nat,+b: Nat) -> Type:
  ({count == 0n : Nat} -> {a == 0n : Nat} & {b == 0n : Nat}) &
  ({a == 0n : Nat} -> {b == 0n : Nat} -> {count == 0n : Nat})

# Guarantees: when both endpoints occur, a post-opening coefficient vanishes exactly when both continuation coefficients vanish.
law first_loss_opening_zero_iff:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +j: Nat
  for +d: Nat
  for +k: Nat
  for +start: G.State
  for +t: G.State
  for +z: G.State
  for settled: {Pop.after(~Unit,~Opening.choose,Unit{},d,[Pop.Group{start,1n}]) == [Pop.Group{t,1n+k},Pop.Group{z,1n+k}] : +List<Pop.Group>}
  iff_at(Pop.paths(~Unit,~Opening.choose,~Tail<D>,~(u => x => losses(~D,~choose,u,x)),Unit{},Tail{ctx,j},d,G.pieces(),start),
    W.mass(~D,~choose,ctx,j,G.pieces(),t),W.mass(~D,~choose,ctx,j,G.pieces(),z))
def first_loss_opening_zero_iff(D,choose,ctx,j,d,k,start,t,z,settled):
  zero_pair(k,W.mass(~D,~choose,ctx,j,G.pieces(),t),W.mass(~D,~choose,ctx,j,G.pieces(),z),
    Pop.paths(~Unit,~Opening.choose,~Tail<D>,~(u => x => losses(~D,~choose,u,x)),Unit{},Tail{ctx,j},d,G.pieces(),start),
    first_loss_opening_transfer(~D,~choose,ctx,j,d,1n+k,start,t,z,settled))

# Branch selection occurs exactly once when a complete seven-draw opening
# has finished. The continuation then retains the selected policy.
type Endpoints<D: Data,Z: Data> is Data:
  Endpoints{after_t: D,after_z: Z,offset: Nat}

def endpoint_count(~D: Data, ~t_move: D -> G.Turn -> P.AtlasMove, ~Z: Data, ~z_move: Z -> G.Turn -> P.AtlasMove,
  both: Endpoints<D,Z>, +x: G.State) -> Nat:
  Endpoints{t,z,+j} = both
  Bool.pick(Nat,E.state_same(x,Opening.t_first()),W.mass(~D,~t_move,t,j,G.pieces(),x),W.mass(~Z,~z_move,z,j,G.pieces(),x))

def at_t(~D: Data, ~t_move: D -> G.Turn -> P.AtlasMove, ~Z: Data, ~z_move: Z -> G.Turn -> P.AtlasMove,
  +t: D, +z: Z, +j: Nat) ->
  {endpoint_count(~D,~t_move,~Z,~z_move,Endpoints{t,z,j},Opening.t_first()) == W.mass(~D,~t_move,t,j,G.pieces(),Opening.t_first()) : Nat}:
  {==}

def at_z(~D: Data, ~t_move: D -> G.Turn -> P.AtlasMove, ~Z: Data, ~z_move: Z -> G.Turn -> P.AtlasMove,
  +t: D, +z: Z, +j: Nat) ->
  {endpoint_count(~D,~t_move,~Z,~z_move,Endpoints{t,z,j},Opening.z_first()) == W.mass(~Z,~z_move,z,j,G.pieces(),Opening.z_first()) : Nat}:
  {==}

# Both directions use the same online policy and quantify over every word.
# A fixed word may have arbitrary length and include any number of refills.
def from_zero(+count: Nat,+t: Nat,+z: Nat, pair: iff_at(count,t,z), empty: {count == 0n : Nat}) ->
  {t == 0n : Nat} & {z == 0n : Nat}:
  (out,back) = pair
  out(empty)

def to_zero(+count: Nat,+t: Nat,+z: Nat, pair: iff_at(count,t,z), left: {t == 0n : Nat}, right: {z == 0n : Nat}) ->
  {count == 0n : Nat}:
  (out,back) = pair
  back(left)(right)

def ZeroSeries(~C: Data, ~coefficient: C -> Nat -> Nat, +input: C) -> Type:
  @+j: Nat -> {coefficient(input,j) == 0n : Nat}

def SideSafe(~D: Data, ~t_move: D -> G.Turn -> P.AtlasMove, ~Z: Data, ~z_move: Z -> G.Turn -> P.AtlasMove,
  +t: D, +z: Z, +a: G.State, +b: G.State, side: Bool) -> Type:
  match side:
    case True{}: Safety.safe(~D,~t_move,t,a)
    case False{}: Safety.safe(~Z,~z_move,z,b)

# Guarantees: if every combined coefficient is zero, the endpoint requested by either value of side survives every input word under its selected continuation policy.
law first_loss_endpoint_survives:
  for ~C: Data
  for ~coefficient: C -> Nat -> Nat
  for ~D: Data
  for ~t_move: D -> G.Turn -> P.AtlasMove
  for ~Z: Data
  for ~z_move: Z -> G.Turn -> P.AtlasMove
  for +input: C
  for +t: D
  for +z: Z
  for +a: G.State
  for +b: G.State
  for side: Bool
  for equivalence: @+j: Nat -> iff_at(coefficient(input,j),W.mass(~D,~t_move,t,j,G.pieces(),a),W.mass(~Z,~z_move,z,j,G.pieces(),b))
  for empty: ZeroSeries(~C,~coefficient,input)
  SideSafe(~D,~t_move,~Z,~z_move,t,z,a,b,side)
def first_loss_endpoint_survives(C,coefficient,D,t_move,Z,z_move,input,t,z,a,b,side,equivalence,empty):
  match side:
    case True{}:
      +word => Safety.first_loss_kernel_survives(~D,~t_move,t,word,a,+j =>
        Pair.fst({W.mass(~D,~t_move,t,j,G.pieces(),a) == 0n : Nat},{W.mass(~Z,~z_move,z,j,G.pieces(),b) == 0n : Nat},
          from_zero(coefficient(input,j),W.mass(~D,~t_move,t,j,G.pieces(),a),W.mass(~Z,~z_move,z,j,G.pieces(),b),equivalence(j),empty(j))))
    case False{}:
      +word => Safety.first_loss_kernel_survives(~Z,~z_move,z,word,b,+j =>
        Pair.snd({W.mass(~D,~t_move,t,j,G.pieces(),a) == 0n : Nat},{W.mass(~Z,~z_move,z,j,G.pieces(),b) == 0n : Nat},
          from_zero(coefficient(input,j),W.mass(~D,~t_move,t,j,G.pieces(),a),W.mass(~Z,~z_move,z,j,G.pieces(),b),equivalence(j),empty(j))))

# Guarantees: if both endpoint policies survive every word, every combined tail coefficient is zero.
law first_loss_safe_endpoints_zero:
  for ~C: Data
  for ~coefficient: C -> Nat -> Nat
  for ~D: Data
  for ~t_move: D -> G.Turn -> P.AtlasMove
  for ~Z: Data
  for ~z_move: Z -> G.Turn -> P.AtlasMove
  for +input: C
  for +t: D
  for +z: Z
  for +a: G.State
  for +b: G.State
  for equivalence: @+j: Nat -> iff_at(coefficient(input,j),W.mass(~D,~t_move,t,j,G.pieces(),a),W.mass(~Z,~z_move,z,j,G.pieces(),b))
  for safe_t: Safety.safe(~D,~t_move,t,a)
  for safe_z: Safety.safe(~Z,~z_move,z,b)
  ZeroSeries(~C,~coefficient,input)
def first_loss_safe_endpoints_zero(C,coefficient,D,t_move,Z,z_move,input,t,z,a,b,equivalence,safe_t,safe_z):
  +j => to_zero(coefficient(input,j),W.mass(~D,~t_move,t,j,G.pieces(),a),W.mass(~Z,~z_move,z,j,G.pieces(),b),
    equivalence(j),Safety.first_loss_kernel_zero(~D,~t_move,t,j,a,safe_t),Safety.first_loss_kernel_zero(~Z,~z_move,z,j,b,safe_z))
