import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Policy.bend as P
import ../Proofs/FirstLossWords.bend as W
import ../Proofs/FirstLossMenu.bend as Menu
import ../Tetris/Value.bend as V

# The five-phase standard-board schedule from Algebra/FirstLossProfile.lean.
# Remaining is the mask AFTER the reveal. Six minus its size is the
# number of earlier draws from the same bag. Bend's vertical J labels
# are translated to preserve the physical sprite.
def scheduled(p: G.Piece,q: Nat) -> P.AtlasMove:
  match p q:
    case G.O{} 0n: P.AtlasMove{G.R0{},2n}
    case G.O{} 1n: P.AtlasMove{G.R0{},7n}
    case G.O{} 2n: P.AtlasMove{G.R0{},4n}
    case G.O{} 3n: P.AtlasMove{G.R0{},7n}
    case G.O{} _: P.AtlasMove{G.R0{},8n}
    case G.I{} 0n: P.AtlasMove{G.R0{},2n}
    case G.I{} 1n: P.AtlasMove{G.R0{},3n}
    case G.I{} 2n: P.AtlasMove{G.R0{},0n}
    case G.I{} 3n: P.AtlasMove{G.R0{},1n}
    case G.I{} _: P.AtlasMove{G.R0{},4n}
    case G.S{} 0n: P.AtlasMove{G.R90{},4n}
    case G.S{} 1n: P.AtlasMove{G.R0{},5n}
    case G.S{} 2n: P.AtlasMove{G.R90{},2n}
    case G.S{} 3n: P.AtlasMove{G.R90{},5n}
    case G.S{} _: P.AtlasMove{G.R0{},0n}
    case G.Z{} 0n: P.AtlasMove{G.R90{},0n}
    case G.Z{} 1n: P.AtlasMove{G.R0{},0n}
    case G.Z{} 2n: P.AtlasMove{G.R90{},0n}
    case G.Z{} 3n: P.AtlasMove{G.R0{},1n}
    case G.Z{} _: P.AtlasMove{G.R90{},6n}
    case G.T{} 0n: P.AtlasMove{G.R0{},7n}
    case G.T{} 1n: P.AtlasMove{G.R0{},3n}
    case G.T{} 2n: P.AtlasMove{G.R0{},7n}
    case G.T{} 3n: P.AtlasMove{G.R0{},3n}
    case G.T{} _: P.AtlasMove{G.R0{},2n}
    case G.L{} 0n: P.AtlasMove{G.R90{},6n}
    case G.L{} 1n: P.AtlasMove{G.R270{},8n}
    case G.L{} 2n: P.AtlasMove{G.R90{},6n}
    case G.L{} 3n: P.AtlasMove{G.R270{},8n}
    case G.L{} _: P.AtlasMove{G.R0{},3n}
    case G.J{} 0n: P.AtlasMove{G.R180{},7n}
    case G.J{} 1n: P.AtlasMove{G.R0{},0n}
    case G.J{} 2n: P.AtlasMove{G.R180{},7n}
    case G.J{} 3n: P.AtlasMove{G.R270{},0n}
    case G.J{} _: P.AtlasMove{G.R0{},0n}

def primary(turn: G.Turn) -> P.AtlasMove:
  G.Turn{b,m,p} = turn
  q = Nat.mod(Nat.mul(2n,Nat.add(Nat.mod(C.total(b),10n),Nat.sub(6n,C.column_count(m)))),5n)
  scheduled(p,q)

def choose(context: Unit,turn: G.Turn) -> P.AtlasMove:
  primary(turn)

# The upside-down T has the same [1,2,1] column intake and a distinct
# landing shape. It may be selected independently on every T reveal.
def flip_move(move: P.AtlasMove) -> Maybe<&2,P.AtlasMove>:
  P.AtlasMove{r,c} = move
  Some{P.AtlasMove{G.R180{},c}}

def flipped(turn: G.Turn) -> Maybe<&2,P.AtlasMove>:
  match turn:
    case G.Turn{b,m,G.T{}}:
      flip_move(primary(G.Turn{b,m,G.T{}}))
    case _: None{}

# The first O followed by the rest of the opening bag, three complete bags,
# and four more draws. Splitting off the O exposes the 31-piece tail.
def losing_tail() -> +List<G.Piece>:
  +bag = G.pieces()
  +two = List.append(&2,G.Piece,bag,bag)
  List.append(&2,G.Piece,[G.I{},G.S{},G.Z{},G.T{},G.L{},G.J{}],
    List.append(&2,G.Piece,bag,List.append(&2,G.Piece,two,[G.O{},G.I{},G.S{},G.Z{}])))

def losing_word() -> +List<G.Piece>:
  Con{G.O{},losing_tail()}

# Guarantees: this prefix first fails on draw 32 under the fixed choices.
# All earlier draws must succeed for first_fails to return true. The tail length fixes the exact
# index for first_loss_word_nonzero in FirstLossSafety.
law fixed_profile_first_loss:
  {W.first_fails(~Unit,~choose,Unit{},losing_word(),G.init()) == True{} : Bool} &
  {List.length(&2,G.Piece,losing_tail()) == 31n : Nat}
def fixed_profile_first_loss():
  ({==},{==})

def adaptive_word() -> +List<G.Piece>:
  List.append(&2,G.Piece,losing_word(),[G.T{},G.L{}])

# Guarantees: even a choice of the better T orientation with access to
# the whole future word cannot survive the first 34 pieces of this deal.
law profile_flips_exhausted:
  {Menu.survives(~primary,~flipped,adaptive_word())(G.init()) == False{} : Bool}
def profile_flips_exhausted():
  {==}

# Guarantees: this single legal word defeats every board-dependent choice
# between the scheduled and flipped T, under the ordinary game runner.
law adaptive_profile_fails:
  for ~flag: G.Turn -> Bool
  {V.run(~Unit,~(ctx => Menu.choice(~primary,~flipped,~flag)),Unit{},adaptive_word())(G.init()) == False{} : Bool}
def adaptive_profile_fails(flag):
  Menu.first_loss_selector_excluded(~primary,~flipped,~flag,adaptive_word(),G.init(),profile_flips_exhausted())
