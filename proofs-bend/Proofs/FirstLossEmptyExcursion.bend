# 18. First loss before returning to the empty board at refill
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Equality.bend as E
import ./Equality.bend as Eq
import ./FirstLossExcursion.bend as X
import ./FirstLossSafety.bend as S
import ./FirstLossBank.bend as Bank
import ./ReturnBranches.bend as Root

# The actual fresh game stores mask 127. A successful last placement of
# a bag stores mask zero until the next draw. Returns look for this latter
# representation. An empty board partway through a bag is not a return.
def refill() -> G.State:
  G.State{G.empty(),0}

def hit(x: G.State) -> Bool:
  E.state_same(x,refill())

def safe_at_refill(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D,
  word: +List<G.Piece>, ok: {X.excursion(~D,~choose,~hit,ctx,word,G.init()) == True{} : Bool}) ->
  {X.excursion(~D,~choose,~hit,ctx,word,refill()) == True{} : Bool}:
  match word:
    case Nil{}: {==}
    case Con{p,ps}: ok

def run_from_empty(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D,
  word: +List<G.Piece>, ok: {V.run(~D,~choose,ctx,word)(refill()) == True{} : Bool}) ->
  {V.run(~D,~choose,ctx,word)(G.init()) == True{} : Bool}:
  match word:
    case Nil{}: {==}
    case Con{p,ps}: ok

# Guarantees: universal safety up to the first live empty-board refill
# from the actual new game is sufficient for survival of every finite
# word. The reverse implication is first_loss_safe_excursion for hit.
law first_loss_empty_excursion_safe:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for opening: @+word: +List<G.Piece> -> {X.excursion(~D,~choose,~hit,ctx,word,G.init()) == True{} : Bool}
  S.safe(~D,~choose,ctx,G.init())
def first_loss_empty_excursion_safe(D,choose,ctx,opening):
  +word => run_from_empty(~D,~choose,ctx,word,X.first_loss_single_return_safe(~D,~choose,~hit,ctx,refill(),
    +y => found => Eq.state_sound(y,refill(),found),+ps => safe_at_refill(~D,~choose,ctx,ps,opening(ps)))(word))

# Guarantees: discharging the single new-game excursion obligation for one
# fixed online policy gives the root statement. No recurrence or return-time
# bound is assumed.
law first_loss_empty_excursion_play:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for opening: @+word: +List<G.Piece> -> {X.excursion(~D,~choose,~hit,ctx,word,G.init()) == True{} : Bool}
  Root.InfinitePlay()
def first_loss_empty_excursion_play(D,choose,ctx,opening):
  Bank.first_loss_bank_from_zero(~D,~choose,ctx,+i => S.first_loss_kernel_zero(~D,~choose,ctx,i,G.init(),
    first_loss_empty_excursion_safe(~D,~choose,ctx,opening)))
