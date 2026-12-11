import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./FirstLossCutoff.bend as Cut
import ./FirstLossSafety.bend as S

# At a successful endpoint, continue with the supplied suffix. A prefix
# that cannot reach a state makes no claim about any later state.
def continuation(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D,
  word: +List<G.Piece>, end: Maybe<&2,G.State>) -> Bool:
  match end:
    case None{}: True{}
    case Some{x}: V.run(~D,~choose,ctx,word)(x)

def after_play(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +word: +List<G.Piece>, +out: Maybe<&2,G.Outcome>,
  safe: {P.resume(V.run(~D,~choose,ctx,word),out) == True{} : Bool}) ->
  {continuation(~D,~choose,ctx,word,Cut.arrived(out)) == True{} : Bool}:
  match out:
    case Some{G.Played{y,lines}}: safe
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}

def after_draw(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +p: G.Piece, +word: +List<G.Piece>, +end: Maybe<&2,G.State>,
  safe: {continuation(~D,~choose,ctx,Con{p,word},end) == True{} : Bool}) ->
  {continuation(~D,~choose,ctx,word,Cut.follow(~D,~choose,ctx,p,end)) == True{} : Bool}:
  match end:
    case None{}: {==}
    case Some{+x}: after_play(~D,~choose,ctx,word,V.step(~D,~choose,ctx,G.draw(x,p)),safe)

# The path is stored newest draw first. Move each head to the front of
# the remaining suffix so the runner always sees the chronological word.
def after_prefix(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +start: G.State,
  +rev: +List<G.Piece>, +suffix: +List<G.Piece>, safe: S.safe(~D,~choose,ctx,start)) ->
  {continuation(~D,~choose,ctx,suffix,Cut.reached(~D,~choose,ctx,start,rev)) == True{} : Bool}:
  match rev:
    case Nil{}: safe(suffix)
    case Con{+p,+rest}: after_draw(~D,~choose,ctx,p,suffix,Cut.reached(~D,~choose,ctx,start,rest),
      after_prefix(~D,~choose,ctx,start,rest,Con{p,suffix},safe))

# Guarantees: survival on every word passes to the endpoint of every
# successful concrete prefix for this same fixed online policy.
law first_loss_reachable_safety:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +start: G.State
  for +rev: +List<G.Piece>
  for +x: G.State
  for path: Cut.Path(~D,~choose,ctx,start,rev,x)
  for safe: S.safe(~D,~choose,ctx,start)
  S.safe(~D,~choose,ctx,x)
def first_loss_reachable_safety(D,choose,ctx,start,rev,x,path,safe):
  +suffix => %path : {continuation(~D,~choose,ctx,suffix,_) == True{} : Bool}
    after_prefix(~D,~choose,ctx,start,rev,suffix,safe)

# Guarantees: for every chosen width, safety of this policy implies the
# reachable zero-extension certificate. No assumption about recurrence
# order or finite state enumeration enters either direction.
law first_loss_cutoff_necessary:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +start: G.State
  for +d: Nat
  for safe: S.safe(~D,~choose,ctx,start)
  Cut.Extends(~D,~choose,ctx,start,d)
def first_loss_cutoff_necessary(D,choose,ctx,start,d,safe):
  +rev => +x => path => early => S.first_loss_kernel_zero(~D,~choose,ctx,d,x,
    first_loss_reachable_safety(~D,~choose,ctx,start,rev,x,path,safe))

def force(+bit: Bool, false_is_impossible: {bit == False{} : Bool} -> Empty) -> {bit == True{} : Bool}:
  match bit:
    case True{}: {==}
    case False{}: Empty.absurd({False{} == True{} : Bool},false_is_impossible({==}))

# Guarantees: the initial window and the reachable extension condition
# certify the very same policy on all finite input words from any start.
law first_loss_cutoff_sufficient:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +start: G.State
  for +d: Nat
  for early: Cut.InitialZeros(~D,~choose,ctx,start,d)
  for extend: Cut.Extends(~D,~choose,ctx,start,d)
  S.safe(~D,~choose,ctx,start)
def first_loss_cutoff_sufficient(D,choose,ctx,start,d,early,extend):
  +word => force(V.run(~D,~choose,ctx,word)(start),
    fail => Cut.exclude_play(~D,~choose,ctx,start,d,early,extend,(word,fail)))
