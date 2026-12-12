import Base
import ../Proofs/ViabilityClasses.bend as V
import ../Proofs/ViabilityTiming.bend as T
import ../Proofs/Arithmetic.bend as A
import ../Tetris/Equality.bend as E

# In this two-state game True can move to either state. False has no move.
# The explicit instances also supply models for the generic proof parameters
# required by the pinned BendTT exporter. It checks the generic bodies with
# opaque parameters.
# One feature merges the two states. Keeping them apart recovers the win.
def live(+target: +List<Bool>, +b: Bool) -> Bool:
  Bool.and(b,V.nonempty(~Bool,target))

def live_push(+xs: +List<Bool>, +ys: +List<Bool>, sub: V.Sub(~Bool,xs,ys), +b: Bool,
  yes: {live(xs,b) == True{} : Bool}) -> {live(ys,b) == True{} : Bool}:
  match b:
    case False{}: yes
    case True{}:
      V.use_first(~Bool,{V.nonempty(~Bool,ys) == True{} : Bool},xs,yes,
        a => hit => V.present(~Bool,ys,a,sub(a,hit)))

def live_mono() -> V.Monotone(~Bool,~live):
  live_push

def live_hit(+b: Bool, hit: E.Member(Bool,b,[True{}])) -> {b == True{} : Bool}:
  match hit:
    case Inl{same}: same
    case Inr{none}: Empty.absurd({b == True{} : Bool},none)

def live_closed() -> V.Closed(~Bool,~live,[True{}]):
  b => hit => Equal.cong(Bool,Bool,a => live([True{}],a),b,True{},live_hit(b,hit))

def coarse(b: Bool) -> Nat:
  0n

def fine(b: Bool) -> Nat:
  match b:
    case False{}: 0n
    case True{}: 1n

def live_within() -> V.Sub(~Bool,[True{}],[False{},True{}]):
  b => hit => Inr{hit}

def cover_coarse() -> V.Covers(~Bool,~[False{},True{}],~coarse,[0n]):
  b => listed => Inl{{==}}

def cover_fine(+b: Bool, listed: E.Member(Bool,b,[False{},True{}])) -> E.Member(Nat,fine(b),[0n,1n]):
  match b:
    case False{}: Inl{{==}}
    case True{}: Inr{Inl{{==}}}

def live_initial() -> V.Sub(~Bool,[True{}],V.boards(~Bool,~[False{},True{}],~fine,[0n,1n])):
  live_within()

def live_peer(+a: Bool,+b: Bool,yes: {a == True{} : Bool},same: {fine(a) == fine(b) : Nat}) ->
  E.Member(Bool,b,[True{}]):
  match a b:
    case False{} value: Empty.absurd(E.Member(Bool,value,[True{}]),A.false_true(yes))
    case True{} False{}: Empty.absurd(E.Member(Bool,False{},[True{}]),A.succ_ne_zero(0n,same))
    case True{} True{}: Inl{{==}}

def live_whole() -> V.Union(~Bool,~[False{},True{}],~fine,[True{}]):
  a => b => hit => listed => same => live_peer(a,b,live_hit(a,hit),same)

def live_lower(+n: Nat) ->
  V.Sub(~Bool,[True{}],V.region(~Bool,~[False{},True{}],~fine,~live,~V.Lower{},[0n,1n],n)):
  V.viability_lower_maximal(~Bool,~[False{},True{}],~fine,~live,~live_mono(),~[True{}],
    ~live_closed(),~live_whole(),~[0n,1n],~live_initial(),n)

def live_upper(+n: Nat) ->
  V.Sub(~Bool,[True{}],V.region(~Bool,~[False{},True{}],~coarse,~live,~V.Upper{},[0n],n)):
  V.viability_upper_bound(~Bool,~[False{},True{}],~coarse,~live,~live_mono(),~[True{}],
    ~live_closed(),~live_within(),~[0n],~cover_coarse(),n)

def split() -> V.Refines(~Bool,~[False{},True{}],~fine,~coarse):
  a => b => x => y => same => {==}

def split_lower(+n: Nat) ->
  V.Sub(~Bool,V.region(~Bool,~[False{},True{}],~coarse,~live,~V.Lower{},[0n],n),
    V.region(~Bool,~[False{},True{}],~fine,~live,~V.Lower{},[0n,1n],n)):
  V.viability_refine_lower(~Bool,~[False{},True{}],~live,~live,~live_mono(),~coarse,~fine,~split(),
    ~[0n,1n],~cover_fine,[0n],n)

def split_upper(+n: Nat) ->
  V.Sub(~Bool,V.region(~Bool,~[False{},True{}],~fine,~live,~V.Upper{},[0n,1n],n),
    V.region(~Bool,~[False{},True{}],~coarse,~live,~V.Upper{},[0n],n)):
  V.viability_refine_upper(~Bool,~[False{},True{}],~live,~live,~live_mono(),~coarse,~fine,~split(),
    ~[0n],~cover_coarse(),[0n,1n],n)

# Both comparisons are strict, even when the starting class counts differ.
def split_complete() ->
  V.Sub(~Bool,[],[True{}]) & V.Sub(~Bool,[True{}],[False{},True{}]):
  V.viability_refine_completed(~Bool,~[False{},True{}],~live,~live_mono(),~coarse,~fine,~split(),
    ~[0n],~cover_coarse(),~[0n,1n],~cover_fine)

def separates(+a: Bool,+b: Bool,x: E.Member(Bool,a,[False{},True{}]),y: E.Member(Bool,b,[False{},True{}]),
  same: {fine(a) == fine(b) : Nat}) -> {a == b : Bool}:
  match a b:
    case False{} False{}: {==}
    case True{} True{}: {==}
    case True{} False{}: Empty.absurd({True{} == False{} : Bool},A.succ_ne_zero(0n,same))
    case False{} True{}: Empty.absurd({False{} == True{} : Bool},A.succ_ne_zero(0n,Equal.sym(Nat,0n,1n,same)))

def sandwich(+n: Nat) ->
  V.Sub(~Bool,[True{}],V.region(~Bool,~[False{},True{}],~fine,~live,~V.Upper{},[0n,1n],n)):
  V.viability_sandwich(~Bool,~[False{},True{}],~fine,~live,~live_mono(),~[0n,1n],~cover_fine,n)

def exact() -> V.Sub(~Bool,[True{}],[True{}]):
  V.viability_singleton_exact(~Bool,~[False{},True{}],~fine,~live,~live_mono(),~separates,~[0n,1n],~cover_fine,2n)

# Guarantees: merging the states leaves both undecided, separating them finds exactly True.
# Why it matters: this checks the direction of both bounds against explicit answers.
law viability_two_state:
  {V.result(~Bool,~[False{},True{}],~coarse,~live,~V.Lower{},[0n]) == [] : +List<Bool>} &
  {V.result(~Bool,~[False{},True{}],~coarse,~live,~V.Upper{},[0n]) == [False{},True{}] : +List<Bool>} &
  {V.result(~Bool,~[False{},True{}],~fine,~live,~V.Lower{},[0n,1n]) == [True{}] : +List<Bool>} &
  {V.result(~Bool,~[False{},True{}],~fine,~live,~V.Upper{},[0n,1n]) == [True{}] : +List<Bool>}
def viability_two_state():
  ({==},{==},{==},{==})

# False has no move and True can only move to False. The two local
# rank checks rule out a closed set without running the fixed point.
def lower_target(+unit: Unit,+b: Bool) -> Bool:
  Bool.not(b)

def down(+xs: +List<Bool>,+b: Bool) -> Bool:
  live(V.select(~Unit,~Bool,~lower_target,Unit{},xs),b)

def down_push(+xs: +List<Bool>,+ys: +List<Bool>,sub: V.Sub(~Bool,xs,ys),+b: Bool,
  yes: {down(xs,b) == True{} : Bool}) -> {down(ys,b) == True{} : Bool}:
  live_push(V.select(~Unit,~Bool,~lower_target,Unit{},xs),V.select(~Unit,~Bool,~lower_target,Unit{},ys),
    x => hit => V.both(E.Member(Bool,x,xs),{Bool.not(x) == True{} : Bool},
      E.Member(Bool,x,V.select(~Unit,~Bool,~lower_target,Unit{},ys)),
      V.selected(~Unit,~Bool,~lower_target,Unit{},xs,x,hit),
      old => no => V.keep(~Unit,~Bool,~lower_target,Unit{},ys,x,sub(x,old),no)),b,yes)

def falling(+b: Bool, hit: E.Member(Bool,b,[False{},True{}])) ->
  {down(V.above(~Bool,~[False{},True{}],~fine,fine(b)),b) == False{} : Bool}:
  match b:
    case False{}: {==}
    case True{}: {==}

def no_member(+b: Bool, hit: E.Member(Bool,b,[])) -> Empty:
  V.viability_rank_excludes(~Bool,~[False{},True{}],~down,~down_push,~fine,~falling,
    ~[],~(+x => none => Empty.absurd({down([],x) == True{} : Bool},none)),
    ~(+x => none => Empty.absurd(E.Member(Bool,x,[False{},True{}]),none)),b,hit)

# One draw goes to any next board from True. Requiring all peers at
# that halfway point rejects the winning True -> True -> True path.
def refill_bounds(+n: Nat) ->
  V.Sub(~Bool,
    V.region(~Bool,~[False{},True{}],~fine,
      ~T.via(~Bool,~[False{},True{}],~live,~T.peers(~Bool,~[False{},True{}],~coarse,~live,~V.Lower{})),
      ~V.Lower{},[0n,1n],n),
    V.region(~Bool,~[False{},True{}],~fine,~T.via(~Bool,~[False{},True{}],~live,~live),~V.Lower{},[0n,1n],n)) &
  V.Sub(~Bool,
    V.region(~Bool,~[False{},True{}],~fine,~T.via(~Bool,~[False{},True{}],~live,~live),~V.Upper{},[0n,1n],n),
    V.region(~Bool,~[False{},True{}],~fine,
      ~T.via(~Bool,~[False{},True{}],~live,~T.peers(~Bool,~[False{},True{}],~coarse,~live,~V.Upper{})),
      ~V.Upper{},[0n,1n],n)):
  T.viability_refill_bounds(~Bool,~[False{},True{}],~fine,~[0n,1n],~cover_fine,
    ~[False{},True{}],~coarse,~live,~live,~live_mono(),~live_mono(),n)

# Guarantees: both timing inclusions can be strict. In the second
# example the only intermediate choice is False, which cannot finish.
law viability_strict_timing:
  {T.via(~Bool,~[False{},True{}],~live,~T.peers(~Bool,~[False{},True{}],~coarse,~live,~V.Lower{}),
    [True{}],True{}) == False{} : Bool} &
  {T.via(~Bool,~[False{},True{}],~live,~live,[True{}],True{}) == True{} : Bool} &
  {T.via(~Bool,~[False{},True{}],~down,~live,[True{}],True{}) == False{} : Bool} &
  {T.via(~Bool,~[False{},True{}],~down,~T.peers(~Bool,~[False{},True{}],~coarse,~live,~V.Upper{}),
    [True{}],True{}) == True{} : Bool}
def viability_strict_timing():
  ({==},{==},{==},{==})
