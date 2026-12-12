# 08. Online policies and entry
import Base
import ../Tetris/Game.bend as G
import ../Tetris/ViabilityReplay.bend as R
import ../Tetris/ViabilityPartition.bend as P

# The first-hit policy on "oi 1 draw lower boards" has a two-state
# reachable component from empty. I clears its own row. O toggles
# between empty and [3,3,0,0] by playing on the unoccupied side.
type Draw is Data:
  Square{}
  Line{}

def key(left: Bool) -> U32:
  Bool.pick(U32,left,51,0)

# Guarantees: the two reachable boards have class IDs 0 and 96 for
# the floor-gap partition. The certificate assigns all three bits to both.
law control_classes:
  {P.feature(P.BuriedRows{1},0,P.board(0)) == 0 : U32} &
  {P.feature(P.BuriedRows{1},51,P.board(51)) == 96 : U32}
def control_classes():
  ({==},{==})

def next(left: Bool,p: Draw) -> Bool:
  match p:
    case Square{}: Bool.not(left)
    case Line{}: left

def play(+b: U32,p: Draw) -> U32:
  match p:
    case Square{}: R.move(b,G.O{},G.R0{},Bool.pick(Nat,U32.is_zero(U32.and(b,1)),0n,2n),4)
    case Line{}: R.move(b,G.I{},G.R0{},0n,4)

# Guarantees: every controlled move on the reachable component has
# its stated exact successor, including line compaction.
law control_closed:
  for +left: Bool
  for +p: Draw
  {play(key(left),p) == key(next(left,p)) : U32}
def control_closed(left,p):
  match left p:
    case False{} Square{}: {==}
    case False{} Line{}: {==}
    case True{} Square{}: {==}
    case True{} Line{}: {==}

def valid(+left: Bool) -> {R.valid(key(left),4) == True{} : Bool}:
  match left:
    case False{}: {==}
    case True{}: {==}

# Run on the actual key returned by replay. On every step, read the
# lower-left cell to select the O column and reject overflow explicitly.
def run(word: +List<Draw>,+b: U32) -> Bool:
  match word:
    case Nil{}: R.valid(b,4)
    case Con{p,tail}:
      Bool.and(R.valid(b,4),run(tail,play(b,p)))

def play_from(+word: +List<Draw>,+left: Bool) ->
  {run(word,key(left)) == True{} : Bool}:
  match word:
    case Nil{}: valid(left)
    case Con{+p,+tail}:
      %Equal.sym(Bool,R.valid(key(left),4),True{},valid(left)) :
        {Bool.and(_,run(tail,play(key(left),p))) == True{} : Bool}
      %Equal.sym(U32,play(key(left),p),key(next(left,p)),control_closed(left,p)) :
        {run(tail,_) == True{} : Bool}
      play_from(tail,next(left,p))

# Guarantees: a single online controller survives every finite prefix
# of every O/I stream from empty on the four-column, four-row control.
law control_survival:
  for +word: +List<Draw>
  {run(word,0) == True{} : Bool}
def control_survival(word):
  play_from(word,False{})

# Empty alone cannot be closed even at refills. In either draw order
# the O and I cannot clear back to empty in a single two-piece bag.
# Guarantees: among refill families containing empty, two distinct
# boards are necessary and the two controlled boards suffice.
law control_minimal:
  {R.order(~Unit,~(+ctx => +x => U32.is_zero(x)),Unit{},0,G.O{},G.I{},4) == False{} : Bool} &
  {R.order(~Unit,~(+ctx => +x => U32.is_zero(x)),Unit{},0,G.I{},G.O{},4) == False{} : Bool} &
  {R.recheck(~(+x => Bool.or(U32.is_zero(x),U32.is_eq(x,51))),0,4) == True{} : Bool} &
  {R.recheck(~(+x => Bool.or(U32.is_zero(x),U32.is_eq(x,51))),51,4) == True{} : Bool}
def control_minimal():
  ({==},{==},{==},{==})
