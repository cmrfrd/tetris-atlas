# 18. First-loss coefficients of a recurring table policy
import Base
import ../Tetris/Game.bend as G
import ../Tetris/StrategyTable.bend as T
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Value.bend as V
import ./FirstLossSafety.bend as S
import ../Tetris/Policy.bend as P
import ./FirstLossTable.bend as L
import ./FirstLossWords.bend as W
import ./FirstLossBank.bend as Bank
import ./ReturnBranches.bend as Root
import ../Tetris/BoardSet.bend as Boards
import ./FamilyEntry.bend as Entry
import ./BoardSet.bend as Sets
import ./Equality.bend as Eq

# Each arrival at a valid target may owe its own positive number of draws
# before the next return. The table itself is fixed through every return.
def Return(~table: T.Table, ~mem: G.Board -> Bool, +x: G.State) -> Type:
  Exists(Nat,left => L.Wins(~T.moves(table),~mem,1n+left,x))

# One renewal receipt per possible future draw suffices for a finite word.
# The input program that supplies these receipts is required for every horizon.
def Receipts(~table: T.Table, ~mem: G.Board -> Bool, count: Nat) -> Type:
  match count:
    case 0n: Unit
    case 1n+n: (@+x: G.State -> {F.landing(~mem,x) == True{} : Bool} -> Return(~table,~mem,x)) & Receipts(~table,~mem,n)

# Each step consumes one element of the word. One renewal receipt is
# available per draw, even when a return takes just one placement.
def continue_run(~table: T.Table, ~mem: G.Board -> Bool, +ps: +List<G.Piece>, +x: G.State, receipt: Return(~table,~mem,x),
  run: @+n: Nat -> L.Wins(~T.moves(table),~mem,1n+n,x) -> {V.run(~T.Table,~L.choose,table,ps)(x) == True{} : Bool}) ->
  {V.run(~T.Table,~L.choose,table,ps)(x) == True{} : Bool}:
  (+n,win) = receipt
  run(n,win)

def at_turn(~table: T.Table, ~mem: G.Board -> Bool, +ps: +List<G.Piece>, +x: G.State, +left: Nat,
  held: L.Wins(~T.moves(table),~mem,left,x),
  again: @+y: G.State -> {F.landing(~mem,y) == True{} : Bool} -> Return(~table,~mem,y),
  run: @+n: Nat -> L.Wins(~T.moves(table),~mem,1n+n,x) -> {V.run(~T.Table,~L.choose,table,ps)(x) == True{} : Bool}) ->
  {V.run(~T.Table,~L.choose,table,ps)(x) == True{} : Bool}:
  match left:
    case 0n: continue_run(~table,~mem,ps,x,again(x,held),run)
    case 1n++n: run(n,held)

def step(~table: T.Table, ~mem: G.Board -> Bool, +ps: +List<G.Piece>, +left: Nat, +out: Maybe<&2,G.Outcome>,
  good: L.step_ok(~T.moves(table),~mem,left,out),
  run: @+y: G.State -> L.Wins(~T.moves(table),~mem,left,y) -> {V.run(~T.Table,~L.choose,table,ps)(y) == True{} : Bool}) ->
  {P.resume(V.run(~T.Table,~L.choose,table,ps),out) == True{} : Bool}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({False{} == True{} : Bool},good)
    case Some{G.TopOut{}}: Empty.absurd({False{} == True{} : Bool},good)
    case Some{G.Played{+y,lines}}: run(y,good)

def run_step(~table: T.Table, ~mem: G.Board -> Bool, +ps: +List<G.Piece>, +p: G.Piece, +x: G.State, +left: Nat,
  +win: L.Wins(~T.moves(table),~mem,1n+left,x), receipts: Receipts(~table,~mem,1n+List.length(&2,G.Piece,ps)),
  run: @+y: G.State -> @+n: Nat -> L.Wins(~T.moves(table),~mem,1n+n,y) -> Receipts(~table,~mem,List.length(&2,G.Piece,ps)) ->
    {V.run(~T.Table,~L.choose,table,ps)(y) == True{} : Bool}) ->
  {V.run(~T.Table,~L.choose,table,Con{p,ps})(x) == True{} : Bool}:
  (again,rest) = receipts
  step(~table,~mem,ps,left,V.step(~T.Table,~L.choose,table,G.draw(x,p)),
    L.revealed(~table,~mem,left,G.draw(x,p),L.at_piece(~T.moves(table),~mem,left,x,p,L.split(~T.moves(table),~mem,left,x,win))),
    +y => good => at_turn(~table,~mem,ps,y,left,good,again,+n => won => run(y,n,won,rest)))

# Guarantees: positive return receipts for each new landing suffice to
# play a whole word under the same table, allowing different return lengths.
law first_loss_renewing_table_word:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +word: +List<G.Piece>
  for +x: G.State
  for +left: Nat
  for +entry: L.Wins(~T.moves(table),~mem,1n+left,x)
  for receipts: Receipts(~table,~mem,List.length(&2,G.Piece,word))
  {V.run(~T.Table,~L.choose,table,word)(x) == True{} : Bool}
def first_loss_renewing_table_word(table,mem,word,x,left,entry,receipts):
  match word:
    case Nil{}: {==}
    case Con{+p,+ps}: run_step(~table,~mem,ps,p,x,left,entry,receipts,
      +y => +n => won => rest => first_loss_renewing_table_word(~table,~mem,ps,y,n,won,rest))

# Guarantees: if the same table supplies the finite returns for every
# horizon, its first-loss coefficients vanish at every offset from entry.
law first_loss_renewing_table:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +x: G.State
  for +left: Nat
  for +entry: L.Wins(~T.moves(table),~mem,1n+left,x)
  for +i: Nat
  for renews: @+count: Nat -> Receipts(~table,~mem,count)
  {W.mass(~T.Table,~L.choose,table,i,G.pieces(),x) == 0n : Nat}
def first_loss_renewing_table(table,mem,x,left,entry,i,renews):
  S.first_loss_kernel_zero(~T.Table,~L.choose,table,i,x,
    +word => first_loss_renewing_table_word(~table,~mem,word,x,left,entry,renews(List.length(&2,G.Piece,word))))

# Guarantees: a positive entry at the actual new game and the same
# return certificate give a return bank satisfying the project's root claim.
law first_loss_renewing_table_infinite_play:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +left: Nat
  for +entry: L.Wins(~T.moves(table),~mem,1n+left,G.init())
  for renews: @+count: Nat -> Receipts(~table,~mem,count)
  Root.InfinitePlay()
def first_loss_renewing_table_infinite_play(table,mem,left,entry,renews):
  Bank.first_loss_bank_from_zero(~T.Table,~L.choose,table,+i =>
    first_loss_renewing_table(~table,~mem,G.init(),left,entry,i,renews))

# The target is the finite set of fresh-bag boards stored in the policy.
# F.landing includes validity and exhaustion. At an admitted board,
# closed_member_wins supplies a seven-draw return for the very same table.
def fresh(~set: Boards.BoardSet, ~table: T.Table, +b: G.Board, +m: U32,
  +closed: {F.closed(~T.moves(table),~(board => Boards.has(set,board)),Boards.boards(set)) == True{} : Bool},
  landed: {F.landing(~(board => Boards.has(set,board)),G.State{b,m}) == True{} : Bool}) -> Return(~table,~(board => Boards.has(set,board)),G.State{b,m}):
  +valid = P.node_valid(G.State{b,m})
  +settled = Eq.and_right(valid,F.settled(~(board => Boards.has(set,board)),G.State{b,m}),landed)
  +zero = Eq.and_left(U32.is_zero(m),Boards.has(set,b),settled)
  +found = Eq.and_right(U32.is_zero(m),Boards.has(set,b),settled)
  (6n, %Equal.sym(U32,m,0,Eq.column_sound(m,0,zero)) : L.Wins(~T.moves(table),~(board => Boards.has(set,board)),7n,G.State{b,_})
    Entry.closed_member_wins(~T.moves(table),~(board => Boards.has(set,board)),Boards.boards(set),b,closed,Sets.has_member(set,b,found)))

def at_landing(~set: Boards.BoardSet, ~table: T.Table, +x: G.State,
  +closed: {F.closed(~T.moves(table),~(b => Boards.has(set,b)),Boards.boards(set)) == True{} : Bool},
  landed: {F.landing(~(b => Boards.has(set,b)),x) == True{} : Bool}) -> Return(~table,~(b => Boards.has(set,b)),x):
  G.State{b,m} = x
  fresh(~set,~table,b,m,closed,landed)

def repeat_closed(~set: Boards.BoardSet, ~table: T.Table, count: Nat,
  +closed: {F.closed(~T.moves(table),~(b => Boards.has(set,b)),Boards.boards(set)) == True{} : Bool}) ->
  Receipts(~table,~(b => Boards.has(set,b)),count):
  match count:
    case 0n: Unit{}
    case 1n+n: (+y => landed => at_landing(~set,~table,y,closed,landed),repeat_closed(~set,~table,n,closed))

# Guarantees: one checked closure on a finite refill family forces every
# first-loss coefficient to vanish, for this table itself and any positive
# entry into the family. The entry state need not be a listed refill.
law first_loss_closed_table_zero:
  for ~set: Boards.BoardSet
  for ~table: T.Table
  for +x: G.State
  for +left: Nat
  for +entry: L.Wins(~T.moves(table),~(b => Boards.has(set,b)),1n+left,x)
  for +closed: {F.closed(~T.moves(table),~(b => Boards.has(set,b)),Boards.boards(set)) == True{} : Bool}
  for +i: Nat
  {W.mass(~T.Table,~L.choose,table,i,G.pieces(),x) == 0n : Nat}
def first_loss_closed_table_zero(set,table,x,left,entry,closed,i):
  first_loss_renewing_table(~table,~(b => Boards.has(set,b)),x,left,entry,i,+n => repeat_closed(~set,~table,n,closed))

# Guarantees: a single finite closure check and a positive entry from the
# actual empty board suffice for the project's infinite-play statement.
law first_loss_closed_table_play:
  for ~set: Boards.BoardSet
  for ~table: T.Table
  for +left: Nat
  for +entry: L.Wins(~T.moves(table),~(b => Boards.has(set,b)),1n+left,G.init())
  for +closed: {F.closed(~T.moves(table),~(b => Boards.has(set,b)),Boards.boards(set)) == True{} : Bool}
  Root.InfinitePlay()
def first_loss_closed_table_play(set,table,left,entry,closed):
  first_loss_renewing_table_infinite_play(~table,~(b => Boards.has(set,b)),left,entry,
    +n => repeat_closed(~set,~table,n,closed))
