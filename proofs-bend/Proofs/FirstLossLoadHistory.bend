import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/History.bend as H
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Bag.bend as Bag
import ./GameHistory.bend as Games
import ./History.bend as Hist
import ./FirstLossColumnLoad.bend as Load
import ./FirstLossDeposit.bend as Deposit

# 3. Accumulated column demand along canonical successful histories
#
# Heights and intermediate boards need never enter the sum: each summand
# is determined by the recorded piece, rotation and horizontal placement.
def delivered(+k: Nat, records: +List<H.PlayRecord>) -> Nat:
  match records:
    case Nil{}: 0n
    case Con{H.PlayRecord{p,r,col,next,lines},tail}:
      Nat.add(Deposit.cell_at(k,Deposit.deposits(p,r,col)),delivered(k,tail))

def actual_step(+b: G.Board, +p: G.Piece, +r: G.Rotation, +col: Nat, +k: Nat, +draw: Maybe<&2,G.Turn>,
  +inside: {Nat.is_lt(k,10n) == True{} : Bool}, +live: {G.is_lost(b) == False{} : Bool}, effect: R.DrawEffect(b,p,draw)) ->
  Load.ledger(k,Nat.add(Load.load(b,k),Deposit.cell_at(k,Deposit.deposits(p,r,col))),R.play_draw(draw,r,col)):
  match draw:
    case None{}: Unit{}
    case Some{G.Turn{+board,+m,+piece}}:
      (+board_eq,+piece_eq,removed) = effect
      +total = Nat.add(Load.load(board,k),Deposit.cell_at(k,Deposit.deposits(piece,r,col)))
      +wanted = Nat.add(Load.load(b,k),Deposit.cell_at(k,Deposit.deposits(p,r,col)))
      +sum_eq = A.add_equal(Load.load(board,k),Load.load(b,k),Deposit.cell_at(k,Deposit.deposits(piece,r,col)),Deposit.cell_at(k,Deposit.deposits(p,r,col)),
        Equal.cong(G.Board,Nat,x => Load.load(x,k),board,b,board_eq),
        Equal.cong(G.Piece,Nat,q => Deposit.cell_at(k,Deposit.deposits(q,r,col)),piece,p,piece_eq))
      +parent = Equal.trans(Bool,G.is_lost(board),G.is_lost(b),False{},Equal.cong(G.Board,Bool,G.is_lost,board,b,board_eq),live)
      %sum_eq : Load.ledger(k,_,G.play(G.Turn{board,m,piece},r,col))
      Deposit.first_loss_fixed_deposit(board,m,piece,r,col,k,inside,parent)

def actual_load(+k: Nat, +total: Nat, +next: G.State, +lines: Nat, +out: G.Outcome,
  accepted: {out == G.Played{next,lines} : G.Outcome}, local: Load.ledger(k,total,out)) ->
  {Nat.add(lines,Load.load(R.state_board(next),k)) == total : Nat}:
  match next:
    case G.State{b,m}:
      %accepted : Load.ledger(k,total,_)
      local

def step(+k: Nat, +s: G.State, +p: G.Piece, +r: G.Rotation, +col: Nat, +y: G.State, +n: Nat,
  inside: {Nat.is_lt(k,10n) == True{} : Bool}, live: {G.is_lost(R.state_board(s)) == False{} : Bool},
  accepted: {R.play_draw(G.draw(s,p),r,col) == G.Played{y,n} : G.Outcome}) ->
  {Nat.add(n,Load.load(R.state_board(y),k)) == Nat.add(Load.load(R.state_board(s),k),Deposit.cell_at(k,Deposit.deposits(p,r,col))) : Nat}:
  match s:
    case G.State{+b,+m}:
      +draw = G.draw(G.State{b,m},p)
      +total = Nat.add(Load.load(b,k),Deposit.cell_at(k,Deposit.deposits(p,r,col)))
      actual_load(k,total,y,n,R.play_draw(draw,r,col),accepted,actual_step(b,p,r,col,k,draw,inside,live,Bag.draw_effect(b,m,p)))

def concatenate(+lines: Nat, +later: Nat, +after: Nat, +mid: Nat, +before: Nat, +delta: Nat, +rest: Nat,
  first: {Nat.add(lines,mid) == Nat.add(before,delta) : Nat}, tail: {Nat.add(later,after) == Nat.add(mid,rest) : Nat}) ->
  {Nat.add(Nat.add(lines,later),after) == Nat.add(before,Nat.add(delta,rest)) : Nat}:
  Equal.trans(Nat,Nat.add(Nat.add(lines,later),after),Nat.add(lines,Nat.add(later,after)),Nat.add(before,Nat.add(delta,rest)),
    A.add_assoc(lines,later,after),Equal.trans(Nat,Nat.add(lines,Nat.add(later,after)),Nat.add(lines,Nat.add(mid,rest)),Nat.add(before,Nat.add(delta,rest)),
      Equal.cong(Nat,Nat,v => Nat.add(lines,v),Nat.add(later,after),Nat.add(mid,rest),tail),
      Equal.trans(Nat,Nat.add(lines,Nat.add(mid,rest)),Nat.add(Nat.add(lines,mid),rest),Nat.add(before,Nat.add(delta,rest)),
        Equal.sym(Nat,Nat.add(Nat.add(lines,mid),rest),Nat.add(lines,Nat.add(mid,rest)),A.add_assoc(lines,mid,rest)),
        Equal.trans(Nat,Nat.add(Nat.add(lines,mid),rest),Nat.add(Nat.add(before,delta),rest),Nat.add(before,Nat.add(delta,rest)),
          Equal.cong(Nat,Nat,v => Nat.add(v,rest),Nat.add(lines,mid),Nat.add(before,delta),first),A.add_assoc(before,delta,rest)))))

def valid_board(+s: G.State, +y: G.State, +n: Nat,
  facts: R.BoardValid(R.state_board(y)) & {Nat.add(C.total(R.state_board(y)),Nat.mul(n,10n)) == Nat.add(C.total(R.state_board(s)),4n) : Nat}) ->
  R.BoardValid(R.state_board(y)):
  (valid,conserved) = facts
  valid

def bundle(+k: Nat, +s: G.State, +end: G.State, +tail: +List<H.PlayRecord>, +p: G.Piece, +r: G.Rotation, +col: Nat, +y: G.State, +n: Nat,
  first: {Nat.add(n,Load.load(R.state_board(y),k)) == Nat.add(Load.load(R.state_board(s),k),Deposit.cell_at(k,Deposit.deposits(p,r,col))) : Nat},
  later: R.BoardValid(R.state_board(end)) &
    {Nat.add(H.cleared(tail),Load.load(R.state_board(end),k)) == Nat.add(Load.load(R.state_board(y),k),delivered(k,tail)) : Nat}) ->
  R.BoardValid(R.state_board(end)) &
    {Nat.add(Nat.add(n,H.cleared(tail)),Load.load(R.state_board(end),k)) ==
      Nat.add(Load.load(R.state_board(s),k),Nat.add(Deposit.cell_at(k,Deposit.deposits(p,r,col)),delivered(k,tail))) : Nat}:
  (valid,following) = later
  (valid,concatenate(n,H.cleared(tail),Load.load(R.state_board(end),k),Load.load(R.state_board(y),k),Load.load(R.state_board(s),k),
    Deposit.cell_at(k,Deposit.deposits(p,r,col)),delivered(k,tail),first,following))

def carry_valid(+s: G.State, +end: G.State, eq: {s == end : G.State}, valid: R.BoardValid(R.state_board(s))) ->
  R.BoardValid(R.state_board(end)):
  %eq : R.BoardValid(R.state_board(_))
  valid

def bounded_history(+records: +List<H.PlayRecord>, +s: G.State, +end: G.State, +k: Nat,
  +inside: {Nat.is_lt(k,10n) == True{} : Bool}, valid: R.BoardValid(R.state_board(s)), history: H.GameHistory(records,s,end)) ->
  R.BoardValid(R.state_board(end)) &
  {Nat.add(H.cleared(records),Load.load(R.state_board(end),k)) == Nat.add(Load.load(R.state_board(s),k),delivered(k,records)) : Nat}:
  match records:
    case Nil{}:
      +eq = {history : {s == end : G.State}}
      (carry_valid(s,end,eq,valid),
       Equal.trans(Nat,Load.load(R.state_board(end),k),Load.load(R.state_board(s),k),Nat.add(Load.load(R.state_board(s),k),0n),
        Equal.cong(G.State,Nat,x => Load.load(R.state_board(x),k),end,s,Equal.sym(G.State,s,end,eq)),
        Equal.sym(Nat,Nat.add(Load.load(R.state_board(s),k),0n),Load.load(R.state_board(s),k),A.add_zero(Load.load(R.state_board(s),k)))))
    case Con{H.PlayRecord{+p,+r,+col,+y,+n},+tail}:
      (+normal,+live) = valid
      (+accepted,rest) = history
      alive = valid_board(s,y,n,Games.step(s,p,r,col,y,n,(normal,live),accepted))
      bundle(k,s,end,tail,p,r,col,y,n,step(k,s,p,r,col,y,n,inside,live,accepted),bounded_history(tail,y,end,k,inside,alive,rest))

def take_ledger(+k: Nat, +records: +List<H.PlayRecord>, +s: G.State, +end: G.State,
  facts: R.BoardValid(R.state_board(end)) &
   {Nat.add(H.cleared(records),Load.load(R.state_board(end),k)) == Nat.add(Load.load(R.state_board(s),k),delivered(k,records)) : Nat}) ->
   {Nat.add(H.cleared(records),Load.load(R.state_board(end),k)) == Nat.add(Load.load(R.state_board(s),k),delivered(k,records)) : Nat}:
  (valid,local) = facts
  local

# Guarantees: each column's delivered cells plus its starting population equal
# its final population plus the common line count on every accepted history.
law first_loss_column_history:
  for +records: +List<H.PlayRecord>
  for +s: G.State
  for +end: G.State
  for +k: Nat
  for +inside: {Nat.is_lt(k,10n) == True{} : Bool}
  for valid: R.BoardValid(R.state_board(s))
  for history: H.GameHistory(records,s,end)
  {Nat.add(H.cleared(records),Load.load(R.state_board(end),k)) == Nat.add(Load.load(R.state_board(s),k),delivered(k,records)) : Nat}
def first_loss_column_history(records,s,end,k,inside,valid,history):
  take_ledger(k,records,s,end,bounded_history(records,s,end,k,inside,valid,history))

def empty_load(+k: Nat) -> {Load.load(G.empty(),k) == 0n : Nat}:
  match k:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n+n: {==}

def bracket(+n: Nat, +population: Nat, +delta: Nat, accounting: {Nat.add(n,population) == delta : Nat},
  bound: {Nat.is_le(population,20n) == True{} : Bool}) ->
  {Nat.is_le(n,delta) == True{} : Bool} & {Nat.is_le(delta,Nat.add(n,20n)) == True{} : Bool}:
  %accounting : {Nat.is_le(n,_) == True{} : Bool} & {Nat.is_le(_,Nat.add(n,20n)) == True{} : Bool}
  (Hist.le_add(n,population),A.add_left(n,population,20n,bound))

def from_empty(+rs: +List<H.PlayRecord>, +end: G.State, +k: Nat, inside: {Nat.is_lt(k,10n) == True{} : Bool},
  facts: R.BoardValid(R.state_board(end)) &
    {Nat.add(H.cleared(rs),Load.load(R.state_board(end),k)) == Nat.add(Load.load(G.empty(),k),delivered(k,rs)) : Nat}) ->
  {Nat.is_le(H.cleared(rs),delivered(k,rs)) == True{} : Bool} & {Nat.is_le(delivered(k,rs),Nat.add(H.cleared(rs),20n)) == True{} : Bool}:
  ((normalized,live),local) = facts
  bracket(H.cleared(rs),Load.load(R.state_board(end),k),delivered(k,rs),
    Equal.trans(Nat,Nat.add(H.cleared(rs),Load.load(R.state_board(end),k)),Nat.add(Load.load(G.empty(),k),delivered(k,rs)),delivered(k,rs),local,
      Equal.cong(Nat,Nat,z => Nat.add(z,delivered(k,rs)),Load.load(G.empty(),k),0n,empty_load(k))),
    Load.first_loss_column_capacity(R.state_board(end),k,live))

def lower(+n: Nat, +x: Nat, +y: Nat, pair: {Nat.is_le(n,x) == True{} : Bool} & {Nat.is_le(x,y) == True{} : Bool}) ->
  {Nat.is_le(n,x) == True{} : Bool}:
  (lo,hi) = pair
  lo

def upper(+n: Nat, +x: Nat, +y: Nat, pair: {Nat.is_le(n,x) == True{} : Bool} & {Nat.is_le(x,y) == True{} : Bool}) ->
  {Nat.is_le(x,y) == True{} : Bool}:
  (lo,hi) = pair
  hi

# Guarantees: from the empty board the number of cells delivered to every
# column is between the total lines cleared and that same number plus twenty.
law first_loss_column_bracket:
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for +k: Nat
  for +inside: {Nat.is_lt(k,10n) == True{} : Bool}
  for history: H.GameHistory(records,G.init(),end)
  {Nat.is_le(H.cleared(records),delivered(k,records)) == True{} : Bool} &
  {Nat.is_le(delivered(k,records),Nat.add(H.cleared(records),20n)) == True{} : Bool}
def first_loss_column_bracket(records,end,k,inside,history):
  # GameHistory is linear evidence. Obtain both conservation and live bounds
  # in one induction instead of requiring the caller to duplicate a history.
  from_empty(records,end,k,inside,bounded_history(records,G.init(),end,k,inside,({==},{==}),history))


def copy_step(+s: G.State, +end: G.State, +p: G.Piece, +r: G.Rotation, +c: Nat, +y: G.State, +lines: Nat, +tail: +List<H.PlayRecord>,
  +selected: {R.play_draw(G.draw(s,p),r,c) == G.Played{y,lines} : G.Outcome},
  copies: H.GameHistory(tail,y,end) & H.GameHistory(tail,y,end)) ->
  H.GameHistory(Con{H.PlayRecord{p,r,c,y,lines},tail},s,end) & H.GameHistory(Con{H.PlayRecord{p,r,c,y,lines},tail},s,end):
  (left,right) = copies
  ((selected,left),(selected,right))

# Split a finite sequence of witnessed transitions into two independent
# views. Each move equality is reusable data, so the game is never replayed.
def copy_history(+records: +List<H.PlayRecord>, +s: G.State, +end: G.State, path: H.GameHistory(records,s,end)) ->
  H.GameHistory(records,s,end) & H.GameHistory(records,s,end):
  match records:
    case Nil{}:
      +eq = {path : {s == end : G.State}}
      (eq,eq)
    case Con{H.PlayRecord{+p,+r,+c,+y,+lines},+tail}:
      (+selected,rest) = path
      copy_step(s,end,p,r,c,y,lines,tail,selected,copy_history(tail,y,end,rest))

def pair_bounds(+rs: +List<H.PlayRecord>, +end: G.State, +k: Nat, +j: Nat,
  in_k: {Nat.is_lt(k,10n) == True{} : Bool}, in_j: {Nat.is_lt(j,10n) == True{} : Bool},
  paths: H.GameHistory(rs,G.init(),end) & H.GameHistory(rs,G.init(),end)) ->
  {Nat.is_le(delivered(k,rs),Nat.add(delivered(j,rs),20n)) == True{} : Bool}:
  (left,right) = paths
  +lines = H.cleared(rs)
  +hi = delivered(k,rs)
  +lo = delivered(j,rs)
  A.le_trans(hi,Nat.add(lines,20n),Nat.add(lo,20n),
    upper(lines,hi,Nat.add(lines,20n),first_loss_column_bracket(rs,end,k,in_k,left)),
    A.add_right(lines,lo,20n,lower(lines,lo,Nat.add(lines,20n),first_loss_column_bracket(rs,end,j,in_j,right))))

# Guarantees: from the new game, the cumulative deposits into two columns
# can never differ by more than twenty cells along a successful history.
law first_loss_column_spread:
  for +rs: +List<H.PlayRecord>
  for +end: G.State
  for +k: Nat
  for +j: Nat
  for in_k: {Nat.is_lt(k,10n) == True{} : Bool}
  for in_j: {Nat.is_lt(j,10n) == True{} : Bool}
  for path: H.GameHistory(rs,G.init(),end)
  {Nat.is_le(delivered(k,rs),Nat.add(delivered(j,rs),20n)) == True{} : Bool}
def first_loss_column_spread(rs,end,k,j,in_k,in_j,path):
  pair_bounds(rs,end,k,j,in_k,in_j,copy_history(rs,G.init(),end,path))
