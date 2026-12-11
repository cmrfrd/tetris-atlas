import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ./Arithmetic.bend as A
import ./FirstLossLoadHistory.bend as Load

# 4. An obstruction to repeating an unbalanced block from the empty board
#
# Compare two physical columns. Suppose each repetition delivers a cells to
# one and at least a+1 to the other. After k repetitions their difference is
# at least k. The canonical column ledger permits at most 20 on a live path.
def add_bounds(+a: Nat,+b: Nat,+c: Nat,+d: Nat, ab: {Nat.is_le(a,b) == True{} : Bool}, cd: {Nat.is_le(c,d) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a,c),Nat.add(b,d)) == True{} : Bool}:
  A.le_trans(Nat.add(a,c),Nat.add(b,c),Nat.add(b,d),A.add_right(a,b,c,ab),A.add_left(b,c,d,cd))

def repeated_gap(+k: Nat, +a: Nat, +b: Nat, +more: {Nat.is_le(1n+a,b) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(k,Nat.mul(k,a)),Nat.mul(k,b)) == True{} : Bool}:
  match k:
    case 0n: {==}
    case 1n++n:
      +lo = Nat.mul(n,a)
      +hi = Nat.mul(n,b)
      %A.add_swap(a,n,lo) : {Nat.is_le(1n+_,Nat.add(b,hi)) == True{} : Bool}
      add_bounds(1n+a,b,Nat.add(n,lo),hi,more,repeated_gap(n,a,b,more))

def cancel_order(+base: Nat, +left: Nat, +right: Nat,
  le: {Nat.is_le(Nat.add(base,left),Nat.add(base,right)) == True{} : Bool}) ->
  {Nat.is_le(left,right) == True{} : Bool}:
  match base:
    case 0n: le
    case 1n++b: cancel_order(b,left,right,le)

def bounded_repeats(+k: Nat, +a: Nat, +b: Nat, +height: Nat,
  gap: {Nat.is_le(1n+a,b) == True{} : Bool},
  spread: {Nat.is_le(Nat.mul(k,b),Nat.add(Nat.mul(k,a),height)) == True{} : Bool}) ->
  {Nat.is_le(k,height) == True{} : Bool}:
  +lo = Nat.mul(k,a)
  +hi = Nat.mul(k,b)
  cancel_order(lo,k,height,A.le_trans(Nat.add(lo,k),hi,Nat.add(lo,height),
    A.le_left(Nat.add(k,lo),Nat.add(lo,k),hi,A.add_comm(k,lo),repeated_gap(k,a,b,gap)),spread))

# Guarantees: in any actual successful history starting at the empty board,
# if cumulative deposits in two physical columns equal k copies of unequal
# per-block loads, k is at most twenty. Block order is unrestricted.
law first_loss_repeated_drift_bound:
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for +i: Nat
  for +j: Nat
  for +k: Nat
  for +a: Nat
  for +b: Nat
  for in_i: {Nat.is_lt(i,10n) == True{} : Bool}
  for in_j: {Nat.is_lt(j,10n) == True{} : Bool}
  for greater: {Nat.is_le(1n+a,b) == True{} : Bool}
  for at_i: {Load.delivered(i,records) == Nat.mul(k,a) : Nat}
  for at_j: {Load.delivered(j,records) == Nat.mul(k,b) : Nat}
  for path: H.GameHistory(records,G.init(),end)
  {Nat.is_le(k,20n) == True{} : Bool}
def first_loss_repeated_drift_bound(records,end,i,j,k,a,b,in_i,in_j,greater,at_i,at_j,path):
  bounded_repeats(k,a,b,20n,greater,
    A.le_right(Nat.mul(k,b),Nat.add(Load.delivered(i,records),20n),Nat.add(Nat.mul(k,a),20n),
      Equal.cong(Nat,Nat,z => Nat.add(z,20n),Load.delivered(i,records),Nat.mul(k,a),at_i),
      A.le_left(Load.delivered(j,records),Nat.mul(k,b),Nat.add(Load.delivered(i,records),20n),at_j,
        Load.first_loss_column_spread(records,end,j,i,in_j,in_i,path))))
