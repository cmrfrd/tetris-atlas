import Base
import ./Arithmetic.bend as A
import ./PotentialCount.bend as C
import ./PotentialPruning.bend as P
import ./GameHistory.bend as H

# Arithmetic contracts for the proposed regional embedding; no game reduction
# or closed regional controller is assumed to exist by these definitions.

def LocalBudget(+height: Nat, +cells: Nat, +deficit: Nat) -> Type:
  {Nat.add(cells,deficit) == Nat.mul(height,5n) : Nat} &
  {Nat.is_le(cells,40n) == True{} : Bool} &
  {Nat.is_le(deficit,48n) == True{} : Bool}

# This is the region with the higher filled base. Offset is nonnegative;
# conservation and the one-sided piece imbalance are explicit hypotheses.
def RaisedBudget(+height: Nat, +offset: Nat, +cells: Nat, +other: Nat,
  +deficit: Nat, +played: Nat, +other_played: Nat) -> Type:
  LocalBudget(height,cells,deficit) &
  {Nat.is_le(other,40n) == True{} : Bool} &
  {Nat.is_le(played,Nat.add(other_played,4n)) == True{} : Bool} &
  {Nat.add(Nat.mul(offset,5n),Nat.add(cells,Nat.mul(other_played,4n))) == Nat.add(Nat.mul(played,4n),other) : Nat}

def cancel_le_left(+common: Nat, +left: Nat, +right: Nat,
  bound: {Nat.is_le(Nat.add(common,left),Nat.add(common,right)) == True{} : Bool}) ->
  {Nat.is_le(left,right) == True{} : Bool}:
  match common:
    case 0n: bound
    case 1n+p: cancel_le_left(p,left,right,bound)

def change_right(+left: Nat, +before: Nat, +after: Nat,
  eq: {before == after : Nat}, bound: {Nat.is_le(left,before) == True{} : Bool}) ->
  {Nat.is_le(left,after) == True{} : Bool}:
  %eq : {Nat.is_le(left,_) == True{} : Bool}
  bound

def ceiling_local(+height: Nat, bound: {Nat.is_le(Nat.mul(height,5n),88n) == True{} : Bool}) ->
  {Nat.is_le(height,17n) == True{} : Bool}:
  match height:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n+ +p:
      Empty.absurd({Nat.is_le(18n+p,17n) == True{} : Bool},A.false_true(
        A.le_trans(90n,Nat.mul(18n+p,5n),88n,
          P.multiply(18n,18n+p,5n,C.add_left(18n,0n,p,A.zero_le(p))),bound)))

def ceiling_global(+height: Nat, bound: {Nat.is_le(Nat.mul(height,5n),104n) == True{} : Bool}) ->
  {Nat.is_le(height,20n) == True{} : Bool}:
  match height:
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
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n+ +p:
      Empty.absurd({Nat.is_le(21n+p,20n) == True{} : Bool},A.false_true(
        A.le_trans(105n,Nat.mul(21n+p,5n),104n,
          P.multiply(21n,21n+p,5n,C.add_left(21n,0n,p,A.zero_le(p))),bound)))

def local(+height: Nat, +cells: Nat, +deficit: Nat,
  budget: LocalBudget(height,cells,deficit)) -> {Nat.is_le(height,17n) == True{} : Bool}:
  (density,cell_cap,deficit_cap) = budget
  ceiling_local(height,A.le_left(Nat.add(cells,deficit),Nat.mul(height,5n),88n,density,
    A.add_bounds(cells,40n,deficit,48n,cell_cap,deficit_cap)))

def allowance(+other_played: Nat) ->
  {Nat.add(Nat.mul(Nat.add(other_played,4n),4n),40n) == Nat.add(Nat.mul(other_played,4n),56n) : Nat}:
  Equal.trans(Nat,Nat.add(Nat.mul(Nat.add(other_played,4n),4n),40n),
    Nat.add(Nat.add(Nat.mul(other_played,4n),16n),40n),Nat.add(Nat.mul(other_played,4n),56n),
    Equal.cong(Nat,Nat,value => Nat.add(value,40n),Nat.mul(Nat.add(other_played,4n),4n),Nat.add(Nat.mul(other_played,4n),16n),H.mul_add(other_played,4n,4n)),
    A.add_assoc(Nat.mul(other_played,4n),16n,40n))

def endpoint_bound(+played: Nat, +other_played: Nat, +other: Nat,
  balance: {Nat.is_le(played,Nat.add(other_played,4n)) == True{} : Bool},
  cell_cap: {Nat.is_le(other,40n) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(Nat.mul(played,4n),other),Nat.add(Nat.mul(other_played,4n),56n)) == True{} : Bool}:
  change_right(Nat.add(Nat.mul(played,4n),other),Nat.add(Nat.mul(Nat.add(other_played,4n),4n),40n),Nat.add(Nat.mul(other_played,4n),56n),
    allowance(other_played),A.add_bounds(Nat.mul(played,4n),Nat.mul(Nat.add(other_played,4n),4n),other,40n,
      P.multiply(played,Nat.add(other_played,4n),4n,balance),cell_cap))

def offset_bound(+offset: Nat, +cells: Nat, +other: Nat, +played: Nat, +other_played: Nat,
  balance: {Nat.is_le(played,Nat.add(other_played,4n)) == True{} : Bool},
  cell_cap: {Nat.is_le(other,40n) == True{} : Bool},
  equation: {Nat.add(Nat.mul(offset,5n),Nat.add(cells,Nat.mul(other_played,4n))) == Nat.add(Nat.mul(played,4n),other) : Nat}) ->
  {Nat.is_le(Nat.add(Nat.mul(offset,5n),cells),56n) == True{} : Bool}:
  +sum = Nat.add(Nat.mul(offset,5n),cells)
  +common = Nat.mul(other_played,4n)
  +flat = Equal.trans(Nat,Nat.add(sum,common),Nat.add(Nat.mul(offset,5n),Nat.add(cells,common)),Nat.add(Nat.mul(played,4n),other),
    A.add_assoc(Nat.mul(offset,5n),cells,common),equation)
  cancel_le_left(common,sum,56n,
    A.le_left(Nat.add(sum,common),Nat.add(common,sum),Nat.add(common,56n),A.add_comm(sum,common),
      A.le_left(Nat.add(Nat.mul(played,4n),other),Nat.add(sum,common),Nat.add(common,56n),
        Equal.sym(Nat,Nat.add(sum,common),Nat.add(Nat.mul(played,4n),other),flat),
        endpoint_bound(played,other_played,other,balance,cell_cap))))

def density_sum(+height: Nat, +offset: Nat, +cells: Nat, +deficit: Nat,
  density: {Nat.add(cells,deficit) == Nat.mul(height,5n) : Nat}) ->
  {Nat.add(Nat.add(Nat.mul(offset,5n),cells),deficit) == Nat.mul(Nat.add(offset,height),5n) : Nat}:
  Equal.trans(Nat,Nat.add(Nat.add(Nat.mul(offset,5n),cells),deficit),Nat.add(Nat.mul(offset,5n),Nat.add(cells,deficit)),Nat.mul(Nat.add(offset,height),5n),
    A.add_assoc(Nat.mul(offset,5n),cells,deficit),
    Equal.trans(Nat,Nat.add(Nat.mul(offset,5n),Nat.add(cells,deficit)),Nat.add(Nat.mul(offset,5n),Nat.mul(height,5n)),Nat.mul(Nat.add(offset,height),5n),
      Equal.cong(Nat,Nat,value => Nat.add(Nat.mul(offset,5n),value),Nat.add(cells,deficit),Nat.mul(height,5n),density),
      Equal.sym(Nat,Nat.mul(Nat.add(offset,height),5n),Nat.add(Nat.mul(offset,5n),Nat.mul(height,5n)),H.mul_add(offset,height,5n))))

def raised(+height: Nat, +offset: Nat, +cells: Nat, +other: Nat, +deficit: Nat, +played: Nat, +other_played: Nat,
  budget: RaisedBudget(height,offset,cells,other,deficit,played,other_played)) ->
  {Nat.is_le(Nat.add(height,offset),20n) == True{} : Bool}:
  ((density,own_cap,deficit_cap),other_cap,balance,equation) = budget
  A.le_left(Nat.add(offset,height),Nat.add(height,offset),20n,A.add_comm(offset,height),
    ceiling_global(Nat.add(offset,height),
      A.le_left(Nat.add(Nat.add(Nat.mul(offset,5n),cells),deficit),Nat.mul(Nat.add(offset,height),5n),104n,
        density_sum(height,offset,cells,deficit,density),
        A.add_bounds(Nat.add(Nat.mul(offset,5n),cells),56n,deficit,48n,
          offset_bound(offset,cells,other,played,other_played,balance,other_cap,equation),deficit_cap))))
