# Arithmetic contracts for the proposed regional embedding; no game reduction
# or closed regional controller is assumed to exist by these definitions.
import Base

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
