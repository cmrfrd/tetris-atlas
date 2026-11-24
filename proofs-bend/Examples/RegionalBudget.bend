import Base
import ../Proofs/RegionalBudget.bend as R

# Guarantees: Concrete natural-number budgets attain the local bound seventeen and combined bound twenty, including saturated deficit/other-cell and imbalance limits.
# Why it matters: The conditional arithmetic domains are inhabited and the numeric height conclusions cannot be lowered; no board or execution is supplied.
law tight_budgets:
  R.LocalBudget(17n,40n,45n) &
  R.RaisedBudget(17n,3n,40n,39n,45n,4n,0n) &
  R.RaisedBudget(16n,4n,32n,40n,48n,38n,35n) &
  {Nat.is_le(17n,17n) == True{} : Bool} &
  {Nat.add(17n,3n) == 20n : Nat} &
  {Nat.add(16n,4n) == 20n : Nat}

def tight_budgets():
  (({==},{==},{==}),(({==},{==},{==}),{==},{==},{==}),(({==},{==},{==}),{==},{==},{==}),{==},{==},{==})
