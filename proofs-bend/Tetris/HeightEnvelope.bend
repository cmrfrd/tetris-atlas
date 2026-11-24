import Base

# A comparison chooses the minimum without unit recursion through large bounds.
def pick(a: Nat, b: Nat, first: Bool) -> Nat:
  match first:
    case True{}: a
    case False{}: b

def minimum(+a: Nat, +b: Nat) -> Nat:
  pick(a,b,Nat.is_le(a,b))

# Necessary bounds for an actual successful history, not a search result.
# used/remaining are actual placement counts in the relevant history segments.
def parent(+start_cap: Nat, +end_cap: Nat, +used: Nat, +remaining: Nat) -> Nat:
  minimum(20n,minimum(Nat.add(start_cap,Nat.mul(4n,used)),Nat.add(end_cap,Nat.mul(4n,remaining))))

# remaining includes the current placement; only used is advanced here.
def temporary(+start_cap: Nat, +end_cap: Nat, +used: Nat, +remaining: Nat) -> Nat:
  minimum(24n,minimum(Nat.add(start_cap,Nat.mul(4n,1n+used)),Nat.add(end_cap,Nat.mul(4n,remaining))))
