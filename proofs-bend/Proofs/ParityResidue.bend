import Base

# The remainder accumulator does not depend on the already-completed quotient.
def same_remainder(+n: Nat, +room: Nat, +first: Nat, +second: Nat, +r: Nat) ->
  {Nat.mod.go(Nat.divmod.go(n, room, first, r)) == Nat.mod.go(Nat.divmod.go(n, room, second, r)) : Nat}:
  match n room:
    case 0n _: {==}
    case 1n+k 0n: same_remainder(k, r, 1n+first, 1n+second, 0n)
    case 1n+k 1n+p: same_remainder(k, p, first, second, 1n+r)

def pair(n: Nat) -> {Nat.mod(2n+n, 2n) == Nat.mod(n, 2n) : Nat}:
  same_remainder(n, 1n, 1n, 0n, 0n)

def add(+prior: Nat,+added: Nat) ->
  {Nat.mod(Nat.add(Nat.mod(prior,2n),added),2n) == Nat.mod(Nat.add(prior,added),2n) : Nat}:
  match prior:
    case 0n: {==}
    case 1n: {==}
    case 2n+k:
      +reduced = Nat.mod(Nat.add(Nat.mod(k, 2n), added), 2n)
      +same = Nat.mod(Nat.add(k, added), 2n)
      Equal.trans(Nat, Nat.mod(Nat.add(Nat.mod(2n+k, 2n), added), 2n), reduced, Nat.mod(2n+Nat.add(k, added), 2n),
        Equal.cong(Nat, Nat, cells => Nat.mod(Nat.add(cells, added), 2n), Nat.mod(2n+k, 2n), Nat.mod(k, 2n), pair(k)),
        Equal.trans(Nat, reduced, same, Nat.mod(2n+Nat.add(k, added), 2n), add(k, added),
          Equal.sym(Nat, Nat.mod(2n+Nat.add(k, added), 2n), same, pair(Nat.add(k, added)))))
