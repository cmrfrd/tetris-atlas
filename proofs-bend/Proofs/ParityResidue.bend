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

def bit(cells: Nat) -> Bool:
  Nat.is_eq(Nat.mod(cells,2n),1n)

def parity_cell(value: Bool) -> {bit(Bool.pick(Nat,value,1n,0n)) == value : Bool}:
  match value:
    case False{}: {==}
    case True{}: {==}

def canonical(value: Nat) -> {Nat.mod(value,2n) == Bool.pick(Nat,bit(value),1n,0n) : Nat}:
  match value:
    case 0n: {==}
    case 1n: {==}
    case 2n++k:
      +low = Nat.mod(k,2n)
      +remainder = Nat.mod(2n+k,2n)
      +as_cell = Bool.pick(Nat,bit(k),1n,0n)
      Equal.trans(Nat,remainder,low,Bool.pick(Nat,bit(2n+k),1n,0n),pair(k),
        Equal.trans(Nat,low,as_cell,Bool.pick(Nat,bit(2n+k),1n,0n),canonical(k),
          Equal.cong(Nat,Nat,n => Bool.pick(Nat,Nat.is_eq(n,1n),1n,0n),low,remainder,
            Equal.sym(Nat,remainder,low,pair(k)))))

def bit_at_most_one(odd: Bool) -> {Nat.is_le(Bool.pick(Nat,odd,1n,0n),1n) == True{} : Bool}:
  match odd:
    case False{}: {==}
    case True{}: {==}

def at_most_one(+cells: Nat) -> {Nat.is_le(Nat.mod(cells,2n),1n) == True{} : Bool}:
  Equal.trans(Bool,Nat.is_le(Nat.mod(cells,2n),1n),Nat.is_le(Bool.pick(Nat,bit(cells),1n,0n),1n),True{},
    Equal.cong(Nat,Bool,n => Nat.is_le(n,1n),Nat.mod(cells,2n),Bool.pick(Nat,bit(cells),1n,0n),canonical(cells)),
    bit_at_most_one(bit(cells)))
