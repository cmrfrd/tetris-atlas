import Base

def parity(n: Nat) -> Bool:
  match n:
    case 0n: False{}
    case 1n+p: Bool.not(parity(p))

# A structural remainder modulo five, independent of Base's division kernel.
def mod_five(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n: 1n
    case 2n: 2n
    case 3n: 3n
    case 4n: 4n
    case 5n+p: mod_five(p)
