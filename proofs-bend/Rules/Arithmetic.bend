import Base

def parity(n: Nat) -> Bool:
  match n:
    case 0n: False{}
    case 1n+p: Bool.not(parity(p))

