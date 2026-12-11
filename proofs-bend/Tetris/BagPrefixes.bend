import Base
import ./Game.bend as G

# The legal branch count decreases by one per reveal and resets at exhaustion.
def prefix_count(turns: Nat, remaining: Nat) -> Nat:
  match turns remaining:
    case 0n _: 1n
    case 1n+n 0n: Nat.mul(G.piece_count(),prefix_count(n,Nat.sub(G.piece_count(),1n)))
    case 1n+n 1n++k: Nat.mul(1n+k,prefix_count(n,k))

def next_phase(remaining: Nat) -> Nat:
  match remaining:
    case 0n: 6n
    case 1n+n: n

def phase_after(turns: Nat, remaining: Nat) -> Nat:
  match turns:
    case 0n: remaining
    case 1n+n: phase_after(n,next_phase(remaining))
