# The symbol for a column records its height and at most five top cells.
import Base
import ./CodecFactors.bend as Factors
import ./Game.bend as Game

type Profile is Data:
  Profile{height: Nat, run: Nat}

def read(+column: U32) -> Profile:
  +height = Game.height(column)
  +missing = U32.and(U32.not(column), Factors.window(height))
  Profile{height, Nat.min(5n, Nat.sub(height, Game.height(missing)))}

def valid(+rows: Nat, profile: Profile) -> Bool:
  match profile:
    case Profile{0n, run}: Nat.is_eq(run, 0n)
    case Profile{1n++lower, +run}:
      Bool.and(Nat.is_le(1n+lower, rows), Bool.and(Nat.is_lt(0n, run), Nat.is_le(run, Nat.min(5n, 1n+lower))))

def filled(profile: Profile) -> U32:
  Profile{+height, run} = profile
  U32.xor(Factors.window(height), Factors.window(Nat.sub(height, run)))

def gap(+lower: Nat, capped: Bool) -> U32:
  match lower capped:
    case 0n _: 0
    case _ True{}: 0
    case 1n+k False{}: U32.shln(1, k)

def empty(profile: Profile) -> U32:
  Profile{+height, +run} = profile
  U32.or(U32.not(Factors.window(height)), gap(Nat.sub(height, run), Nat.is_eq(run, 5n)))
