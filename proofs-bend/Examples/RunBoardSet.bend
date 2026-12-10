# Native board-set benchmark: insert N distinct low boards, then 10·N lookups.
# Usage: run N   (prints build and lookup times in milliseconds and a hit check)
import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S

# Bijective on U32: odd multiply, then xorshift.
def scramble(x: U32) -> U32:
  +y = (x * 2654435761 : U32)
  (y .^. (y >> 16n) : U32)

def chunk(y: U32, shift: Nat) -> U32:
  ((y >> shift) .&. 63 : U32)

# Columns 0-5 hold every bit of scramble(i), so distinct indices give distinct
# boards. Every column is below 2^6, so the board height is at most six.
def sample(+i: U32) -> G.Board:
  +y = scramble(i)
  +z = scramble((i .^. 1540483477 : U32))
  G.Board{chunk(y, 0n), chunk(y, 6n), chunk(y, 12n), chunk(y, 18n), chunk(y, 24n), (y >> 30n : U32),
    chunk(z, 0n), chunk(z, 6n), chunk(z, 12n), chunk(z, 18n)}

def build(n: Nat, +i: U32, set: S.BoardSet) -> S.BoardSet:
  match n:
    case 0n: set
    case 1n+p: build(p, (i + 1 : U32), S.insert(set, sample(i)))

# One pass over indices 0 .. 2N-1: the first N are stored, the rest are not.
def probe(n: Nat, +j: U32, +set: S.BoardSet, hits: U32) -> U32:
  match n:
    case 0n: hits
    case 1n+p: probe(p, (j + 1 : U32), set, (hits + Bool.to_u32(S.has(set, sample(j))) : U32))

def rounds(k: Nat, +width: Nat, +set: S.BoardSet, hits: U32) -> U32:
  match k:
    case 0n: hits
    case 1n+p: rounds(p, width, set, probe(width, 0, set, hits))

def verdict(ok: Bool) -> IO(Unit):
  match ok:
    case True{}: IO.print("check=ok")
    case False{}: IO.die(Unit, 1, "board-set hit count or size mismatch")

def run(+n: Nat, +count: U32) -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    +set : S.BoardSet <- IO.pure(S.BoardSet, build(n, 0, S.empty()))
    +built : Nat <- IO.now()
    +hits : U32 <- IO.pure(U32, rounds(5n, Nat.add(n, n), set, 0))
    done : Nat <- IO.now()
    +stored : Nat <- IO.pure(Nat, S.size(set))
    IO.print(String.concat(["n=", Nat.show(n), " stored=", Nat.show(stored), " hits=", U32.show(hits),
      " build_ms=", Nat.show(Nat.sub(built, start)), " lookup_ms=", Nat.show(Nat.sub(done, built))]))
    verdict(Bool.and(U32.is_eq(hits, (count * 5 : U32)), Nat.is_eq(stored, n)))

def launch(n: Maybe<&2, Nat>, count: Maybe<&2, U32>) -> IO(Unit):
  match n count:
    case Some{+k} Some{+c}: run(k, c)
    case _ _: IO.die(Unit, 2, "usage: run N")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_, Con{+text, Nil{}}}: launch(Nat.read(text), U32.read(text))
    case _: IO.die(Unit, 2, "usage: run N")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
