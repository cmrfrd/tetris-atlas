# Synthetic successor evaluation on varied normalized boards, all pieces/columns.
# This is a runtime workload, not a policy or a reachability proof.
import Base
import ../Tetris/Game.bend as G
import ./Main.bend as B

def piece(n: Nat) -> G.Piece:
  match n:
    case 0n: G.O{}
    case 1n: G.I{}
    case 2n: G.S{}
    case 3n: G.Z{}
    case 4n: G.T{}
    case 5n: G.L{}
    case _: G.J{}

def starts(piece: G.Piece, rotation: G.Rotation) -> U32:
  match piece rotation:
    case G.O{} _: 9
    case G.I{} G.R0{}: 7
    case G.I{} G.R180{}: 7
    case G.I{} _: 10
    case _ G.R0{}: 8
    case _ G.R180{}: 8
    case _ _: 9

def board(+seed: U32) -> G.Board:
  +mask = U32.shrn(1048575, U32.to_nat(U32.and(seed, 15)))
  G.Board{U32.and(seed, mask), U32.and(U32.shrn(seed, 3n), mask),
    U32.and(U32.xor(seed, 17353), mask), U32.and(U32.shln(seed, 2n), mask),
    U32.and(U32.xor(seed, 39175), mask), U32.and(U32.shrn(seed, 5n), mask),
    U32.and(U32.xor(seed, 197205), mask), U32.and(U32.shln(seed, 1n), mask),
    U32.and(U32.xor(seed, 60843), mask), 0}

def attempt(+seed: U32) -> G.Outcome:
  +p = piece(U32.to_nat(U32.mod(U32.shrn(seed, 8n), 7)))
  +r = B.rotation(U32.is_ne(U32.and(seed, 1), 0), U32.is_ne(U32.and(seed, 2), 0))
  G.play(G.Turn{board(seed), 0, p}, r,
    U32.to_nat(U32.mod(U32.shrn(seed, 16n), starts(p, r))))

def digest(out: G.Outcome) -> U32:
  match out:
    case G.Invalid{}: 4294967295
    case G.TopOut{}: 1234567
    case G.Played{G.State{board, remaining}, lines}:
      U32.xor(B.digest(board), U32.from_nat(lines))

def run(fuel: Nat, +seed: U32, checksum: U32) -> U32:
  match fuel:
    case 0n: checksum
    case 1n+p:
      run(p, B.mix(seed), U32.add(checksum, digest(attempt(seed))))

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    IO.print(U32.show(run(B.count(args), 1937245, 0)))
