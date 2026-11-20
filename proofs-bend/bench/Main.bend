# Runtime harness only; never imported by PROOF.bend.
import Base
import ../Tetris/Game.bend as G

def next(piece: G.Piece) -> G.Piece:
  match piece:
    case G.O{}: G.I{}
    case G.I{}: G.S{}
    case G.S{}: G.Z{}
    case G.Z{}: G.T{}
    case G.T{}: G.L{}
    case G.L{}: G.J{}
    case G.J{}: G.O{}

def rotation(lo: Bool, hi: Bool) -> G.Rotation:
  match lo hi:
    case False{} False{}: G.R0{}
    case True{} False{}: G.R90{}
    case False{} True{}: G.R180{}
    case True{} True{}: G.R270{}

def move(turn: Maybe<&2, G.Turn>, +seed: U32) -> G.Outcome:
  match turn:
    case None{}: G.Invalid{}
    case Some{t}:
      G.play(t, rotation(U32.is_ne(U32.and(seed, 1), 0),
        U32.is_ne(U32.and(seed, 2), 0)), U32.to_nat(U32.mod(U32.shrn(seed, 8n), 7)))

def mix(+seed: U32) -> U32:
  U32.add(U32.mul(seed, 1664525), 1013904223)

def digest(board: G.Board) -> U32:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  U32.xor(U32.xor(U32.xor(U32.xor(a, b), U32.xor(c, d)),
                  U32.xor(U32.xor(e, f), U32.xor(g, h))), U32.xor(i, j))

def finish(out: G.Outcome, checksum: U32, losses: Nat) -> U32 & Nat:
  match out:
    case G.Invalid{}: (4294967295, losses)
    case G.TopOut{}: (checksum, 1n+losses)
    case G.Played{G.State{board, remaining}, lines}:
      (U32.add(checksum, U32.add(digest(board), U32.from_nat(lines))), losses)

# Count exactly one placement attempt per fuel unit; reset after a top-out.
# Every draw follows the O,I,S,Z,T,L,J cycle, with varied legal rotations/columns.
def run(fuel: Nat, out: G.Outcome, +piece: G.Piece, +seed: U32,
        checksum: U32, losses: Nat) -> U32 & Nat:
  match fuel out:
    case 0n _:
      finish(out, checksum, losses)
    case 1n+p G.Invalid{}:
      (4294967295, losses)
    case 1n+p G.TopOut{}:
      run(p, move(G.draw(G.init(), piece), seed), next(piece), mix(seed), checksum, 1n+losses)
    case 1n+p G.Played{G.State{+board, remaining}, lines}:
      run(p, move(G.draw(G.State{board, remaining}, piece), seed), next(piece), mix(seed),
          U32.add(checksum, U32.add(digest(board), U32.from_nat(lines))), losses)

def count_or(m: Maybe<&2, Nat>) -> Nat:
  match m:
    case None{}: 100000n
    case Some{n}: n

def count(args: List<String>) -> Nat:
  match args:
    case _ <> n <> _: count_or(Nat.read(n))
    case _: 100000n

def show(result: U32 & Nat) -> String:
  (checksum, losses) = result
  U32.show(checksum) ++ " " ++ Nat.show(losses)

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    IO.print(show(run(count(args), G.Played{G.init(), 0n}, G.O{}, 1937245, 0, 0n)))
