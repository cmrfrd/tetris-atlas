# Synthetic normalized boards: sampled single moves or complete board expansion.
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

# Reuse each board across every piece and all forty action codes.
def columns(count: Nat, +board: G.Board, +piece: G.Piece, +rotation: G.Rotation, checksum: U32) -> U32:
  match count:
    case 0n: checksum
    case 1n+ +p: columns(p,board,piece,rotation,U32.add(checksum,digest(G.play(G.Turn{board,0,piece},rotation,p))))

def pieces(count: Nat, +board: G.Board, checksum: U32) -> U32:
  match count:
    case 0n: checksum
    case 1n+ +p:
      +current = piece(p)
      pieces(p,board,columns(10n,board,current,G.R0{},columns(10n,board,current,G.R90{},
        columns(10n,board,current,G.R180{},columns(10n,board,current,G.R270{},checksum)))))

def expand(count: Nat, +seed: U32, checksum: U32) -> U32:
  match count:
    case 0n: checksum
    case 1n+p: expand(p,B.mix(seed),pieces(7n,board(seed),checksum))

def selected(batch: Bool, count: Nat) -> U32:
  match batch:
    case True{}: expand(count,1937245,0)
    case False{}: run(count,1937245,0)

def from_args(args: List<String>) -> U32:
  match args:
    case _ <> count <> mode <> _: selected(String.eq(mode,"expand"),B.count_or(Nat.read(count)))
    case _: run(B.count(args),1937245,0)

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    IO.print(U32.show(from_args(args)))
