import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Policy.bend as P
import ../Tetris/Potential.bend as Potential
import ../Training/BoardEnvelope.bend as E
import ../Training/Metrics.bend as M

def word(a: U32, b: U32, c: U32, d: U32) -> U32:
  U32.or(U32.or(a, U32.shln(b, 8n)), U32.or(U32.shln(c, 16n), U32.shln(d, 24n)))

def lane(word: U32, offset: Nat) -> U32:
  U32.and(U32.shrn(word, offset), 63)

# Each record is two little-endian U32 words. Each word packs five
# six-bit columns in the low 30 bits.
def board(+lo: U32, +hi: U32) -> G.Board:
  G.Board{lane(lo, 0n), lane(lo, 6n), lane(lo, 12n), lane(lo, 18n), lane(lo, 24n),
    lane(hi, 0n), lane(hi, 6n), lane(hi, 12n), lane(hi, 18n), lane(hi, 24n)}

type Counts is Data:
  Counts{accepted: Nat, invalid: Nat, pruned: Nat, max_deficit: Nat}

def count(+b: G.Board, +cap: Nat, valid: Bool, previous: Counts) -> Counts:
  match valid previous:
    case False{} Counts{accepted, invalid, pruned, maximum}: Counts{accepted, 1n+invalid, pruned, maximum}
    case True{} Counts{accepted, invalid, pruned, maximum}:
      +deficit = Potential.value(b)
      Counts{1n+accepted, invalid, Nat.add(pruned, Bool.pick(Nat, Nat.is_lt(Nat.add(cap, 28n), deficit), 1n, 0n)),
        Nat.max(maximum, deficit)}

def visit(+lo: U32, +hi: U32, cap: Nat, residue: Nat, previous: Counts) -> Counts:
  +b = board(lo, hi)
  +valid = Bool.and(U32.is_zero(U32.shrn(U32.or(lo, hi), 30n)),
    Bool.and(P.node_valid(G.State{b, 0}), Bool.and(E.accepts(E.Bounded{6n, 2n}, M.surface(b)),
      Nat.is_eq(Nat.mod(R.board_cells(b), 10n), residue))))
  count(b, cap, valid, previous)

def batch(bytes: +List<U32>, +cap: Nat, +residue: Nat, stats: Counts, after: Counts -> IO(Unit)) -> IO(Unit):
  match bytes:
    case Nil{}: after(stats)
    case Con{a, Con{b, Con{c, Con{d, Con{e, Con{f, Con{g, Con{h, rest}}}}}}}}:
      batch(rest, cap, residue, visit(word(a,b,c,d), word(e,f,g,h), cap, residue, stats), after)
    case _: IO.die(Unit, 2, "truncated board word")

def finish(stats: Counts, file: File) -> IO(Unit):
  Counts{accepted, invalid, pruned, maximum} = stats
  do IO<Unit>:
    Unit <- File.close(file)
    IO.print(String.join([Nat.show(accepted), Nat.show(invalid), Nat.show(pruned), Nat.show(maximum)], ","))

def input(bytes: +List<U32>, file: File, cap: Nat, residue: Nat, stats: Counts,
  next: File -> Counts -> IO(Unit)) -> IO(Unit):
  match bytes:
    case Nil{}: finish(stats, file)
    case group: batch(group, cap, residue, stats, next(file))

def read_result(result: File & Result<&1, &1, U32 & String, +List<U32>>,
  cap: Nat, residue: Nat, stats: Counts, next: File -> Counts -> IO(Unit)) -> IO(Unit):
  (file, data) = result
  do IO<Unit>:
    bytes : +List<U32> <- IO.pass(+List<U32>, data)
    input(bytes, file, cap, residue, stats, next)

def read(fuel: Nat, file: File, +cap: Nat, +residue: Nat, stats: Counts) -> IO(Unit):
  match fuel:
    case 0n: IO.die(Unit, 2, "input exceeded audit budget")
    case 1n+rest:
      do IO<Unit>:
        data : File & Result<&1, &1, U32 & String, +List<U32>> <- File.read_bytes(file, 32768)
        read_result(data, cap, residue, stats, handle => counts => read(rest, handle, cap, residue, counts))

def run(path: String, cap: Maybe<&2, Nat>, residue: Maybe<&2, Nat>) -> IO(Unit):
  match cap residue:
    case Some{limit} Some{phase}:
      do IO<Unit>:
        file : File <- IO.try(File, File.open(path, "r"))
        read(8192n, file, limit, phase, Counts{0n, 0n, 0n, 0n})
    case _ _: IO.die(Unit, 2, "expected natural-number cap and residue")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{path, Con{cap, Con{residue, Nil{}}}}}: run(path, Nat.read(cap), Nat.read(residue))
    case _: IO.die(Unit, 2, "usage: handoff-budget BOARD_WORDS TARGET_DEFICIT_CAP OCCUPANCY_RESIDUE")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
