# Given the family and the represented roots, independently verify that
# every possible hit is covered by a root or its mirror. Supply roots
# without their reflected copies, with the empty board included.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S
import ../Tetris/FamilyCoverage.bend as Cover
import ../Tetris/FamilyInput.bend as I
import ./RunFamilyStream.bend as Stream

type Roots is Data:
  Roots{set: S.BoardSet, count: U32}

def add(fields: Maybe<&2, +List<U32>>, roots: Roots) -> IO(Roots):
  match fields roots:
    case Some{[a,b,c,d,e,f,g,h,i,j]} Roots{set,n}:
      IO.pure(Roots, Roots{S.insert(set, G.Board{a,b,c,d,e,f,g,h,i,j}), U32.inc(n)})
    case _ _: IO.die(Roots, 2, "bad root line")

def line(text: String, empty: Bool, file: File, roots: Roots, next: File -> Roots -> IO(Roots)) -> IO(Roots):
  match empty:
    case True{}:
      do IO<Roots>:
        Unit <- File.close(file)
        return roots
    case False{}:
      do IO<Roots>:
        out : Roots <- add(I.parse(String.split(String.trim(text), ' ')), roots)
        next(file, out)

def loaded(result: File & Result<&1,&1,U32 & String,String>, roots: Roots,
  next: File -> Roots -> IO(Roots)) -> IO(Roots):
  (file, contents) = result
  do IO<Roots>:
    +text : String <- IO.pass(String, contents)
    line(text, String.is_empty(text), file, roots, next)

def read(n: Nat, file: File, roots: Roots) -> IO(Roots):
  match n:
    case 0n: IO.die(Roots, 2, "too many roots")
    case 1n+k:
      do IO<Roots>:
        result : File & Result<&1,&1,U32 & String,String> <- File.read_line(file, I.line_limit())
        loaded(result, roots, f => r => read(k, f, r))

def report(ok: Bool, size: U32, roots: U32) -> IO(Unit):
  match ok:
    case False{}: IO.die(Unit, 2, "uncovered landing")
    case True{}:
      IO.print("BEND_COVERAGE_OK family=" ++ U32.show(size) ++ " roots=" ++ U32.show(roots) ++ " domain=282475249")

def verify(input: I.BoardList, roots: Roots) -> IO(Unit):
  I.BoardList{family, size} = input
  Roots{+set, +count} = roots
  ok = Bool.and(Nat.is_eq(S.size(set), U32.to_nat(count)), Bool.and(S.has(set, G.empty()), Cover.covers(family, set)))
  report(ok, size, count)

def run(args: List<String>) -> IO(Unit):
  match args:
    case [exe, path, source]:
      do IO<Unit>:
        family : I.BoardList <- Stream.load(path, I.board_limit())
        file : File <- IO.try(File, File.open(source, "r"))
        reps : Roots <- read(1n+U32.to_nat(I.board_limit()), file, Roots{S.empty(),0})
        verify(family, reps)
    case _: IO.die(Unit, 2, "usage: family-coverage FAMILY ROOTS")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(args)
