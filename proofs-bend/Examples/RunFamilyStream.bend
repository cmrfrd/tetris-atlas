# family-stream FAMILY ROOTS STREAM
# family-stream --full FAMILY STREAM ...
# Keep State opaque. A file receipt is diagnostic. Only a Verified verdict
# from the pure checker permits printing BEND_FULL_OK.
import Base
import ../Tetris/FamilyInput.bend as I
import ../Tetris/FamilyStream.bend as R
import ../Tetris/FamilyVerifier.bend as V

def resume_rows(result: Result<&2,&1,String,I.BoardList>, file: File,
  next: File -> I.BoardList -> IO(I.BoardList)) -> IO(I.BoardList):
  match result:
    case Fail{why}: IO.die(I.BoardList, 2, why)
    case Done{set}: next(file, set)

def line(eof: Bool, file: File, text: String, set: I.BoardList,
  next: File -> I.BoardList -> IO(I.BoardList)) -> IO(I.BoardList):
  match eof:
    case True{}:
      do IO<I.BoardList>:
        Unit <- File.close(file)
        return set
    case False{}: resume_rows(I.row(text, set), file, next)

def loaded(result: File & Result<&1,&1,U32 & String,String>, set: I.BoardList,
  next: File -> I.BoardList -> IO(I.BoardList)) -> IO(I.BoardList):
  (file, contents) = result
  do IO<I.BoardList>:
    +text : String <- IO.pass(String, contents)
    line(String.is_empty(text), file, text, set, next)

def rows(fuel: Nat, file: File, set: I.BoardList) -> IO(I.BoardList):
  match fuel:
    case 0n: IO.die(I.BoardList, 2, "too many rows")
    case 1n+more:
      do IO<I.BoardList>:
        result : File & Result<&1,&1,U32 & String,String> <- File.read_line(file, I.line_limit())
        loaded(result, set, f => s => rows(more, f, s))

def load(path: String, limit: U32) -> IO(I.BoardList):
  do IO<I.BoardList>:
    file : File <- IO.try(File, File.open(path, "r"))
    rows(1n+U32.to_nat(limit), file, I.empty())

def done(result: V.Verdict) -> IO(Unit):
  match result:
    case V.Error{why}: IO.die(Unit, 2, why)
    case V.Partial{}: IO.pure(Unit, Unit{})
    case V.Verified{size, count}:
      IO.print("BEND_FULL_OK family=" ++ U32.show(size) ++ " roots=" ++ U32.show(count))

def resume(step: V.Step, file: File, next: File -> V.State -> (V.State -> IO(Unit)) -> IO(Unit),
  rest: V.State -> IO(Unit)) -> IO(Unit):
  match step:
    case V.Step{state, V.Stop{why}}: IO.die(Unit, 2, why)
    case V.Step{state, V.More{}}: next(file, state, rest)
    case V.Step{state, V.Receipt{size, count, R.Stats{p,e,l,n,h}}}:
      do IO<Unit>:
        Unit <- File.close(file)
        IO.print("BEND_REPLAY_OK family=" ++ U32.show(size) ++ " roots=" ++ U32.show(count) ++
          " positions=" ++ U32.show(p) ++ " edges=" ++ U32.show(e) ++ " leaves=" ++ U32.show(l) ++
          " lines=" ++ U32.show(n) ++ " digest=" ++ U32.show(h))
        rest(state)

def payload(result: File & Result<&1,&1,U32 & String,+List<U32>>, prefix: +List<U32>, state: V.State,
  next: File -> V.State -> (V.State -> IO(Unit)) -> IO(Unit), rest: V.State -> IO(Unit)) -> IO(Unit):
  (file, contents) = result
  do IO<Unit>:
    bytes : +List<U32> <- IO.pass(+List<U32>, contents)
    resume(V.push(V.bag_size(), I.Frame{prefix, bytes}, state), file, next, rest)

def read(size: U32, file: File, prefix: +List<U32>, state: V.State,
  next: File -> V.State -> (V.State -> IO(Unit)) -> IO(Unit), rest: V.State -> IO(Unit)) -> IO(Unit):
  match size:
    case 0: resume(V.push(V.bag_size(), I.Frame{prefix, []}, state), file, next, rest)
    case n:
      do IO<Unit>:
        data : File & Result<&1,&1,U32 & String,+List<U32>> <- File.read_bytes(file, n)
        payload(data, prefix, state, next, rest)

def header(result: File & Result<&1,&1,U32 & String,+List<U32>>, state: V.State,
  next: File -> V.State -> (V.State -> IO(Unit)) -> IO(Unit), rest: V.State -> IO(Unit)) -> IO(Unit):
  (file, contents) = result
  do IO<Unit>:
    +prefix : +List<U32> <- IO.pass(+List<U32>, contents)
    read(I.request(I.header(prefix)), file, prefix, state, next, rest)

# File.read_bytes returns a short block at EOF. Only a nine-byte trailer
# can end a file. There is room for 50,000 records and the trailer.
def records(fuel: Nat, file: File, state: V.State, rest: V.State -> IO(Unit)) -> IO(Unit):
  match fuel:
    case 0n: IO.die(Unit, 2, "too many records")
    case 1n+more:
      do IO<Unit>:
        result : File & Result<&1,&1,U32 & String,+List<U32>> <- File.read_bytes(file, I.header_size())
        header(result, state, f => s => r => records(more, f, s, r), rest)

def files(paths: List<String>, state: V.State) -> IO(Unit):
  match paths:
    case Nil{}: done(V.close(V.columns(), state))
    case Con{path, tail}:
      do IO<Unit>:
        file : File <- IO.try(File, File.open(path, "r"))
        records(1n+U32.to_nat(I.record_limit()), file, state, s => files(tail, s))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe,Con{"--full",Con{path,paths}}}:
      do IO<Unit>:
        all : I.BoardList <- load(path, I.board_limit())
        files(paths, V.full(all))
    case [exe, path, roots, stream]:
      do IO<Unit>:
        all : I.BoardList <- load(path, I.board_limit())
        pending : I.BoardList <- load(roots, I.record_limit())
        files([stream], V.single(all, pending))
    case _: IO.die(Unit, 2, "usage: family-stream FAMILY ROOTS STREAM | --full FAMILY STREAM ...")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
