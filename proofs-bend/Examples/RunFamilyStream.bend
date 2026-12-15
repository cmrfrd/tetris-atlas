# family-stream FAMILY ROOTS STREAM
# family-stream --full FAMILY STREAM ...
# FAMILY and ROOTS contain ten decimal column masks per line. STREAM is
# the bounded PRUNE_STREAM format documented in search-c/verify_family.c.
# A single receipt covers exactly ROOTS. In --full mode each supplied root
# also discharges its mirror (Proofs/MirrorLayers.bend). Only the final
# verdict requires every family bit consumed, the empty board present and
# an exhaustive scan of the landing test against the accepted record trie.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Reflection.bend as Mirror
import ../Tetris/FamilyStream.bend as R
import ../Tetris/BoardSet.bend as S
import ../Tetris/FamilyCertificate.bend as Cert

type BoardList is Type:
  BoardList{bits: Array<U32>, count: U32}

def field(value: Maybe<&2, U32>, tail: Maybe<&2, +List<U32>>) -> Maybe<&2, +List<U32>>:
  match value tail:
    case Some{n} Some{xs}: Some{Con{n, xs}}
    case _ _: None{}

def parse(fields: +List<String>) -> Maybe<&2, +List<U32>>:
  match fields:
    case Nil{}: Some{[]}
    case Con{item, rest}: field(U32.read(item), parse(rest))

def board_key(values: Maybe<&2, +List<U32>>) -> Maybe<&2, U32>:
  match values:
    case Some{[a,b,c,d,e,f,g,h,i,j]}:
      +board = {G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      Bool.pick(Maybe<&2, U32>, U32.is_zero(G.full_rows(board)), R.key(board), None{})
    case _: None{}

def inserted(pair: Array<U32> & Bool, count: U32) -> IO(BoardList):
  (bits, duplicate) = pair
  match duplicate:
    case True{}: IO.die(BoardList, 2, "duplicate board")
    case False{}: IO.pure(BoardList, BoardList{bits, U32.inc(count)})

def insert(rank: Maybe<&2, U32>, set: BoardList) -> IO(BoardList):
  match rank set:
    case Some{r} BoardList{bits, count}: inserted(R.toggle(bits, r), count)
    case None{} _: IO.die(BoardList, 2, "invalid boundary board")

def line(eof: Bool, bounded: Bool, file: File, text: String, set: BoardList, next: File -> BoardList -> IO(BoardList)) -> IO(BoardList):
  match eof bounded:
    case True{} _:
      do IO<BoardList>:
        Unit <- File.close(file)
        return set
    case False{} False{}: IO.die(BoardList, 2, "overlong board line")
    case False{} True{}:
      do IO<BoardList>:
        grown : BoardList <- insert(board_key(parse(String.split(String.trim(text), ' '))), set)
        next(file, grown)

def loaded(result: File & Result<&1,&1,U32 & String,String>, set: BoardList,
  next: File -> BoardList -> IO(BoardList)) -> IO(BoardList):
  (file, contents) = result
  do IO<BoardList>:
    +text : String <- IO.pass(String, contents)
    line(String.is_empty(text), Nat.is_lt(String.length(text), 128n), file, text, set, next)

def rows(fuel: Nat, file: File, set: BoardList) -> IO(BoardList):
  match fuel:
    case 0n: IO.die(BoardList, 2, "too many rows")
    case 1n+more:
      do IO<BoardList>:
        result : File & Result<&1,&1,U32 & String,String> <- File.read_line(file, 128)
        loaded(result, set, f => s => rows(more, f, s))

def load(path: String, limit: U32) -> IO(BoardList):
  do IO<BoardList>:
    file : File <- IO.try(File, File.open(path, "r"))
    rows(1n+U32.to_nat(limit), file, BoardList{R.empty(), 0})

# Read an exact byte count. A short read fails even at a record boundary.
def sized(ok: Bool, file: File, data: +List<U32>) -> IO(File & +List<U32>):
  match ok:
    case False{}: IO.die(File & +List<U32>, 2, "short stream")
    case True{}: IO.pure(File & +List<U32>, (file, data))

def checked(result: File & Result<&1,&1,U32 & String,+List<U32>>, n: U32) -> IO(File & +List<U32>):
  (file, contents) = result
  do IO<File & +List<U32>>:
    +data : +List<U32> <- IO.pass(+List<U32>, contents)
    sized(Nat.is_eq(List.length(&2, U32, data), U32.to_nat(n)), file, data)

def read(file: File, +n: U32) -> IO(File & +List<U32>):
  do IO<File & +List<U32>>:
    result : File & Result<&1,&1,U32 & String,+List<U32>> <- File.read_bytes(file, n)
    checked(result, n)

def word(a: U32, b: U32, c: U32, d: U32) -> U32:
  U32.or(U32.or(a, U32.shln(b, 8n)), U32.or(U32.shln(c, 16n), U32.shln(d, 24n)))

# Every accepted record removes exactly one requested root, and in full
# mode its reflection as well. Testing the old bit rejects a gap hidden by
# a duplicate, including one in a different file or in the other orientation.
type Pending is Type:
  Pending{bits: Array<U32>, left: U32, whole: Bool}

type Batch is Type:
  Batch{family: Array<U32>, pending: Pending, size: U32, count: U32, roots: S.BoardSet, stats: R.Stats}

def verdict(ok: Bool, size: U32, count: U32) -> IO(Unit):
  match ok:
    case False{}: IO.die(Unit, 2, "uncovered landing")
    case True{}: IO.print("BEND_FULL_OK family=" ++ U32.show(size) ++ " roots=" ++ U32.show(count))

def done(left: U32, whole: Bool, size: U32, count: U32, complete: Bool, batch: Cert.Batch) -> IO(Unit):
  match whole complete:
    case _ False{}: IO.die(Unit, 2, "uncovered boards=" ++ U32.show(left))
    case False{} True{}: IO.pure(Unit, Unit{})
    case True{} True{}: verdict(Cert.finish(10n, batch), size, count)

def require_all(ok: Bool, pending: Pending, next: Pending -> IO(Unit)) -> IO(Unit):
  match ok:
    case False{}: IO.die(Unit, 2, "missing roots")
    case True{}: next(pending)

def covered(pending: Pending, next: Pending -> IO(Unit)) -> IO(Unit):
  Pending{bits, +left, +whole} = pending
  require_all(Bool.or(whole, U32.is_zero(left)), Pending{bits, left, whole}, next)

def reset(result: Cert.Batch, pending: Pending, size: U32, count: U32, next: Batch -> IO(Unit)) -> IO(Unit):
  match result:
    case Cert.Rejected{}: IO.die(Unit, 2, "invalid batch")
    case Cert.Collected{family, roots, stats}: next(Batch{family, pending, size, count, roots, stats})

def report(ok: Bool, file: File, batch: Batch, next: Batch -> IO(Unit)) -> IO(Unit):
  match ok:
    case False{}: IO.die(Unit, 2, "incorrect end record")
    case True{}:
      Batch{family, pending, +size, +count, roots, R.Stats{+p,+e,+l,+n,+h}} = batch
      do IO<Unit>:
        Unit <- File.close(file)
        IO.print("BEND_REPLAY_OK family=" ++ U32.show(size) ++ " roots=" ++ U32.show(count) ++
          " positions=" ++ U32.show(p) ++ " edges=" ++ U32.show(e) ++ " leaves=" ++ U32.show(l) ++
          " lines=" ++ U32.show(n) ++ " digest=" ++ U32.show(h))
        reset(Cert.add(7n, Cert.EndFile{}, Cert.Collected{family, roots, R.Stats{p,e,l,n,h}}),
          pending, size, count, next)

def trailer(z: U32, records: U32, high: U32, file: File, batch: Batch, next: Batch -> IO(Unit)) -> IO(Unit):
  Batch{family, pending, size, +count, roots, stats} = batch
  ok = Bool.and(U32.is_eq(z, 90), Bool.and(U32.is_ne(count, 0),
    Bool.and(U32.is_eq(records, count), U32.is_zero(high))))
  covered(pending, p => report(ok, file, Batch{family, p, size, count, roots, stats}, next))

def accepted(result: Cert.Batch, pending: Pending, size: U32, count: U32, file: File,
  next: File -> Batch -> IO(Unit)) -> IO(Unit):
  match result:
    case Cert.Collected{family, roots, stats}:
      next(file, Batch{family, pending, size, U32.inc(count), roots, stats})
    case Cert.Rejected{}: IO.die(Unit, 2, "invalid or incomplete strategy at record " ++ U32.show(U32.inc(count)))

def play(data: File & +List<U32>, board: G.Board, batch: Batch, next: File -> Batch -> IO(Unit)) -> IO(Unit):
  (file, moves) = data
  Batch{family, pending, size, count, roots, stats} = batch
  result = Cert.add(7n, Cert.Record{board, moves}, Cert.Collected{family, roots, stats})
  accepted(result, pending, size, count, file, next)

def removed(pair: Array<U32> & Bool, left: U32, whole: Bool) -> IO(Pending):
  (bits, present) = pair
  match present:
    case False{}: IO.die(Pending, 2, "duplicate or unexpected root")
    case True{}: IO.pure(Pending, Pending{bits, U32.sub(left, 1), whole})

def reflected(same: Bool, rank: U32, pending: Pending) -> IO(Pending):
  match same pending:
    case False{} Pending{bits, left, True{}}: removed(R.toggle(bits, rank), left, True{})
    case _ remaining: IO.pure(Pending, remaining)

def consume(+rank: U32, +mirror: U32, pending: Pending) -> IO(Pending):
  Pending{bits, left, whole} = pending
  do IO<Pending>:
    rest : Pending <- removed(R.toggle(bits, rank), left, whole)
    reflected(U32.is_eq(rank, mirror), mirror, rest)

def take_root(member: Array<U32> & Bool, rank: U32, mirror: U32, board: G.Board, n: U32, file: File,
  pending: Pending, size: U32, count: U32, roots: S.BoardSet, stats: R.Stats, next: File -> Batch -> IO(Unit)) -> IO(Unit):
  (family, ok) = member
  match ok:
    case False{}: IO.die(Unit, 2, "root outside the family")
    case True{}:
      do IO<Unit>:
        rest : Pending <- consume(rank, mirror, pending)
        data : File & +List<U32> <- read(file, n)
        play(data, board, Batch{family, rest, size, count, roots, stats}, next)

def root(rank: Maybe<&2, U32>, mirror: Maybe<&2, U32>, header_ok: Bool, board: G.Board, n: U32,
  file: File, batch: Batch, next: File -> Batch -> IO(Unit)) -> IO(Unit):
  match rank mirror header_ok:
    case Some{+r} Some{m} True{}:
      Batch{family, pending, size, count, roots, stats} = batch
      take_root(R.has(family, r), r, m, board, n, file, pending, size, count, roots, stats, next)
    case _ _ _: IO.die(Unit, 2, "invalid strategy record")

# A successful short read is EOF. Only a nine-byte trailer may end a
# stream. Each root starts with ten little-endian column words followed
# by a 64-bit size bounded by the 13,699 nonempty draw prefixes.
def header(bytes: +List<U32>, file: File, batch: Batch, next: File -> Batch -> (Batch -> IO(Unit)) -> IO(Unit),
  rest: Batch -> IO(Unit)) -> IO(Unit):
  match bytes:
    case [z,a,b,c,d,h,i,j,k]: trailer(z, word(a,b,c,d), word(h,i,j,k), file, batch, rest)
    case [r,a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3,d0,d1,d2,d3,e0,e1,e2,e3,f0,f1,f2,f3,g0,g1,g2,g3,h0,h1,h2,h3,i0,i1,i2,i3,j0,j1,j2,j3,n0,n1,n2,n3,k0,k1,k2,k3]:
      +board = {G.Board{word(a0,a1,a2,a3),word(b0,b1,b2,b3),word(c0,c1,c2,c3),word(d0,d1,d2,d3),word(e0,e1,e2,e3),
        word(f0,f1,f2,f3),word(g0,g1,g2,g3),word(h0,h1,h2,h3),word(i0,i1,i2,i3),word(j0,j1,j2,j3)} : G.Board}
      +n = word(n0,n1,n2,n3)
      ok = Bool.and(U32.is_eq(r, 82), Bool.and(U32.is_le(n, 13699), U32.is_zero(word(k0,k1,k2,k3))))
      root(R.key(board), R.key(Mirror.board(board)), ok, board, n, file, batch, f => b => next(f, b, rest))
    case _: IO.die(Unit, 2, "bad header")

def record(result: File & Result<&1,&1,U32 & String,+List<U32>>, batch: Batch,
  next: File -> Batch -> (Batch -> IO(Unit)) -> IO(Unit), rest: Batch -> IO(Unit)) -> IO(Unit):
  (file, contents) = result
  do IO<Unit>:
    bytes : +List<U32> <- IO.pass(+List<U32>, contents)
    header(bytes, file, batch, next, rest)

# 50,000 records fit all per-file counters in U32 even without memo hits.
# Only one continuation is consumed, so the remaining files are threaded
# through the recursion rather than captured twice.
def records(fuel: Nat, file: File, batch: Batch, rest: Batch -> IO(Unit)) -> IO(Unit):
  match fuel:
    case 0n: IO.die(Unit, 2, "too many records")
    case 1n+more:
      do IO<Unit>:
        result : File & Result<&1,&1,U32 & String,+List<U32>> <- File.read_bytes(file, 49)
        record(result, batch, f => b => r => records(more, f, b, r), rest)

def unpack(batch: Batch, next: Array<U32> -> Pending -> U32 -> S.BoardSet -> IO(Unit)) -> IO(Unit):
  Batch{family, pending, size, count, roots, stats} = batch
  next(family, pending, count, roots)

def files(paths: List<String>, family: Array<U32>, pending: Pending, +size: U32, +count: U32, roots: S.BoardSet) -> IO(Unit):
  match paths:
    case Nil{}:
      Pending{bits, +left, whole} = pending
      done(left, whole, size, count, U32.is_zero(left), Cert.Collected{family, roots, R.initial()})
    case Con{path, tail}:
      do IO<Unit>:
        file : File <- IO.try(File, File.open(path, "r"))
        records(U32.to_nat(50001), file, Batch{family, pending, size, 0, roots, R.initial()},
          b => unpack(b, a => p => n => r => files(tail, a, p, size, U32.add(count, n), r)))

def single(family: BoardList, roots: BoardList, stream: String) -> IO(Unit):
  BoardList{all, size} = family
  BoardList{bits, count} = roots
  files([stream], all, Pending{bits, count, False{}}, size, 0, S.empty())

def whole(pair: Array<U32> & Array<U32>, +size: U32, paths: List<String>) -> IO(Unit):
  (family, bits) = pair
  files(paths, family, Pending{bits, size, True{}}, size, 0, S.empty())

def start(pair: Array<U32> & Bool, size: U32, paths: List<String>) -> IO(Unit):
  (family, empty) = pair
  match empty:
    case False{}: IO.die(Unit, 2, "missing empty board")
    case True{}: whole(Array.clone(U32, family), size, paths)

def full(all: BoardList, paths: List<String>) -> IO(Unit):
  BoardList{family, size} = all
  start(R.has(family, 0), size, paths)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe,Con{"--full",Con{path,paths}}}:
      do IO<Unit>:
        all : BoardList <- load(path, 282475249)
        full(all, paths)
    case [exe, path, roots, stream]:
      do IO<Unit>:
        all : BoardList <- load(path, 282475249)
        pending : BoardList <- load(roots, 50000)
        single(all, pending, stream)
    case _: IO.die(Unit, 2, "usage: family-stream FAMILY ROOTS STREAM | --full FAMILY STREAM ...")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
