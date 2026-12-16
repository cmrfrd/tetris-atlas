# The storage format is deliberately separate from the game and the proof.
# A frame is one record header and its payload, or a file trailer. The host
# requests at most one bounded payload. Decoding checks the actual length.
import Base
import ./Game.bend as G
import ./FamilyStream.bend as R
import ./Reflection.bend as Mirror

# The line bound includes the terminator. Each file can hold 50,000 roots
# without overflowing the per-file statistics even if no subtree is shared.
def line_limit() -> U32:
  128

def record_limit() -> U32:
  50000

def header_size() -> U32:
  49

# Each of ten solid boundary columns admits heights zero through six.
def board_limit() -> U32:
  282475249

# A seven-piece permutation tree has 13,699 nonempty draw prefixes.
def move_limit() -> U32:
  13699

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

def empty() -> BoardList:
  BoardList{R.empty(), 0}

def inserted(pair: Array<U32> & Bool, count: U32) -> Result<&2,&1,String,BoardList>:
  (bits, duplicate) = pair
  match duplicate:
    case True{}: Fail{"duplicate board"}
    case False{}: Done{BoardList{bits, U32.inc(count)}}

def insert(rank: Maybe<&2,U32>, set: BoardList) -> Result<&2,&1,String,BoardList>:
  match rank set:
    case Some{r} BoardList{bits, count}: inserted(R.toggle(bits, r), count)
    case None{} _: Fail{"invalid boundary board"}

def bounded(ok: Bool, text: String, set: BoardList) -> Result<&2,&1,String,BoardList>:
  match ok:
    case False{}: Fail{"overlong board line"}
    case True{}: insert(board_key(parse(String.split(String.trim(text), ' '))), set)

def row(+text: String, set: BoardList) -> Result<&2,&1,String,BoardList>:
  bounded(Nat.is_lt(String.length(text), U32.to_nat(line_limit())), text, set)

# Logical fold of the same line operation used while reading the file.
def load(lines: +List<String>, current: Result<&2,&1,String,BoardList>) -> Result<&2,&1,String,BoardList>:
  match lines current:
    case Nil{} last: last
    case Con{line, rest} Fail{why}: Fail{why}
    case Con{line, rest} Done{set}: load(rest, row(line, set))

type Header is Data:
  Moves{board: G.Board, size: U32}
  Trailer{count: U32}
  Invalid{}

type Frame is Data:
  Frame{prefix: +List<U32>, payload: +List<U32>}

def word(a: U32, b: U32, c: U32, d: U32) -> U32:
  U32.or(U32.or(a, U32.shln(b, 8n)), U32.or(U32.shln(c, 16n), U32.shln(d, 24n)))

# Little endian. R (82) carries ten column words and a bounded U64 length.
# Z (90) is a nine-byte trailer carrying a U64 count and no further bytes.
def header(bytes: +List<U32>) -> Header:
  match bytes:
    case [z,a,b,c,d,h,i,j,k]:
      ok = Bool.and(U32.is_eq(z, 90), U32.is_zero(word(h,i,j,k)))
      Bool.pick(Header, ok, Trailer{word(a,b,c,d)}, Invalid{})
    case [r,a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3,d0,d1,d2,d3,e0,e1,e2,e3,f0,f1,f2,f3,g0,g1,g2,g3,h0,h1,h2,h3,i0,i1,i2,i3,j0,j1,j2,j3,n0,n1,n2,n3,k0,k1,k2,k3]:
      +board = {G.Board{word(a0,a1,a2,a3),word(b0,b1,b2,b3),word(c0,c1,c2,c3),word(d0,d1,d2,d3),word(e0,e1,e2,e3),
        word(f0,f1,f2,f3),word(g0,g1,g2,g3),word(h0,h1,h2,h3),word(i0,i1,i2,i3),word(j0,j1,j2,j3)} : G.Board}
      +n = word(n0,n1,n2,n3)
      ok = Bool.and(U32.is_eq(r, 82), Bool.and(U32.is_le(n, move_limit()), U32.is_zero(word(k0,k1,k2,k3))))
      Bool.pick(Header, ok, Moves{board, n}, Invalid{})
    case _: Invalid{}

def request(tag: Header) -> U32:
  match tag:
    case Moves{board, n}: n
    case _: 0

def decode(frame: Frame) -> Header:
  Frame{prefix, payload} = frame
  +tag = header(prefix)
  ok = Nat.is_eq(List.length(&2, U32, payload), U32.to_nat(request(tag)))
  Bool.pick(Header, ok, tag, Invalid{})

# Full replay removes a mirror pair from one copy of the family. A partial
# replay checks membership separately and consumes only the requested roots.
type Mode is Type:
  Full{}
  Part{family: Array<U32>}

type Progress is Type:
  Failed{reason: String}
  Tracking{mode: Mode, pending: Array<U32>, left: U32, size: U32, total: U32, count: U32}

def removed(pair: Array<U32> & Bool, mode: Mode, left: U32, size: U32, total: U32, count: U32) -> Progress:
  (bits, present) = pair
  match present:
    case False{}: Failed{"duplicate or unexpected root"}
    case True{}: Tracking{mode, bits, U32.sub(left, 1), size, total, count}

def pair_root(rank: U32, same: Bool, first: Progress) -> Progress:
  match same first:
    case False{} Tracking{Full{}, bits, left, size, total, count}:
      removed(R.toggle(bits, rank), Full{}, left, size, total, count)
    case _ remaining: remaining

def single_root(member: Array<U32> & Bool, bits: Array<U32>, rank: U32, left: U32, size: U32,
  total: U32, count: U32) -> Progress:
  (family, ok) = member
  match ok:
    case False{}: Failed{"root outside the family"}
    case True{}: removed(R.toggle(bits, rank), Part{family}, left, size, total, count)

def claim(rank: Maybe<&2,U32>, mirror: Maybe<&2,U32>, bounded: Bool, mode: Mode, bits: Array<U32>,
  left: U32, size: U32, total: U32, count: U32) -> Progress:
  match rank mirror bounded mode:
    case Some{+r} Some{+m} True{} Full{}:
      first = removed(R.toggle(bits, r), Full{}, left, size, total, count)
      pair_root(m, U32.is_eq(r, m), first)
    case Some{+r} Some{m} True{} Part{family}:
      single_root(R.has(family, r), bits, r, left, size, total, count)
    case _ _ _ _: Failed{"invalid strategy record"}

def trailer(ok: Bool, covered: Bool, mode: Mode, bits: Array<U32>, left: U32, size: U32,
  total: U32) -> Progress:
  match ok covered mode:
    case False{} _ _: Failed{"incorrect end record"}
    case True{} False{} Part{family}: Failed{"missing roots"}
    case True{} _ kind: Tracking{kind, bits, left, size, total, 0}

def track(progress: Progress, tag: Header) -> Progress:
  match progress tag:
    case Failed{why} _: Failed{why}
    case _ Invalid{}: Failed{"bad header"}
    case Tracking{mode, bits, left, size, total, +count} Moves{+board, n}:
      claim(R.key(board), R.key(Mirror.board(board)), U32.is_lt(count, record_limit()),
        mode, bits, left, size, U32.inc(total), U32.inc(count))
    case Tracking{mode, bits, +left, size, total, +count} Trailer{records}:
      ok = Bool.and(U32.is_ne(count, 0), U32.is_eq(count, records))
      trailer(ok, U32.is_zero(left), mode, bits, left, size, total)
