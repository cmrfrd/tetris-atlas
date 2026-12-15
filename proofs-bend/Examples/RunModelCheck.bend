# Native cross-check of the cheap board model (Tetris/Model.bend) against G.play.
# Usage: run FILE
# Each line of FILE: kind rank column, ten parent column words, ten child
# column words, lines (decimal, kind 0..6 for I J L O S T Z, a move byte's
# rank and column). scripts/model-bench/gen_xcheck.py writes it from a
# search-c/model_trace.c trace. For every line:
#   - the parent board is encoded as a model board, which must be normal
#     and decode back to the same words;
#   - every piece, rotation and column 0..10 is played on both forms, the
#     decoded model outcome must equal the G.play outcome and a played
#     model board must be normal again (its row list matches its columns);
#   - unless lines is 99, the recorded move must give the recorded child
#     and line count (the C engine's result).
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/FamilyStream.bend as R
import ../Tetris/Policy.bend as P
import ../Tetris/Model.bend as M

type Tally is Data:
  Tally{lines: U32, pairs: U32, recorded: U32, bad: U32}

def keep(clear: Bool, r: Nat, rest: +List<Nat>) -> +List<Nat>:
  match clear:
    case True{}: Con{r, rest}
    case False{}: rest

# Rows below the top with a clear bit, pushed upward so the list decreases.
def scan(k: Nat, +r: Nat, +w: U32, holes: +List<Nat>) -> +List<Nat>:
  match k:
    case 0n: holes
    case 1n+p: scan(p, 1n+r, w, keep(U32.is_zero(U32.and(U32.shrn(w, r), 1)), r, holes))

def encode_col(+w: U32) -> M.Col:
  +h = G.height(w)
  M.Col{h, scan(h, 0n, w, [])}

def empty_at(+r: Nat, w: U32) -> Nat:
  Bool.pick(Nat, U32.is_zero(U32.and(U32.shrn(w, r), 1)), 1n, 0n)

def row_gaps(+r: Nat, board: G.Board) -> Nat:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      Nat.add(empty_at(r, a), Nat.add(empty_at(r, b), Nat.add(empty_at(r, c), Nat.add(empty_at(r, d),
      Nat.add(empty_at(r, e), Nat.add(empty_at(r, f), Nat.add(empty_at(r, g), Nat.add(empty_at(r, h),
      Nat.add(empty_at(r, i), empty_at(r, j))))))))))

# Rows 0..19 of the words (rows above are empty on a live board).
def row_list(n: Nat, +r: Nat, +board: G.Board) -> +List<Nat>:
  match n:
    case 0n: []
    case 1n+p: Con{row_gaps(r, board), row_list(p, 1n+r, board)}

def encode(+board: G.Board) -> M.Board:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      M.Board{encode_col(a), encode_col(b), encode_col(c), encode_col(d), encode_col(e),
              encode_col(f), encode_col(g), encode_col(h), encode_col(i), encode_col(j),
              row_list(20n, 0n, G.Board{a, b, c, d, e, f, g, h, i, j})}

def out_same(left: G.Outcome, right: G.Outcome) -> Bool:
  match left right:
    case G.Invalid{} G.Invalid{}: True{}
    case G.TopOut{} G.TopOut{}: True{}
    case G.Played{s, n} G.Played{t, m}: Bool.and(E.state_same(s, t), Nat.is_eq(n, m))
    case _ _: False{}

def kind(k: Nat) -> G.Piece:
  match k:
    case 0n: G.I{}
    case 1n: G.J{}
    case 2n: G.L{}
    case 3n: G.O{}
    case 4n: G.S{}
    case 5n: G.T{}
    case _: G.Z{}

def rotation(r: Nat) -> G.Rotation:
  match r:
    case 0n: G.R0{}
    case 1n: G.R90{}
    case 2n: G.R180{}
    case _: G.R270{}

# A played model board must again be normal, row list included.
def kept(+out: M.Out) -> Bool:
  match out:
    case M.MOk{board, lines}: M.normal(board)
    case _: True{}

def agree(+out: M.Out, game: G.Outcome) -> Bool:
  Bool.and(kept(out), out_same(M.decode_out(out, 0), game))

def one(+m: M.Board, +parent: G.Board, +piece: G.Piece, +rot: G.Rotation, +col: Nat) -> Bool:
  agree(M.play(m, piece, rot, col), G.play(G.Turn{parent, 0, piece}, rot, col))

# All 7 x 4 x 11 (piece, rotation, column) triples; returns mismatches.
def columns(n: Nat, +m: M.Board, +parent: G.Board, +piece: G.Piece, +rot: G.Rotation, bad: U32) -> U32:
  match n:
    case 0n: bad
    case 1n+ +c: columns(c, m, parent, piece, rot, (bad + Bool.to_u32(Bool.not(one(m, parent, piece, rot, c))) : U32))

def rotations(n: Nat, +m: M.Board, +parent: G.Board, +piece: G.Piece, bad: U32) -> U32:
  match n:
    case 0n: bad
    case 1n+ +r: rotations(r, m, parent, piece, columns(11n, m, parent, piece, rotation(r), bad))

def kinds(n: Nat, +m: M.Board, +parent: G.Board, bad: U32) -> U32:
  match n:
    case 0n: bad
    case 1n+ +k: kinds(k, m, parent, rotations(4n, m, parent, kind(k), bad))

def played(+m: M.Board, +piece: G.Piece, move: P.AtlasMove, child: G.Board, lines: U32) -> Bool:
  match move:
    case P.AtlasMove{rot, x}:
      agree(M.play(m, piece, rot, x), G.Played{G.State{child, 0}, U32.to_nat(lines)})

def recorded(+m: M.Board, +k: Nat, +rank: U32, +col: U32, child: G.Board, +lines: U32) -> Bool:
  +piece = kind(k)
  played(m, piece, R.decode(piece, (rank * 16 + col : U32)), child, lines)

def check(values: Maybe<&2, +List<U32>>, tally: Tally) -> Tally:
  match values tally:
    case Some{[k, rank, col, a, b, c, d, e, f, g, h, i, j, p, q, r, s, t, u, v, w, x, y, +lines]} Tally{n, pairs, rec, bad}:
      +parent = {G.Board{a, b, c, d, e, f, g, h, i, j} : G.Board}
      +m = encode(parent)
      +round = Bool.and(M.normal(m), E.board_same(M.decode(m), parent))
      +skip = U32.is_eq(lines, 99)
      +ok = Bool.or(skip, recorded(m, U32.to_nat(k), rank, col, G.Board{p, q, r, s, t, u, v, w, x, y}, lines))
      +miss = kinds(7n, m, parent, Bool.to_u32(Bool.not(Bool.and(round, ok))))
      Tally{(n + 1 : U32), (pairs + 308 : U32), (rec + Bool.to_u32(Bool.not(skip)) : U32), (bad + miss : U32)}
    case _ _: Tally{0, 0, 0, 4294967295}

def field(value: Maybe<&2, U32>, tail: Maybe<&2, +List<U32>>) -> Maybe<&2, +List<U32>>:
  match value tail:
    case Some{n} Some{xs}: Some{Con{n, xs}}
    case _ _: None{}

def parse(fields: +List<String>) -> Maybe<&2, +List<U32>>:
  match fields:
    case Nil{}: Some{[]}
    case Con{item, rest}: field(U32.read(item), parse(rest))

def report(tally: Tally) -> IO(Unit):
  match tally:
    case Tally{n, pairs, rec, +bad}:
      do IO<Unit>:
        IO.print("MODEL_XCHECK lines=" ++ U32.show(n) ++ " pairs=" ++ U32.show(pairs) ++
          " recorded=" ++ U32.show(rec) ++ " mismatches=" ++ U32.show(bad))
        Bool.pick(IO(Unit), U32.is_zero(bad), IO.print("MODEL_XCHECK_OK"), IO.die(Unit, 1, "MODEL_XCHECK_FAIL"))

def line(eof: Bool, file: File, text: String, tally: Tally, next: File -> Tally -> IO(Tally)) -> IO(Tally):
  match eof:
    case True{}:
      do IO<Tally>:
        Unit <- File.close(file)
        return tally
    case False{}: next(file, check(parse(String.split(String.trim(text), ' ')), tally))

def loaded(result: File & Result<&1,&1,U32 & String,String>, tally: Tally, next: File -> Tally -> IO(Tally)) -> IO(Tally):
  (file, contents) = result
  do IO<Tally>:
    +text : String <- IO.pass(String, contents)
    line(String.is_empty(text), file, text, tally, next)

def rows(fuel: Nat, file: File, tally: Tally) -> IO(Tally):
  match fuel:
    case 0n: IO.die(Tally, 2, "too many lines")
    case 1n+more:
      do IO<Tally>:
        result : File & Result<&1,&1,U32 & String,String> <- File.read_line(file, 512)
        loaded(result, tally, f => t => rows(more, f, t))

def run(path: String) -> IO(Unit):
  do IO<Unit>:
    file : File <- IO.try(File, File.open(path, "r"))
    tally : Tally <- rows(U32.to_nat(4000000), file, Tally{0, 0, 0, 0})
    report(tally)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_, Con{path, Nil{}}}: run(path)
    case _: IO.die(Unit, 2, "usage: run FILE")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
