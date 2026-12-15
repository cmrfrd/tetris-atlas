# Guided replay of one bag-boundary record on the cheap board model, shaped
# for evaluation inside the proof checker. The record is the moves of a
# PRUNE_STREAM record (search-c/verify_family.c) in the same walk order:
# depth first from (root, all seven kinds), kinds in the order I J L O S T Z,
# each move followed at once by the walk of its successor unless that
# position was completed before in this root. Each move says what follows:
#
#   Go{rank, col}        a new position; its own moves follow
#   Hit{rank, col, slot} a position completed before with the same bag:
#                        the slot-th board in that bag's memo bucket, newest
#                        first, which must equal the computed board
#   End{rank, col}       the bag's last piece; the board must be in the family
#
# rank and col are the move byte's two nibbles, decoded by FamilyStream.choice.
# A position enters the memo only after its own walk succeeded, so a hit
# names a won position. The replay recomputes every board; the record
# supplies choices and memo slots only.
import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./FamilyStream.bend as R
import ./Model.bend as M

type Step is Data:
  Go{rank: Nat, col: Nat}
  Hit{rank: Nat, col: Nat, slot: Nat}
  End{rank: Nat, col: Nat}

# Kinds still to be drawn in this bag, in walk order.
type Bag is Data:
  Bag{i: Bool, j: Bool, l: Bool, o: Bool, s: Bool, t: Bool, z: Bool}

# Completed positions of this root: a trie over the seven bag bits.
type Memo is Data:
  Blank{}
  Bucket{boards: +List<M.Board>}
  Fork{no: Memo, yes: Memo}

# Family boards at the boundary: hole-free, ten heights 0..6, one level a column.
type Fam is Data:
  Out{}
  In{}
  F7{h0: Fam, h1: Fam, h2: Fam, h3: Fam, h4: Fam, h5: Fam, h6: Fam}

type Cur is Data:
  Failed{}
  Live{steps: +List<Step>, memo: Memo}

def full_bag() -> Bag:
  Bag{True{}, True{}, True{}, True{}, True{}, True{}, True{}}

def key(bag: Bag) -> +List<Bool>:
  match bag:
    case Bag{i, j, l, o, s, t, z}: [i, j, l, o, s, t, z]

def is_empty(bag: Bag) -> Bool:
  match bag:
    case Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}: True{}
    case _: False{}

def insert(key: +List<Bool>, +board: M.Board, memo: Memo) -> Memo:
  match key memo:
    case Nil{} Bucket{boards}: Bucket{Con{board, boards}}
    case Nil{} _: Bucket{[board]}
    case Con{False{}, rest} Fork{no, yes}: Fork{insert(rest, board, no), yes}
    case Con{True{}, rest} Fork{no, yes}: Fork{no, insert(rest, board, yes)}
    case Con{False{}, rest} _: Fork{insert(rest, board, Blank{}), Blank{}}
    case Con{True{}, rest} _: Fork{Blank{}, insert(rest, board, Blank{})}

def nth(slot: Nat, boards: +List<M.Board>) -> Maybe<&2, M.Board>:
  match slot boards:
    case _ Nil{}: None{}
    case 0n Con{b, rest}: Some{b}
    case 1n+p Con{b, rest}: nth(p, rest)

def find(key: +List<Bool>, +slot: Nat, memo: Memo) -> Maybe<&2, M.Board>:
  match key memo:
    case Nil{} Bucket{boards}: nth(slot, boards)
    case Con{False{}, rest} Fork{no, yes}: find(rest, slot, no)
    case Con{True{}, rest} Fork{no, yes}: find(rest, slot, yes)
    case _ _: None{}

def hole_free(col: M.Col) -> Bool:
  match col:
    case M.Col{h, Nil{}}: True{}
    case _: False{}

def level(col: M.Col, fam: Fam) -> Fam:
  match col fam:
    case M.Col{0n, Nil{}} F7{a, b, c, d, e, f, g}: a
    case M.Col{1n, Nil{}} F7{a, b, c, d, e, f, g}: b
    case M.Col{2n, Nil{}} F7{a, b, c, d, e, f, g}: c
    case M.Col{3n, Nil{}} F7{a, b, c, d, e, f, g}: d
    case M.Col{4n, Nil{}} F7{a, b, c, d, e, f, g}: e
    case M.Col{5n, Nil{}} F7{a, b, c, d, e, f, g}: f
    case M.Col{6n, Nil{}} F7{a, b, c, d, e, f, g}: g
    case _ _: Out{}

def accepted(fam: Fam) -> Bool:
  match fam:
    case In{}: True{}
    case _: False{}

def member(board: M.Board, fam: Fam) -> Bool:
  match board:
    case M.Board{a, b, c, d, e, f, g, h, i, j, rows}:
      accepted(level(j, level(i, level(h, level(g, level(f, level(e, level(d, level(c, level(b, level(a, fam)))))))))))

def remove(piece: G.Piece, bag: Bag) -> Bag:
  match piece bag:
    case G.I{} Bag{i, j, l, o, s, t, z}: Bag{False{}, j, l, o, s, t, z}
    case G.J{} Bag{i, j, l, o, s, t, z}: Bag{i, False{}, l, o, s, t, z}
    case G.L{} Bag{i, j, l, o, s, t, z}: Bag{i, j, False{}, o, s, t, z}
    case G.O{} Bag{i, j, l, o, s, t, z}: Bag{i, j, l, False{}, s, t, z}
    case G.S{} Bag{i, j, l, o, s, t, z}: Bag{i, j, l, o, False{}, t, z}
    case G.T{} Bag{i, j, l, o, s, t, z}: Bag{i, j, l, o, s, False{}, z}
    case G.Z{} Bag{i, j, l, o, s, t, z}: Bag{i, j, l, o, s, t, False{}}

def apply(+board: M.Board, +piece: G.Piece, move: P.AtlasMove) -> M.Out:
  match move:
    case P.AtlasMove{rot, col}: M.play(board, piece, rot, col)

def play(+board: M.Board, +piece: G.Piece, +rank: Nat, +col: Nat) -> M.Out:
  apply(board, piece, R.choice(piece, rank, col))

def checked(ok: Bool, cur: Cur) -> Cur:
  match ok:
    case True{}: cur
    case False{}: Failed{}

def landed(+bag: Bag, out: M.Out, fam: Fam, cur: Cur) -> Cur:
  match out:
    case M.MOk{board, lines}: checked(Bool.and(is_empty(bag), member(board, fam)), cur)
    case _: Failed{}

def matched(found: Maybe<&2, M.Board>, board: M.Board, cur: Cur) -> Cur:
  match found:
    case Some{old}: checked(M.same(old, board), cur)
    case None{}: Failed{}

def recalled(+bag: Bag, out: M.Out, +slot: Nat, cur: Cur) -> Cur:
  match out cur:
    case M.MOk{board, lines} Live{steps, memo}:
      +key = key(bag)
      +memo = memo
      matched(find(key, slot, memo), board, Live{steps, memo})
    case _ _: Failed{}

def remember(+key: +List<Bool>, +board: M.Board, cur: Cur) -> Cur:
  match cur:
    case Live{steps, memo}: Live{steps, insert(key, board, memo)}
    case Failed{}: Failed{}

def entered(+bag: Bag, out: M.Out, cur: Cur, visit: M.Board -> Bag -> Cur -> Cur) -> Cur:
  match out:
    case M.MOk{+board, lines}:
      remember(key(bag), board, checked(Bool.not(is_empty(bag)), visit(board, bag, cur)))
    case _: Failed{}

def act(step: Step, +board: M.Board, +piece: G.Piece, +bag: Bag, fam: Fam, cur: Cur,
  visit: M.Board -> Bag -> Cur -> Cur) -> Cur:
  match step:
    case Go{rank, col}: entered(bag, play(board, piece, rank, col), cur, visit)
    case Hit{rank, col, slot}: recalled(bag, play(board, piece, rank, col), slot, cur)
    case End{rank, col}: landed(bag, play(board, piece, rank, col), fam, cur)

def turn(here: Bool, +board: M.Board, +piece: G.Piece, +bag: Bag, fam: Fam, cur: Cur,
  visit: M.Board -> Bag -> Cur -> Cur) -> Cur:
  match here cur:
    case False{} c: c
    case True{} Live{Con{step, rest}, memo}: act(step, board, piece, remove(piece, bag), fam, Live{rest, memo}, visit)
    case True{} _: Failed{}

# Depth shrinks on each placement; a bag has seven pieces.
def walk(depth: Nat, +board: M.Board, +bag: Bag, +fam: Fam, cur: Cur) -> Cur:
  match depth bag:
    case 0n _: Failed{}
    case 1n+ +d Bag{+i, +j, +l, +o, +s, +t, +z}:
      +now = {Bag{i, j, l, o, s, t, z} : Bag}
      +c1 = turn(i, board, G.I{}, now, fam, cur, b => k => c => walk(d, b, k, fam, c))
      +c2 = turn(j, board, G.J{}, now, fam, c1, b => k => c => walk(d, b, k, fam, c))
      +c3 = turn(l, board, G.L{}, now, fam, c2, b => k => c => walk(d, b, k, fam, c))
      +c4 = turn(o, board, G.O{}, now, fam, c3, b => k => c => walk(d, b, k, fam, c))
      +c5 = turn(s, board, G.S{}, now, fam, c4, b => k => c => walk(d, b, k, fam, c))
      +c6 = turn(t, board, G.T{}, now, fam, c5, b => k => c => walk(d, b, k, fam, c))
      turn(z, board, G.Z{}, now, fam, c6, b => k => c => walk(d, b, k, fam, c))

def done(cur: Cur) -> Bool:
  match cur:
    case Live{Nil{}, memo}: True{}
    case _: False{}

# A record wins its bag: every move is legal and safe, every end board is in
# the family and the record is consumed exactly.
def wins(+board: M.Board, steps: +List<Step>, +fam: Fam) -> Bool:
  done(walk(7n, board, full_bag(), fam, Live{steps, Blank{}}))
