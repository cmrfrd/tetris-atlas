import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S
import ../Tetris/Cells.bend as C
import ../Tetris/Equality.bend as E
import ../Tetris/Invariant.bend as Inv
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/FamilyCoverage.bend as Cover
import ../Tetris/FamilyStream.bend as R
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./BoardUniverse.bend as Universe
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./FamilyStream.bend as Replay
import ./FamilyDomain.bend as D

# 08. Online policies and entry
#
# Every scan preserves the lookup table. When its flag is true it
# certifies both the earlier checks and the newly visited subtree.

def Checked(~tree: U.Tree<U32>, -Q: Type, -out: Array<U32> & Bool) -> Type:
  @-Post: (Array<U32> & Bool -> Type) ->
    (@+ok: Bool -> ({ok == True{} : Bool} -> Q) -> Post((U.build(U32, tree), ok))) -> Post(out)

def checked(~tree: U.Tree<U32>, -Q: Type, +ok: Bool, claim: {ok == True{} : Bool} -> Q) ->
  Checked(~tree, Q, (U.build(U32, tree), ok)):
  Post => yield => yield(ok, claim)

def lift(~tree: U.Tree<U32>, -P: Type, -Q: Type, -out: Array<U32> & Bool,
  done: Checked(~tree, P, out), f: P -> Q) -> Checked(~tree, Q, out):
  done(c => Checked(~tree, Q, c), +ok => claim => checked(~tree, Q, ok, yes => f(claim(yes))))

def Covers(~tree: U.Tree<U32>, +root: S.BoardSet, +board: G.Board) -> Type:
  {Replay.member(tree, board) == True{} : Bool} -> {ML.either_side([root], board) == True{} : Bool}

def visit(~tree: U.Tree<U32>, -Q: Type, +root: S.BoardSet, +board: G.Board, +prior: Bool,
  claim: {prior == True{} : Bool} -> Q, hit: Bool, key: {Replay.member(tree, board) == hit : Bool}) ->
  Checked(~tree, Q & Covers(~tree, root, board), Cover.test((U.build(U32, tree), hit), prior, root, board)):
  match hit:
    case False{}:
      checked(~tree, Q & Covers(~tree, root, board), prior, yes =>
        (claim(yes), found => Empty.absurd({ML.either_side([root], board) == True{} : Bool},
          A.false_true(Equal.trans(Bool, False{}, Replay.member(tree, board), True{},
            Equal.sym(Bool, Replay.member(tree, board), False{}, key), found)))))
    case True{}:
      +side = ML.either_side([root], board)
      checked(~tree, Q & Covers(~tree, root, board), Bool.and(prior, side), +yes =>
        (claim(Equality.and_left(prior, side, yes)), found => Equality.and_right(prior, side, yes)))

def read(~tree: U.Tree<U32>, -Q: Type, +root: S.BoardSet, +board: G.Board, +prior: Bool,
  claim: {prior == True{} : Bool} -> Q, +rank: U32, key: {R.key(board) == Some{rank} : Maybe<&2,U32>},
  found: U.ReadAt(U32, U.build(U32, tree), Update.extent(U32, U.build(U32, tree)), U32.shrn(rank, 5n))) ->
  Checked(~tree, Q & Covers(~tree, root, board), Cover.test(R.has(U.build(U32, tree), rank), prior, root, board)):
  (+word, (+seen, _)) = found
  -table = U.build(U32, tree)
  -pair = Array.get(U32, table, U32.shrn(rank, 5n))
  +hit = U32.is_ne(U32.and(word, R.bit(rank)), 0)
  %Equal.sym(Array<U32> & U32, pair, (table, word), seen) :
    Checked(~tree, Q & Covers(~tree, root, board), Cover.test(R.flagged(_, rank), prior, root, board))
  visit(~tree, Q, root, board, prior, claim, hit,
    Equal.trans(Bool, Replay.member(tree, board), Replay.test(tree, Some{rank}), hit,
      Equal.cong(Maybe<&2,U32>, Bool, r => Replay.test(tree, r), R.key(board), Some{rank}, key),
      Equal.cong(Array<U32> & U32, Bool, item => Pair.snd(Array<U32>, Bool, R.flagged(item, rank)),
        pair, (table, word), seen)))

def leaf(~tree: U.Tree<U32>, -Q: Type, +root: S.BoardSet, +board: G.Board, +prior: Bool,
  claim: {prior == True{} : Bool} -> Q, rank: Maybe<&2,U32>, key: {R.key(board) == rank : Maybe<&2,U32>}) ->
  Checked(~tree, Q & Covers(~tree, root, board), Cover.check(rank, root, board, (U.build(U32, tree), prior))):
  match rank:
    case None{}:
      visit(~tree, Q, root, board, prior, claim, False{},
        Equal.cong(Maybe<&2,U32>, Bool, r => Replay.test(tree, r), R.key(board), None{}, key))
    case Some{+r}:
      read(~tree, Q, root, board, prior, claim, r, key,
        U.native_read_at_known_size(U32, U.build(U32, tree), Update.extent(U32, U.build(U32, tree)),
          U32.shrn(r, 5n), U.size_matches(U32, U.build(U32, tree))))

# The traversal prepends columns. Its path to a board runs right to left.
def prepend(prefix: +List<U32>, suffix: +List<U32>) -> +List<U32>:
  match prefix:
    case Nil{}: suffix
    case Con{x, rest}: prepend(rest, Con{x, suffix})

def All(~tree: U.Tree<U32>, +root: S.BoardSet, +n: Nat, +suffix: +List<U32>) -> Type:
  @+prefix: +List<U32> -> Universe.Fits(n, prefix, D.columns()) ->
    Covers(~tree, root, Inv.to_board(prepend(prefix, suffix)))

def base(~tree: U.Tree<U32>, +root: S.BoardSet, +suffix: +List<U32>,
  covers: Covers(~tree, root, Inv.to_board(suffix)), prefix: +List<U32>,
  fits: Universe.Fits(0n, prefix, D.columns())) ->
  Covers(~tree, root, Inv.to_board(prepend(prefix, suffix))):
  match prefix:
    case Nil{}: covers
    case Con{+x,+tail}: Empty.absurd(Covers(~tree, root, Inv.to_board(prepend(tail, Con{x,suffix}))), fits)

# Select the one subtree requested by a column membership proof.
def Choices(~tree: U.Tree<U32>, +root: S.BoardSet, +n: Nat, +suffix: +List<U32>, xs: +List<U32>) -> Type:
  match xs:
    case Nil{}: Unit
    case Con{x,rest}: All(~tree, root, n, Con{x,suffix}) & Choices(~tree, root, n, suffix, rest)

def select(~tree: U.Tree<U32>, +root: S.BoardSet, +n: Nat, +suffix: +List<U32>, xs: +List<U32>,
  +x: U32, hit: E.Member(U32, x, xs), parts: Choices(~tree, root, n, suffix, xs)) ->
  All(~tree, root, n, Con{x,suffix}):
  match xs:
    case Nil{}: Empty.absurd(All(~tree, root, n, Con{x,suffix}), hit)
    case Con{+head,+rest}:
      match hit:
        case Inl{eq}:
          (one, later) = parts
          %Equal.sym(U32, x, head, eq) : All(~tree, root, n, Con{_,suffix})
          one
        case Inr{found}:
          (one, later) = parts
          select(~tree, root, n, suffix, rest, x, found, later)

def descend(~tree: U.Tree<U32>, +root: S.BoardSet, +n: Nat, +suffix: +List<U32>,
  parts: Choices(~tree, root, n, suffix, D.columns()), prefix: +List<U32>,
  fits: Universe.Fits(1n+n, prefix, D.columns())) ->
  Covers(~tree, root, Inv.to_board(prepend(prefix, suffix))):
  match prefix:
    case Nil{}: Empty.absurd(Covers(~tree, root, Inv.to_board(suffix)), fits)
    case Con{+x,+rest}:
      (hit, later) = fits
      select(~tree, root, n, suffix, D.columns(), x, hit, parts)(rest, later)

def seven(~tree: U.Tree<U32>, -Q: Type, +root: S.BoardSet, +n: Nat, +suffix: +List<U32>,
  results: (((((((Q & All(~tree, root, n, Con{0,suffix})) & All(~tree, root, n, Con{1,suffix}))
    & All(~tree, root, n, Con{3,suffix})) & All(~tree, root, n, Con{7,suffix}))
    & All(~tree, root, n, Con{15,suffix})) & All(~tree, root, n, Con{31,suffix}))
    & All(~tree, root, n, Con{63,suffix}))) -> Q & All(~tree, root, 1n+n, suffix):
  (((((((prior, a),b),c),d),e),f),g) = results
  (prior, +prefix => fits =>
    descend(~tree, root, n, suffix, (a,b,c,d,e,f,g,Unit{}), prefix, fits))

def at_zero(~tree: U.Tree<U32>, -Q: Type, +root: S.BoardSet, +suffix: +List<U32>,
  both: Q & Covers(~tree, root, Inv.to_board(suffix))) -> Q & All(~tree, root, 0n, suffix):
  (prior, covered) = both
  (prior, +prefix => fits => base(~tree, root, suffix, covered, prefix, fits))

# Carry each postcondition into the next call, along with ownership of
# the returned table. Only the final flag is needed by the caller.
def scan(~tree: U.Tree<U32>, k: Nat, -Q: Type, +root: S.BoardSet, +suffix: +List<U32>,
  -pending: Array<U32> & Bool, prior: Checked(~tree, Q, pending)) ->
  Checked(~tree, Q & All(~tree, root, k, suffix), Cover.scan(k, suffix, root, pending)):
  match k:
    case 0n:
      +board = Inv.to_board(suffix)
      prior(c => Checked(~tree, Q & All(~tree, root, 0n, suffix), Cover.scan(0n, suffix, root, c)),
        +ok => claim =>
          lift(~tree, Q & Covers(~tree, root, board), Q & All(~tree, root, 0n, suffix),
            Cover.scan(0n, suffix, root, (U.build(U32, tree), ok)),
            leaf(~tree, Q, root, board, ok, claim, R.key(board), {==}),
            both => at_zero(~tree, Q, root, suffix, both)))
    case 1n+ +n:
      -a = Cover.scan(n, Con{0,suffix}, root, pending)
      -b = Cover.scan(n, Con{1,suffix}, root, a)
      -c = Cover.scan(n, Con{3,suffix}, root, b)
      -d = Cover.scan(n, Con{7,suffix}, root, c)
      -e = Cover.scan(n, Con{15,suffix}, root, d)
      -f = Cover.scan(n, Con{31,suffix}, root, e)
      -g = Cover.scan(n, Con{63,suffix}, root, f)
      -qa = Q & All(~tree, root, n, Con{0,suffix})
      -qb = qa & All(~tree, root, n, Con{1,suffix})
      -qc = qb & All(~tree, root, n, Con{3,suffix})
      -qd = qc & All(~tree, root, n, Con{7,suffix})
      -qe = qd & All(~tree, root, n, Con{15,suffix})
      -qf = qe & All(~tree, root, n, Con{31,suffix})
      -qg = qf & All(~tree, root, n, Con{63,suffix})
      va = scan(~tree, n, Q,  root, Con{0,suffix}, pending, prior)
      vb = scan(~tree, n, qa, root, Con{1,suffix}, a, va)
      vc = scan(~tree, n, qb, root, Con{3,suffix}, b, vb)
      vd = scan(~tree, n, qc, root, Con{7,suffix}, c, vc)
      ve = scan(~tree, n, qd, root, Con{15,suffix}, d, vd)
      vf = scan(~tree, n, qe, root, Con{31,suffix}, e, ve)
      vg = scan(~tree, n, qf, root, Con{63,suffix}, f, vf)
      lift(~tree, qg, Q & All(~tree, root, 1n+n, suffix), g, vg,
        parts => seven(~tree, Q, root, n, suffix, parts))

def extract(~tree: U.Tree<U32>, -Q: Type, -out: Array<U32> & Bool,
  done: Checked(~tree, Q, out), yes: {Pair.snd(Array<U32>, Bool, out) == True{} : Bool}) -> Q:
  done(c => {Pair.snd(Array<U32>, Bool, c) == True{} : Bool} -> Q,
    +ok => claim => claim)(yes)

def discard_unit(-Q: Type, both: Unit & Q) -> Q:
  (_, result) = both
  result

def complete(~tree: U.Tree<U32>, +root: S.BoardSet, +n: Nat,
  yes: {Cover.covers_at(n, U.build(U32, tree), root) == True{} : Bool}) ->
  All(~tree, root, n, []):
  -start = {(U.build(U32, tree), True{}) : Array<U32> & Bool}
  done = scan(~tree, n, Unit, root, [], start, checked(~tree, Unit, True{}, ok => Unit{}))
  discard_unit(All(~tree, root, n, []), extract(~tree, Unit & All(~tree, root, n, []), Cover.scan(n, [], root, start), done, yes))

def key_present(~tree: U.Tree<U32>, +rank: Maybe<&2,U32>, hit: {Replay.test(tree, rank) == True{} : Bool}) ->
  {D.has_key(rank) == True{} : Bool}:
  match rank:
    case None{}: hit
    case Some{r}: {==}

def apply(~tree: U.Tree<U32>, +root: S.BoardSet, all: All(~tree, root, 10n, []), +board: G.Board,
  fits: Universe.Fits(10n, C.columns(board), D.columns())) -> Covers(~tree, root, board):
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (ma,mb,mc,md,me,mf,mg,mh,mi,mj,_) = fits
      all([j,i,h,g,f,e,d,c,b,a], (mj,mi,mh,mg,mf,me,md,mc,mb,ma,Unit{}))

# Abstract the depth until after the induction so the checker does not
# try to normalize 7^10 visits while type checking the generic lemma.
def ten(~tree: U.Tree<U32>, +root: S.BoardSet, +n: Nat, depth: {n == 10n : Nat},
  all: All(~tree, root, n, [])) -> All(~tree, root, 10n, []):
  %depth : All(~tree, root, _, [])
  all

# Guarantees: a successful scan covers every hit, for arbitrary board words and any landing table.
# Why it matters: the certificate needs no assumption that the seven-value index is injective.
law family_scan_covers:
  for ~tree: U.Tree<U32>
  for +root: S.BoardSet
  for +n: Nat
  for depth: {n == 10n : Nat}
  for yes: {Cover.covers_at(n, U.build(U32, tree), root) == True{} : Bool}
  for +board: G.Board
  for +hit: {Replay.member(tree, board) == True{} : Bool}
  {ML.either_side([root], board) == True{} : Bool}
def family_scan_covers(tree, root, n, depth, yes, board, hit):
  apply(~tree, root, ten(~tree, root, n, depth, complete(~tree, root, n, yes)), board,
    D.family_key_domain(board, key_present(~tree, R.key(board), hit)))(hit)
