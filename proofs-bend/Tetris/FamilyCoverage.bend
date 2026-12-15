# Scan the seven admissible values of each column, independently of how
# the family bitset was populated. Keep the original bitset and a sticky
# success flag. Only hits need the exact representative-trie lookup.
import Base
import ./Game.bend as G
import ./BoardSet.bend as S
import ./Invariant.bend as Inv
import ./FamilyStream.bend as R
import ./MirrorLayers.bend as ML

def test(found: Array<U32> & Bool, prior: Bool, +root: S.BoardSet, board: G.Board) -> Array<U32> & Bool:
  (table, hit) = found
  match hit:
    case False{}: (table, prior)
    case True{}: (table, Bool.and(prior, ML.either_side([root], board)))

def check(rank: Maybe<&2, U32>, root: S.BoardSet, board: G.Board, pending: Array<U32> & Bool) -> Array<U32> & Bool:
  match rank:
    case None{}: pending
    case Some{r}:
      (table, prior) = pending
      test(R.has(table, r), prior, root, board)

def scan(k: Nat, +suffix: +List<U32>, +root: S.BoardSet, pending: Array<U32> & Bool) -> Array<U32> & Bool:
  match k:
    case 0n:
      +board = Inv.to_board(suffix)
      check(R.key(board), root, board, pending)
    case 1n+ +n:
      a = scan(n, Con{0, suffix}, root, pending)
      b = scan(n, Con{1, suffix}, root, a)
      c = scan(n, Con{3, suffix}, root, b)
      d = scan(n, Con{7, suffix}, root, c)
      e = scan(n, Con{15, suffix}, root, d)
      f = scan(n, Con{31, suffix}, root, e)
      scan(n, Con{63, suffix}, root, f)

def covers_at(n: Nat, table: Array<U32>, root: S.BoardSet) -> Bool:
  Pair.snd(Array<U32>, Bool, scan(n, [], root, (table, True{})))

def covers(table: Array<U32>, root: S.BoardSet) -> Bool:
  covers_at(10n, table, root)
