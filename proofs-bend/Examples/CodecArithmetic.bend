import Base
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecArithmetic.bend as A
import ../Tetris/CodecHoleFree.bend as H

def same_rank(a: Maybe<&2, Nat>, b: Maybe<&2, Nat>) -> Bool:
  match a b:
    case None{} None{}: True{}
    case Some{i} Some{j}: Nat.is_eq(i, j)
    case _ _: False{}

def same_word(+n: Nat, a: Maybe<&2, Word(n)>, b: Maybe<&2, Word(n)>) -> Bool:
  match a b:
    case None{} None{}: True{}
    case Some{x} Some{y}: Cmp.is_eq(Word.cmp(n, x, y))
    case _ _: False{}

def prepend(+n: Nat, +bit: Bool, words: List<&2, Word(n)>) -> List<&2, Word(1n+n)>:
  match words:
    case []: []
    case Con{word, rest}: Con{WCon{bit, word}, prepend(n, bit, rest)}

def words(+n: Nat) -> List<&2, Word(n)>:
  match n:
    case 0n: [WNil{}]
    case 1n+k:
      +suffixes = words(k)
      List.append(&2, Word(1n+k), prepend(k, False{}, suffixes), prepend(k, True{}, suffixes))

def ranks_same(+n: Nat, +cursor: A.Cursor, +table: C.Table<n>, pending: List<&2, Word(n)>) -> Bool:
  match pending:
    case []: True{}
    case Con{+word, rest}:
      Bool.and(same_rank(A.rank(n, cursor, word), C.rank(n, table, word)), ranks_same(n, cursor, table, rest))

def selects_same(+n: Nat, +cursor: A.Cursor, +table: C.Table<n>, +index: Nat) -> Bool:
  match index:
    case 0n: same_word(n, A.select(n, cursor, 0n), C.select(n, table, 0n))
    case 1n+i:
      Bool.and(same_word(n, A.select(n, cursor, 1n+i), C.select(n, table, 1n+i)), selects_same(n, cursor, table, i))

def equivalent(+columns: Nat, +rows: Nat) -> Bool:
  +n = Nat.mul(columns, rows)
  +cursor = A.initial(columns, rows)
  +table = H.build(columns, rows)
  Bool.and(ranks_same(n, cursor, table, words(n)), selects_same(n, cursor, table, C.count(n, table)))

law codec_arithmetic_complete_fixtures:
  {equivalent(2n, 0n) == True{} : Bool} &
  {equivalent(2n, 2n) == True{} : Bool} &
  {equivalent(2n, 3n) == True{} : Bool}

def codec_arithmetic_complete_fixtures():
  ({==}, {==}, {==})
