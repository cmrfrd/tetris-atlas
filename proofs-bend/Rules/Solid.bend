import Base
import ../Tetris/Game.bend as G

# A structural specification: low one bits, followed only by zero bits.
def zero_bits(n: Nat, word: Word(n)) -> Bool:
  match n:
    case 0n: True{}
    case 1n+p:
      match word:
        case WCon{False{}, tail}: zero_bits(p, tail)
        case WCon{True{}, tail}: False{}

def prefix_bits(n: Nat, word: Word(n)) -> Bool:
  match n:
    case 0n: True{}
    case 1n+p:
      match word:
        case WCon{False{}, tail}: zero_bits(p, tail)
        case WCon{True{}, tail}: prefix_bits(p, tail)

def column_prefix(column: U32) -> Bool:
  U32{word} = column
  prefix_bits(32n, word)

# Constant-size bitwise test, including zero and the all-one raw word.
def column(+column: U32) -> Bool:
  U32.is_zero(U32.and(column, U32.inc(column)))

def columns(board: G.Board) -> Bool:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  Bool.and(column(a),Bool.and(column(b),Bool.and(column(c),Bool.and(column(d),Bool.and(column(e),
    Bool.and(column(f),Bool.and(column(g),Bool.and(column(h),Bool.and(column(i),column(j))))))))))

def prefixes(board: G.Board) -> Bool:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  Bool.and(column_prefix(a),Bool.and(column_prefix(b),Bool.and(column_prefix(c),Bool.and(column_prefix(d),Bool.and(column_prefix(e),
    Bool.and(column_prefix(f),Bool.and(column_prefix(g),Bool.and(column_prefix(h),Bool.and(column_prefix(i),column_prefix(j))))))))))
