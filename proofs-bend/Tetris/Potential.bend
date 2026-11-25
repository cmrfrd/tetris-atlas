import Base
import ./Game.bend as G
import ./Cells.bend as C

# Remove the initial low run of ones; keep occupied bits above the first zero.
def overhang_bits(n: Nat, word: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match word:
        case WCon{False{}, tail}: WCon{False{}, tail}
        case WCon{True{}, tail}: WCon{False{}, overhang_bits(p, tail)}

def overhang_spec(column: U32) -> U32:
  U32{word} = column
  U32{overhang_bits(32n, word)}

def overhang(+column: U32) -> U32:
  U32.and(column, U32.inc(column))

def marked(columns: +List<U32>) -> U32:
  match columns:
    case Nil{}: 0
    case Con{head, tail}: U32.or(overhang(head), marked(tail))

# Physical counts use the existing structural cell count, not Base's SWAR code.
def missing(+mask: U32, column: U32) -> Nat:
  C.column_count(U32.and(mask, U32.not(column)))

def cost(columns: +List<U32>, +mask: U32) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{head, tail}: Nat.add(missing(mask, head), cost(tail, mask))

def value(+board: G.Board) -> Nat:
  cost(C.columns(board), marked(C.columns(board)))

# Independent fixed-column interpretation of the required rows and their gaps.
def required_spec(board: G.Board) -> U32:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  U32.or(overhang_spec(a),U32.or(overhang_spec(b),U32.or(overhang_spec(c),U32.or(overhang_spec(d),
    U32.or(overhang_spec(e),U32.or(overhang_spec(f),U32.or(overhang_spec(g),U32.or(overhang_spec(h),
      U32.or(overhang_spec(i),U32.or(overhang_spec(j),0))))))))))

def deficits(+mask: U32, board: G.Board) -> G.Board:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  G.Board{U32.and(mask,U32.not(a)),U32.and(mask,U32.not(b)),U32.and(mask,U32.not(c)),
    U32.and(mask,U32.not(d)),U32.and(mask,U32.not(e)),U32.and(mask,U32.not(f)),
    U32.and(mask,U32.not(g)),U32.and(mask,U32.not(h)),U32.and(mask,U32.not(i)),U32.and(mask,U32.not(j))}

def value_spec(+board: G.Board) -> Nat:
  C.total(deficits(required_spec(board),board))

# Necessary budget for histories whose terminal potential is at most cap.
def prunable_to(board: G.Board, depth: Nat, cap: Nat) -> Bool:
  Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),value(board))

def prunable(board: G.Board, depth: Nat) -> Bool:
  prunable_to(board,depth,0n)

def cleared_value(cleared: G.Board & Nat) -> Nat:
  (board, count) = cleared
  value(board)

def PlayBound(+before: G.Board, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{after, remaining}, lines}:
      {Nat.is_le(value(before), Nat.add(value(after), 4n)) == True{} : Bool}
