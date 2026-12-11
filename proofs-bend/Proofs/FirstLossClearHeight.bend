import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Collapse.bend as Collapse
import ./Height.bend as Height

# Deleting row r strictly below the top occupied cell moves that top down one
# place. There is no condition on gaps between the deleted row and the top.
def tail_bound(+head: Bool, +h: Nat, +r: Nat, bound: {Nat.is_le(3n+r,C.height_cons(head,h)) == True{} : Bool}) ->
  {Nat.is_le(2n+r,h) == True{} : Bool}:
  match head h:
    case False{} 0n: bound
    case True{} 0n: bound
    case _ 1n+k: bound

def lift(+head: Bool, +before: Nat, +after: Nat, +r: Nat,
  bound: {Nat.is_le(2n+r,before) == True{} : Bool}, +eq: {1n+after == before : Nat}) ->
  {1n+C.height_cons(head,after) == C.height_cons(head,before) : Nat}:
  match after:
    case 0n:
      %eq : {1n+C.height_cons(head,0n) == C.height_cons(head,_) : Nat}
      Empty.absurd({1n+C.height_cons(head,0n) == C.height_cons(head,1n) : Nat},
        A.false_true(A.le_right(2n+r,before,1n,Equal.sym(Nat,1n,before,eq),bound)))
    case 1n++k:
      %eq : {1n+C.height_cons(head,1n+k) == C.height_cons(head,_) : Nat}
      {==}

def base(+head: Bool, +h: Nat, bound: {Nat.is_le(2n,C.height_cons(head,h)) == True{} : Bool}) ->
  {1n+h == C.height_cons(head,h) : Nat}:
  match head h:
    case False{} 0n: Empty.absurd({1n == 0n : Nat},A.false_true(bound))
    case True{} 0n: {==}
    case _ 1n+k: {==}

def below(+n: Nat, +word: Word(n), +r: Nat, bound: {Nat.is_le(2n+r,C.height(n,word)) == True{} : Bool}) ->
  {1n+C.height(n,C.erase(n,word,r)) == C.height(n,word) : Nat}:
  match n word r:
    case 0n WNil{} +r: Empty.absurd({1n == 0n : Nat},A.false_true(bound))
    case 1n++k WCon{+head,+rest} 0n:
      %Equal.sym(Nat,C.height(1n+k,Word.shr.pad(k,rest)),C.height(k,rest),Height.padded_height(k,rest)) :
        {1n+_ == C.height_cons(head,C.height(k,rest)) : Nat}
      base(head,C.height(k,rest),bound)
    case 1n++k WCon{+head,+rest} 1n++row:
      +inner = C.height(k,rest)
      +bound2 = tail_bound(head,inner,row,bound)
      lift(head,inner,C.height(k,C.erase(k,rest,row)),row,bound2,below(k,rest,row,bound2))

# Guarantees: the engine's actual collapse drops a column's height by exactly
# one when its highest occupied cell lies strictly above the removed row.
law skyline_buried_clear:
  for +column: U32
  for +r: Nat
  for bound: {Nat.is_le(2n+r,G.height(column)) == True{} : Bool}
  {1n+G.height(G.collapse_col(column,U32.sub(U32.shln(1,r),1))) == G.height(column) : Nat}
def skyline_buried_clear(column,r,bound):
  match column:
    case U32{+w}:
      +c = {U32{w} : U32}
      +a = G.collapse_col(c,U32.sub(U32.shln(1,r),1))
      +b = C.erase_column(c,r)
      %Equal.sym(U32,a,b,Collapse.column_exact(c,r)) : {1n+G.height(_) == G.height(c) : Nat}
      %Equal.sym(Nat,G.height(b),C.column_height(b),Height.exact(b)) : {1n+_ == G.height(c) : Nat}
      %Equal.sym(Nat,G.height(c),C.column_height(c),Height.exact(c)) : {1n+C.column_height(b) == _ : Nat}
      below(32n,w,r,A.le_right(2n+r,G.height(c),C.column_height(c),Height.exact(c),bound))
