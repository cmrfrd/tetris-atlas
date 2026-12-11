import Base
import ../Tetris/Game.bend as G
import ../Tetris/Frame.bend as F
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Height.bend as Height
import ./Collapse.bend as Collapse
import ./Frame.bend as Frame
import ./FullClear.bend as Clear
import ./FirstLossColumnLoad.bend as Load
import ./PotentialCount.bend as Order

# A full row hits every column. Removing a buried cell translates the top
# down one row. If the removed cell is the top, a gap beneath it can
# lower the column farther. The following inequality covers both cases.
def under_cons(+head: Bool,+smaller: Nat,+larger: Nat,
  bound: {Nat.is_le(1n+smaller,larger) == True{} : Bool}) ->
  {Nat.is_le(1n+C.height_cons(head,smaller),C.height_cons(head,larger)) == True{} : Bool}:
  match head smaller larger:
    case False{} 0n 0n: bound
    case True{} 0n 0n: bound
    case False{} 0n 1n+k: A.zero_le(1n+k)
    case True{} 0n 1n+k: bound
    case bit 1n+k 0n: Empty.absurd({Nat.is_le(3n+k,C.height_cons(bit,0n)) == True{} : Bool},A.false_true(bound))
    case bit 1n+k 1n+j: bound

def at_floor(+head: Bool,+h: Nat, occupied: {head == True{} : Bool}) ->
  {Nat.is_le(1n+h,C.height_cons(head,h)) == True{} : Bool}:
  match head h:
    case False{} 0n: occupied
    case True{} 0n: {==}
    case _ 1n+k: A.le_refl(2n+k)

def erase_bound(+n: Nat,+w: Word(n),+r: Nat,yes: {C.bit(n,w,r) == True{} : Bool}) ->
  {Nat.is_le(1n+C.height(n,C.erase(n,w,r)),C.height(n,w)) == True{} : Bool}:
  match n w r:
    case 0n WNil{} _: yes
    case 1n++k WCon{+h,+t} 0n:
      %Equal.sym(Nat,C.height(1n+k,Word.shr.pad(k,t)),C.height(k,t),Height.padded_height(k,t)) :
        {Nat.is_le(1n+_,C.height_cons(h,C.height(k,t))) == True{} : Bool}
      at_floor(h,C.height(k,t),yes)
    case 1n++k WCon{+h,+t} 1n++j:
      under_cons(h,C.height(k,C.erase(k,t,j)),C.height(k,t),erase_bound(k,t,j,yes))

def column(+cell: U32,+r: Nat,yes: {C.cell(cell,r) == True{} : Bool}) ->
  {Nat.is_le(1n+G.height(G.collapse_col(cell,U32.sub(U32.shln(1,r),1))),G.height(cell)) == True{} : Bool}:
  match cell:
    case U32{+w}:
      +old = {U32{w} : U32}
      +a = G.collapse_col(old,U32.sub(U32.shln(1,r),1))
      +b = C.erase_column(old,r)
      %Equal.sym(U32,a,b,Collapse.column_exact(old,r)) : {Nat.is_le(1n+G.height(_),G.height(old)) == True{} : Bool}
      %Equal.sym(Nat,G.height(b),C.column_height(b),Height.exact(b)) : {Nat.is_le(1n+_,G.height(old)) == True{} : Bool}
      %Equal.sym(Nat,G.height(old),C.column_height(old),Height.exact(old)) : {Nat.is_le(1n+C.column_height(b),_) == True{} : Bool}
      erase_bound(32n,w,r,yes)

def level(+b: G.Board,+k: Nat) -> Nat:
  G.height(F.col(b,k))

def collapse_bound(+b: G.Board,+r: Nat,+k: Nat, inside: {Nat.is_lt(k,10n) == True{} : Bool},
  full: {C.full_at(b,r) == True{} : Bool}) ->
  {Nat.is_le(1n+level(G.collapse(b,U32.sub(U32.shln(1,r),1)),k),level(b,k)) == True{} : Bool}:
  +keep = U32.sub(U32.shln(1,r),1)
  %Equal.sym(U32,F.col(G.collapse(b,keep),k),G.collapse_col(F.col(b,k),keep),Frame.collapse_cols(b,keep,k)) :
    {Nat.is_le(1n+G.height(_),level(b,k)) == True{} : Bool}
  column(F.col(b,k),r,Load.occupied(b,r,k,inside,full))

def charged(+k: Nat, result: G.Board & Nat) -> Nat:
  (b,n) = result
  Nat.add(n,level(b,k))

def all_clears(+fuel: Nat,+b: G.Board,+mask: U32,+offset: Nat,+done: Bool,+k: Nat,
  +inside: {Nat.is_lt(k,10n) == True{} : Bool}, +sync: {G.full_rows(b) == mask : U32},
  tested: {U32.is_zero(mask) == done : Bool}) ->
  {Nat.is_le(charged(k,G.clear(fuel,mask,b,offset,done)),Nat.add(offset,level(b,k))) == True{} : Bool}:
  match fuel done:
    case 0n _: A.le_refl(Nat.add(offset,level(b,k)))
    case 1n+n True{}: A.le_refl(Nat.add(offset,level(b,k)))
    case 1n++n False{}:
      +r = U32.ctz(mask)
      +keep = U32.sub(U32.shln(1,r),1)
      +next = G.collapse_col(mask,keep)
      +after = G.collapse(b,keep)
      later = G.clear(n,next,after,1n+offset,U32.is_zero(next))
      +bound = collapse_bound(b,r,k,inside,Clear.chosen_full(b,mask,tested,sync))
      A.le_trans(charged(k,later),Nat.add(1n+offset,level(after,k)),Nat.add(offset,level(b,k)),
        all_clears(n,after,next,1n+offset,U32.is_zero(next),k,inside,Clear.next_sync(b,mask,sync),{==}),
        A.le_left(Nat.add(offset,1n+level(after,k)),Nat.add(1n+offset,level(after,k)),Nat.add(offset,level(b,k)),
          A.add_succ(offset,level(after,k)),Order.add_left(offset,1n+level(after,k),level(b,k),bound)))

# Guarantees: on every physical column, final height plus lines removed
# is at most the pre-clear height, including columns with buried holes.
law first_loss_clear_profile:
  for +b: G.Board
  for +k: Nat
  for inside: {Nat.is_lt(k,10n) == True{} : Bool}
  {Nat.is_le(charged(k,G.clear(4n,G.full_rows(b),b,0n,U32.is_zero(G.full_rows(b)))),level(b,k)) == True{} : Bool}
def first_loss_clear_profile(b,k,inside):
  all_clears(4n,b,G.full_rows(b),0n,U32.is_zero(G.full_rows(b)),k,inside,{==},{==})
