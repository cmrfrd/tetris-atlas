import Base
import ../Tetris/Game.bend as G
import ../Tetris/Frame.bend as F
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./Count.bend as Count
import ./FullClear.bend as Clear
import ./Frame.bend as Frame
import ./Limits.bend as Limits
import ./Height.bend as Height
import ./Addition.bend as Add
import ./Collision.bend as Collision
import ./Merge.bend as Merge

# 1. Column populations under the standard move
#
# A successful move adds the landed sprite to each physical column.
# All cleared lines subtract the same population from every column, so
# any difference between two column populations tracks deposited cells alone.

def load(+b: G.Board, k: Nat) -> Nat:
  C.column_count(F.col(b,k))

def select_bit(+board: G.Board, +row: Nat, +k: Nat, inside: {Nat.is_lt(k,10n) == True{} : Bool},
  bits: Count.FullBits(board,row)) -> {C.cell(F.col(board,k),row) == True{} : Bool}:
  match board k:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 0n:
      (proof,_,_,_,_,_,_,_,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 1n:
      (_,proof,_,_,_,_,_,_,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 2n:
      (_,_,proof,_,_,_,_,_,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 3n:
      (_,_,_,proof,_,_,_,_,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 4n:
      (_,_,_,_,proof,_,_,_,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 5n:
      (_,_,_,_,_,proof,_,_,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 6n:
      (_,_,_,_,_,_,proof,_,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 7n:
      (_,_,_,_,_,_,_,proof,_,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 8n:
      (_,_,_,_,_,_,_,_,proof,_) = bits
      proof
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} 9n:
      (_,_,_,_,_,_,_,_,_,proof) = bits
      proof
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n: Empty.absurd({C.cell(0,row) == True{} : Bool},A.false_true(inside))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 11n+n: Empty.absurd({C.cell(0,row) == True{} : Bool},A.false_true(inside))

def occupied(+board: G.Board, +row: Nat, +k: Nat, inside: {Nat.is_lt(k,10n) == True{} : Bool},
  full: {C.full_at(board,row) == True{} : Bool}) -> {C.cell(F.col(board,k),row) == True{} : Bool}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      select_bit(G.Board{a,b,c,d,e,f,g,h,i,j},row,k,inside,Count.all_true(C.cell(a,row),C.cell(b,row),C.cell(c,row),
        C.cell(d,row),C.cell(e,row),C.cell(f,row),C.cell(g,row),C.cell(h,row),C.cell(i,row),C.cell(j,row),full))

def collapse_load(+board: G.Board, +row: Nat, +k: Nat, inside: {Nat.is_lt(k,10n) == True{} : Bool},
  full: {C.full_at(board,row) == True{} : Bool}) ->
  {1n+load(G.collapse(board,U32.sub(U32.shln(1,row),1)),k) == load(board,k) : Nat}:
  +keep = U32.sub(U32.shln(1,row),1)
  %Equal.sym(U32,F.col(G.collapse(board,keep),k),G.collapse_col(F.col(board,k),keep),Frame.collapse_cols(board,keep,k)) :
    {1n+C.column_count(_) == load(board,k) : Nat}
  Count.column_full_succ(F.col(board,k),row,occupied(board,row,k,inside,full))

def clear_total(+k: Nat, result: G.Board & Nat) -> Nat:
  (b,n) = result
  Nat.add(n,load(b,k))

# This invariant even covers exhausted clearing fuel. Only rows actually
# removed contribute to the counter, so no normalization hypothesis is needed.
def clear_column(+fuel: Nat, +board: G.Board, +mask: U32, +offset: Nat, +done: Bool, +k: Nat,
  +inside: {Nat.is_lt(k,10n) == True{} : Bool}, +sync: {G.full_rows(board) == mask : U32},
  tested: {U32.is_zero(mask) == done : Bool}) ->
  {clear_total(k,G.clear(fuel,mask,board,offset,done)) == Nat.add(offset,load(board,k)) : Nat}:
  match fuel done:
    case 0n _: {==}
    case 1n+n True{}: {==}
    case 1n++n False{}:
      +keep = U32.sub(U32.shln(1,U32.ctz(mask)),1)
      +next = G.collapse_col(mask,keep)
      +after = G.collapse(board,keep)
      +local = collapse_load(board,U32.ctz(mask),k,inside,Clear.chosen_full(board,mask,tested,sync))
      Equal.trans(Nat,clear_total(k,G.clear(n,next,after,1n+offset,U32.is_zero(next))),
        1n+Nat.add(offset,load(after,k)),Nat.add(offset,load(board,k)),
        clear_column(n,after,next,1n+offset,U32.is_zero(next),k,inside,Clear.next_sync(board,mask,sync),{==}),
        Equal.trans(Nat,1n+Nat.add(offset,load(after,k)),Nat.add(offset,1n+load(after,k)),Nat.add(offset,load(board,k)),
          Equal.sym(Nat,Nat.add(offset,1n+load(after,k)),1n+Nat.add(offset,load(after,k)),A.add_succ(offset,load(after,k))),
          Equal.cong(Nat,Nat,z => Nat.add(offset,z),1n+load(after,k),load(board,k),local)))

def union_load(+left: G.Board, +right: G.Board, +k: Nat, disjoint: P.BoardDisjoint(left,right)) ->
  {load(P.or_board(left,right),k) == Nat.add(load(left,k),load(right,k)) : Nat}:
  match left right k:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 0n:
      (proof,_,_,_,_,_,_,_,_,_) = disjoint
      Add.column(a,p,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 1n:
      (_,proof,_,_,_,_,_,_,_,_) = disjoint
      Add.column(b,q,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 2n:
      (_,_,proof,_,_,_,_,_,_,_) = disjoint
      Add.column(c,r,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 3n:
      (_,_,_,proof,_,_,_,_,_,_) = disjoint
      Add.column(d,s,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 4n:
      (_,_,_,_,proof,_,_,_,_,_) = disjoint
      Add.column(e,t,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 5n:
      (_,_,_,_,_,proof,_,_,_,_) = disjoint
      Add.column(f,u,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 6n:
      (_,_,_,_,_,_,proof,_,_,_) = disjoint
      Add.column(g,v,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 7n:
      (_,_,_,_,_,_,_,proof,_,_) = disjoint
      Add.column(h,w,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 8n:
      (_,_,_,_,_,_,_,_,proof,_) = disjoint
      Add.column(i,x,proof)
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y} 9n:
      (_,_,_,_,_,_,_,_,_,proof) = disjoint
      Add.column(j,y,proof)
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 10n+n: {==}

def merged_load(+b: G.Board, +piece: G.Piece, +r: G.Rotation, +col: Nat, +k: Nat, live: {G.is_lost(b) == False{} : Bool}) ->
  {load(G.merge(b,G.shape(piece,r),col),k) == Nat.add(load(b,k),load(P.sprite(b,G.shape(piece,r),col),k)) : Nat}:
  +shape = G.shape(piece,r)
  +sprite = P.sprite(b,shape,col)
  Equal.trans(Nat,load(G.merge(b,shape,col),k),load(P.or_board(b,sprite),k),Nat.add(load(b,k),load(sprite,k)),
    Equal.cong(G.Board,Nat,x => load(x,k),G.merge(b,shape,col),P.or_board(b,sprite),Merge.actual(b,shape,col)),
    union_load(b,sprite,k,Collision.actual(b,piece,r,col,live)))

def ledger(+k: Nat, +total: Nat, out: G.Outcome) -> Data:
  match out:
    case G.Played{G.State{b,m},lines}: {Nat.add(lines,load(b,k)) == total : Nat}
    case _: Unit

def finish_ledger(+k: Nat, +total: Nat, +b: G.Board, +m: U32, +lines: Nat, lost: Bool,
  accounting: {Nat.add(lines,load(b,k)) == total : Nat}) ->
  ledger(k,total,G.finish_if(b,m,lines,lost)):
  match lost:
    case True{}: Unit{}
    case False{}: accounting

def cleared_ledger(+k: Nat, +total: Nat, +m: U32, out: G.Board & Nat, accounting: {clear_total(k,out) == total : Nat}) ->
  ledger(k,total,G.finish(m,out)):
  match out:
    case (+b,+lines): finish_ledger(k,total,b,m,lines,G.is_lost(b),accounting)

def fitted(+b: G.Board, +m: U32, +shape: G.Shape, +col: Nat, +k: Nat, +total: Nat, ok: Bool,
  inside: {Nat.is_lt(k,10n) == True{} : Bool}, merged: {load(G.merge(b,shape,col),k) == total : Nat}) ->
  ledger(k,total,G.play_if(b,m,shape,col,ok)):
  match ok:
    case False{}: Unit{}
    case True{}:
      +before = G.merge(b,shape,col)
      +mask = G.full_rows(before)
      out = G.clear(4n,mask,before,0n,U32.is_zero(mask))
      cleared_ledger(k,total,m,out,Equal.trans(Nat,clear_total(k,out),load(before,k),total,
        clear_column(4n,before,mask,0n,U32.is_zero(mask),k,inside,{==},{==}),merged))

def shaped(+b: G.Board, +m: U32, +shape: G.Shape, +col: Nat, +k: Nat, +total: Nat,
  inside: {Nat.is_lt(k,10n) == True{} : Bool}, merged: {load(G.merge(b,shape,col),k) == total : Nat}) ->
  ledger(k,total,G.play_shape(b,m,shape,col)):
  match shape:
    case G.Shape{a,b0,c,d,+width}:
      fitted(b,m,G.Shape{a,b0,c,d,width},col,k,total,Nat.is_le(col,Nat.sub(10n,width)),inside,merged)

# Guarantees: each played move from a live board adds exactly the sprite's
# population in physical column k and subtracts the reported line count.
law first_loss_column_load:
  for +b: G.Board
  for +m: U32
  for +piece: G.Piece
  for +r: G.Rotation
  for +col: Nat
  for +k: Nat
  for inside: {Nat.is_lt(k,10n) == True{} : Bool}
  for live: {G.is_lost(b) == False{} : Bool}
  ledger(k,Nat.add(load(b,k),load(P.sprite(b,G.shape(piece,r),col),k)),G.play(G.Turn{b,m,piece},r,col))
def first_loss_column_load(b,m,piece,r,col,k,inside,live):
  shaped(b,m,G.shape(piece,r),col,k,Nat.add(load(b,k),load(P.sprite(b,G.shape(piece,r),col),k)),
    inside,merged_load(b,piece,r,col,k,live))

# 2. Capacity of an individual column of a surviving board
def tail_height(h: Nat) -> {Nat.is_le(h,C.height_cons(False{},h)) == True{} : Bool}:
  match h:
    case 0n: {==}
    case 1n++n: A.le_step(1n+n,1n+n,A.le_refl(1n+n))

def head_height(h: Nat) -> {1n+h == C.height_cons(True{},h) : Nat}:
  match h:
    case 0n: {==}
    case 1n+n: {==}

def count_height(+width: Nat, +word: Word(width)) ->
  {Nat.is_le(C.count(width,word),C.height(width,word)) == True{} : Bool}:
  match width word:
    case 0n WNil{}: {==}
    case 1n++n WCon{False{},+w}:
      A.le_trans(C.count(n,w),C.height(n,w),C.height_cons(False{},C.height(n,w)),count_height(n,w),tail_height(C.height(n,w)))
    case 1n++n WCon{True{},+w}:
      %head_height(C.height(n,w)) : {Nat.is_le(1n+C.count(n,w),_) == True{} : Bool}
      count_height(n,w)

def capacity_word(+column: U32, h: {Nat.is_le(G.height(column),20n) == True{} : Bool}) ->
  {Nat.is_le(C.column_count(column),20n) == True{} : Bool}:
  match column:
    case U32{+w}:
      A.le_trans(C.count(32n,w),C.height(32n,w),20n,count_height(32n,w),
        A.le_left(G.height(U32{w}),C.height(32n,w),20n,Height.exact(U32{w}),h))

def capacity_at(+k: Nat, +b: G.Board, heights: P.Heights(b)) ->
  {Nat.is_le(load(b,k),20n) == True{} : Bool}:
  match k b:
    case 0n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (bound,_,_,_,_,_,_,_,_,_) = heights
      capacity_word(a,bound)
    case 1n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,bound,_,_,_,_,_,_,_,_) = heights
      capacity_word(b,bound)
    case 2n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,bound,_,_,_,_,_,_,_) = heights
      capacity_word(c,bound)
    case 3n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,_,bound,_,_,_,_,_,_) = heights
      capacity_word(d,bound)
    case 4n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,_,_,bound,_,_,_,_,_) = heights
      capacity_word(e,bound)
    case 5n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,_,_,_,bound,_,_,_,_) = heights
      capacity_word(f,bound)
    case 6n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,_,_,_,_,bound,_,_,_) = heights
      capacity_word(g,bound)
    case 7n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,_,_,_,_,_,bound,_,_) = heights
      capacity_word(h,bound)
    case 8n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,_,_,_,_,_,_,bound,_) = heights
      capacity_word(i,bound)
    case 9n G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      (_,_,_,_,_,_,_,_,_,bound) = heights
      capacity_word(j,bound)
    case 10n+n G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

# Guarantees: every column of a live standard board contains at most twenty
# cells, including columns with holes beneath the highest block.
law first_loss_column_capacity:
  for +b: G.Board
  for +k: Nat
  for live: {G.is_lost(b) == False{} : Bool}
  {Nat.is_le(load(b,k),20n) == True{} : Bool}
def first_loss_column_capacity(b,k,live):
  capacity_at(k,b,Limits.of_board(b,live))
