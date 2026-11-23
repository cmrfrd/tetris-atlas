import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Placement.bend as P
import ../Rules/Occupancy.bend as O
import ../Rules/RowSupport.bend as R
import ../Rules/Clearing.bend as ClearingSpec
import ../Rules/State.bend as State
import ./WordEquality.bend as WordEq
import ./Arithmetic.bend as Arithmetic
import ./Algebra.bend as Algebra
import ./Merge.bend as Merge
import ./Rows.bend as Rows
import ./Occupancy.bend as Occupancy
import ./Subset.bend as Subset
import ./Budget.bend as Budget

# One Boolean row, followed by structural induction over all stored rows.
def all_bool(a: Bool,b: Bool,c: Bool,d: Bool,e: Bool,f: Bool,g: Bool,h: Bool,i: Bool,j: Bool) -> Bool:
  Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(a,b),c),d),e),f),g),h),i),j)

def any_bool(s0: Bool,s1: Bool,s2: Bool,s3: Bool,s4: Bool,s5: Bool,s6: Bool,s7: Bool,s8: Bool,s9: Bool) -> Bool:
  Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(s0,s1),s2),s3),s4),s5),s6),s7),s8),s9)

def after_bool(a: Bool,b: Bool,c: Bool,d: Bool,e: Bool,f: Bool,g: Bool,h: Bool,i: Bool,j: Bool,s0: Bool,s1: Bool,s2: Bool,s3: Bool,s4: Bool,s5: Bool,s6: Bool,s7: Bool,s8: Bool,s9: Bool) -> Bool:
  all_bool(Bool.or(a,s0),Bool.or(b,s1),Bool.or(c,s2),Bool.or(d,s3),Bool.or(e,s4),Bool.or(f,s5),Bool.or(g,s6),Bool.or(h,s7),Bool.or(i,s8),Bool.or(j,s9))

def or_false(a: Bool) -> {Bool.or(a,False{}) == a : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def and_false(a: Bool,b: Bool) -> {Bool.and(a,False{}) == Bool.and(b,False{}) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def row_frame(+a: Bool,+b: Bool,+c: Bool,+d: Bool,+e: Bool,+f: Bool,+g: Bool,+h: Bool,+i: Bool,+j: Bool,+s0: Bool,+s1: Bool,+s2: Bool,+s3: Bool,+s4: Bool,+s5: Bool,+s6: Bool,+s7: Bool,+s8: Bool,+s9: Bool) ->
  {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9),Bool.not(any_bool(s0,s1,s2,s3,s4,s5,s6,s7,s8,s9))) == Bool.and(all_bool(a,b,c,d,e,f,g,h,i,j),Bool.not(any_bool(s0,s1,s2,s3,s4,s5,s6,s7,s8,s9))) : Bool}:
  match s0 s1 s2 s3 s4 s5 s6 s7 s8 s9:
    case True{} +s1 +s2 +s3 +s4 +s5 +s6 +s7 +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,True{},s1,s2,s3,s4,s5,s6,s7,s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} True{} +s2 +s3 +s4 +s5 +s6 +s7 +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},True{},s2,s3,s4,s5,s6,s7,s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} True{} +s3 +s4 +s5 +s6 +s7 +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},True{},s3,s4,s5,s6,s7,s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} True{} +s4 +s5 +s6 +s7 +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},True{},s4,s5,s6,s7,s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} False{} True{} +s5 +s6 +s7 +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},True{},s5,s6,s7,s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} False{} False{} True{} +s6 +s7 +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},True{},s6,s7,s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} False{} False{} False{} True{} +s7 +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},True{},s7,s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} False{} False{} False{} False{} True{} +s8 +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},True{},s8,s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} False{} False{} False{} False{} False{} True{} +s9:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},True{},s9),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} True{}:
      and_false(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},True{}),all_bool(a,b,c,d,e,f,g,h,i,j))
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{}:
      %or_false(a) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(_,b,c,d,e,f,g,h,i,j),True{}) : Bool}
      %or_false(b) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),_,c,d,e,f,g,h,i,j),True{}) : Bool}
      %or_false(c) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),_,d,e,f,g,h,i,j),True{}) : Bool}
      %or_false(d) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),Bool.or(c,False{}),_,e,f,g,h,i,j),True{}) : Bool}
      %or_false(e) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),Bool.or(c,False{}),Bool.or(d,False{}),_,f,g,h,i,j),True{}) : Bool}
      %or_false(f) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),Bool.or(c,False{}),Bool.or(d,False{}),Bool.or(e,False{}),_,g,h,i,j),True{}) : Bool}
      %or_false(g) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),Bool.or(c,False{}),Bool.or(d,False{}),Bool.or(e,False{}),Bool.or(f,False{}),_,h,i,j),True{}) : Bool}
      %or_false(h) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),Bool.or(c,False{}),Bool.or(d,False{}),Bool.or(e,False{}),Bool.or(f,False{}),Bool.or(g,False{}),_,i,j),True{}) : Bool}
      %or_false(i) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),Bool.or(c,False{}),Bool.or(d,False{}),Bool.or(e,False{}),Bool.or(f,False{}),Bool.or(g,False{}),Bool.or(h,False{}),_,j),True{}) : Bool}
      %or_false(j) : {Bool.and(after_bool(a,b,c,d,e,f,g,h,i,j,False{},False{},False{},False{},False{},False{},False{},False{},False{},False{}),True{}) == Bool.and(all_bool(Bool.or(a,False{}),Bool.or(b,False{}),Bool.or(c,False{}),Bool.or(d,False{}),Bool.or(e,False{}),Bool.or(f,False{}),Bool.or(g,False{}),Bool.or(h,False{}),Bool.or(i,False{}),_),True{}) : Bool}
      {==}

def all_words(+n: Nat,a: Word(n),b: Word(n),c: Word(n),d: Word(n),e: Word(n),f: Word(n),g: Word(n),h: Word(n),i: Word(n),j: Word(n)) -> Word(n):
  Word.and(n,Word.and(n,Word.and(n,Word.and(n,Word.and(n,Word.and(n,Word.and(n,Word.and(n,Word.and(n,a,b),c),d),e),f),g),h),i),j)

def any_words(+n: Nat,s0: Word(n),s1: Word(n),s2: Word(n),s3: Word(n),s4: Word(n),s5: Word(n),s6: Word(n),s7: Word(n),s8: Word(n),s9: Word(n)) -> Word(n):
  Word.or(n,Word.or(n,Word.or(n,Word.or(n,Word.or(n,Word.or(n,Word.or(n,Word.or(n,Word.or(n,s0,s1),s2),s3),s4),s5),s6),s7),s8),s9)

def after_words(+n: Nat,a: Word(n),b: Word(n),c: Word(n),d: Word(n),e: Word(n),f: Word(n),g: Word(n),h: Word(n),i: Word(n),j: Word(n),s0: Word(n),s1: Word(n),s2: Word(n),s3: Word(n),s4: Word(n),s5: Word(n),s6: Word(n),s7: Word(n),s8: Word(n),s9: Word(n)) -> Word(n):
  all_words(n,Word.or(n,a,s0),Word.or(n,b,s1),Word.or(n,c,s2),Word.or(n,d,s3),Word.or(n,e,s4),Word.or(n,f,s5),Word.or(n,g,s6),Word.or(n,h,s7),Word.or(n,i,s8),Word.or(n,j,s9))

def word_frame(+n: Nat,+a: Word(n),+b: Word(n),+c: Word(n),+d: Word(n),+e: Word(n),+f: Word(n),+g: Word(n),+h: Word(n),+i: Word(n),+j: Word(n),+s0: Word(n),+s1: Word(n),+s2: Word(n),+s3: Word(n),+s4: Word(n),+s5: Word(n),+s6: Word(n),+s7: Word(n),+s8: Word(n),+s9: Word(n)) ->
  {Word.and(n,after_words(n,a,b,c,d,e,f,g,h,i,j,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9),Word.not(n,any_words(n,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9))) == Word.and(n,all_words(n,a,b,c,d,e,f,g,h,i,j),Word.not(n,any_words(n,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9))) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n++p:
      match a b c d e f g h i j s0 s1 s2 s3 s4 s5 s6 s7 s8 s9:
        case WCon{+ah,+at} WCon{+bh,+bt} WCon{+ch,+ct} WCon{+dh,+dt} WCon{+eh,+et} WCon{+fh,+ft} WCon{+gh,+gt} WCon{+hh,+ht} WCon{+ih,+it} WCon{+jh,+jt} WCon{+s0h,+s0t} WCon{+s1h,+s1t} WCon{+s2h,+s2t} WCon{+s3h,+s3t} WCon{+s4h,+s4t} WCon{+s5h,+s5t} WCon{+s6h,+s6t} WCon{+s7h,+s7t} WCon{+s8h,+s8t} WCon{+s9h,+s9t}:
          Equal.trans(Word(1n+p),WCon{Bool.and(after_bool(ah,bh,ch,dh,eh,fh,gh,hh,ih,jh,s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h),Bool.not(any_bool(s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h))),Word.and(p,after_words(p,at,bt,ct,dt,et,ft,gt,ht,it,jt,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t),Word.not(p,any_words(p,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t)))},WCon{Bool.and(after_bool(ah,bh,ch,dh,eh,fh,gh,hh,ih,jh,s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h),Bool.not(any_bool(s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h))),Word.and(p,all_words(p,at,bt,ct,dt,et,ft,gt,ht,it,jt),Word.not(p,any_words(p,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t)))},WCon{Bool.and(all_bool(ah,bh,ch,dh,eh,fh,gh,hh,ih,jh),Bool.not(any_bool(s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h))),Word.and(p,all_words(p,at,bt,ct,dt,et,ft,gt,ht,it,jt),Word.not(p,any_words(p,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t)))},
            WordEq.cons(p,Bool.and(after_bool(ah,bh,ch,dh,eh,fh,gh,hh,ih,jh,s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h),Bool.not(any_bool(s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h))),Word.and(p,after_words(p,at,bt,ct,dt,et,ft,gt,ht,it,jt,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t),Word.not(p,any_words(p,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t))),Word.and(p,all_words(p,at,bt,ct,dt,et,ft,gt,ht,it,jt),Word.not(p,any_words(p,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t))),word_frame(p,at,bt,ct,dt,et,ft,gt,ht,it,jt,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t)),
            Equal.cong(Bool,Word(1n+p),value => WCon{value,Word.and(p,all_words(p,at,bt,ct,dt,et,ft,gt,ht,it,jt),Word.not(p,any_words(p,s0t,s1t,s2t,s3t,s4t,s5t,s6t,s7t,s8t,s9t)))},Bool.and(after_bool(ah,bh,ch,dh,eh,fh,gh,hh,ih,jh,s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h),Bool.not(any_bool(s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h))),Bool.and(all_bool(ah,bh,ch,dh,eh,fh,gh,hh,ih,jh),Bool.not(any_bool(s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h))),row_frame(ah,bh,ch,dh,eh,fh,gh,hh,ih,jh,s0h,s1h,s2h,s3h,s4h,s5h,s6h,s7h,s8h,s9h)))

def overlay_frame(+board: G.Board,+sprite: G.Board) ->
  {U32.and(G.full_rows(P.or_board(board,sprite)),U32.not(O.rows(sprite))) ==
    U32.and(G.full_rows(board),U32.not(O.rows(sprite))) : U32}:
  match board sprite:
    case G.Board{U32{+a},U32{+b},U32{+c},U32{+d},U32{+e},U32{+f},U32{+g},U32{+h},U32{+i},U32{+j}} G.Board{U32{+s0},U32{+s1},U32{+s2},U32{+s3},U32{+s4},U32{+s5},U32{+s6},U32{+s7},U32{+s8},U32{+s9}}:
      WordEq.u32(Word.and(32n,after_words(32n,a,b,c,d,e,f,g,h,i,j,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9),Word.not(32n,any_words(32n,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9))),Word.and(32n,all_words(32n,a,b,c,d,e,f,g,h,i,j),Word.not(32n,any_words(32n,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9))),word_frame(32n,a,b,c,d,e,f,g,h,i,j,s0,s1,s2,s3,s4,s5,s6,s7,s8,s9))

def merge_frame(+board: G.Board,+shape: G.Shape,+column: Nat) ->
  {U32.and(G.full_rows(G.merge(board,shape,column)),U32.not(O.rows(R.sprite(board,shape,column)))) ==
    U32.and(G.full_rows(board),U32.not(O.rows(R.sprite(board,shape,column)))) : U32}:
  +sprite = R.sprite(board,shape,column)
  +mask = U32.not(O.rows(sprite))
  Equal.trans(U32,U32.and(G.full_rows(G.merge(board,shape,column)),mask),
    U32.and(G.full_rows(P.or_board(board,sprite)),mask),U32.and(G.full_rows(board),mask),
    Equal.cong(G.Board,U32,value => U32.and(G.full_rows(value),mask),
      G.merge(board,shape,column),P.or_board(board,sprite),Merge.actual(board,shape,column)),
    overlay_frame(board,sprite))

def supported(+board: G.Board,+shape: G.Shape,+column: Nat,
  normalized: {G.full_rows(board) == 0 : U32}) ->
  {U32.and(G.full_rows(G.merge(board,shape,column)),U32.not(O.rows(R.sprite(board,shape,column)))) == 0 : U32}:
  +mask = U32.not(O.rows(R.sprite(board,shape,column)))
  Equal.trans(U32,U32.and(G.full_rows(G.merge(board,shape,column)),mask),U32.and(G.full_rows(board),mask),0,
    merge_frame(board,shape,column),
    Equal.trans(U32,U32.and(G.full_rows(board),mask),U32.and(0,mask),0,
      Equal.cong(U32,U32,value => U32.and(value,mask),G.full_rows(board),0,normalized),Algebra.u32_and_zero(mask)))

# Pointwise inclusion works at every Nat row, including out-of-width rows.
# It never assumes that observation commutes with bitwise complement there.
def included_at(+n: Nat,+left: Word(n),+right: Word(n),+row: Nat,
  included: {Word.and(n,left,Word.not(n,right)) == Word.zero(n) : Word(n)},
  full: {C.bit(n,left,row) == True{} : Bool}) ->
  {C.bit(n,right,row) == True{} : Bool}:
  match n:
    case 0n:
      Empty.absurd({C.bit(0n,right,row) == True{} : Bool},Arithmetic.false_true(full))
    case 1n++p:
      match left right row:
        case WCon{False{},at} WCon{bh,bt} 0n:
          Empty.absurd({bh == True{} : Bool},Arithmetic.false_true(full))
        case WCon{True{},at} WCon{True{},bt} 0n: {==}
        case WCon{True{},+at} WCon{False{},+bt} 0n:
          Empty.absurd({False{} == True{} : Bool},Arithmetic.false_true(Equal.sym(Bool,True{},False{},
            Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
              Word.and(1n+p,WCon{True{},at},Word.not(1n+p,WCon{False{},bt})),Word.zero(1n+p),included))))
        case WCon{ah,+at} WCon{bh,+bt} 1n++r:
          included_at(p,at,bt,r,
            Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,WCon{ah,at},Word.not(1n+p,WCon{bh,bt})),Word.zero(1n+p),included),full)

def cell_included(+left: U32,+right: U32,+row: Nat,
  included: {U32.and(left,U32.not(right)) == 0 : U32},
  full: {C.cell(left,row) == True{} : Bool}) ->
  {C.cell(right,row) == True{} : Bool}:
  match left right:
    case U32{+a} U32{+b}:
      included_at(32n,a,b,row,Equal.cong(U32,Word(32n),value => Subset.bits(value),
        U32.and(U32{a},U32.not(U32{b})),0,included),full)

def touched(+board: G.Board,+shape: G.Shape,+column: Nat,+row: Nat,
  normalized: {G.full_rows(board) == 0 : U32},
  full: {C.full_at(G.merge(board,shape,column),row) == True{} : Bool}) ->
  {O.at(R.sprite(board,shape,column),row) == True{} : Bool}:
  +merged = G.merge(board,shape,column)
  +sprite = R.sprite(board,shape,column)
  Equal.trans(Bool,O.at(sprite,row),C.cell(O.rows(sprite),row),True{},
    Equal.sym(Bool,C.cell(O.rows(sprite),row),O.at(sprite,row),Occupancy.exact(sprite,row)),
    cell_included(G.full_rows(merged),O.rows(sprite),row,supported(board,shape,column,normalized),
      Equal.trans(Bool,C.cell(G.full_rows(merged),row),C.full_at(merged,row),True{},Rows.exact(merged,row),full)))

def clear_lift(+original: G.Board,+sprite: G.Board,cleared: G.Board & Nat,
  exact: ClearingSpec.Complete(original,G.full_rows(original),0n,cleared),
  bound: {Nat.is_le(C.column_count(G.full_rows(original)),C.column_count(O.rows(sprite))) == True{} : Bool}) ->
  {Nat.is_le(State.lines(cleared),C.column_count(O.rows(sprite))) == True{} : Bool}:
  match cleared:
    case (child,+count):
      match exact:
        case (normal,filtered,counted,cells):
          %Equal.sym(Nat,count,C.column_count(G.full_rows(original)),counted) : {Nat.is_le(_,C.column_count(O.rows(sprite))) == True{} : Bool}
          bound

def clear_bound(+board: G.Board,+shape: G.Shape,+column: Nat,
  +normalized: {G.full_rows(board) == 0 : U32}) ->
  {Nat.is_le(State.lines(G.clear(4n,G.full_rows(G.merge(board,shape,column)),G.merge(board,shape,column),0n,
    U32.is_zero(G.full_rows(G.merge(board,shape,column))))),C.column_count(O.rows(R.sprite(board,shape,column)))) == True{} : Bool}:
  clear_lift(G.merge(board,shape,column),R.sprite(board,shape,column),
    G.clear(4n,G.full_rows(G.merge(board,shape,column)),G.merge(board,shape,column),0n,U32.is_zero(G.full_rows(G.merge(board,shape,column)))),
    Budget.clear_exact(board,shape,column,normalized),
    Subset.u32_count(G.full_rows(G.merge(board,shape,column)),O.rows(R.sprite(board,shape,column)),supported(board,shape,column,normalized)))
