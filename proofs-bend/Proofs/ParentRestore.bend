import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ../Tetris/Occupancy.bend as O
import ../Tetris/RowSupport.bend as Support
import ../Tetris/RowRestore.bend as Rows
import ../Tetris/ParentRestore.bend as R
import ../Tetris/State.bend as State
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Subset.bend as Subset
import ./WordEquality.bend as WordEq
import ./Merge.bend as Merge
import ./Collision.bend as Collision
import ./Budget.bend as Budget
import ./RowRestore.bend as RowRestore

# Deleting a known disjoint operand reverses OR, including every overflow bit.
def word(+n: Nat,+left: Word(n),+right: Word(n),
  disjoint: {Word.and(n,left,right) == Word.zero(n) : Word(n)}) ->
  {Word.and(n,Word.or(n,left,right),Word.not(n,right)) == left : Word(n)}:
  match n:
    case 0n:
      match left:
        case WNil{}: {==}
    case 1n++p:
      match left right:
        case WCon{False{},+at} WCon{False{},+bt}:
          WordEq.cons(p,False{},Word.and(p,Word.or(p,at,bt),Word.not(p,bt)),at,
            word(p,at,bt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,WCon{False{},at},WCon{False{},bt}),Word.zero(1n+p),disjoint)))
        case WCon{False{},+at} WCon{True{},+bt}:
          WordEq.cons(p,False{},Word.and(p,Word.or(p,at,bt),Word.not(p,bt)),at,
            word(p,at,bt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,WCon{False{},at},WCon{True{},bt}),Word.zero(1n+p),disjoint)))
        case WCon{True{},+at} WCon{False{},+bt}:
          WordEq.cons(p,True{},Word.and(p,Word.or(p,at,bt),Word.not(p,bt)),at,
            word(p,at,bt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,WCon{True{},at},WCon{False{},bt}),Word.zero(1n+p),disjoint)))
        case WCon{True{},+at} WCon{True{},+bt}:
          Empty.absurd({Word.and(1n+p,Word.or(1n+p,WCon{True{},at},WCon{True{},bt}),Word.not(1n+p,WCon{True{},bt})) == WCon{True{},at} : Word(1n+p)},
            A.false_true(Equal.sym(Bool,True{},False{},Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
              Word.and(1n+p,WCon{True{},at},WCon{True{},bt}),Word.zero(1n+p),disjoint))))

def column(+left: U32,+right: U32,disjoint: {U32.and(left,right) == 0 : U32}) ->
  {U32.and(U32.or(left,right),U32.not(right)) == left : U32}:
  match left right:
    case U32{+a} U32{+b}:
      WordEq.u32(Word.and(32n,Word.or(32n,a,b),Word.not(32n,b)),a,
        word(32n,a,b,Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{a},U32{b}),0,disjoint)))

def overlay(+board: G.Board,+sprite: G.Board,disjoint: P.BoardDisjoint(board,sprite)) ->
  {R.erase(P.or_board(board,sprite),sprite) == board : G.Board}:
  match board sprite:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y}:
      (d0,d1,d2,d3,d4,d5,d6,d7,d8,d9) = disjoint
      %Equal.sym(U32,U32.and(U32.or(a,p),U32.not(p)),a,column(a,p,d0)) :
        {G.Board{_,U32.and(U32.or(b,q),U32.not(q)),U32.and(U32.or(c,r),U32.not(r)),U32.and(U32.or(d,s),U32.not(s)),U32.and(U32.or(e,t),U32.not(t)),U32.and(U32.or(f,u),U32.not(u)),U32.and(U32.or(g,v),U32.not(v)),U32.and(U32.or(h,w),U32.not(w)),U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(b,q),U32.not(q)),b,column(b,q,d1)) :
        {G.Board{a,_,U32.and(U32.or(c,r),U32.not(r)),U32.and(U32.or(d,s),U32.not(s)),U32.and(U32.or(e,t),U32.not(t)),U32.and(U32.or(f,u),U32.not(u)),U32.and(U32.or(g,v),U32.not(v)),U32.and(U32.or(h,w),U32.not(w)),U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(c,r),U32.not(r)),c,column(c,r,d2)) :
        {G.Board{a,b,_,U32.and(U32.or(d,s),U32.not(s)),U32.and(U32.or(e,t),U32.not(t)),U32.and(U32.or(f,u),U32.not(u)),U32.and(U32.or(g,v),U32.not(v)),U32.and(U32.or(h,w),U32.not(w)),U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(d,s),U32.not(s)),d,column(d,s,d3)) :
        {G.Board{a,b,c,_,U32.and(U32.or(e,t),U32.not(t)),U32.and(U32.or(f,u),U32.not(u)),U32.and(U32.or(g,v),U32.not(v)),U32.and(U32.or(h,w),U32.not(w)),U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(e,t),U32.not(t)),e,column(e,t,d4)) :
        {G.Board{a,b,c,d,_,U32.and(U32.or(f,u),U32.not(u)),U32.and(U32.or(g,v),U32.not(v)),U32.and(U32.or(h,w),U32.not(w)),U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(f,u),U32.not(u)),f,column(f,u,d5)) :
        {G.Board{a,b,c,d,e,_,U32.and(U32.or(g,v),U32.not(v)),U32.and(U32.or(h,w),U32.not(w)),U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(g,v),U32.not(v)),g,column(g,v,d6)) :
        {G.Board{a,b,c,d,e,f,_,U32.and(U32.or(h,w),U32.not(w)),U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(h,w),U32.not(w)),h,column(h,w,d7)) :
        {G.Board{a,b,c,d,e,f,g,_,U32.and(U32.or(i,x),U32.not(x)),U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(i,x),U32.not(x)),i,column(i,x,d8)) :
        {G.Board{a,b,c,d,e,f,g,h,_,U32.and(U32.or(j,y),U32.not(y))} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,U32.and(U32.or(j,y),U32.not(y)),j,column(j,y,d9)) :
        {G.Board{a,b,c,d,e,f,g,h,i,_} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      {==}

def merge(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,
  live: {G.is_lost(board) == False{} : Bool}) ->
  {R.erase(G.merge(board,G.shape(piece,rotation),column),Support.sprite(board,G.shape(piece,rotation),column)) == board : G.Board}:
  +shape = G.shape(piece,rotation)
  +sprite = Support.sprite(board,shape,column)
  Equal.trans(G.Board,R.erase(G.merge(board,shape,column),sprite),R.erase(P.or_board(board,sprite),sprite),board,
    Equal.cong(G.Board,G.Board,value => R.erase(value,sprite),G.merge(board,shape,column),P.or_board(board,sprite),Merge.actual(board,shape,column)),
    overlay(board,sprite,Collision.actual(board,piece,rotation,column,live)))

def cleared(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,
  live: {G.is_lost(board) == False{} : Bool},normalized: {G.full_rows(board) == 0 : U32}) ->
  {R.restore(O.result(G.clear(4n,G.full_rows(G.merge(board,G.shape(piece,rotation),column)),G.merge(board,G.shape(piece,rotation),column),0n,
    U32.is_zero(G.full_rows(G.merge(board,G.shape(piece,rotation),column))))),G.full_rows(G.merge(board,G.shape(piece,rotation),column)),
    Support.sprite(board,G.shape(piece,rotation),column)) == board : G.Board}:
  +shape = G.shape(piece,rotation)
  +placed = G.merge(board,shape,column)
  +mask = G.full_rows(placed)
  +sprite = Support.sprite(board,shape,column)
  Equal.trans(G.Board,R.restore(O.result(G.clear(4n,mask,placed,0n,U32.is_zero(mask))),mask,sprite),R.erase(placed,sprite),board,
    Equal.cong(G.Board,G.Board,value => R.erase(value,sprite),Rows.board(O.result(G.clear(4n,mask,placed,0n,U32.is_zero(mask))),mask),placed,
      RowRestore.clear_lift(placed,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),Budget.clear_exact(board,shape,column,normalized))),
    merge(board,piece,rotation,column,live))

# Failures supply no successor. The Played branch pins only its board recovery.
def Recovered(+parent: G.Board,+mask: U32,+sprite: G.Board,outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{state,lines}: {R.restore(State.state_board(state),mask,sprite) == parent : G.Board}

def finish_if(+parent: G.Board,+mask: U32,+sprite: G.Board,+child: G.Board,remaining: U32,count: Nat,lost: Bool,
  recovered: {R.restore(child,mask,sprite) == parent : G.Board}) ->
  Recovered(parent,mask,sprite,G.finish_if(child,remaining,count,lost)):
  match lost:
    case True{}: Unit{}
    case False{}: recovered

def finish(+parent: G.Board,+mask: U32,+sprite: G.Board,remaining: U32,cleared: G.Board & Nat,
  recovered: {R.restore(O.result(cleared),mask,sprite) == parent : G.Board}) ->
  Recovered(parent,mask,sprite,G.finish(remaining,cleared)):
  match cleared:
    case (+child,count): finish_if(parent,mask,sprite,child,remaining,count,G.is_lost(child),recovered)

def play_if(+board: G.Board,remaining: U32,+shape: G.Shape,+column: Nat,valid: Bool,
  recovered: {R.restore(O.result(G.clear(4n,G.full_rows(G.merge(board,shape,column)),G.merge(board,shape,column),0n,
    U32.is_zero(G.full_rows(G.merge(board,shape,column))))),G.full_rows(G.merge(board,shape,column)),Support.sprite(board,shape,column)) == board : G.Board}) ->
  Recovered(board,G.full_rows(G.merge(board,shape,column)),Support.sprite(board,shape,column),G.play_if(board,remaining,shape,column,valid)):
  match valid:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board,shape,column)
      +mask = G.full_rows(placed)
      finish(board,mask,Support.sprite(board,shape,column),remaining,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),recovered)

def play_shape(+board: G.Board,remaining: U32,+shape: G.Shape,+column: Nat,
  recovered: {R.restore(O.result(G.clear(4n,G.full_rows(G.merge(board,shape,column)),G.merge(board,shape,column),0n,
    U32.is_zero(G.full_rows(G.merge(board,shape,column))))),G.full_rows(G.merge(board,shape,column)),Support.sprite(board,shape,column)) == board : G.Board}) ->
  Recovered(board,G.full_rows(G.merge(board,shape,column)),Support.sprite(board,shape,column),G.play_shape(board,remaining,shape,column)):
  match shape:
    case G.Shape{+a,+b,+c,+d,+width}:
      play_if(board,remaining,G.Shape{a,b,c,d,width},column,Nat.is_le(column,Nat.sub(10n,width)),recovered)

def play(+board: G.Board,remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,
  live: {G.is_lost(board) == False{} : Bool},normalized: {G.full_rows(board) == 0 : U32}) ->
  Recovered(board,G.full_rows(G.merge(board,G.shape(piece,rotation),column)),Support.sprite(board,G.shape(piece,rotation),column),
    G.play(G.Turn{board,remaining,piece},rotation,column)):
  play_shape(board,remaining,G.shape(piece,rotation),column,cleared(board,piece,rotation,column,live,normalized))

def transfer(+board: G.Board,+mask: U32,+sprite: G.Board,+outcome: G.Outcome,+next: G.State,+lines: Nat,
  accepted: {outcome == G.Played{next,lines} : G.Outcome},recovered: Recovered(board,mask,sprite,outcome)) ->
  {R.restore(State.state_board(next),mask,sprite) == board : G.Board}:
  %accepted : Recovered(board,mask,sprite,_)
  recovered

def successful(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  live: {G.is_lost(board) == False{} : Bool},normalized: {G.full_rows(board) == 0 : U32},
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {R.restore(State.state_board(next),G.full_rows(G.merge(board,G.shape(piece,rotation),column)),Support.sprite(board,G.shape(piece,rotation),column)) == board : G.Board}:
  transfer(board,G.full_rows(G.merge(board,G.shape(piece,rotation),column)),Support.sprite(board,G.shape(piece,rotation),column),
    G.play(G.Turn{board,remaining,piece},rotation,column),next,lines,accepted,play(board,remaining,piece,rotation,column,live,normalized))
