import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ../Tetris/Potential.bend as V
import ./PotentialLanding.bend as Landing
import ./Potential.bend as Potential
import ./Merge.bend as Merge
import ./Arithmetic.bend as A
import ./Rows.bend as Rows
import ./Count.bend as Count

# Total fixed-board observation; an out-of-range index observes zero.
def at(board: G.Board, index: Nat) -> U32:
  match board index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} 0n: a
    case G.Board{a,b,c,d,e,f,g,h,i,j} 1n: b
    case G.Board{a,b,c,d,e,f,g,h,i,j} 2n: c
    case G.Board{a,b,c,d,e,f,g,h,i,j} 3n: d
    case G.Board{a,b,c,d,e,f,g,h,i,j} 4n: e
    case G.Board{a,b,c,d,e,f,g,h,i,j} 5n: f
    case G.Board{a,b,c,d,e,f,g,h,i,j} 6n: g
    case G.Board{a,b,c,d,e,f,g,h,i,j} 7n: h
    case G.Board{a,b,c,d,e,f,g,h,i,j} 8n: i
    case G.Board{a,b,c,d,e,f,g,h,i,j} 9n: j
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n+k: 0

def Blocked(+column: U32) -> Type:
  {C.cell(column,0n) == False{} : Bool} & {C.cell(column,1n) == True{} : Bool}

# Zero is a prefix too. The nonzero members are exactly low runs of ones.
def Prefix(+mask: U32) -> Data:
  {U32.and(mask,U32.inc(mask)) == 0 : U32}

# Observing bit one suffices to rule out filling beneath the cover.
def order_bit(+old: U32, +sprite: U32, ordered: Landing.ColumnOrder(old,sprite)) ->
  {C.cell(U32.and(V.overhang(old),U32.not(V.overhang(U32.or(old,sprite)))),1n) == False{} : Bool}:
  Equal.cong(U32,Bool,value => C.cell(value,1n),
    U32.and(V.overhang(old),U32.not(V.overhang(U32.or(old,sprite)))),0,ordered)

def scalar(+old: U32, +sprite: U32, blocked: Blocked(old), ordered: Landing.ColumnOrder(old,sprite)) ->
  Blocked(U32.or(old,sprite)):
  match old sprite:
    case U32{WCon{True{},tail}} U32{sw}:
      (bottom,top) = blocked
      Empty.absurd(Blocked(U32.or(U32{WCon{True{},tail}},U32{sw})),
        A.false_true(Equal.sym(Bool,True{},False{},bottom)))
    case U32{WCon{False{},WCon{False{},tail}}} U32{sw}:
      (bottom,top) = blocked
      Empty.absurd(Blocked(U32.or(U32{WCon{False{},WCon{False{},tail}}},U32{sw})),A.false_true(top))
    case U32{WCon{False{},WCon{True{},tail}}} U32{WCon{False{},WCon{head,rest}}}:
      ({==},{==})
    case U32{WCon{False{},WCon{True{},+tail}}} U32{WCon{True{},WCon{+head,+rest}}}:
      Empty.absurd(Blocked(U32.or(U32{WCon{False{},WCon{True{},tail}}},U32{WCon{True{},WCon{head,rest}}})),
        A.false_true(Equal.sym(Bool,True{},False{},
          order_bit(U32{WCon{False{},WCon{True{},tail}}},U32{WCon{True{},WCon{head,rest}}},ordered))))

def at_or(+board: G.Board, +sprite: G.Board, +index: Nat) ->
  {at(P.or_board(board,sprite),index) == U32.or(at(board,index),at(sprite,index)) : U32}:
  match board sprite index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 0n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 1n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 2n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 3n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 4n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 5n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 6n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 7n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 8n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 9n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 10n+k: {==}

def at_order(+board: G.Board, +sprite: G.Board, +index: Nat, ordered: Landing.BoardOrder(board,sprite)) ->
  Landing.ColumnOrder(at(board,index),at(sprite,index)):
  match board sprite index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 0n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p0
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 1n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p1
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 2n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p2
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 3n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p3
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 4n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p4
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 5n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p5
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 6n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p6
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 7n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p7
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 8n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p8
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 9n:
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = ordered
      p9
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y} 10n+k:
      Landing.unchanged(0)

def merge(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +index: Nat,
  live: {G.is_lost(board) == False{} : Bool}, blocked: Blocked(at(board,index))) ->
  Blocked(at(G.merge(board,G.shape(piece,rotation),column),index)):
  +sprite = P.sprite_board(G.shape(piece,rotation),column,
    P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)))
  %Equal.sym(G.Board,G.merge(board,G.shape(piece,rotation),column),P.or_board(board,sprite),
    Merge.actual(board,G.shape(piece,rotation),column)) : Blocked(at(_,index))
  %Equal.sym(U32,at(P.or_board(board,sprite),index),U32.or(at(board,index),at(sprite,index)),
    at_or(board,sprite,index)) : Blocked(_)
  scalar(at(board,index),at(sprite,index),blocked,
    at_order(board,sprite,index,Landing.actual(board,piece,rotation,column,live)))

def bits(+board: G.Board, full: {C.full_at(board,0n) == True{} : Bool}) -> Count.FullBits(board,0n):
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  Count.all_true(C.cell(a,0n),C.cell(b,0n),C.cell(c,0n),C.cell(d,0n),C.cell(e,0n),
    C.cell(f,0n),C.cell(g,0n),C.cell(h,0n),C.cell(i,0n),C.cell(j,0n),full)

def conflict(+board: G.Board, +index: Nat, blocked: Blocked(at(board,index)),
  full: Count.FullBits(board,0n)) -> Empty:
  match board index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} 0n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(a,0n),True{},
        Equal.sym(Bool,C.cell(a,0n),False{},bottom),p0))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 1n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(b,0n),True{},
        Equal.sym(Bool,C.cell(b,0n),False{},bottom),p1))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 2n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(c,0n),True{},
        Equal.sym(Bool,C.cell(c,0n),False{},bottom),p2))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 3n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(d,0n),True{},
        Equal.sym(Bool,C.cell(d,0n),False{},bottom),p3))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 4n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(e,0n),True{},
        Equal.sym(Bool,C.cell(e,0n),False{},bottom),p4))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 5n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(f,0n),True{},
        Equal.sym(Bool,C.cell(f,0n),False{},bottom),p5))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 6n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(g,0n),True{},
        Equal.sym(Bool,C.cell(g,0n),False{},bottom),p6))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 7n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(h,0n),True{},
        Equal.sym(Bool,C.cell(h,0n),False{},bottom),p7))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 8n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(i,0n),True{},
        Equal.sym(Bool,C.cell(i,0n),False{},bottom),p8))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 9n:
      (bottom,top) = blocked
      (p0,p1,p2,p3,p4,p5,p6,p7,p8,p9) = full
      A.false_true(Equal.trans(Bool,False{},C.cell(j,0n),True{},
        Equal.sym(Bool,C.cell(j,0n),False{},bottom),p9))
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n+k:
      (bottom,top) = blocked
      A.false_true(top)

def missing_case(flag: Bool, +board: G.Board, +index: Nat, blocked: Blocked(at(board,index)),
  same: {C.full_at(board,0n) == flag : Bool}) -> {flag == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}:
      Empty.absurd({True{} == False{} : Bool},conflict(board,index,blocked,bits(board,same)))

def missing(+board: G.Board, +index: Nat, blocked: Blocked(at(board,index))) ->
  {C.cell(G.full_rows(board),0n) == False{} : Bool}:
  Equal.trans(Bool,C.cell(G.full_rows(board),0n),C.full_at(board,0n),False{},
    Rows.exact(board,0n),missing_case(C.full_at(board,0n),board,index,blocked,{==}))

def prefix_zero(+mask: U32, low: {C.cell(mask,0n) == False{} : Bool}, prefix: Prefix(mask)) ->
  {mask == 0 : U32}:
  match mask:
    case U32{WCon{False{},+tail}}:
      %Potential.overhang(U32{WCon{False{},tail}}) : {_ == 0 : U32}
      prefix
    case U32{WCon{True{},tail}}:
      Empty.absurd({U32{WCon{True{},tail}} == 0 : U32},
        A.false_true(Equal.sym(Bool,True{},False{},low)))

def prefix(+board: G.Board, +index: Nat, blocked: Blocked(at(board,index)),
  prefix: Prefix(G.full_rows(board))) -> {G.full_rows(board) == 0 : U32}:
  prefix_zero(G.full_rows(board),missing(board,index,blocked),prefix)
