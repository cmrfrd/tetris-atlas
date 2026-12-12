import Base
import ../Tetris/Game.bend as G
import ../Tetris/ViabilityRoof.bend as V
import ../Tetris/Cells.bend as C
import ../Tetris/Occupancy.bend as O
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./Height.bend as Height
import ./LandedSupport.bend as Landed
import ./Occupancy.bend as Occ
import ./OccupancyDrop.bend as Drop
import ./Rows.bend as Rows
import ./Support.bend as Support

# 03. Clearing rows

# A clear requires both an unobstructed row and coverage of every
# column whose skyline falls short. A hard drop cannot fill a buried gap.
def covered(h: Nat,z: U32,+row: Nat) -> Bool:
  Bool.or(Nat.is_lt(row,h),C.cell(z,row))

def lt_zero(+n: Nat) -> {Nat.is_lt(n,0n) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def clamped(+i: Nat,+h: Nat) ->
  {Nat.is_lt(3n+i,Nat.max(3n,h)) == Nat.is_lt(3n+i,h) : Bool}:
  match h:
    case 0n: lt_zero(i)
    case 1n: lt_zero(i)
    case 2n: lt_zero(i)
    case 3n+k: {==}

def both(+x: Bool) -> {Bool.or(x,False{}) == Bool.and(x,True{}) : Bool}:
  match x:
    case True{}: {==}
    case False{}: {==}

def factor_bit(+x: Bool,+z: Bool,+tall: Bool,
  over: {tall == True{} : Bool} -> {z == False{} : Bool},
  under: {tall == False{} : Bool} -> {x == False{} : Bool}) ->
  {Bool.or(x,z) == Bool.and(Bool.or(Bool.not(tall),x),Bool.or(tall,z)) : Bool}:
  match tall:
    case True{}:
      %Equal.sym(Bool,z,False{},over({==})) : {Bool.or(x,_) == Bool.and(x,True{}) : Bool}
      both(x)
    case False{}:
      %Equal.sym(Bool,x,False{},under({==})) : {Bool.or(_,z) == z : Bool}
      {==}

def vacant(+x: U32,+row: Nat,side: A.RowCut(row,G.height(x)),short: {Nat.is_lt(row,G.height(x)) == False{} : Bool}) ->
  {C.cell(x,row) == False{} : Bool}:
  match side:
    case Inl{below}:
      Empty.absurd({C.cell(x,row) == False{} : Bool},A.false_true(
        Equal.trans(Bool,False{},Nat.is_lt(row,G.height(x)),True{},
          Equal.sym(Bool,Nat.is_lt(row,G.height(x)),False{},short),below)))
    case Inr{le}: Support.column_bit_false(x,row,le)

def factor_cell(+x: U32,+z: U32,+i: Nat,support: Landed.ColumnSupport(x,z)) ->
  {C.cell(U32.or(x,z),3n+i) == Bool.and(V.intact(x,3n+i),covered(Nat.max(3n,G.height(x)),z,3n+i)) : Bool}:
  +row: Nat = 3n+i
  %Equal.sym(Bool,C.cell(U32.or(x,z),row),Bool.or(C.cell(x,row),C.cell(z,row)),Occ.cell_or(x,z,row)) :
    {_ == Bool.and(V.intact(x,row),covered(Nat.max(3n,G.height(x)),z,row)) : Bool}
  %Equal.sym(Bool,Nat.is_lt(row,Nat.max(3n,G.height(x))),Nat.is_lt(row,G.height(x)),clamped(i,G.height(x))) :
    {Bool.or(C.cell(x,row),C.cell(z,row)) == Bool.and(V.intact(x,row),Bool.or(_,C.cell(z,row))) : Bool}
  factor_bit(C.cell(x,row),C.cell(z,row),Nat.is_lt(row,G.height(x)),
    support(row),short => vacant(x,row,A.cut(row,G.height(x)),short))

def cover(hs: +List<Nat>,zs: +List<U32>,+row: Nat,acc: Bool) -> Bool:
  match hs zs:
    case Nil{} _: acc
    case Con{h,tail} Nil{}: False{}
    case Con{h,tail} Con{z,rest}: cover(tail,rest,row,Bool.and(acc,covered(h,z,row)))

def Supported(pairs: +List<C.ColumnPair>) -> Type:
  match pairs:
    case Nil{}: Unit
    case Con{C.ColumnPair{x,z},rest}: Landed.ColumnSupport(x,z) & Supported(rest)

def exchange(+a: Bool,+b: Bool,+c: Bool,+d: Bool) ->
  {Bool.and(Bool.and(a,b),Bool.and(c,d)) == Bool.and(Bool.and(a,c),Bool.and(b,d)) : Bool}:
  match a b c:
    case False{} _ _: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} _: {==}

def factor(+pairs: +List<C.ColumnPair>,+i: Nat,+a: Bool,+b: Bool,support: Supported(pairs)) ->
  {C.full_fold(C.unions(pairs),3n+i,Bool.and(a,b)) ==
    Bool.and(V.open_row(C.lefts(pairs),3n+i,a),
      cover(V.clamped_heights(C.lefts(pairs)),C.rights(pairs),3n+i,b)) : Bool}:
  match pairs:
    case Nil{}: {==}
    case Con{C.ColumnPair{+x,+z},+rest}:
      (head,tail) = support
      +row: Nat = 3n+i
      +c = V.intact(x,row)
      +d = covered(Nat.max(3n,G.height(x)),z,row)
      %Equal.sym(Bool,C.cell(U32.or(x,z),row),Bool.and(c,d),factor_cell(x,z,i,head)) :
        {C.full_fold(C.unions(rest),row,Bool.and(Bool.and(a,b),_)) ==
          Bool.and(V.open_row(C.lefts(rest),row,Bool.and(a,c)),
            cover(V.clamped_heights(C.lefts(rest)),C.rights(rest),row,Bool.and(b,d))) : Bool}
      %Equal.sym(Bool,Bool.and(Bool.and(a,b),Bool.and(c,d)),
        Bool.and(Bool.and(a,c),Bool.and(b,d)),exchange(a,b,c,d)) :
        {C.full_fold(C.unions(rest),row,_) ==
          Bool.and(V.open_row(C.lefts(rest),row,Bool.and(a,c)),
            cover(V.clamped_heights(C.lefts(rest)),C.rights(rest),row,Bool.and(b,d))) : Bool}
      factor(rest,i,Bool.and(a,c),Bool.and(b,d),tail)

# Guarantees: a landed sprite completes a row exactly when both tests pass.
# Column heights below three need no distinction at these rows.
law roof_full_row:
  for +board: G.Board
  for +sprite: G.Board
  for +i: Nat
  for support: Landed.BoardSupport(board,sprite)
  {C.cell(G.full_rows(P.or_board(board,sprite)),3n+i) ==
    Bool.and(V.unblocked(board,3n+i),cover(V.roof(board),C.columns(sprite),3n+i,True{})) : Bool}
def roof_full_row(board,sprite,i,support):
  match board sprite:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+j,+k} G.Board{+p,+q,+r,+s,+t,+u,+v,+w,+x,+y}:
      (sa,sb,sc,sd,se,sf,sg,sh,sj,sk) = support
      +before: G.Board = G.Board{a,b,c,d,e,f,g,h,j,k}
      +added: G.Board = G.Board{p,q,r,s,t,u,v,w,x,y}
      %Equal.sym(Bool,C.cell(G.full_rows(P.or_board(before,added)),3n+i),
        C.full_at(P.or_board(before,added),3n+i),Rows.exact(P.or_board(before,added),3n+i)) :
        {_ == Bool.and(V.unblocked(before,3n+i),cover(V.roof(before),C.columns(added),3n+i,True{})) : Bool}
      factor(C.boards(before,added),i,True{},True{},(sa,sb,sc,sd,se,sf,sg,sh,sj,sk,Unit{}))

# The highest occupied row itself cannot contain a buried hole.
def at_base(+head: Bool,+h: Nat,bound: {Nat.is_le(C.height_cons(head,h),1n) == True{} : Bool}) ->
  {Bool.or(Bool.not(Nat.is_lt(0n,C.height_cons(head,h))),head) == True{} : Bool}:
  match head h:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case x 1n+k:
      Empty.absurd({Bool.or(Bool.not(Nat.is_lt(0n,C.height_cons(x,1n+k))),x) == True{} : Bool},A.false_true(bound))

def above_base(+head: Bool,+h: Nat,+r: Nat) ->
  {Nat.is_lt(1n+r,C.height_cons(head,h)) == Nat.is_lt(r,h) : Bool}:
  match head h:
    case False{} 0n: Equal.sym(Bool,Nat.is_lt(r,0n),False{},lt_zero(r))
    case True{} 0n: {==}
    case _ 1n+k: {==}

def top_bit(+n: Nat,+word: Word(n),+row: Nat,
  bound: {Nat.is_le(C.height(n,word),1n+row) == True{} : Bool}) ->
  {Bool.or(Bool.not(Nat.is_lt(row,C.height(n,word))),C.bit(n,word,row)) == True{} : Bool}:
  match n:
    case 0n:
      %Equal.sym(Bool,Nat.is_lt(row,0n),False{},lt_zero(row)) : {Bool.or(Bool.not(_),False{}) == True{} : Bool}
      {==}
    case 1n++k:
      match word row:
        case WCon{head,tail} 0n: at_base(head,C.height(k,tail),bound)
        case WCon{+head,+tail} 1n++r:
          %Equal.sym(Bool,Nat.is_lt(1n+r,C.height_cons(head,C.height(k,tail))),
            Nat.is_lt(r,C.height(k,tail)),above_base(head,C.height(k,tail),r)) :
            {Bool.or(Bool.not(_),C.bit(k,tail,r)) == True{} : Bool}
          top_bit(k,tail,r,Support.tail_bound(head,C.height(k,tail),1n+r,bound))

def top_column(+x: U32,+r: Nat,bound: {Nat.is_le(G.height(x),1n+r) == True{} : Bool}) ->
  {V.intact(x,r) == True{} : Bool}:
  match x:
    case U32{+w}:
      %Equal.sym(Nat,G.height(U32{w}),C.column_height(U32{w}),Height.exact(U32{w})) :
        {Bool.or(Bool.not(Nat.is_lt(r,_)),C.cell(U32{w},r)) == True{} : Bool}
      top_bit(32n,w,r,A.le_left(G.height(U32{w}),C.column_height(U32{w}),1n+r,Height.exact(U32{w}),bound))

def top_row(+xs: +List<U32>,+h: Nat,+r: Nat,bounds: Drop.Bounds(xs,h),
  +low: {Nat.is_le(h,1n+r) == True{} : Bool}) ->
  {V.open_row(xs,r,True{}) == True{} : Bool}:
  match xs:
    case Nil{}: {==}
    case Con{+x,+rest}:
      (le,tail) = bounds
      %Equal.sym(Bool,V.intact(x,r),True{},top_column(x,r,A.le_trans(G.height(x),h,1n+r,le,low))) :
        {V.open_row(rest,r,_) == True{} : Bool}
      top_row(rest,h,r,tail,low)

# Guarantees: on a seven-row board, only the two rows below the ceiling
# can obstruct an overflowing piece through buried gaps.
law roof_unblocked:
  for +b: G.Board
  for +i: Nat
  for low: {Nat.is_le(G.height(O.rows(b)),7n) == True{} : Bool}
  {V.unblocked(b,6n+i) == True{} : Bool}
def roof_unblocked(b,i,low):
  top_row(C.columns(b),G.height(O.rows(b)),6n+i,Drop.board_bounds(b),
    A.le_trans(G.height(O.rows(b)),7n,7n+i,low,A.zero_le(i)))
