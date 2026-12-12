import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Occupancy.bend as O
import ../Tetris/Placement.bend as P
import ../Tetris/State.bend as State
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./FilterIndex.bend as Index
import ./SpriteRows.bend as Rows
import ./ViabilityLanding.bend as L
import ./WordEquality.bend as Eq

# 02. Placement and hard drop

# Pack and shift after taking the row union. OR commutes with both
# operations, and columns clipped by the right wall disappear on both sides.
def land(x: U32, shift: Nat) -> U32:
  U32.shrn(G.packed_cells(x),shift)

def masked_or(+n: Nat, +a: Word(n), +b: Word(n), +mask: Word(n)) ->
  {Word.and(n,Word.or(n,a,b),mask) == Word.or(n,Word.and(n,a,mask),Word.and(n,b,mask)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+k:
      match a b mask:
        case WCon{False{},+x} WCon{+h,+y} WCon{+m,+z}:
          Eq.cons(k,Bool.and(h,m),Word.and(k,Word.or(k,x,y),z),Word.or(k,Word.and(k,x,z),Word.and(k,y,z)),
            masked_or(k,x,y,z))
        case WCon{True{},+x} WCon{h,+y} WCon{True{},+z}:
          Eq.cons(k,True{},Word.and(k,Word.or(k,x,y),z),Word.or(k,Word.and(k,x,z),Word.and(k,y,z)),
            masked_or(k,x,y,z))
        case WCon{True{},+x} WCon{+h,+y} WCon{False{},+z}:
          %A.and_false(h) : {WCon{False{},Word.and(k,Word.or(k,x,y),z)} ==
            WCon{_,Word.or(k,Word.and(k,x,z),Word.and(k,y,z))} : Word(1n+k)}
          Eq.cons(k,False{},Word.and(k,Word.or(k,x,y),z),Word.or(k,Word.and(k,x,z),Word.and(k,y,z)),
            masked_or(k,x,y,z))

def bounded_or(+a: U32, +b: U32, +mask: U32) ->
  {U32.and(U32.or(a,b),mask) == U32.or(U32.and(a,mask),U32.and(b,mask)) : U32}:
  match a b mask:
    case U32{+x} U32{+y} U32{+z}:
      Eq.u32(Word.and(32n,Word.or(32n,x,y),z),Word.or(32n,Word.and(32n,x,z),Word.and(32n,y,z)),
        masked_or(32n,x,y,z))

def land_or(+a: U32, +b: U32, +shift: Nat) ->
  {land(U32.or(a,b),shift) == U32.or(land(a,shift),land(b,shift)) : U32}:
  %Equal.sym(U32,G.packed_cells(U32.or(a,b)),U32.or(G.packed_cells(a),G.packed_cells(b)),bounded_or(a,b,4026531840)) :
    {U32.shrn(_,shift) == U32.or(land(a,shift),land(b,shift)) : U32}
  Bits.u32_shrn_or(shift,G.packed_cells(a),G.packed_cells(b))

def transform(values: +List<U32>, +shift: Nat) -> +List<U32>:
  match values:
    case Nil{}: []
    case Con{x,xs}: Con{land(x,shift),transform(xs,shift)}

def fold(+values: +List<U32>, +acc: U32, +shift: Nat) ->
  {land(State.or_fold(values,acc),shift) == State.or_fold(transform(values,shift),land(acc,shift)) : U32}:
  match values:
    case Nil{}: {==}
    case Con{+x,+xs}:
      %land_or(acc,x,shift) : {land(State.or_fold(xs,U32.or(acc,x)),shift) == State.or_fold(transform(xs,shift),_) : U32}
      fold(xs,U32.or(acc,x),shift)

def landed(board: G.Board, +shift: Nat) -> G.Board:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  G.Board{land(a,shift),land(b,shift),land(c,shift),land(d,shift),land(e,shift),
    land(f,shift),land(g,shift),land(h,shift),land(i,shift),land(j,shift)}

def union(+board: G.Board, +shift: Nat) ->
  {land(O.rows(board),shift) == O.rows(landed(board,shift)) : U32}:
  match board:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: fold([b,c,d,e,f,g,h,i,j],a,shift)

def raw(shape: G.Shape) -> G.Window4:
  G.Shape{a,b,c,d,width} = shape
  G.Window4{a,b,c,d}

def padding(+x: U32) -> G.Board:
  G.Board{x,x,x,x,x,x,x,x,x,x}

def put(+col: Nat, +shape: G.Shape, +shift: Nat) ->
  {landed(G.put_window(col,G.empty(),raw(shape)),shift) ==
    G.put_window(col,padding(land(0,shift)),P.sprite_window(shape,shift)) : G.Board}:
  match col shape:
    case 0n G.Shape{a,b,c,d,w}: {==}
    case 1n G.Shape{a,b,c,d,w}: {==}
    case 2n G.Shape{a,b,c,d,w}: {==}
    case 3n G.Shape{a,b,c,d,w}: {==}
    case 4n G.Shape{a,b,c,d,w}: {==}
    case 5n G.Shape{a,b,c,d,w}: {==}
    case 6n G.Shape{a,b,c,d,w}: {==}
    case 7n G.Shape{a,b,c,d,w}: {==}
    case 8n G.Shape{a,b,c,d,w}: {==}
    case 9n G.Shape{a,b,c,d,w}: {==}
    case 10n+n _: {==}

def mask(shape: G.Shape, col: Nat) -> U32:
  O.rows(G.put_window(col,G.empty(),raw(shape)))

def empty_lane(+shift: Nat) -> {land(0,shift) == 0 : U32}:
  match shift:
    case 0n: {==}
    case 1n++s: Equal.cong(U32,U32,U32.shr,land(0,s),0,empty_lane(s))

def shifted(+shape: G.Shape, +col: Nat, +shift: Nat) ->
  {land(mask(shape,col),shift) == O.rows(P.sprite_board(shape,col,shift)) : U32}:
  %empty_lane(shift) :
    {land(mask(shape,col),shift) == O.rows(G.put_window(col,padding(_),P.sprite_window(shape,shift))) : U32}
  %put(col,shape,shift) : {land(mask(shape,col),shift) == O.rows(_) : U32}
  union(G.put_window(col,G.empty(),raw(shape)),shift)

# After 25 right shifts only the seven highest bits remain. Inspect
# those seven from the top, stopping at the first occupied row.
def seven(+g: Bool, +f: Bool, +e: Bool, +d: Bool, +c: Bool, +b: Bool, +a: Bool) ->
  {Nat.is_le(G.height(U32{WCon{a,WCon{b,WCon{c,WCon{d,WCon{e,WCon{f,WCon{g,Word.zero(25n)}}}}}}}}),7n) == True{} : Bool}:
  match g f e d c b a:
    case True{} _ _ _ _ _ _: {==}
    case False{} True{} _ _ _ _ _: {==}
    case False{} False{} True{} _ _ _ _: {==}
    case False{} False{} False{} True{} _ _ _: {==}
    case False{} False{} False{} False{} True{} _ _: {==}
    case False{} False{} False{} False{} False{} True{} _: {==}
    case False{} False{} False{} False{} False{} False{} True{}: {==}
    case False{} False{} False{} False{} False{} False{} False{}: {==}

def shift25(+bits: U32) -> {Nat.is_le(G.height(U32.shrn(bits,25n)),7n) == True{} : Bool}:
  match bits:
    case U32{WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{_,WCon{a,WCon{b,WCon{c,WCon{d,WCon{e,WCon{f,WCon{g,WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}:
      seven(g,f,e,d,c,b,a)

# Clipping removes lanes before the row union, so these bounds apply
# even without the fitting-move premises of the public laws.
def low_height(+bits: U32, +shift: Nat, high: {Nat.is_le(25n,shift) == True{} : Bool}) ->
  {Nat.is_le(G.height(U32.shrn(bits,shift)),7n) == True{} : Bool}:
  %A.sub_partition(shift,25n,high) : {Nat.is_le(G.height(U32.shrn(bits,_)),7n) == True{} : Bool}
  shift25(U32.shrn(bits,Nat.sub(shift,25n)))

# Guarantees: a fitting sprite shifted at least 25 places has height at most seven on any board.
# Why it matters: this case of a truncated landing cannot introduce a cell above row seven.
law sprite_low:
  for +b: G.Board
  for +p: G.Piece
  for +r: G.Rotation
  for +col: Nat
  for fits: {Nat.is_le(col,Nat.sub(10n,P.shape_width(G.shape(p,r)))) == True{} : Bool}
  for high: {Nat.is_le(25n,L.shift(b,G.shape(p,r),col)) == True{} : Bool}
  {Nat.is_le(G.height(O.rows(P.sprite(b,G.shape(p,r),col))),7n) == True{} : Bool}
def sprite_low(b,p,r,col,fits,high):
  +shape = G.shape(p,r)
  +shift = L.shift(b,shape,col)
  %shifted(shape,col,shift) : {Nat.is_le(G.height(_),7n) == True{} : Bool}
  low_height(G.packed_cells(mask(shape,col)),shift,high)

# Guarantees: a fitting sprite shifted at most 24 places misses every zero-based row from 0 through 3.
# Why it matters: even a vertical I that protrudes above seven rows cannot fill a hole in those four rows.
law sprite_above_floor:
  for +b: G.Board
  for +p: G.Piece
  for +r: G.Rotation
  for +col: Nat
  for +row: Nat
  for fits: {Nat.is_le(col,Nat.sub(10n,P.shape_width(G.shape(p,r)))) == True{} : Bool}
  for s: {Nat.is_le(L.shift(b,G.shape(p,r),col),24n) == True{} : Bool}
  for low: {Nat.is_le(row,3n) == True{} : Bool}
  {C.cell(O.rows(P.sprite(b,G.shape(p,r),col)),row) == False{} : Bool}
def sprite_above_floor(b,p,r,col,row,fits,s,low):
  +shape = G.shape(p,r)
  +shift = L.shift(b,shape,col)
  +bits = mask(shape,col)
  %shifted(shape,col,shift) : {C.cell(_,row) == False{} : Bool}
  Equal.trans(Bool,C.cell(land(bits,shift),row),C.cell(G.packed_cells(bits),Nat.add(row,shift)),False{},
    Index.shrn_cell_index(G.packed_cells(bits),shift,row),
    Rows.packed_low_zero(bits,Nat.add(row,shift),A.le_lt(Nat.add(row,shift),27n,A.add_bounds(row,3n,shift,24n,low,s))))
