import Base
import ../Tetris/Game.bend as G
import ../Tetris/ViabilityRoof.bend as V
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ../Tetris/Occupancy.bend as O
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./LandedSupport.bend as Landed
import ./Merge.bend as Merge
import ./OccupancyDrop.bend as Drop
import ./RowSupport.bend as Touched
import ./ViabilityClearing.bend as Clear
import ./ViabilityLanding.bend as L
import ./ViabilityRows.bend as R
import ./ViabilitySprite.bend as S

# 03. Clearing rows

def flags(+b: G.Board,+i: Nat,low: {V.fits(b) == True{} : Bool}) ->
  {V.unblocked(b,4n+i) == V.free(V.signature(b),i) : Bool}:
  match i:
    case 0n: {==}
    case 1n: {==}
    case 2n+j: R.roof_unblocked(b,j,low)

# Accepted input entails the physical bound needed for hard-drop support.
def refute(+x: Bool,no: {x == True{} : Bool} -> Empty) -> {x == False{} : Bool}:
  match x:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool},no({==}))

def live(+b: G.Board,low: {V.fits(b) == True{} : Bool}) ->
  {G.is_lost(b) == False{} : Bool}:
  refute(G.is_lost(b),lost => A.false_true(
    Equal.trans(Bool,False{},Bool.not(G.is_lost(b)),True{},
      Equal.cong(Bool,Bool,Bool.not,True{},G.is_lost(b),Equal.sym(Bool,G.is_lost(b),True{},lost)),
      Equal.trans(Bool,Bool.not(G.is_lost(b)),Nat.is_le(G.height(O.rows(b)),20n),True{},
        Equal.sym(Bool,Nat.is_le(G.height(O.rows(b)),20n),Bool.not(G.is_lost(b)),Clear.ceiling(b)),
        A.le_trans(G.height(O.rows(b)),7n,20n,low,{==})))))

def HighLanding(b: G.Board,s: G.Shape,col: Nat) -> Data:
  {Nat.is_le(L.shift(b,s,col),24n) == True{} : Bool}

# An overflowing drop can only clear rows touched by the new piece.
def untouched(+b: G.Board,+p: G.Piece,+r: G.Rotation,+col: Nat,+row: Nat,
  clear: {G.full_rows(b) == 0 : U32},
  high: HighLanding(b,G.shape(p,r),col),bottom: {Nat.is_le(row,3n) == True{} : Bool}) ->
  {C.cell(G.full_rows(G.merge(b,G.shape(p,r),col)),row) == False{} : Bool}:
  +s = G.shape(p,r)
  +mask = G.full_rows(G.merge(b,s,col))
  +piece = O.rows(P.sprite(b,s,col))
  refute(C.cell(mask,row),filled => A.false_true(
    Equal.trans(Bool,False{},C.cell(piece,row),True{},
      Equal.sym(Bool,C.cell(piece,row),False{},S.sprite_above_floor(b,p,r,col,row,high,bottom)),
      Touched.cell_included(mask,piece,row,Touched.supported(b,s,col,clear),filled))))

def fills(+sig: V.Signature,+z: G.Board,+row: Nat) -> Bool:
  match row:
    case 0n: False{}
    case 1n: False{}
    case 2n: False{}
    case 3n: False{}
    case 4n++i: Bool.and(V.free(sig,i),R.cover(V.heights(sig),C.columns(z),4n+i,True{}))

def completion(+b: G.Board,+p: G.Piece,+r: G.Rotation,+col: Nat,+row: Nat,
  clear: {G.full_rows(b) == 0 : U32},+low: {V.fits(b) == True{} : Bool},
  high: HighLanding(b,G.shape(p,r),col)) ->
  {C.cell(G.full_rows(G.merge(b,G.shape(p,r),col)),row) ==
    fills(V.signature(b),P.sprite(b,G.shape(p,r),col),row) : Bool}:
  match row:
    case 0n: untouched(b,p,r,col,0n,clear,high,{==})
    case 1n: untouched(b,p,r,col,1n,clear,high,{==})
    case 2n: untouched(b,p,r,col,2n,clear,high,{==})
    case 3n: untouched(b,p,r,col,3n,clear,high,{==})
    case 4n++i:
      +s = G.shape(p,r)
      +z = P.sprite(b,s,col)
      %Equal.sym(G.Board,G.merge(b,s,col),P.or_board(b,z),Merge.actual(b,s,col)) :
        {C.cell(G.full_rows(_),4n+i) == fills(V.signature(b),z,4n+i) : Bool}
      %flags(b,i,low) :
        {C.cell(G.full_rows(P.or_board(b,z)),4n+i) ==
          Bool.and(_,R.cover(V.roof(b),C.columns(z),4n+i,True{})) : Bool}
      R.roof_full_row(b,z,1n+i,Landed.actual(b,p,r,col,live(b,low)))

# Everything strictly above the cap comes from the sprite.
def overflow(+b: G.Board,+s: G.Shape,+col: Nat,low: {V.fits(b) == True{} : Bool}) ->
  {Clear.upper(O.rows(G.merge(b,s,col))) == Clear.upper(O.rows(P.sprite(b,s,col))) : U32}:
  +z = P.sprite(b,s,col)
  %Equal.sym(G.Board,G.merge(b,s,col),P.or_board(b,z),Merge.actual(b,s,col)) :
    {Clear.upper(O.rows(_)) == Clear.upper(O.rows(z)) : U32}
  %Equal.sym(U32,O.rows(P.or_board(b,z)),U32.or(O.rows(b),O.rows(z)),Drop.rows_union(b,z)) :
    {Clear.upper(_) == Clear.upper(O.rows(z)) : U32}
  %Equal.sym(U32,Clear.upper(U32.or(O.rows(b),O.rows(z))),U32.or(Clear.upper(O.rows(b)),Clear.upper(O.rows(z))),
    Bits.u32_shrn_or(7n,O.rows(b),O.rows(z))) : {_ == Clear.upper(O.rows(z)) : U32}
  %Equal.sym(U32,Clear.upper(O.rows(b)),0,Clear.low_upper(O.rows(b),low)) :
    {U32.or(_,Clear.upper(O.rows(z))) == Clear.upper(O.rows(z)) : U32}
  Drop.zero_left(Clear.upper(O.rows(z)))

# When the drop finishes low, the original board and sprite both have
# zero bits above the ceiling. Clearing cannot make either one taller.
def low_drop(+b: G.Board,+p: G.Piece,+r: G.Rotation,+col: Nat,+m: U32,
  low: {V.fits(b) == True{} : Bool},
  high: {Nat.is_le(25n,L.shift(b,G.shape(p,r),col)) == True{} : Bool}) ->
  {Clear.finish(G.merge(b,G.shape(p,r),col),m) == True{} : Bool}:
  +s = G.shape(p,r)
  +placed = G.merge(b,s,col)
  +z = P.sprite(b,s,col)
  Clear.finish_low(placed,m,
    Equal.trans(Bool,V.fits(placed),Clear.passes(Clear.upper(O.rows(placed))),True{},
      Clear.fits_upper(placed),
      Equal.cong(U32,Bool,Clear.passes,Clear.upper(O.rows(placed)),0,
        Equal.trans(U32,Clear.upper(O.rows(placed)),Clear.upper(O.rows(z)),0,
          overflow(b,s,col,low),S.sprite_low(b,s,col,high)))))

def full_mask(+a: G.Board,+b: G.Board,+p: G.Piece,+r: G.Rotation,+col: Nat,
  +clear_a: {G.full_rows(a) == 0 : U32},+clear_b: {G.full_rows(b) == 0 : U32},
  +low_a: {V.fits(a) == True{} : Bool},+low_b: {V.fits(b) == True{} : Bool},
  +same: {V.signature(a) == V.signature(b) : V.Signature},
  +high_a: HighLanding(a,G.shape(p,r),col),+high_b: HighLanding(b,G.shape(p,r),col),
  same_sprite: {P.sprite(a,G.shape(p,r),col) == P.sprite(b,G.shape(p,r),col) : G.Board}) ->
  {G.full_rows(G.merge(a,G.shape(p,r),col)) == G.full_rows(G.merge(b,G.shape(p,r),col)) : U32}:
  +s = G.shape(p,r)
  +left = G.full_rows(G.merge(a,s,col))
  +right = G.full_rows(G.merge(b,s,col))
  +x = P.sprite(a,s,col)
  +y = P.sprite(b,s,col)
  Clear.same_cells(left,right,+i =>
    Equal.trans(Bool,C.cell(left,i),fills(V.signature(a),x,i),C.cell(right,i),
      completion(a,p,r,col,i,clear_a,low_a,high_a),
      Equal.trans(Bool,fills(V.signature(a),x,i),fills(V.signature(b),x,i),C.cell(right,i),
        Equal.cong(V.Signature,Bool,v => fills(v,x,i),V.signature(a),V.signature(b),same),
        Equal.trans(Bool,fills(V.signature(b),x,i),fills(V.signature(b),y,i),C.cell(right,i),
          Equal.cong(G.Board,Bool,z => fills(V.signature(b),z,i),x,y,same_sprite),
          Equal.sym(Bool,C.cell(right,i),fills(V.signature(b),y,i),
            completion(b,p,r,col,i,clear_b,low_b,high_b))))))

def agreement(+a: G.Board,+b: G.Board,+p: G.Piece,+r: G.Rotation,+col: Nat,+m: U32,
  clear_a: {G.full_rows(a) == 0 : U32},clear_b: {G.full_rows(b) == 0 : U32},
  +low_a: {V.fits(a) == True{} : Bool},+low_b: {V.fits(b) == True{} : Bool},
  +same: {V.signature(a) == V.signature(b) : V.Signature},
  heights_eq: {V.roof(a) == V.roof(b) : +List<Nat>},split: A.RowCut(24n,L.shift(a,G.shape(p,r),col))) ->
  {Clear.finish(G.merge(a,G.shape(p,r),col),m) == Clear.finish(G.merge(b,G.shape(p,r),col),m) : Bool}:
  match split:
    case Inl{large}:
      +s = G.shape(p,r)
      +high = A.lt_succ_le(24n,L.shift(a,s,col),large)
      %Equal.sym(Bool,Clear.finish(G.merge(b,s,col),m),True{},
        low_drop(b,p,r,col,m,low_b,L.roof_shift_high(a,b,s,col,heights_eq,high))) :
        {Clear.finish(G.merge(a,s,col),m) == _ : Bool}
      low_drop(a,p,r,col,m,low_a,high)
    case Inr{+small}:
      +s = G.shape(p,r)
      +equal = L.roof_shift_exact(a,b,s,col,heights_eq,small)
      +other = A.le_left(L.shift(a,s,col),L.shift(b,s,col),24n,equal,small)
      +z = Equal.cong(Nat,G.Board,d => P.sprite_board(s,col,d),L.shift(a,s,col),L.shift(b,s,col),equal)
      +left = G.merge(a,s,col)
      +right = G.merge(b,s,col)
      +x = Clear.upper(O.rows(P.sprite(a,s,col)))
      +y = Clear.upper(O.rows(P.sprite(b,s,col)))
      Clear.finish_same(left,right,m,
        full_mask(a,b,p,r,col,clear_a,clear_b,low_a,low_b,same,small,other,z),
        Equal.trans(U32,Clear.upper(O.rows(left)),x,Clear.upper(O.rows(right)),overflow(a,s,col,low_a),
          Equal.trans(U32,x,y,Clear.upper(O.rows(right)),
            Equal.cong(G.Board,U32,v => Clear.upper(O.rows(v)),P.sprite(a,s,col),P.sprite(b,s,col),z),
            Equal.sym(U32,Clear.upper(O.rows(right)),y,overflow(b,s,col,low_b)))))

def checked(+a: G.Board,+b: G.Board,+m: U32,+s: G.Shape,+col: Nat,
  ok: {Clear.finish(G.merge(a,s,col),m) == Clear.finish(G.merge(b,s,col),m) : Bool},
  +valid: Bool) ->
  {V.accepts(G.play_if(a,m,s,col,valid)) == V.accepts(G.play_if(b,m,s,col,valid)) : Bool}:
  match valid:
    case False{}: {==}
    case True{}: ok

def play_shape(+a: G.Board,+b: G.Board,+m: U32,+s: G.Shape,+col: Nat,
  ok: {Clear.finish(G.merge(a,s,col),m) == Clear.finish(G.merge(b,s,col),m) : Bool}) ->
  {V.accepts(G.play_shape(a,m,s,col)) == V.accepts(G.play_shape(b,m,s,col)) : Bool}:
  match s:
    case G.Shape{p,q,r,t,+width}:
      checked(a,b,m,G.Shape{p,q,r,t,width},col,ok,Nat.is_le(col,Nat.sub(10n,width)))

# Guarantees: the clamped skyline and two buried-gap flags decide
# seven-row acceptance for every hard drop, including invalid columns.
# No claim is made about identical successor signatures or a second turn.
law roof_acceptance:
  for +a: G.Board
  for +b: G.Board
  for +m: U32
  for +p: G.Piece
  for +r: G.Rotation
  for +col: Nat
  for clear_a: {G.full_rows(a) == 0 : U32}
  for clear_b: {G.full_rows(b) == 0 : U32}
  for low_a: {V.fits(a) == True{} : Bool}
  for low_b: {V.fits(b) == True{} : Bool}
  for +same: {V.signature(a) == V.signature(b) : V.Signature}
  {V.accepts(G.play(G.Turn{a,m,p},r,col)) == V.accepts(G.play(G.Turn{b,m,p},r,col)) : Bool}
def roof_acceptance(a,b,m,p,r,col,clear_a,clear_b,low_a,low_b,same):
  play_shape(a,b,m,G.shape(p,r),col,
    agreement(a,b,p,r,col,m,clear_a,clear_b,low_a,low_b,same,
      Equal.cong(V.Signature,+List<Nat>,V.heights,V.signature(a),V.signature(b),same),
      A.cut(24n,L.shift(a,G.shape(p,r),col))))
