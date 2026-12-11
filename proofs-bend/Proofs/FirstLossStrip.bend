import Base
import ../Tetris/Game.bend as G
import ../Tetris/Frame.bend as F
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./BoardHeight.bend as Height
import ./Height.bend as Shift
import ./BoundaryKey.bend as Max
import ./OccupancyDrop.bend as Drop
import ./Frame.bend as Frame

# Relative to a strip ceiling, empty sprite columns exert no constraint.
# 'base' is the smallest shift for this shape on an empty board.
def Support(+cell: U32,+old: U32,+base: Nat,+h: Nat) -> Data:
  {Nat.is_le(Nat.sub(base,h),G.distance(cell,old)) == True{} : Bool}

def inactive(+old: U32,+base: Nat,+h: Nat,le: {Nat.is_le(base,32n) == True{} : Bool}) -> Support(0,old,base,h):
  A.le_trans(Nat.sub(base,h),base,32n,A.sub_le(base,h),le)

def match_support(shape: G.Shape,w: G.Window4,+base: Nat,+h: Nat) -> Type:
  G.Shape{p,q,r,s,width} = shape
  G.Window4{a,b,c,d} = w
  Support(p,a,base,h) & Support(q,b,base,h) & Support(r,c,base,h) & Support(s,d,base,h)

def shift_bound(+s: G.Shape,+w: G.Window4,+h: Nat,+base: Nat,
  facts: match_support(s,w,base,h)) -> {Nat.is_le(Nat.sub(base,h),P.landing_shift(w,s)) == True{} : Bool}:
  match s w:
    case G.Shape{+p,+q,+r,+s,width} G.Window4{+a,+b,+c,+d}:
      (hp,hq,hr,hs) = facts
      +k = Nat.sub(base,h)
      A.min_lower(k,Nat.min(G.distance(p,a),G.distance(q,b)),Nat.min(G.distance(r,c),G.distance(s,d)),
        A.min_lower(k,G.distance(p,a),G.distance(q,b),hp,hq),A.min_lower(k,G.distance(r,c),G.distance(s,d),hr,hs))

# The I piece uses the tenth column vertically. The other six kinds have
# height two in their initial orientation. Each pair owns one width-3 strip.
def rotation(p: G.Piece) -> G.Rotation:
  match p:
    case G.I{}: G.R90{}
    case _: G.R0{}

def start(p: G.Piece) -> Nat:
  match p:
    case G.O{}: 0n
    case G.T{}: 0n
    case G.S{}: 3n
    case G.Z{}: 3n
    case G.J{}: 6n
    case G.L{}: 6n
    case G.I{}: 9n

def rise(p: G.Piece) -> Nat:
  match p:
    case G.I{}: 4n
    case _: 2n

def base(p: G.Piece) -> Nat:
  match p:
    case G.I{}: 28n
    case _: 30n

def span(p: G.Piece) -> Nat:
  match p:
    case G.I{}: 1n
    case _: 3n

def Fits(+bits: U32,+h: Nat) -> Data:
  {Nat.is_le(G.height(bits),h) == True{} : Bool}

def Strip(+p: G.Piece,+w: G.Window4,+h: Nat) -> Type:
  match p w:
    case G.I{} G.Window4{a,b,c,d}: Fits(a,h)
    case _ G.Window4{a,b,c,d}: Fits(a,h) & Fits(b,h) & Fits(c,h)

def supported(+p: G.Piece,+w: G.Window4,+h: Nat, strip: Strip(p,w,h)) ->
  match_support(G.shape(p,rotation(p)),w,base(p),h):
  match p w:
    case G.O{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      (Drop.distance_lower(G.col_1100(),a,30n,h,{==},ha),
       Drop.distance_lower(G.col_1100(),b,30n,h,{==},hb),
       inactive(c,30n,h,{==}),
       inactive(d,30n,h,{==}))
    case G.I{} G.Window4{+a,+b,+c,+d}:
      (Drop.distance_lower(G.col_1111(),a,28n,h,{==},strip),
       inactive(b,28n,h,{==}),
       inactive(c,28n,h,{==}),
       inactive(d,28n,h,{==}))
    case G.S{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      (Drop.distance_lower(G.col_0100(),a,30n,h,{==},ha),
       Drop.distance_lower(G.col_1100(),b,30n,h,{==},hb),
       Drop.distance_lower(G.col_1000(),c,30n,h,{==},hc),
       inactive(d,30n,h,{==}))
    case G.Z{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      (Drop.distance_lower(G.col_1000(),a,30n,h,{==},ha),
       Drop.distance_lower(G.col_1100(),b,30n,h,{==},hb),
       Drop.distance_lower(G.col_0100(),c,30n,h,{==},hc),
       inactive(d,30n,h,{==}))
    case G.T{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      (Drop.distance_lower(G.col_1000(),a,30n,h,{==},ha),
       Drop.distance_lower(G.col_1100(),b,30n,h,{==},hb),
       Drop.distance_lower(G.col_1000(),c,30n,h,{==},hc),
       inactive(d,30n,h,{==}))
    case G.J{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      (Drop.distance_lower(G.col_1100(),a,30n,h,{==},ha),
       Drop.distance_lower(G.col_0100(),b,30n,h,{==},hb),
       Drop.distance_lower(G.col_0100(),c,30n,h,{==},hc),
       inactive(d,30n,h,{==}))
    case G.L{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      (Drop.distance_lower(G.col_0100(),a,30n,h,{==},ha),
       Drop.distance_lower(G.col_0100(),b,30n,h,{==},hb),
       Drop.distance_lower(G.col_1100(),c,30n,h,{==},hc),
       inactive(d,30n,h,{==}))

def space(+growth: Nat,+base: Nat,+h: Nat,+shift: Nat, total: {32n == Nat.add(growth,base) : Nat},
  lower: {Nat.is_le(Nat.sub(base,h),shift) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(32n,shift),Nat.add(growth,h)) == True{} : Bool}:
  +s = Drop.sub_to_add(base,h,shift,lower)
  +b = A.add_left(growth,base,Nat.add(h,shift),s)
  Drop.add_to_sub(32n,shift,Nat.add(growth,h),
    A.le_right(32n,Nat.add(growth,Nat.add(h,shift)),Nat.add(shift,Nat.add(growth,h)),
      Equal.trans(Nat,Nat.add(growth,Nat.add(h,shift)),Nat.add(Nat.add(growth,h),shift),Nat.add(shift,Nat.add(growth,h)),
        Equal.sym(Nat,Nat.add(Nat.add(growth,h),shift),Nat.add(growth,Nat.add(h,shift)),A.add_assoc(growth,h,shift)),
        A.add_comm(Nat.add(growth,h),shift)),
      A.le_left(Nat.add(growth,base),32n,Nat.add(growth,Nat.add(h,shift)),Equal.sym(Nat,32n,Nat.add(growth,base),total),b)))

def room(+p: G.Piece,+h: Nat,+shift: Nat, lower: {Nat.is_le(Nat.sub(base(p),h),shift) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(32n,shift),Nat.add(rise(p),h)) == True{} : Bool}:
  match p:
    case G.I{}: space(4n,28n,h,shift,{==},lower)
    case G.O{}: space(2n,30n,h,shift,{==},lower)
    case G.S{}: space(2n,30n,h,shift,{==},lower)
    case G.Z{}: space(2n,30n,h,shift,{==},lower)
    case G.T{}: space(2n,30n,h,shift,{==},lower)
    case G.L{}: space(2n,30n,h,shift,{==},lower)
    case G.J{}: space(2n,30n,h,shift,{==},lower)

def sprite_column(+p: G.Piece,+shape_col: U32,+h: Nat,+shift: Nat,
  bounded: {Nat.is_le(G.height(G.packed_cells(shape_col)),32n) == True{} : Bool},
  room: {Nat.is_le(Nat.sub(32n,shift),Nat.add(rise(p),h)) == True{} : Bool}) ->
  Fits(U32.shrn(G.packed_cells(shape_col),shift),Nat.add(rise(p),h)):
  +bits = G.packed_cells(shape_col)
  %Equal.sym(Nat,G.height(U32.shrn(bits,shift)),Nat.sub(G.height(bits),shift),Shift.shrn(shift,bits)) :
    {Nat.is_le(_,Nat.add(rise(p),h)) == True{} : Bool}
  A.le_trans(Nat.sub(G.height(bits),shift),Nat.sub(32n,shift),Nat.add(rise(p),h),
    Drop.sub_mono(G.height(bits),shift,32n,shift,bounded,A.le_refl(shift)),room)

def merge_col(+p: G.Piece,+old: U32,+shape_col: U32,+h: Nat,+shift: Nat, within: Fits(old,h),
  bounded: {Nat.is_le(G.height(G.packed_cells(shape_col)),32n) == True{} : Bool},
  room: {Nat.is_le(Nat.sub(32n,shift),Nat.add(rise(p),h)) == True{} : Bool}) ->
  Fits(U32.or(old,U32.shrn(G.packed_cells(shape_col),shift)),Nat.add(rise(p),h)):
  +added = U32.shrn(G.packed_cells(shape_col),shift)
  %Equal.sym(Nat,G.height(U32.or(old,added)),Nat.max(G.height(old),G.height(added)),Height.column_or(old,added)) :
    {Nat.is_le(_,Nat.add(rise(p),h)) == True{} : Bool}
  Max.max_bound(G.height(old),G.height(added),Nat.add(rise(p),h),
    A.le_trans(G.height(old),h,Nat.add(rise(p),h),within,A.add_right(0n,rise(p),h,A.zero_le(rise(p)))),
    sprite_column(p,shape_col,h,shift,bounded,room))

def merged_strip(+p: G.Piece,+w: G.Window4,+h: Nat,strip: Strip(p,w,h),
  +room: {Nat.is_le(Nat.sub(32n,P.landing_shift(w,G.shape(p,rotation(p)))),Nat.add(rise(p),h)) == True{} : Bool}) ->
  Strip(p,G.place_window(w,G.shape(p,rotation(p))),Nat.add(rise(p),h)):
  match p w:
    case G.O{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      +sh = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.O{},rotation(G.O{})))
      (merge_col(G.O{},a,G.col_1100(),h,sh,ha,{==},room),
       merge_col(G.O{},b,G.col_1100(),h,sh,hb,{==},room),
       merge_col(G.O{},c,0,h,sh,hc,{==},room))
    case G.I{} G.Window4{+a,+b,+c,+d}:
      +sh = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.I{},rotation(G.I{})))
      merge_col(G.I{},a,G.col_1111(),h,sh,strip,{==},room)
    case G.S{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      +sh = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.S{},rotation(G.S{})))
      (merge_col(G.S{},a,G.col_0100(),h,sh,ha,{==},room),
       merge_col(G.S{},b,G.col_1100(),h,sh,hb,{==},room),
       merge_col(G.S{},c,G.col_1000(),h,sh,hc,{==},room))
    case G.Z{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      +sh = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.Z{},rotation(G.Z{})))
      (merge_col(G.Z{},a,G.col_1000(),h,sh,ha,{==},room),
       merge_col(G.Z{},b,G.col_1100(),h,sh,hb,{==},room),
       merge_col(G.Z{},c,G.col_0100(),h,sh,hc,{==},room))
    case G.T{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      +sh = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.T{},rotation(G.T{})))
      (merge_col(G.T{},a,G.col_1000(),h,sh,ha,{==},room),
       merge_col(G.T{},b,G.col_1100(),h,sh,hb,{==},room),
       merge_col(G.T{},c,G.col_1000(),h,sh,hc,{==},room))
    case G.J{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      +sh = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.J{},rotation(G.J{})))
      (merge_col(G.J{},a,G.col_1100(),h,sh,ha,{==},room),
       merge_col(G.J{},b,G.col_0100(),h,sh,hb,{==},room),
       merge_col(G.J{},c,G.col_0100(),h,sh,hc,{==},room))
    case G.L{} G.Window4{+a,+b,+c,+d}:
      (ha,hb,hc) = strip
      +sh = P.landing_shift(G.Window4{a,b,c,d},G.shape(G.L{},rotation(G.L{})))
      (merge_col(G.L{},a,G.col_0100(),h,sh,ha,{==},room),
       merge_col(G.L{},b,G.col_0100(),h,sh,hb,{==},room),
       merge_col(G.L{},c,G.col_1100(),h,sh,hc,{==},room))

def fits(p: G.Piece) -> {Nat.is_le(start(p),Nat.sub(10n,P.shape_width(G.shape(p,rotation(p))))) == True{} : Bool}:
  match p:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.J{}: {==}
    case G.L{}: {==}

def placed(+p: G.Piece,+w: G.Window4,+h: Nat,before: Strip(p,w,h),contact: Strip(p,w,h)) ->
  Strip(p,G.place_window(w,G.shape(p,rotation(p))),Nat.add(rise(p),h)):
  merged_strip(p,w,h,before,room(p,h,P.landing_shift(w,G.shape(p,rotation(p))),
    shift_bound(G.shape(p,rotation(p)),w,h,base(p),supported(p,w,h,contact))))

def from_one(+a: U32,+b: U32,+c: U32,+d: U32,+h: Nat,+fit: Fits(a,h)) ->
  Strip(G.I{},G.place_window(G.Window4{a,b,c,d},G.shape(G.I{},G.R90{})),4n+h):
  placed(G.I{},G.Window4{a,b,c,d},h,fit,fit)

def two_uses(+p: G.Piece,+w: G.Window4,+h: Nat,bounds: Strip(p,w,h)) ->
  Strip(p,G.place_window(w,G.shape(p,rotation(p))),Nat.add(rise(p),h)):
  match p w:
    case G.I{} G.Window4{a,b,c,d}: from_one(a,b,c,d,h,bounds)
    case G.O{} G.Window4{+a,+b,+c,+d}:
      (x,y,z) = bounds
      +ha = {x : Fits(a,h)}
      +hb = {y : Fits(b,h)}
      +hc = {z : Fits(c,h)}
      placed(G.O{},G.Window4{a,b,c,d},h,(ha,hb,hc),(ha,hb,hc))
    case G.S{} G.Window4{+a,+b,+c,+d}:
      (x,y,z) = bounds
      +ha = {x : Fits(a,h)}
      +hb = {y : Fits(b,h)}
      +hc = {z : Fits(c,h)}
      placed(G.S{},G.Window4{a,b,c,d},h,(ha,hb,hc),(ha,hb,hc))
    case G.Z{} G.Window4{+a,+b,+c,+d}:
      (x,y,z) = bounds
      +ha = {x : Fits(a,h)}
      +hb = {y : Fits(b,h)}
      +hc = {z : Fits(c,h)}
      placed(G.Z{},G.Window4{a,b,c,d},h,(ha,hb,hc),(ha,hb,hc))
    case G.T{} G.Window4{+a,+b,+c,+d}:
      (x,y,z) = bounds
      +ha = {x : Fits(a,h)}
      +hb = {y : Fits(b,h)}
      +hc = {z : Fits(c,h)}
      placed(G.T{},G.Window4{a,b,c,d},h,(ha,hb,hc),(ha,hb,hc))
    case G.L{} G.Window4{+a,+b,+c,+d}:
      (x,y,z) = bounds
      +ha = {x : Fits(a,h)}
      +hb = {y : Fits(b,h)}
      +hc = {z : Fits(c,h)}
      placed(G.L{},G.Window4{a,b,c,d},h,(ha,hb,hc),(ha,hb,hc))
    case G.J{} G.Window4{+a,+b,+c,+d}:
      (x,y,z) = bounds
      +ha = {x : Fits(a,h)}
      +hb = {y : Fits(b,h)}
      +hc = {z : Fits(c,h)}
      placed(G.J{},G.Window4{a,b,c,d},h,(ha,hb,hc),(ha,hb,hc))

# Guarantees: a horizontal pair strip grows by at most two rows per
# assigned placement, and the I strip by at most four. Only occupied
# strip columns enter the hypothesis, including at the right wall.
law first_loss_strip_merge:
  for +p: G.Piece
  for +b: G.Board
  for +h: Nat
  for strip: Strip(p,G.read_window(start(p),b),h)
  Strip(p,G.read_window(start(p),G.merge(b,G.shape(p,rotation(p)),start(p))),Nat.add(rise(p),h))
def first_loss_strip_merge(p,b,h,strip):
  +w = G.read_window(start(p),b)
  %Equal.sym(G.Window4,G.read_window(start(p),G.merge(b,G.shape(p,rotation(p)),start(p))),G.place_window(w,G.shape(p,rotation(p))),
    Frame.merge_window_fit(b,p,rotation(p),start(p),fits(p))) : Strip(p,_,Nat.add(rise(p),h))
  two_uses(p,w,h,strip)
