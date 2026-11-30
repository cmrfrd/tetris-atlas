import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofClass.bend as Class
import ../Tetris/Equality.bend as In
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBandDecision.bend as NatProof
import ./CodecRoofClassLaws.bend as Laws
import ../Tetris/CodecRoofProfile.bend as Reader
import ./Equality.bend as Eq
import ./Scan.bend as Scan
import ../Tetris/Placement.bend as Place
import ./CodecRoofBand.bend as Bounds
import ./CodecRoofBandLaws.bend as Band
import ./CodecRoofWindow.bend as Win
import ./CodecRoofWindowLaws.bend as Window

def select_shift(+shift: Nat, +bound: Nat, +side: A.RowCut(shift, bound),
  +left: U32, +right: U32, +raw: U32,
  limit: {Nat.is_lt(shift, 1n+bound) == True{} : Bool},
  top: {U32.is_eq(Class.observe(left, raw, bound), Class.observe(right, raw, bound)) == True{} : Bool},
  lower: {Nat.is_lt(shift, bound) == True{} : Bool} -> Laws.Observation(left, right, raw, shift)) ->
  Laws.Observation(left, right, raw, shift):
  match side:
    case Inl{small}: lower(small)
    case Inr{after}:
      +same = A.le_antisymm(shift, bound, A.lt_succ_le(shift, 1n+bound, limit), after)
      +pl = Class.observe(left, raw, shift)
      +ql = Class.observe(left, raw, bound)
      +pr = Class.observe(right, raw, shift)
      +qr = Class.observe(right, raw, bound)
      Equal.trans(U32, pl, ql, pr,
        Equal.cong(Nat, U32, at => Class.observe(left, raw, at), shift, bound, same),
        Equal.trans(U32, ql, qr, pr, Eq.column_sound(ql, qr, top),
          Equal.cong(Nat, U32, at => Class.observe(right, raw, at), bound, shift, Equal.sym(Nat, shift, bound, same))))

def checked_shift(+count: Nat, +left: U32, +right: U32, +raw: U32, +shift: Nat,
  limit: {Nat.is_lt(shift, count) == True{} : Bool},
  +checked: {Class.shifts(count, left, right, raw) == True{} : Bool}) -> Laws.Observation(left, right, raw, shift):
  match count:
    case 0n: Empty.absurd(Laws.Observation(left, right, raw, shift), Scan.lt_zero(shift,limit))
    case 1n+k:
      +top = U32.is_eq(Class.observe(left, raw, k), Class.observe(right, raw, k))
      +lower = Class.shifts(k, left, right, raw)
      select_shift(shift,k,A.cut(shift,k),left,right,raw,limit,Eq.and_left(top,lower,checked),
        small => checked_shift(k,left,right,raw,shift,small,Eq.and_right(top,lower,checked)))

def checked_lane(+count: Nat,+entries: +List<U32>, +left: U32, +right: U32, +raw: U32, +shift: Nat,
  member: In.Member(U32,raw,entries), +limit: {Nat.is_lt(shift,count) == True{} : Bool},
  +yes: {Class.compare_lanes(count,entries,left,right) == True{} : Bool}) -> Laws.Observation(left,right,raw,shift):
  match entries member:
    case Nil{} _: Empty.absurd(Laws.Observation(left,right,raw,shift),member)
    case Con{+head,+rest} Inl{+at}:
      +checked = Eq.and_left(Class.shifts(count,left,right,head),Class.compare_lanes(count,rest,left,right),yes)
      +same = checked_shift(count,left,right,head,shift,limit,checked)
      Equal.trans(U32, Class.observe(left, raw, shift), Class.observe(left, head, shift), Class.observe(right, raw, shift),
        Equal.cong(U32,U32,lane => Class.observe(left,lane,shift),raw,head,at),
        Equal.trans(U32, Class.observe(left, head, shift), Class.observe(right, head, shift), Class.observe(right, raw, shift),
          same, Equal.cong(U32,U32,lane => Class.observe(right,lane,shift),head,raw,Equal.sym(U32,raw,head,at))))
    case Con{+head,+rest} Inr{next}:
      checked_lane(count,rest,left,right,raw,shift,next,limit,
        Eq.and_right(Class.shifts(count,left,right,head),Class.compare_lanes(count,rest,left,right),yes))

def checked_columns(+count: Nat,+left: U32,+right: U32,
  heights: {Nat.is_eq(Game.height(left),Game.height(right)) == True{} : Bool},
  observations: {Class.compare_lanes(count,Class.lanes(),left,right) == True{} : Bool}) -> Laws.ColumnAt(count,left,right):
  (NatProof.eq_nat_sound(Game.height(left),Game.height(right),heights),
    +raw => +shift => member => limit =>
      checked_lane(count,Class.lanes(),left,right,raw,shift,member,limit,observations))

def selected(+count: Nat,+flag: Bool,+left: U32,+right: U32,
  +seen: {Bool.and(Nat.is_eq(Game.height(left),Game.height(right)),Class.compare_lanes(count,Class.lanes(),left,right)) == flag : Bool}) ->
  Laws.ColumnAt(count,left,Class.select(flag,left,right)):
  match flag:
    case False{}: ({==}, raw => shift => member => limit => {==})
    case True{}:
      checked_columns(count,left,right,
        Eq.and_left(Nat.is_eq(Game.height(left),Game.height(right)),Class.compare_lanes(count,Class.lanes(),left,right),seen),
        Eq.and_right(Nat.is_eq(Game.height(left),Game.height(right)),Class.compare_lanes(count,Class.lanes(),left,right),seen))

def choose_exact(+count: Nat,+raw: U32,+candidate: U32) -> Laws.ColumnAt(count,raw,Class.choose(count,raw,candidate)):
  selected(count,Class.agrees_at(count,raw,candidate),raw,candidate,{==})

def representative_at(+count: Nat,+raw: U32) -> Laws.ColumnAt(count,raw,Class.representative_at(count,raw)):
  choose_exact(count,raw,Reader.filled(Reader.read(raw)))

def Laws.codec_roof_class_representative_exact(raw):
  representative_at(33n,raw)

def active(code: U32) -> Bool:
  Bool.not(U32.is_zero(code))

def order(code: U32) -> Cmp:
  match code:
    case 1: LT{}
    case 2: EQ{}
    case _: GT{}

def active_code(+tag: Cmp) -> {active(Class.order_code(tag)) == True{} : Bool}:
  match tag:
    case LT{}: {==}
    case EQ{}: {==}
    case GT{}: {==}

def order_code(+tag: Cmp) -> {order(Class.order_code(tag)) == tag : Cmp}:
  match tag:
    case LT{}: {==}
    case EQ{}: {==}
    case GT{}: {==}

def decode_active(+fits: Bool, +column: U32, +raw: U32, +shift: Nat) ->
  {active(Class.accepted(fits,column,raw,shift)) == fits : Bool}:
  match fits:
    case False{}: {==}
    case True{}: active_code(Nat.cmp(Class.distance(column,raw,shift),shift))

def fit_same(+left: U32, +right: U32, +raw: U32, +shift: Nat, seen: Laws.Observation(left,right,raw,shift)) ->
  {Roof.lane_ok(left,Band.landed(raw,shift)) == Roof.lane_ok(right,Band.landed(raw,shift)) : Bool}:
  +a = Class.observe(left,raw,shift)
  +b = Class.observe(right,raw,shift)
  +l = Roof.lane_ok(left,Band.landed(raw,shift))
  +r = Roof.lane_ok(right,Band.landed(raw,shift))
  Equal.trans(Bool,l,active(a),r,Equal.sym(Bool,active(a),l,decode_active(l,left,raw,shift)),
    Equal.trans(Bool,active(a),active(b),r,Equal.cong(U32,Bool,active,a,b,seen),decode_active(r,right,raw,shift)))

def decode_order(+column: U32, +raw: U32, +shift: Nat, fits: {Roof.lane_ok(column,Band.landed(raw,shift)) == True{} : Bool}) ->
  {order(Class.observe(column,raw,shift)) == Nat.cmp(Class.distance(column,raw,shift),shift) : Cmp}:
  +from = Class.observe(column,raw,shift)
  +tag = Nat.cmp(Class.distance(column,raw,shift),shift)
  Equal.trans(Cmp,order(from),order(Class.order_code(tag)),tag,
    Equal.cong(Bool,Cmp,b => order(Class.accepted(b,column,raw,shift)),Roof.lane_ok(column,Band.landed(raw,shift)),True{},fits),
    order_code(tag))

def order_same(+left: U32, +right: U32, +raw: U32, +shift: Nat,
  +seen: Laws.Observation(left,right,raw,shift), +fits: {Roof.lane_ok(left,Band.landed(raw,shift)) == True{} : Bool}) ->
  {Nat.cmp(Class.distance(left,raw,shift),shift) == Nat.cmp(Class.distance(right,raw,shift),shift) : Cmp}:
  +a = Class.observe(left,raw,shift)
  +b = Class.observe(right,raw,shift)
  +l = Nat.cmp(Class.distance(left,raw,shift),shift)
  +r = Nat.cmp(Class.distance(right,raw,shift),shift)
  +lf = Roof.lane_ok(left,Band.landed(raw,shift))
  +rf = Roof.lane_ok(right,Band.landed(raw,shift))
  +rfits = Equal.trans(Bool,rf,lf,True{},Equal.sym(Bool,lf,rf,fit_same(left,right,raw,shift,seen)),fits)
  Equal.trans(Cmp,l,order(a),r,Equal.sym(Cmp,order(a),l,decode_order(left,raw,shift,fits)),
    Equal.trans(Cmp,order(a),order(b),r,Equal.cong(U32,Cmp,order,a,b,seen),decode_order(right,raw,shift,rfits)))

def contact(+l: Game.Window4, +shape: Game.Shape, +shift: Nat) -> Bool:
  Nat.is_eq(shift,Place.landing_shift(Roof.erase_window(l,Place.sprite_window(shape,shift)),shape))

def raw_at(shape: Game.Shape, slot: Nat) -> U32:
  match shape slot:
    case Game.Shape{a,b,c,d,_} 0n: a
    case Game.Shape{a,b,c,d,_} 1n: b
    case Game.Shape{a,b,c,d,_} 2n: c
    case Game.Shape{a,b,c,d,_} _: d

type WindowCodes<-l: Game.Window4, -r: Game.Window4, -shape: Game.Shape, -shift: Nat> is Data:
  Codes{
    first: Laws.Observation(Window.at(l,0n),Window.at(r,0n),raw_at(shape,0n),shift),
    second: Laws.Observation(Window.at(l,1n),Window.at(r,1n),raw_at(shape,1n),shift),
    third: Laws.Observation(Window.at(l,2n),Window.at(r,2n),raw_at(shape,2n),shift),
    fourth: Laws.Observation(Window.at(l,3n),Window.at(r,3n),raw_at(shape,3n),shift)
  }

def WindowFits(+l: Game.Window4, +shape: Game.Shape, +shift: Nat) -> Type:
  Game.Window4{a,b,c,d} = l
  Game.Shape{x,y,z,t,_} = shape
  Win.FitsFour(Roof.lane_ok(a,Band.landed(x,shift)), Roof.lane_ok(b,Band.landed(y,shift)),
    Roof.lane_ok(c,Band.landed(z,shift)), Roof.lane_ok(d,Band.landed(t,shift)))

def contact_parts(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape, +shift: Nat, codes: WindowCodes<l,r,shape,shift>,
  fits: WindowFits(l,shape,shift)) -> {contact(l,shape,shift) == contact(r,shape,shift) : Bool}:
  match l r shape:
    case Game.Window4{+a,+b,+c,+d} Game.Window4{+p,+q,+r1,+s} Game.Shape{+x,+y,+z,+t,width}:
      Codes{ap,bq,cr,ds} = codes
      (fa,fb,fc,fd) = fits
      +first = Place.landing_shift(Roof.erase_window(l,Place.sprite_window(shape,shift)),shape)
      +second = Place.landing_shift(Roof.erase_window(r,Place.sprite_window(shape,shift)),shape)
      Win.same_root(shift,first,second,
        Win.cmp_four_same(shift,Class.distance(a,x,shift),Class.distance(b,y,shift),Class.distance(c,z,shift),Class.distance(d,t,shift),
          Class.distance(p,x,shift),Class.distance(q,y,shift),Class.distance(r1,z,shift),Class.distance(s,t,shift),
          order_same(a,p,x,shift,ap,fa),order_same(b,q,y,shift,bq,fb),order_same(c,r1,z,shift,cr,fc),order_same(d,s,t,shift,ds,fd)))

def contact_same(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape, +shift: Nat, codes: WindowCodes<l,r,shape,shift>,
  fits: {Roof.window_ok(l,Place.sprite_window(shape,shift)) == True{} : Bool}) ->
  {contact(l,shape,shift) == contact(r,shape,shift) : Bool}:
  match l shape:
    case Game.Window4{+a,+b,+c,+d} Game.Shape{+x,+y,+z,+t,width}:
      contact_parts(l,r,shape,shift,codes,Win.known_four(Roof.lane_ok(a,Band.landed(x,shift)), Roof.lane_ok(b,Band.landed(y,shift)),
        Roof.lane_ok(c,Band.landed(z,shift)), Roof.lane_ok(d,Band.landed(t,shift)), fits))

def shift_same(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape, +shift: Nat, codes: WindowCodes<l,r,shape,shift>) ->
  {Roof.at_shift(l,shape,shift) == Roof.at_shift(r,shape,shift) : Bool}:
  match l r shape:
    case Game.Window4{+a,+b,+c,+d} Game.Window4{+p,+q,+r1,+s} Game.Shape{+x,+y,+z,+t,width}:
      Codes{+ap,+bq,+cr,+ds} = codes
      +allowed = Nat.is_le(shift,Place.empty_shift(shape))
      +lf = Roof.window_ok(l,Place.sprite_window(shape,shift))
      +rf = Roof.window_ok(r,Place.sprite_window(shape,shift))
      +lc = contact(l,shape,shift)
      +rc = contact(r,shape,shift)
      +same = Win.window_fit(a,b,c,d,p,q,r1,s,Band.landed(x,shift),Band.landed(y,shift),Band.landed(z,shift),Band.landed(t,shift),
        fit_same(a,p,x,shift,ap),fit_same(b,q,y,shift,bq),fit_same(c,r1,z,shift,cr),fit_same(d,s,t,shift,ds))
      Equal.cong(Bool,Bool,ok => Bool.and(allowed,ok),Bool.and(lf,lc),Bool.and(rf,rc),
        Win.gate_pair(lf,rf,lc,rc,lf,{==},same,fit => contact_same(l,r,shape,shift,Codes{ap,bq,cr,ds},fit)))

def Listed(+raw: U32) -> Data:
  In.Member(U32,raw,Class.lanes())

def listed_empty() -> Listed(0):
  Inl{{==}}

def listed_1000() -> Listed(Game.col_1000()):
  Inr{Inl{{==}}}

def listed_1100() -> Listed(Game.col_1100()):
  Inr{Inr{Inl{{==}}}}

def listed_0100() -> Listed(Game.col_0100()):
  Inr{Inr{Inr{Inl{{==}}}}}

def listed_1111() -> Listed(Game.col_1111()):
  Inr{Inr{Inr{Inr{Inl{{==}}}}}}

def listed_0110() -> Listed(Game.col_0110()):
  Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}

def listed_1110() -> Listed(Game.col_1110()):
  Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}

def listed_0010() -> Listed(Game.col_0010()):
  Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}

def ShapeLanes(shape: Game.Shape) -> Type:
  Game.Shape{a,b,c,d,_} = shape
  Listed(a) & Listed(b) & Listed(c) & Listed(d)

def canonical(+piece: Game.Piece, +rotation: Game.Rotation) -> ShapeLanes(Game.shape(piece,rotation)):
  match piece rotation:
    case Game.O{} _: (listed_1100(), listed_1100(), listed_empty(), listed_empty())
    case Game.I{} Game.R0{}: (listed_1000(), listed_1000(), listed_1000(), listed_1000())
    case Game.I{} Game.R90{}: (listed_1111(), listed_empty(), listed_empty(), listed_empty())
    case Game.I{} Game.R180{}: (listed_1000(), listed_1000(), listed_1000(), listed_1000())
    case Game.I{} Game.R270{}: (listed_1111(), listed_empty(), listed_empty(), listed_empty())
    case Game.S{} Game.R0{}: (listed_0100(), listed_1100(), listed_1000(), listed_empty())
    case Game.S{} Game.R90{}: (listed_1100(), listed_0110(), listed_empty(), listed_empty())
    case Game.S{} Game.R180{}: (listed_0100(), listed_1100(), listed_1000(), listed_empty())
    case Game.S{} Game.R270{}: (listed_1100(), listed_0110(), listed_empty(), listed_empty())
    case Game.Z{} Game.R0{}: (listed_1000(), listed_1100(), listed_0100(), listed_empty())
    case Game.Z{} Game.R90{}: (listed_0110(), listed_1100(), listed_empty(), listed_empty())
    case Game.Z{} Game.R180{}: (listed_1000(), listed_1100(), listed_0100(), listed_empty())
    case Game.Z{} Game.R270{}: (listed_0110(), listed_1100(), listed_empty(), listed_empty())
    case Game.T{} Game.R0{}: (listed_1000(), listed_1100(), listed_1000(), listed_empty())
    case Game.T{} Game.R90{}: (listed_0100(), listed_1110(), listed_empty(), listed_empty())
    case Game.T{} Game.R180{}: (listed_0100(), listed_1100(), listed_0100(), listed_empty())
    case Game.T{} Game.R270{}: (listed_1110(), listed_0100(), listed_empty(), listed_empty())
    case Game.L{} Game.R0{}: (listed_0100(), listed_0100(), listed_1100(), listed_empty())
    case Game.L{} Game.R90{}: (listed_1110(), listed_0010(), listed_empty(), listed_empty())
    case Game.L{} Game.R180{}: (listed_1100(), listed_1000(), listed_1000(), listed_empty())
    case Game.L{} Game.R270{}: (listed_1000(), listed_1110(), listed_empty(), listed_empty())
    case Game.J{} Game.R0{}: (listed_1100(), listed_0100(), listed_0100(), listed_empty())
    case Game.J{} Game.R90{}: (listed_0010(), listed_1110(), listed_empty(), listed_empty())
    case Game.J{} Game.R180{}: (listed_1000(), listed_1000(), listed_1100(), listed_empty())
    case Game.J{} Game.R270{}: (listed_1110(), listed_1000(), listed_empty(), listed_empty())

def code_window(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape, +shift: Nat,
  +bound: {Nat.is_lt(shift,33n) == True{} : Bool}, lanes: ShapeLanes(shape), same: Laws.WindowMatch(l,r)) ->
  WindowCodes<l,r,shape,shift>:
  match l r shape:
    case Game.Window4{a,b,c,d} Game.Window4{p,q,r1,s} Game.Shape{+x,+y,+z,+t,width}:
      (mx,my,mz,mt) = lanes
      ((_, first), (_, second), (_, third), (_, fourth)) = same
      Codes{first(x,shift,mx,bound),second(y,shift,my,bound),third(z,shift,mz,bound),fourth(t,shift,mt,bound)}

def lead_height(+l: Game.Window4, +r: Game.Window4, same: Laws.WindowMatch(l,r)) ->
  {Game.height(Roof.left_lane(l)) == Game.height(Roof.left_lane(r)) : Nat} & Laws.WindowMatch(l,r):
  match l r:
    case Game.Window4{a,b,c,d} Game.Window4{p,q,r1,s}:
      ((+first, test), bq, cr, ds) = same
      (first, ((first,test), bq, cr, ds))

def anchor_same(+l: Game.Window4, +r: Game.Window4, +shape: Game.Shape,
  lanes: ShapeLanes(shape), combined: {Game.height(Roof.left_lane(l)) == Game.height(Roof.left_lane(r)) : Nat} & Laws.WindowMatch(l,r)) ->
  {Roof.candidate(l,shape) == Roof.candidate(r,shape) : Bool}:
  (height,same) = combined
  +p = Game.height(Roof.left_lane(l))
  +q = Game.height(Roof.left_lane(r))
  +raw = Roof.left_raw(shape)
  +maximum = Game.height(raw)
  +shift = Nat.sub(maximum,p)
  +below = A.le_lt(shift,32n,A.le_trans(shift,maximum,32n,A.sub_le(maximum,p),Bounds.height_bound(raw)))
  +seen = code_window(l,r,shape,shift,below,lanes,same)
  +shared = Bool.and(Nat.is_lt(0n,p),Roof.at_shift(r,shape,shift))
  Equal.trans(Bool,Roof.candidate(l,shape),shared,Roof.candidate(r,shape),
    Equal.cong(Bool,Bool,ok => Bool.and(Nat.is_lt(0n,p),ok),Roof.at_shift(l,shape,shift),Roof.at_shift(r,shape,shift),
      shift_same(l,r,shape,shift,seen)),
    Equal.cong(Nat,Bool,at => Bool.and(Nat.is_lt(0n,at), Roof.at_shift(r,shape,Nat.sub(maximum,at))),p,q,height))

def Laws.codec_roof_class_candidate_exact(left, right, piece, rotation, same):
  anchor_same(left,right,Game.shape(piece,rotation),canonical(piece,rotation),lead_height(left,right,same))

def restrict_observations(+largest: Nat,+raw: U32,+enough: {Nat.is_le(32n,largest) == True{} : Bool},
  observed: Laws.ColumnAt(1n+largest,raw,Class.representative_at(1n+largest,raw))) ->
  Laws.Column(raw,Class.representative_at(1n+largest,raw)):
  (height,test) = observed
  (height,+lane => +shift => member => below => test(lane,shift,member,
    A.le_lt(shift,largest,A.le_trans(shift,32n,largest,A.lt_succ_le(shift,33n,below),enough))))

def enough_observations(+largest: Nat,+raw: U32,+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  Laws.Column(raw,Class.representative_at(1n+largest,raw)):
  restrict_observations(largest,raw,enough,representative_at(1n+largest,raw))

def Laws.codec_roof_class_reduce_at_exact(largest,window,piece,rotation,enough):
  Game.Window4{+a,+b,+c,+d} = window
  Laws.codec_roof_class_candidate_exact(window,Laws.map_window(1n+largest,window),piece,rotation,
    (enough_observations(largest,a,enough),enough_observations(largest,b,enough),
      enough_observations(largest,c,enough),enough_observations(largest,d,enough)))

def Laws.codec_roof_class_reduce_exact(window,piece,rotation):
  Laws.codec_roof_class_reduce_at_exact(32n,window,piece,rotation,{==})
