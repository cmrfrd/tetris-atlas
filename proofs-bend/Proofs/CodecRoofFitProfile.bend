import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place
import ./Arithmetic.bend as A
import ./CodecRoofBand.bend as BandProof
import ./CodecRoofBandDecision.bend as Decision
import ./CodecRoofBandLaws.bend as Band
import ./CodecRoofClass.bend as ClassProof
import ./CodecRoofClassLaws.bend as Class
import ./CodecRoofFitProfileLaws.bend as Laws
import ./CodecRoofProfileLaws.bend as Profile
import ./CodecRoofTop.bend as TopProof
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofWindow.bend as Window
import ./Scan.bend as Scan
import ./Support.bend as Support

def bottom_in_band(+raw: U32,+shift: Nat,+cut: Nat,
  +space: {Nat.is_le(Nat.add(cut,shift),28n) == True{} : Bool},
  active: {U32.is_zero(Band.landed(raw,shift)) == False{} : Bool},
  order: A.RowCut(U32.ctz(Band.landed(raw,shift)),cut)) ->
  {Nat.is_le(cut,U32.ctz(Band.landed(raw,shift))) == True{} : Bool}:
  match order:
    case Inr{within}: within
    case Inl{below}:
      +sprite = Band.landed(raw,shift)
      +low = U32.ctz(sprite)
      +row = Nat.add(low,shift)
      +edge = Nat.add(cut,shift)
      +within = A.le_trans(1n+row,edge,28n,A.add_right(1n+low,cut,shift,A.lt_succ_le(low,cut,below)),space)
      Empty.absurd({Nat.is_le(cut,low) == True{} : Bool},A.false_true(
        Equal.trans(Bool,False{},Cells.cell(sprite,low),True{},
          Equal.sym(Bool,Cells.cell(sprite,low),False{},BandProof.bit_from_band(raw,shift,low,A.le_lt(1n+row,28n,within))),
          Scan.selected(sprite,active))))

def height_cut(+raw: U32,+shift: Nat,+height: Nat,
  exact: {Game.height(Band.landed(raw,shift)) == height : Nat},
  +limit: {Nat.is_le(height,Nat.sub(32n,shift)) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(height,4n),U32.ctz(Band.landed(raw,shift))) == True{} : Bool}:
  match height:
    case 0n: A.zero_le(U32.ctz(Band.landed(raw,shift)))
    case 1n: A.zero_le(U32.ctz(Band.landed(raw,shift)))
    case 2n: A.zero_le(U32.ctz(Band.landed(raw,shift)))
    case 3n: A.zero_le(U32.ctz(Band.landed(raw,shift)))
    case 4n: A.zero_le(U32.ctz(Band.landed(raw,shift)))
    case 5n++rest:
      +sprite = Band.landed(raw,shift)
      +within = Support.add_bound(shift,32n,5n+rest,BandProof.positive_sub_bound(shift,32n,4n+rest,limit),limit)
      +room = A.le_left(Nat.add(shift,5n+rest),Nat.add(5n+rest,shift),32n,A.add_comm(shift,5n+rest),within)
      +active = Window.lane_nonzero(sprite,U32.is_zero(sprite),{==},
        Equal.cong(Nat,Bool,h => Nat.is_lt(0n,h),Game.height(sprite),5n+rest,exact))
      bottom_in_band(raw,shift,1n+rest,room,active,A.cut(U32.ctz(sprite),1n+rest))

def Laws.codec_roof_four_cell_band(raw,shift):
  height_cut(raw,shift,Game.height(Band.landed(raw,shift)),{==},BandProof.landed_height_bound(raw,shift))

def lane_gate(+left: U32,+right: U32,+raw: U32,+shift: Nat,gate: Bool,
  height: {Game.height(left) == Game.height(right) : Nat},
  +exact: {Nat.is_eq(Game.height(left),Game.height(Band.landed(raw,shift))) == gate : Bool},
  upper: {U32.shrn(left,Laws.cut(left)) == U32.shrn(right,Laws.cut(left)) : U32}) ->
  {Roof.lane_ok(left,Band.landed(raw,shift)) == Roof.lane_ok(right,Band.landed(raw,shift)) : Bool}:
  match gate:
    case False{}:
      +sprite = Band.landed(raw,shift)
      +out = Bool.or(U32.is_zero(sprite),False{})
      Equal.trans(Bool,Roof.lane_ok(left,sprite),out,Roof.lane_ok(right,sprite),Decision.failed_fit(left,sprite,exact),
        Equal.sym(Bool,Roof.lane_ok(right,sprite),out,
          Decision.failed_fit(right,sprite,Decision.eq_height_right(Game.height(left),Game.height(right),Game.height(sprite),False{},height,exact))))
    case True{}:
      +sprite = Band.landed(raw,shift)
      +aligned = Decision.eq_nat_sound(Game.height(left),Game.height(sprite),exact)
      +cut = Equal.cong(Nat,Nat,h => Nat.sub(h,4n),Game.height(left),Game.height(sprite),aligned)
      Profile.codec_roof_fit_above_cut(left,right,sprite,Laws.cut(sprite),height,
        Decision.slice_at(left,right,Laws.cut(left),Laws.cut(sprite),cut,upper),Laws.codec_roof_four_cell_band(raw,shift))

def Laws.codec_roof_four_cell_fit(left,right,raw,shift,same):
  Laws.SameLane{height,upper} = same
  lane_gate(left,right,raw,shift,Nat.is_eq(Game.height(left),Game.height(Band.landed(raw,shift))),height,{==},upper)

def same_shift(+left: Game.Window4,+right: Game.Window4,+shape: Game.Shape,+shift: Nat,same: Laws.SameWindow<left,right>) ->
  {Roof.window_ok(left,Place.sprite_window(shape,shift)) == Roof.window_ok(right,Place.sprite_window(shape,shift)) : Bool}:
  match left right shape:
    case Game.Window4{+a,+b,+c,+d} Game.Window4{+p,+q,+s,+t} Game.Shape{+w,+x,+y,+z,_}:
      Laws.SameFour{ap,bq,cs,dt} = same
      Window.window_fit(a,b,c,d,p,q,s,t,Band.landed(w,shift),Band.landed(x,shift),Band.landed(y,shift),Band.landed(z,shift),
        Laws.codec_roof_four_cell_fit(a,p,w,shift,ap),Laws.codec_roof_four_cell_fit(b,q,x,shift,bq),
        Laws.codec_roof_four_cell_fit(c,s,y,shift,cs),Laws.codec_roof_four_cell_fit(d,t,z,shift,dt))

def lane_height(+left: U32,+right: U32,same: Laws.SameColumn<left,right>) ->
  {Game.height(left) == Game.height(right) : Nat}:
  Laws.SameLane{height,_} = same
  height

def Laws.codec_roof_four_cell_candidate(left,right,shape,same):
  match left right:
    case Game.Window4{+a,+b,+c,+d} Game.Window4{+p,+q,+s,+t}:
      Laws.SameFour{+head,second,third,fourth} = same
      +l : Game.Window4 = Game.Window4{a,b,c,d}
      +r : Game.Window4 = Game.Window4{p,q,s,t}
      +height = Game.height(a)
      +other = Game.height(p)
      +max = Game.height(Roof.left_raw(shape))
      +shift = Nat.sub(max,height)
      +sprite = Place.sprite_window(shape,shift)
      +enabled = Nat.is_lt(0n,height)
      +within = Nat.is_le(shift,Place.empty_shift(shape))
      Equal.trans(Bool,Fit.fits(l,shape),Bool.and(enabled,Bool.and(within,Roof.window_ok(r,sprite))),Fit.fits(r,shape),
        Equal.cong(Bool,Bool,ok => Bool.and(enabled,Bool.and(within,ok)),Roof.window_ok(l,sprite),Roof.window_ok(r,sprite),
          same_shift(l,r,shape,shift,Laws.SameFour{head,second,third,fourth})),
        Equal.cong(Nat,Bool,h => Bool.and(Nat.is_lt(0n,h),Bool.and(Nat.is_le(Nat.sub(max,h),Place.empty_shift(shape)),
          Roof.window_ok(r,Place.sprite_window(shape,Nat.sub(max,h))))),height,other,lane_height(a,p,head)))

def Laws.codec_roof_three_cell_fit_counterexample():
  ({==},{==},{==},{==})

def upper_height(+left: U32,+right: U32,
  +tall: {Nat.is_le(16n,Game.height(left)) == True{} : Bool},
  upper: {U32.shrn(left,12n) == U32.shrn(right,12n) : U32}) ->
  {Game.height(left) == Game.height(right) : Nat}:
  +lh = Game.height(left)
  +rh = Game.height(right)
  +a = Nat.sub(lh,12n)
  +b = Nat.sub(rh,12n)
  +same = TopProof.remaining_height(left,right,upper)
  +minimum = A.le_right(4n,a,b,same,A.le_sub(12n,lh,4n,tall))
  +below_left = A.le_trans(12n,16n,lh,{==},tall)
  +below_right = BandProof.positive_sub_bound(12n,rh,3n,minimum)
  Equal.trans(Nat,lh,12n+a,rh,Equal.sym(Nat,12n+a,lh,A.sub_partition(lh,12n,below_left)),
    Equal.trans(Nat,12n+a,12n+b,rh,Equal.cong(Nat,Nat,n => 12n+n,a,b,same),A.sub_partition(rh,12n,below_right)))

def cut_above_lower(+height: Nat,tall: {Nat.is_le(16n,height) == True{} : Bool}) ->
  {Nat.add(Nat.sub(height,16n),12n) == Nat.sub(height,4n) : Nat}:
  +extra = Nat.sub(height,16n)
  Equal.trans(Nat,Nat.add(extra,12n),12n+extra,Nat.sub(height,4n),
    A.add_comm(extra,12n),Equal.cong(Nat,Nat,h => Nat.sub(h,4n),16n+extra,height,A.sub_partition(height,16n,tall)))

def Laws.codec_roof_fit_upper_band(left,right,tall,upper):
  +height = Game.height(left)
  +more = Nat.sub(height,16n)
  +start = Nat.add(more,12n)
  +lhs = U32.shrn(left,12n)
  +rhs = U32.shrn(right,12n)
  +same = Equal.trans(U32,U32.shrn(left,start),U32.shrn(lhs,more),U32.shrn(right,start),
    Equal.sym(U32,U32.shrn(lhs,more),U32.shrn(left,start),TopProof.trim(left,more)),
    Equal.trans(U32,U32.shrn(lhs,more),U32.shrn(rhs,more),U32.shrn(right,start),
      Equal.cong(U32,U32,bits => U32.shrn(bits,more),lhs,rhs,upper),TopProof.trim(right,more)))
  Laws.SameLane{upper_height(left,right,tall,upper),
    Decision.slice_at(left,right,start,Laws.cut(left),cut_above_lower(height,tall),same)}

def Laws.codec_roof_fit_projected_column(column,tall):
  Laws.codec_roof_fit_upper_band(column,Top.keep_upper(column),tall,TopProof.same_upper(column))

def class_fit_at(+left: Game.Window4,+right: Game.Window4,+shape: Game.Shape,+shift: Nat,codes: ClassProof.WindowCodes<left,right,shape,shift>) ->
  {Roof.window_ok(left,Place.sprite_window(shape,shift)) == Roof.window_ok(right,Place.sprite_window(shape,shift)) : Bool}:
  match left right shape:
    case Game.Window4{+a,+b,+c,+d} Game.Window4{+p,+q,+s,+t} Game.Shape{+w,+x,+y,+z,_}:
      ClassProof.Codes{ap,bq,cs,dt} = codes
      Window.window_fit(a,b,c,d,p,q,s,t,Band.landed(w,shift),Band.landed(x,shift),Band.landed(y,shift),Band.landed(z,shift),
        ClassProof.fit_same(a,p,w,shift,ap),ClassProof.fit_same(b,q,x,shift,bq),
        ClassProof.fit_same(c,s,y,shift,cs),ClassProof.fit_same(d,t,z,shift,dt))

def class_fit(+left: Game.Window4,+right: Game.Window4,+shape: Game.Shape,lanes: ClassProof.ShapeLanes(shape),
  exact: {Game.height(Roof.left_lane(left)) == Game.height(Roof.left_lane(right)) : Nat} & Class.WindowMatch(left,right)) ->
  {Fit.fits(left,shape) == Fit.fits(right,shape) : Bool}:
  (height,observed) = exact
  +a = Game.height(Roof.left_lane(left))
  +p = Game.height(Roof.left_lane(right))
  +raw = Roof.left_raw(shape)
  +h = Game.height(raw)
  +shift = Nat.sub(h,a)
  +guard = Nat.is_le(shift,Place.empty_shift(shape))
  +sprite = Place.sprite_window(shape,shift)
  +inside = A.le_lt(shift,32n,A.le_trans(shift,h,32n,A.sub_le(h,a),BandProof.height_bound(raw)))
  +codes = ClassProof.code_window(left,right,shape,shift,inside,lanes,observed)
  Equal.trans(Bool,Fit.fits(left,shape),Bool.and(Nat.is_lt(0n,a),Bool.and(guard,Roof.window_ok(right,sprite))),Fit.fits(right,shape),
    Equal.cong(Bool,Bool,ok => Bool.and(Nat.is_lt(0n,a),Bool.and(guard,ok)),Roof.window_ok(left,sprite),Roof.window_ok(right,sprite),
      class_fit_at(left,right,shape,shift,codes)),
    Equal.cong(Nat,Bool,n => Bool.and(Nat.is_lt(0n,n),Bool.and(Nat.is_le(Nat.sub(h,n),Place.empty_shift(shape)),
      Roof.window_ok(right,Place.sprite_window(shape,Nat.sub(h,n))))),a,p,height))

def Laws.codec_roof_fit_guarded_window(window,piece,rotation):
  Game.Window4{+a,+b,+c,+d} = window
  +reduced = Class.map_window(33n,window)
  class_fit(window,reduced,Game.shape(piece,rotation),ClassProof.canonical(piece,rotation),
    ClassProof.lead_height(window,reduced,(Class.codec_roof_class_representative_exact(a),
      Class.codec_roof_class_representative_exact(b),Class.codec_roof_class_representative_exact(c),
      Class.codec_roof_class_representative_exact(d))))
