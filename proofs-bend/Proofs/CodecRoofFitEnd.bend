import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place
import ./CodecRoofBandLaws.bend as Band
import ./CodecRoofFitEndLaws.bend as Laws
import ./CodecRoofWindow.bend as Window
import ./Sprite.bend as Sprite

def empty_fit(+left: U32,+right: U32,+shift: Nat) ->
  {Roof.lane_ok(left,Band.landed(0,shift)) == Roof.lane_ok(right,Band.landed(0,shift)) : Bool}:
  %Equal.sym(U32,Band.landed(0,shift),0,Sprite.zero_shift(shift)) : {Roof.lane_ok(left,_) == Roof.lane_ok(right,_) : Bool}
  {==}

def preserve(+left: Game.Window4,+right: Game.Window4,+shape: Game.Shape,
  +head: {Roof.left_lane(left) == Roof.left_lane(right) : U32},
  fits: {Roof.window_ok(left,Place.sprite_window(shape,Nat.sub(Game.height(Roof.left_raw(shape)),Game.height(Roof.left_lane(left))))) ==
    Roof.window_ok(right,Place.sprite_window(shape,Nat.sub(Game.height(Roof.left_raw(shape)),Game.height(Roof.left_lane(left))))) : Bool}) ->
  {Fit.fits(left,shape) == Fit.fits(right,shape) : Bool}:
  +a = Roof.left_lane(left)
  +b = Roof.left_lane(right)
  +shift = Nat.sub(Game.height(Roof.left_raw(shape)),Game.height(a))
  +sprite = Place.sprite_window(shape,shift)
  +enabled = Nat.is_lt(0n,Game.height(a))
  +range = Nat.is_le(shift,Place.empty_shift(shape))
  +middle = Bool.and(enabled,Bool.and(range,Roof.window_ok(right,sprite)))
  Equal.trans(Bool,Fit.fits(left,shape),middle,Fit.fits(right,shape),
    Equal.cong(Bool,Bool,ok => Bool.and(enabled,Bool.and(range,ok)),Roof.window_ok(left,sprite),Roof.window_ok(right,sprite),fits),
    Equal.cong(U32,Bool,col => Bool.and(Nat.is_lt(0n,Game.height(col)),
      Bool.and(Nat.is_le(Nat.sub(Game.height(Roof.left_raw(shape)),Game.height(col)),Place.empty_shift(shape)),
        Roof.window_ok(right,Place.sprite_window(shape,Nat.sub(Game.height(Roof.left_raw(shape)),Game.height(col)))))),a,b,head))

def one(+window: Game.Window4,+a: U32) ->
  {Fit.ending(Laws.right_aligned(1n,window),Game.Shape{a,0,0,0,1n}) == Fit.fits(window,Game.Shape{a,0,0,0,1n}) : Bool}:
  match window:
    case Game.Window4{+w,+x,+y,+z}:
      +shift = Nat.sub(Game.height(Game.packed_cells(a)),Game.height(w))
      +empty = Band.landed(0,shift)
      preserve(Game.Window4{w,0,0,0},Game.Window4{w,x,y,z},Game.Shape{a,0,0,0,1n},{==},
        Window.window_fit(w,0,0,0,w,x,y,z,Band.landed(a,shift),empty,empty,empty,{==},
          empty_fit(0,x,shift),empty_fit(0,y,shift),empty_fit(0,z,shift)))

def two(+window: Game.Window4,+a: U32,+b: U32) ->
  {Fit.ending(Laws.right_aligned(2n,window),Game.Shape{a,b,0,0,2n}) == Fit.fits(window,Game.Shape{a,b,0,0,2n}) : Bool}:
  match window:
    case Game.Window4{+w,+x,+y,+z}:
      +shift = Nat.sub(Game.height(Game.packed_cells(a)),Game.height(w))
      +empty = Band.landed(0,shift)
      preserve(Game.Window4{w,x,0,0},Game.Window4{w,x,y,z},Game.Shape{a,b,0,0,2n},{==},
        Window.window_fit(w,x,0,0,w,x,y,z,Band.landed(a,shift),Band.landed(b,shift),empty,empty,
          {==},{==},empty_fit(0,y,shift),empty_fit(0,z,shift)))

def three(+window: Game.Window4,+a: U32,+b: U32,+c: U32) ->
  {Fit.ending(Laws.right_aligned(3n,window),Game.Shape{a,b,c,0,3n}) == Fit.fits(window,Game.Shape{a,b,c,0,3n}) : Bool}:
  match window:
    case Game.Window4{+w,+x,+y,+z}:
      +shift = Nat.sub(Game.height(Game.packed_cells(a)),Game.height(w))
      preserve(Game.Window4{w,x,y,0},Game.Window4{w,x,y,z},Game.Shape{a,b,c,0,3n},{==},
        Window.window_fit(w,x,y,0,w,x,y,z,Band.landed(a,shift),Band.landed(b,shift),Band.landed(c,shift),Band.landed(0,shift),
          {==},{==},{==},empty_fit(0,z,shift)))

def Laws.codec_roof_fit_ready_at_right_edge(window,piece,rotation):
  match piece rotation:
    case Game.O{} _: two(window,Game.col_1100(),Game.col_1100())
    case Game.I{} Game.R0{}: {==}
    case Game.I{} Game.R90{}: one(window,Game.col_1111())
    case Game.I{} Game.R180{}: {==}
    case Game.I{} Game.R270{}: one(window,Game.col_1111())
    case Game.S{} Game.R0{}: three(window,Game.col_0100(),Game.col_1100(),Game.col_1000())
    case Game.S{} Game.R90{}: two(window,Game.col_1100(),Game.col_0110())
    case Game.S{} Game.R180{}: three(window,Game.col_0100(),Game.col_1100(),Game.col_1000())
    case Game.S{} Game.R270{}: two(window,Game.col_1100(),Game.col_0110())
    case Game.Z{} Game.R0{}: three(window,Game.col_1000(),Game.col_1100(),Game.col_0100())
    case Game.Z{} Game.R90{}: two(window,Game.col_0110(),Game.col_1100())
    case Game.Z{} Game.R180{}: three(window,Game.col_1000(),Game.col_1100(),Game.col_0100())
    case Game.Z{} Game.R270{}: two(window,Game.col_0110(),Game.col_1100())
    case Game.T{} Game.R0{}: three(window,Game.col_1000(),Game.col_1100(),Game.col_1000())
    case Game.T{} Game.R90{}: two(window,Game.col_0100(),Game.col_1110())
    case Game.T{} Game.R180{}: three(window,Game.col_0100(),Game.col_1100(),Game.col_0100())
    case Game.T{} Game.R270{}: two(window,Game.col_1110(),Game.col_0100())
    case Game.L{} Game.R0{}: three(window,Game.col_0100(),Game.col_0100(),Game.col_1100())
    case Game.L{} Game.R90{}: two(window,Game.col_1110(),Game.col_0010())
    case Game.L{} Game.R180{}: three(window,Game.col_1100(),Game.col_1000(),Game.col_1000())
    case Game.L{} Game.R270{}: two(window,Game.col_1000(),Game.col_1110())
    case Game.J{} Game.R0{}: three(window,Game.col_1100(),Game.col_0100(),Game.col_0100())
    case Game.J{} Game.R90{}: two(window,Game.col_0010(),Game.col_1110())
    case Game.J{} Game.R180{}: three(window,Game.col_1000(),Game.col_1000(),Game.col_1100())
    case Game.J{} Game.R270{}: two(window,Game.col_1110(),Game.col_1000())

def gated_empty(+window: Game.Window4,+shape: Game.Shape,off: {Roof.left_lane(window) == 0 : U32}) ->
  {Fit.fits(window,shape) == False{} : Bool}:
  +top = Roof.left_lane(window)
  +shift = Nat.sub(Game.height(Roof.left_raw(shape)),Game.height(top))
  %Equal.sym(U32,top,0,off) : {Bool.and(Nat.is_lt(0n,Game.height(_)),
    Bool.and(Nat.is_le(shift,Place.empty_shift(shape)),Roof.window_ok(window,Place.sprite_window(shape,shift)))) == False{} : Bool}
  {==}

def Laws.codec_roof_fit_empty_anchor(window,shape,off):
  Game.Shape{a,b,c,d,+width} = shape
  gated_empty(Fit.end_window(width,window),Game.Shape{a,b,c,d,width},off)
