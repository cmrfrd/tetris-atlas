import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ./CodecRoofBandLaws.bend as Band
import ./CodecRoofClassLaws.bend as Class
import ./CodecRoofTopFitSupport.bend as Top
import ./CodecRoofWindowLaws.bend as Window

# 458. Four-cell summaries for the fit-only roof filter

def cut(column: U32) -> Nat:
  Nat.sub(Game.height(column),4n)

type SameColumn<-left: U32,-right: U32> is Data:
  SameLane{height: {Game.height(left) == Game.height(right) : Nat},
    upper: {U32.shrn(left,cut(left)) == U32.shrn(right,cut(left)) : U32}}

type SameWindow<-left: Game.Window4,-right: Game.Window4> is Data:
  SameFour{
    first: SameColumn<Window.at(left,0n),Window.at(right,0n)>,
    second: SameColumn<Window.at(left,1n),Window.at(right,1n)>,
    third: SameColumn<Window.at(left,2n),Window.at(right,2n)>,
    fourth: SameColumn<Window.at(left,3n),Window.at(right,3n)>}

# Guarantees: every occupied bit in a packed landed lane lies in its top four rows.
# Why it matters: fit does not need a fifth bit for supporting contact.
law codec_roof_four_cell_band:
  for +raw: U32
  for +shift: Nat
  {Nat.is_le(cut(Band.landed(raw,shift)),U32.ctz(Band.landed(raw,shift))) == True{} : Bool}

# Guarantees: height and the top four cells determine the lane-fit decision, even for an empty lane or height mismatch.
# Why it matters: fit-compatible columns can share a smaller symbol when counting prefixes.
law codec_roof_four_cell_fit:
  for +left: U32
  for +right: U32
  for +raw: U32
  for +shift: Nat
  for same: SameColumn<left,right>
  {Roof.lane_ok(left,Band.landed(raw,shift)) == Roof.lane_ok(right,Band.landed(raw,shift)) : Bool}

# Guarantees: the actual fit-only candidate agrees on two windows with matching four-cell summaries.
# Why it matters: the counted geometry can use those summaries across all column heights, including wall padding.
law codec_roof_four_cell_candidate:
  for +left: Game.Window4
  for +right: Game.Window4
  for +shape: Game.Shape
  for same: SameWindow<left,right>
  {Fit.fits(left,shape) == Fit.fits(right,shape) : Bool}

# Guarantees: equal heights and equal top three cells can conceal the fourth cell needed by a vertical I.
# Why it matters: dropping that fourth cell can change the local fit decision.
law codec_roof_three_cell_fit_counterexample:
  {Game.height(15) == Game.height(14) : Nat}
    & {U32.shrn(15,1n) == U32.shrn(14,1n) : U32}
    & {Roof.lane_ok(15,Band.landed(Game.col_1111(),28n)) == True{} : Bool}
    & {Roof.lane_ok(14,Band.landed(Game.col_1111(),28n)) == False{} : Bool}

# Guarantees: at height 16 or above, the fixed top eight board rows determine the four-cell fit summary.
# Why it matters: lower completions through row 11 can all reuse the same fit decision.
law codec_roof_fit_upper_band:
  for +left: U32
  for +right: U32
  for +tall: {Nat.is_le(16n,Game.height(left)) == True{} : Bool}
  for +upper: {U32.shrn(left,12n) == U32.shrn(right,12n) : U32}
  SameColumn<left,right>

# Guarantees: clearing rows below the fixed top eight preserves the full fit summary of a column of height at least 16.
# Why it matters: the split counter can hand actual geometry decisions to the upper-band representative.
law codec_roof_fit_projected_column:
  for +column: U32
  for tall: {Nat.is_le(16n,Game.height(column)) == True{} : Bool}
  SameColumn<column,Top.keep_upper(column)>

# Guarantees: the existing guarded column reduction also preserves a canonical fit-only decision.
# Why it matters: a native counter can reuse the checked column classes and still charge the original physical bytes.
law codec_roof_fit_guarded_window:
  for +window: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Fit.fits(window,Game.shape(piece,rotation)) ==
    Fit.fits(Class.map_window(33n,window),Game.shape(piece,rotation)) : Bool}
