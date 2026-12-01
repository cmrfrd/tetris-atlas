import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofBands.bend as BandProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofNativeEligibility.bend as EligibleProof
import ./CodecRoofNativeEligibilityLaws.bend as Eligible
import ./CodecRoofNativeRowsLaws.bend as Sweep
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofBandPrefixLaws.bend as Laws

def shifted_fits(+cut: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) ->
  {Eligible.upper_masks(cut,fixed,columns) == Upper.fits_masks(cut,fixed,Upper.shifted_layout(cut,columns)) : Bool}:
  match fixed columns:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,_}: {==}
    case Con{Count.Fixed{_,_},_} Nil{}: {==}
    case Con{Count.Fixed{+yes,+no},+rest} Con{+head,+tail}:
      +gate = Upper.matches(U32.shrn(head,cut),U32.shrn(yes,cut),U32.shrn(no,cut))
      Equal.cong(Bool,Bool,following => Bool.and(gate,following),Eligible.upper_masks(cut,rest,tail),
        Upper.fits_masks(cut,rest,Upper.shifted_layout(cut,tail)),shifted_fits(cut,rest,tail))

def Laws.codec_roof_bands_prefix_exact(width,low,high,prefix,board,inside):
  +columns = Grid.native_columns(width,Nat.add(low,high),board)
  +fixed = Upper.masks(width,prefix)
  +bottom = Eligible.column_masks(low,fixed,columns)
  +from = Eligible.upper_masks(low,fixed,columns)
  +shifted = Upper.shifted_layout(low,columns)
  +top = Bands.native_upper(width,low,high,board)
  +aligned = Upper.fits_masks(low,fixed,shifted)
  +wanted = Upper.fits_masks(low,fixed,top)
  +same_top = Equal.trans(Bool,from,aligned,wanted,shifted_fits(low,fixed,columns),
    Equal.cong(+List<U32>,Bool,Upper.fits_masks(low,fixed),shifted,top,
      Equal.sym(+List<U32>,top,shifted,Bands.codec_roof_bands_native_upper(width,low,high,board,inside))))
  Equal.trans(Bool,Prefix.observed(width,prefix,columns),Bool.and(bottom,from),Bool.and(bottom,wanted),
    Eligible.codec_roof_native_prefix_band_masks(low,width,prefix,columns),
    Equal.cong(Bool,Bool,b => Bool.and(bottom,b),from,wanted,same_top))

def reverse_inside(rows: Nat,+depth: Nat,within: {Nat.is_lt(depth,rows) == True{} : Bool}) ->
  {Nat.is_lt(Nat.sub(rows,1n+depth),rows) == True{} : Bool}:
  match rows:
    case 0n: Empty.absurd({Nat.is_lt(Nat.sub(0n,1n+depth),0n) == True{} : Bool},GridProof.below_zero(depth,within))
    case 1n++k: A.le_lt(Nat.sub(k,depth),k,A.sub_le(k,depth))

def Laws.codec_roof_bands_sweep_cell(width,low,high,fixed,board,depth,column,inside,in_band,in_width):
  +columns = Grid.native_columns(width,Nat.add(low,high),board)
  +rows = Sweep.grid_of(low,fixed,Sweep.words(low,fixed,columns))
  +bottom = Grid.transpose(width,low,Bands.lower_columns(width,low,high,board))
  +r = Nat.sub(low,1n+depth)
  +native = Grid.native_cell(columns,column,r)
  +cell = Grid.cell(low,width,bottom,r,column)
  Equal.trans(Bool,Grid.cell(low,Sweep.fixed_width(fixed),rows,depth,column),native,cell,
    Sweep.codec_roof_native_recipe_grid_cell(low,fixed,columns,depth,column,in_band,in_width),
    Equal.sym(Bool,cell,native,Bands.codec_roof_bands_native_lower_cell(width,low,high,board,r,column,inside,reverse_inside(low,depth,in_band))))
