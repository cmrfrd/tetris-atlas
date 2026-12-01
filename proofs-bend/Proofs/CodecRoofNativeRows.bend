import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecRoofAssemblySweep.bend as SweepProof
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofNativeRowsLaws.bend as Laws

def Laws.codec_roof_native_row_word_cell(row,fixed,columns,column,within):
  match fixed columns column:
    case Nil{} _ k:
      Empty.absurd({False{} == Grid.native_cell(columns,k,row) : Bool},GridProof.below_zero(k,within))
    case Con{Count.Fixed{_,_},rest} Nil{} 0n: {==}
    case Con{Count.Fixed{_,_},rest} Con{_,tail} 0n: {==}
    case Con{Count.Fixed{_,_},rest} Nil{} 1n+k: Laws.codec_roof_native_row_word_cell(row,rest,[],k,within)
    case Con{Count.Fixed{_,_},rest} Con{_,tail} 1n+k: Laws.codec_roof_native_row_word_cell(row,rest,tail,k,within)

def Laws.codec_roof_native_schedule_cell(rows,fixed,columns,depth,column,in_band,in_width):
  match rows depth:
    case 0n k: Empty.absurd({False{} == Grid.native_cell(columns,column,0n) : Bool},GridProof.below_zero(k,in_band))
    case 1n++k 0n:
      +read = Grid.native_cell(columns,column,k)
      Equal.trans(Bool,Cells.bit(Row.width(Row.constraints(k,fixed)),Laws.word(k,fixed,columns),column),read,
        Grid.native_cell(columns,column,Nat.sub(k,0n)),Laws.codec_roof_native_row_word_cell(k,fixed,columns,column,in_width),
        Equal.cong(Nat,Bool,n => Grid.native_cell(columns,column,n),k,Nat.sub(k,0n),
          Equal.sym(Nat,Nat.sub(k,0n),k,A.sub_zero(k))))
    case 1n+k 1n+d: Laws.codec_roof_native_schedule_cell(k,fixed,columns,d,column,in_band,in_width)

def Laws.codec_roof_native_lower_occurrences(rows,tail,limit,fixed,columns,wanted,within):
  Sweep.codec_roof_assembly_sweep_at_bucket(rows,tail,limit,fixed,Laws.words(rows,fixed,columns),wanted,within)

def mask_width(+row: Nat,+fixed: +List<Count.Fixed>) ->
  {Row.width(Row.constraints(row,fixed)) == Laws.fixed_width(fixed) : Nat}:
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{_,_},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Row.width(Row.constraints(row,rest)),Laws.fixed_width(rest),mask_width(row,rest))

def recipe_round_step(+fixed: +List<Count.Fixed>,+remaining: Nat,
  +recipe: Sweep.Rows(1n+remaining,fixed),
  recur: @+rest: Sweep.Rows(remaining,fixed) -> {Laws.recipe_of(remaining,fixed,Laws.grid_of(remaining,fixed,rest)) == rest : Sweep.Rows(remaining,fixed)}) ->
  {Laws.recipe_of(1n+remaining,fixed,Laws.grid_of(1n+remaining,fixed,recipe)) == recipe : Sweep.Rows(1n+remaining,fixed)}:
  (+top,+rest) = recipe
  +native = Laws.fixed_width(fixed)
  +mask = Row.width(Row.constraints(remaining,fixed))
  +head = Grid.fit(mask,native,Grid.fit(native,mask,top))
  +suffix = Laws.recipe_of(remaining,fixed,Laws.grid_of(remaining,fixed,rest))
  +fit = A.le_right(mask,mask,native,mask_width(remaining,fixed),A.le_refl(mask))
  Equal.trans(Sweep.Rows(1n+remaining,fixed),(head,suffix),(top,suffix),(top,rest),
    Equal.cong(Word(mask),Sweep.Rows(1n+remaining,fixed),v => (v,suffix),head,top,
      Grid.codec_roof_grid_fit_roundtrip(mask,native,top,fit)),
    Equal.cong(Sweep.Rows(remaining,fixed),Sweep.Rows(1n+remaining,fixed),v => (top,v),suffix,rest,recur(rest)))

def Laws.codec_roof_native_recipe_roundtrip(rows,fixed,recipe):
  match rows recipe:
    case 0n Unit{}: {==}
    case 1n++k _:
      recipe_round_step(fixed,k,recipe,rest => Laws.codec_roof_native_recipe_roundtrip(k,fixed,rest))

def Laws.codec_roof_native_grid_roundtrip(rows,fixed,grid):
  match rows grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+top,+rest}:
      +native = Laws.fixed_width(fixed)
      +mask = Row.width(Row.constraints(k,fixed))
      +head = Grid.fit(native,mask,Grid.fit(mask,native,top))
      +suffix = Laws.grid_of(k,fixed,Laws.recipe_of(k,fixed,rest))
      +fit = A.le_left(mask,native,mask,mask_width(k,fixed),A.le_refl(mask))
      Equal.trans(Grid.Grid(1n+k,native),Grid.Line{head,suffix},Grid.Line{top,suffix},Grid.Line{top,rest},
        Equal.cong(Word(native),Grid.Grid(1n+k,native),v => Grid.Line{v,suffix},head,top,
          Grid.codec_roof_grid_fit_roundtrip(native,mask,top,fit)),
        Equal.cong(Grid.Grid(k,native),Grid.Grid(1n+k,native),v => Grid.Line{top,v},suffix,rest,
          Laws.codec_roof_native_grid_roundtrip(k,fixed,rest)))

def grid_cell(rows: Nat,+fixed: +List<Count.Fixed>,depth: Nat,+recipe: Sweep.Rows(rows,fixed),+column: Nat,
  within: {Nat.is_lt(column,Laws.fixed_width(fixed)) == True{} : Bool}) ->
  {Grid.cell(rows,Laws.fixed_width(fixed),Laws.grid_of(rows,fixed,recipe),depth,column) ==
    Laws.scheduled_cell(rows,fixed,depth,recipe,column) : Bool}:
  match rows depth:
    case 0n _: {==}
    case 1n+k 0n:
      (top,_) = recipe
      GridProof.fit_cell(Laws.fixed_width(fixed),Row.width(Row.constraints(k,fixed)),top,column,within)
    case 1n+k 1n+d:
      (_,rest) = recipe
      grid_cell(k,fixed,d,rest,column,within)

def Laws.codec_roof_native_recipe_grid_cell(rows,fixed,columns,depth,column,in_band,in_width):
  +recipe = Laws.words(rows,fixed,columns)
  Equal.trans(Bool,Grid.cell(rows,Laws.fixed_width(fixed),Laws.grid_of(rows,fixed,recipe),depth,column),
    Laws.scheduled_cell(rows,fixed,depth,recipe,column),Grid.native_cell(columns,column,Nat.sub(rows,1n+depth)),
    grid_cell(rows,fixed,depth,recipe,column,in_width),
    Laws.codec_roof_native_schedule_cell(rows,fixed,columns,depth,column,in_band,in_width))
