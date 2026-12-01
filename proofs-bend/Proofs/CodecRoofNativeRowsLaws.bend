import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPhysicalRowLaws.bend as Row

# 200. Native column view of the exact lower sweep

def word(+row: Nat,+fixed: +List<Count.Fixed>,columns: +List<U32>) -> Word(Row.width(Row.constraints(row,fixed))):
  match fixed columns:
    case Nil{} _: WNil{}
    case Con{Count.Fixed{_,_},rest} Nil{}: WCon{False{},word(row,rest,[])}
    case Con{Count.Fixed{_,_},rest} Con{bits,tail}: WCon{Cells.cell(bits,row),word(row,rest,tail)}

def words(rows: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Sweep.Rows(rows,fixed):
  match rows:
    case 0n: Unit{}
    case 1n++k: (word(k,fixed,columns),words(k,fixed,columns))

# Guarantees: the row supplied to the sweep reads the same physical cells as the native column masks at every offset covered by the mask list.
# Why it matters: the native columns use bottom-origin row indices and the typed sweep reads those exact indices.
law codec_roof_native_row_word_cell:
  for +row: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +column: Nat
  for within: {Nat.is_lt(column,List.length(&2,Count.Fixed,fixed)) == True{} : Bool}
  {Cells.bit(Row.width(Row.constraints(row,fixed)),word(row,fixed,columns),column) == Grid.native_cell(columns,column,row) : Bool}

def scheduled_cell(rows: Nat,+fixed: +List<Count.Fixed>,depth: Nat,recipe: Sweep.Rows(rows,fixed),+column: Nat) -> Bool:
  match rows depth:
    case 0n _: False{}
    case 1n+k 0n:
      (top,_) = recipe
      Cells.bit(Row.width(Row.constraints(k,fixed)),top,column)
    case 1n+k 1n+d:
      (_,rest) = recipe
      scheduled_cell(k,fixed,d,rest,column)

# Guarantees: the native recipe visits the top row of the lower band first and reads every subsequent row at its correct physical index.
# Why it matters: reversing the row order or shifting the cut would change which prefix bits constrain each board.
law codec_roof_native_schedule_cell:
  for +rows: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +depth: Nat
  for +column: Nat
  for +in_band: {Nat.is_lt(depth,rows) == True{} : Bool}
  for +in_width: {Nat.is_lt(column,List.length(&2,Count.Fixed,fixed)) == True{} : Bool}
  {scheduled_cell(rows,fixed,depth,words(rows,fixed,columns),column) ==
    Grid.native_cell(columns,column,Nat.sub(rows,1n+depth)) : Bool}

# Guarantees: exact lower sweep membership applies to the row sequence read directly from the codec's U32 column masks.
# Why it matters: callers can use positioned column data without constructing the proof's row words.
law codec_roof_native_lower_occurrences:
  for +rows: Nat
  for +tail: Nat
  for +limit: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +wanted: Nat
  for within: {Nat.is_le(wanted,tail) == True{} : Bool}
  Sweep.AtBucket(Sweep.inspected(rows,1n+tail,limit,fixed,words(rows,fixed,columns)),
    Assembly.assemble(rows,limit,1n+tail,fixed,Assembly.Seed{}),wanted)

def fixed_width(fixed: +List<Count.Fixed>) -> Nat:
  List.length(&2,Count.Fixed,fixed)

# This grid's first line is the highest physical row, matching the sweep.
def grid_of(rows: Nat,+fixed: +List<Count.Fixed>,recipe: Sweep.Rows(rows,fixed)) -> Grid.Grid(rows,fixed_width(fixed)):
  match rows:
    case 0n: Unit{}
    case 1n++k:
      (top,rest) = recipe
      Grid.Line{Grid.fit(fixed_width(fixed),Row.width(Row.constraints(k,fixed)),top),grid_of(k,fixed,rest)}

def recipe_of(rows: Nat,+fixed: +List<Count.Fixed>,grid: Grid.Grid(rows,fixed_width(fixed))) -> Sweep.Rows(rows,fixed):
  match rows grid:
    case 0n Unit{}: Unit{}
    case 1n++k Grid.Line{top,rest}:
      (Grid.fit(Row.width(Row.constraints(k,fixed)),fixed_width(fixed),top),recipe_of(k,fixed,rest))

# Guarantees: a full typed sweep recipe can be stored as a rectangular top-first grid and recovered exactly.
# Why it matters: no distinct sequence of positioned row words shares the same rectangular board.
law codec_roof_native_recipe_roundtrip:
  for +rows: Nat
  for +fixed: +List<Count.Fixed>
  for +recipe: Sweep.Rows(rows,fixed)
  {recipe_of(rows,fixed,grid_of(rows,fixed,recipe)) == recipe : Sweep.Rows(rows,fixed)}

# Guarantees: every width-correct top-first rectangular grid is reconstructed from its unique typed sweep recipe.
# Why it matters: using the sweep recipe loses no rectangular layout.
law codec_roof_native_grid_roundtrip:
  for +rows: Nat
  for +fixed: +List<Count.Fixed>
  for +grid: Grid.Grid(rows,fixed_width(fixed))
  {grid_of(rows,fixed,recipe_of(rows,fixed,grid)) == grid : Grid.Grid(rows,fixed_width(fixed))}

# Guarantees: the top-first rectangular grid of the native sweep recipe gives the original column's physical cell at the reversed row index.
# Why it matters: the recipe round trip and native mask reads share the same cell coordinates.
law codec_roof_native_recipe_grid_cell:
  for +rows: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +depth: Nat
  for +column: Nat
  for +in_band: {Nat.is_lt(depth,rows) == True{} : Bool}
  for +in_width: {Nat.is_lt(column,fixed_width(fixed)) == True{} : Bool}
  {Grid.cell(rows,fixed_width(fixed),grid_of(rows,fixed,words(rows,fixed,columns)),depth,column) ==
    Grid.native_cell(columns,column,Nat.sub(rows,1n+depth)) : Bool}
