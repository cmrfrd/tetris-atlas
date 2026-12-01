import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofAssemblyMembersLaws.bend as Members
import ./CodecRoofNativeRowsLaws.bend as Native
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofPrefixLaws.bend as Prefix

# 201. Lower-row eligibility from native column predicates

def SameWidth(+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Data:
  {Native.fixed_width(fixed) == List.length(&2,U32,columns) : Nat}

def matches(+row: Nat,fixed: +List<Count.Fixed>,columns: +List<U32>) -> Bool:
  match fixed columns:
    case Nil{} Nil{}: True{}
    case Con{Count.Fixed{ones,zeros},rest} Con{bits,tail}:
      Bool.and(Prefix.cell_fits(bits,ones,zeros,row),matches(row,rest,tail))
    case _ _: False{}

def row_cells(+row: Nat,columns: +List<U32>) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{bits,tail}: Nat.add(Bool.pick(Nat,Cells.cell(bits,row),1n,0n),row_cells(row,tail))

def found(choice: Maybe<&2,Nat>) -> Bool:
  match choice:
    case None{}: False{}
    case Some{_}: True{}

def population(+forced: Nat,selected: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match selected:
    case None{}: None{}
    case Some{picked}: Some{Nat.add(forced,picked)}

def proper(+limit: Nat,+cells: Nat) -> Bool:
  Bool.and(Nat.is_lt(0n,cells),Nat.is_lt(cells,limit))

def evaluate(+limit: Nat,+row: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Maybe<&2,Nat>:
  +cells = row_cells(row,columns)
  Choices.keep(Bool.and(matches(row,fixed,columns),proper(limit,cells)),cells)

# Guarantees: inspecting the row's required and forbidden bits succeeds exactly when its native cells satisfy all the column masks.
# Why it matters: contradictory cells and wrong fixed bits are excluded for the same reason in both representations.
law codec_roof_native_row_mask_exact:
  for +row: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +in_word: {Nat.is_lt(row,32n) == True{} : Bool}
  for same_width: SameWidth(fixed,columns)
  {found(Members.pick_from(Row.constraints(row,fixed),Native.word(row,fixed,columns))) == matches(row,fixed,columns) : Bool}

# Guarantees: the sweep word's occupied-cell count equals the count obtained directly from the native columns.
# Why it matters: the occupancy gate and the lower-band total use physical cells rather than free-choice labels.
law codec_roof_native_row_population_exact:
  for +row: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for same_width: SameWidth(fixed,columns)
  {Cells.count(Row.width(Row.constraints(row,fixed)),Native.word(row,fixed,columns)) == row_cells(row,columns) : Nat}

# Guarantees: the sweep accepts a native row exactly if it fits the prefix masks and its occupied count lies strictly between zero and the width limit.
# Why it matters: its returned population is the direct native count needed by the full lower-band predicate.
law codec_roof_native_row_eligibility_exact:
  for +limit: Nat
  for +row: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +in_word: {Nat.is_lt(row,32n) == True{} : Bool}
  for +same_width: SameWidth(fixed,columns)
  {population(Row.forced_count(Row.constraints(row,fixed)),Choices.choice(limit,Row.constraints(row,fixed),Native.word(row,fixed,columns))) ==
    evaluate(limit,row,fixed,columns) : Maybe<&2,Nat>}

def column_masks(+rows: Nat,fixed: +List<Count.Fixed>,columns: +List<U32>) -> Bool:
  match fixed columns:
    case Nil{} Nil{}: True{}
    case Con{Count.Fixed{ones,zeros},rest} Con{bits,tail}:
      Bool.and(Prefix.low_rows(rows,bits,ones,zeros),column_masks(rows,rest,tail))
    case _ _: False{}

def row_masks(rows: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Bool:
  match rows:
    case 0n: True{}
    case 1n++k: Bool.and(row_masks(k,fixed,columns),matches(k,fixed,columns))

# Guarantees: the conjunction of native row-mask tests is exactly the lower prefix test taken column by column.
# Why it matters: the independent upper-mask split and the lower-board occurrence proof enforce the same prefix.
law codec_roof_native_lower_masks_exact:
  for +rows: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +same_width: SameWidth(fixed,columns)
  {column_masks(rows,fixed,columns) == row_masks(rows,fixed,columns) : Bool}

def append_population(+slots: Nat,prior: Maybe<&2,Nat>,row: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match prior row:
    case Some{a} Some{b}: Sweep.clip(slots,Some{Nat.add(a,b)})
    case _ _: None{}

def lower_total(rows: Nat,+slots: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,mass: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match rows:
    case 0n: mass
    case 1n++k: lower_total(k,slots,limit,fixed,columns,append_population(slots,mass,evaluate(limit,k,fixed,columns)))

def total(target: Sweep.Target) -> Maybe<&2,Nat>:
  Sweep.Target{_,count} = target
  count

def layout(target: Sweep.Target) -> Assembly.Layout:
  Sweep.Target{board,_} = target
  board

# Guarantees: the complete sweep recipe's eligibility and occupied total equal the fold of the direct native row predicates.
# Why it matters: lower-band membership can be determined from the native column masks and physical population.
law codec_roof_native_lower_total_exact:
  for +rows: Nat
  for +slots: Nat
  for +limit: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +native: {Nat.is_le(rows,32n) == True{} : Bool}
  for +same_width: SameWidth(fixed,columns)
  {total(Sweep.inspected(rows,slots,limit,fixed,Native.words(rows,fixed,columns))) ==
    lower_total(rows,slots,limit,fixed,columns,Some{0n}) : Maybe<&2,Nat>}

# Guarantees: a native lower board occurs once at the physical total given by the native predicate, and zero times in the other tracked buckets.
# Why it matters: this ties the native mask and occupancy conditions directly to the exact membership of an assembled layout.
law codec_roof_native_lower_eligibility_at_bucket:
  for +rows: Nat
  for +tail: Nat
  for +limit: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +wanted: Nat
  for +native: {Nat.is_le(rows,32n) == True{} : Bool}
  for +same_width: SameWidth(fixed,columns)
  for within: {Nat.is_le(wanted,tail) == True{} : Bool}
  {Members.multiplicity(layout(Sweep.inspected(rows,1n+tail,limit,fixed,Native.words(rows,fixed,columns))),
    Assembly.bucket(Assembly.assemble(rows,limit,1n+tail,fixed,Assembly.Seed{}),wanted)) ==
    Sweep.measure(lower_total(rows,1n+tail,limit,fixed,columns,Some{0n}),wanted) : Nat}

def upper_masks(+cut: Nat,fixed: +List<Count.Fixed>,columns: +List<U32>) -> Bool:
  match fixed columns:
    case Nil{} Nil{}: True{}
    case Con{Count.Fixed{ones,zeros},rest} Con{bits,tail}:
      Bool.and(Upper.matches(U32.shrn(bits,cut),U32.shrn(ones,cut),U32.shrn(zeros,cut)),upper_masks(cut,rest,tail))
    case _ _: False{}

# Guarantees: arbitrary prefix observations on native columns split into the lower-mask gate and the shifted upper-mask gate.
# Why it matters: the two bands jointly impose exactly the codec prefix with no missing boundary cell.
law codec_roof_native_prefix_band_masks:
  for +cut: Nat
  for +width: Nat
  for +prefix: +List<Bool>
  for +columns: +List<U32>
  {Prefix.observed(width,prefix,columns) ==
    Bool.and(column_masks(cut,Upper.masks(width,prefix),columns),upper_masks(cut,Upper.masks(width,prefix),columns)) : Bool}
