import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper

# 110. Physical prefix capture for the roof counter

def agrees(filled: Bool, actual: Bool) -> Bool:
  match filled:
    case True{}: actual
    case False{}: Bool.not(actual)

def column(+rows: Nat, +bits: U32, prefix: +List<Bool>) -> Bool:
  match rows prefix:
    case 0n _: True{}
    case 1n+k Nil{}: True{}
    case 1n+k Con{head,tail}: Bool.and(agrees(head,Cells.cell(bits,k)),column(k,bits,tail))

def observed(+count: Nat, +prefix: +List<Bool>, board: +List<U32>) -> Bool:
  match count board:
    case 0n Nil{}: True{}
    case 1n+k Con{bits,rest}:
      Bool.and(column(20n,bits,prefix),observed(k,List.drop(&2,Bool,prefix,20n),rest))
    case _ _: False{}

def fits(bits: U32, fixed: Count.Fixed) -> Bool:
  Count.Fixed{ones,zeros} = fixed
  Upper.matches(bits,ones,zeros)

def captured(bits: U32, given: Upper.Masked) -> Bool:
  Upper.Masked{fixed,_} = given
  fits(bits,fixed)

def rest(given: Upper.Masked) -> +List<Bool>:
  Upper.Masked{_,tail} = given
  tail

def matches_board(board: +List<U32>, fixed: +List<Count.Fixed>) -> Bool:
  match board fixed:
    case Nil{} Nil{}: True{}
    case Con{bits,rest} Con{mask,tail}: Bool.and(fits(bits,mask),matches_board(rest,tail))
    case _ _: False{}

# Guarantees: the bits skipped by the native column splitter are exactly the consumed prefix entries.
# Why it matters: each call starts the next physical column at the proper bit.
law codec_roof_prefix_split_rest:
  for +rows: Nat
  for +prefix: +List<Bool>
  {rest(Upper.take(rows,prefix)) == List.drop(&2,Bool,prefix,rows) : +List<Bool>}

# Guarantees: native required and forbidden masks check exactly the supplied top-first cells of a physical column.
# Why it matters: completing an unfilled prefix cannot accidentally fix or release a cell.
law codec_roof_prefix_column_exact:
  for +rows: Nat
  for +prefix: +List<Bool>
  for +bits: U32
  for +within: {Nat.is_le(rows,32n) == True{} : Bool}
  {captured(bits,Upper.take(rows,prefix)) == column(rows,bits,prefix) : Bool}

# Guarantees: the masks the native roof counter builds accept exactly the column-major, top-first prefix observations on boards of the specified width.
# Why it matters: the production roof counter and the reference board language start with the same fixed cells.
law codec_roof_prefix_board_exact:
  for +count: Nat
  for +prefix: +List<Bool>
  for +board: +List<U32>
  {matches_board(board,Upper.masks(count,prefix)) == observed(count,prefix,board) : Bool}

def follows(+required: U32, +forbidden: U32, byte: Upper.Byte) -> Bool:
  Upper.Byte{bits,_,_} = byte
  Upper.matches(bits,required,forbidden)

def refine(+required: U32, +forbidden: U32, choices: +List<Upper.Byte>) -> +List<Upper.Byte>:
  match choices:
    case Nil{}: []
    case Con{+head,tail}: List.filter.put(Upper.Byte,head,refine(required,forbidden,tail),follows(required,forbidden,head))

def refine_board(+required: U32, +forbidden: U32, choices: +List<+List<Upper.Byte>>) -> +List<+List<Upper.Byte>>:
  match choices:
    case Nil{}: []
    case Con{column,tail}: Con{refine(required,forbidden,column),refine_board(required,forbidden,tail)}

# Guarantees: intersecting two masks restricts an existing list of candidate bytes without changing the surviving order or weights.
# Why it matters: each prefix-conditioned search uses precisely the surviving byte choices.
law codec_roof_prefix_options_refined:
  for +left: Nat
  for +yes: U32
  for +no: U32
  for +required: U32
  for +forbidden: U32
  {Upper.options(left,U32.or(required,yes),U32.or(forbidden,no)) ==
    refine(required,forbidden,Upper.options(left,yes,no)) : +List<Upper.Byte>}

# Guarantees: the actual row-correction schedule restricts each column of the prefix schedule by the specified upper masks.
# Why it matters: forcing a uniform row counts exactly that restriction of the same set of upper assignments.
law codec_roof_prefix_row_schedule_refined:
  for +fixed: +List<Count.Fixed>
  for +required: U32
  for +forbidden: U32
  {Bound.columns(fixed,required,forbidden) ==
    refine_board(required,forbidden,Upper.columns(fixed)) : +List<+List<Upper.Byte>>}

def cell_fits(+bits: U32, +required: U32, +forbidden: U32, +row: Nat) -> Bool:
  Bool.and(agrees(Cells.cell(required,row),Bool.and(Cells.cell(bits,row),Cells.cell(required,row))),
    Bool.not(Bool.and(Cells.cell(bits,row),Cells.cell(forbidden,row))))

def low_rows(rows: Nat, +bits: U32, +required: U32, +forbidden: U32) -> Bool:
  match rows:
    case 0n: True{}
    case 1n++k: Bool.and(low_rows(k,bits,required,forbidden),cell_fits(bits,required,forbidden,k))

# Guarantees: a native prefix mask tests its lower rows and its shifted upper mask independently.
# Why it matters: at the cut after row 11, the upper enumeration and lower completion count enforce the same prefix together.
law codec_roof_prefix_mask_bands:
  for +rows: Nat
  for +bits: U32
  for +required: U32
  for +forbidden: U32
  {Upper.matches(bits,required,forbidden) ==
    Bool.and(low_rows(rows,bits,required,forbidden),
      Upper.matches(U32.shrn(bits,rows),U32.shrn(required,rows),U32.shrn(forbidden,rows))) : Bool}

def filled_cells(+row: Nat, fixed: +List<Count.Fixed>) -> Nat:
  match fixed:
    case Nil{}: 0n
    case Con{Count.Fixed{ones,_},tail}:
      Nat.add(Bool.pick(Nat,Cells.cell(ones,row),1n,0n),filled_cells(row,tail))

def free_cells(+row: Nat, fixed: +List<Count.Fixed>) -> Nat:
  match fixed:
    case Nil{}: 0n
    case Con{Count.Fixed{ones,zeros},tail}:
      Nat.add(Bool.pick(Nat,Bool.not(Bool.or(Cells.cell(ones,row),Cells.cell(zeros,row))),1n,0n),free_cells(row,tail))

# Guarantees: the lower coefficient builder sees the same forced-one and free-cell counts as direct physical row observations.
# Why it matters: each lower-row coefficient is formed from the correct number of remaining choices.
law codec_roof_prefix_row_counts_exact:
  for +row: Nat
  for +fixed: +List<Count.Fixed>
  for +within: {Nat.is_lt(row,32n) == True{} : Bool}
  {Count.row_at(fixed,row) == Count.Row{filled_cells(row,fixed),free_cells(row,fixed)} : Count.Row}
