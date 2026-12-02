import Base
import ../Tetris/Cells.bend as Cells

# 199. Bijection between physical rows and columns

type Line<-rest: Nat,-width: Nat> is Data:
  Line{bits: Word(width),tail: Grid(rest,width)}

def Grid(lines: Nat,+width: Nat) -> Data:
  match lines:
    case 0n: Unit
    case 1n+k: Line<k,width>

def row_words(+height: Nat,+width: Nat,grid: Grid(height,width)) -> +List<Word(width)>:
  match height grid:
    case 0n Unit{}: []
    case 1n+k Line{head,tail}: Con{head,row_words(k,width,tail)}

def row_union(+width: Nat,rows: +List<Word(width)>) -> Word(width):
  match rows:
    case Nil{}: Word.zero(width)
    case Con{head,tail}: Word.or(width,row_union(width,tail),head)

def empty_lines(lines: Nat) -> Grid(lines,0n):
  match lines:
    case 0n: Unit{}
    case 1n+k: Line{WNil{},empty_lines(k)}

def push(width: Nat,+height: Nat,row: Word(width),columns: Grid(width,height)) -> Grid(width,1n+height):
  match width row columns:
    case 0n WNil{} Unit{}: Unit{}
    case 1n+k WCon{bit,rest} Line{column,tail}:
      Line{WCon{bit,column},push(k,height,rest,tail)}

def transpose(lines: Nat,+width: Nat,grid: Grid(lines,width)) -> Grid(width,lines):
  match lines grid:
    case 0n Unit{}: empty_lines(width)
    case 1n++k Line{row,rest}: push(width,k,row,transpose(k,width,rest))

def cell(lines: Nat,+width: Nat,grid: Grid(lines,width),line: Nat,+offset: Nat) -> Bool:
  match lines grid line:
    case 0n Unit{} _: False{}
    case 1n+k Line{bits,tail} 0n: Cells.bit(width,bits,offset)
    case 1n+k Line{bits,tail} 1n+r: cell(k,width,tail,r,offset)

# Guarantees: transposing a rectangular grid twice recovers exactly its original ordered words, including empty dimensions.
# Why it matters: lower row layouts and the matching column grids cannot alias or omit any board.
law codec_roof_grid_transpose_involution:
  for +lines: Nat
  for +width: Nat
  for +grid: Grid(lines,width)
  {transpose(width,lines,transpose(lines,width,grid)) == grid : Grid(lines,width)}

# Guarantees: transposition swaps the two physical cell coordinates, with out-of-range reads false in either representation.
# Why it matters: a row and its native column view constrain the same cells.
law codec_roof_grid_transpose_cell:
  for +lines: Nat
  for +width: Nat
  for +grid: Grid(lines,width)
  for +r: Nat
  for +c: Nat
  {cell(width,lines,transpose(lines,width,grid),c,r) == cell(lines,width,grid,r,c) : Bool}

def fit(dst: Nat,src: Nat,word: Word(src)) -> Word(dst):
  match dst src word:
    case 0n _ _: WNil{}
    case 1n+k 0n WNil{}: Word.zero(1n+k)
    case 1n+k 1n+j WCon{bit,rest}: WCon{bit,fit(k,j,rest)}

def low_columns(+height: Nat,columns: +List<U32>) -> Grid(List.length(&2,U32,columns),height):
  match columns:
    case Nil{}: Unit{}
    case Con{U32{bits},rest}: Line{fit(height,32n,bits),low_columns(height,rest)}

def native_columns(lines: Nat,+height: Nat,columns: Grid(lines,height)) -> +List<U32>:
  match lines columns:
    case 0n Unit{}: []
    case 1n+k Line{bits,rest}: Con{U32{fit(32n,height,bits)},native_columns(k,height,rest)}

def native_cell(columns: +List<U32>,column: Nat,row: Nat) -> Bool:
  match columns column:
    case Nil{} _: False{}
    case Con{bits,_} 0n: Cells.cell(bits,row)
    case Con{_,rest} 1n+k: native_cell(rest,k,row)

def physical_rows(+height: Nat,+columns: +List<U32>) -> Grid(height,List.length(&2,U32,columns)):
  transpose(List.length(&2,U32,columns),height,low_columns(height,columns))

# Guarantees: every row cell read below the band cut equals the native U32 column's physical cell at the same position.
# Why it matters: the row sweep uses the actual prefix board's lower cells, with bottom row indexed zero.
law codec_roof_grid_native_row_cell:
  for +height: Nat
  for +columns: +List<U32>
  for +row: Nat
  for +column: Nat
  for within: {Nat.is_lt(row,height) == True{} : Bool}
  {cell(height,List.length(&2,U32,columns),physical_rows(height,columns),row,column) == native_cell(columns,column,row) : Bool}

def from_rows(+height: Nat,+width: Nat,rows: Grid(height,width)) -> +List<U32>:
  native_columns(width,height,transpose(height,width,rows))

# Guarantees: reconstructing native column masks from any rectangular row grid preserves every representable cell and pads higher cells with zero.
# Why it matters: physical row assignments can be composed with upper columns without altering their lower cells.
law codec_roof_grid_reconstruct_cell:
  for +height: Nat
  for +width: Nat
  for +rows: Grid(height,width)
  for +row: Nat
  for +column: Nat
  for within: {Nat.is_lt(row,32n) == True{} : Bool}
  {native_cell(from_rows(height,width,rows),column,row) == cell(height,width,rows,row,column) : Bool}

# Guarantees: the native round trip preserves every physical cell of the input board below the selected cut.
# Why it matters: the row representation and the codec's lower column masks describe the same board without identifying distinct assignments.
law codec_roof_grid_native_lower_roundtrip:
  for +height: Nat
  for +columns: +List<U32>
  for +row: Nat
  for +column: Nat
  for +in_band: {Nat.is_lt(row,height) == True{} : Bool}
  for +in_word: {Nat.is_lt(row,32n) == True{} : Bool}
  {native_cell(from_rows(height,List.length(&2,U32,columns),physical_rows(height,columns)),column,row) ==
    native_cell(columns,column,row) : Bool}

# Guarantees: resizing a word to a wider carrier and back preserves its complete bits.
# Why it matters: a lower word can be padded into a native mask without losing any represented cell.
law codec_roof_grid_fit_roundtrip:
  for +width: Nat
  for +carrier: Nat
  for +word: Word(width)
  for within: {Nat.is_le(width,carrier) == True{} : Bool}
  {fit(width,carrier,fit(carrier,width,word)) == word : Word(width)}
