import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecRoofGridLaws.bend as Grid

# 214. Full and occupied row masks of a complete column grid

def combine(all: Bool,left: Bool,right: Bool) -> Bool:
  match all:
    case True{}: Bool.and(left,right)
    case False{}: Bool.or(left,right)

def fill(all: Bool,+width: Nat) -> Word(width):
  match all:
    case True{}: Word.not(width,Word.zero(width))
    case False{}: Word.zero(width)

def merge(all: Bool,+width: Nat,left: Word(width),right: Word(width)) -> Word(width):
  match all:
    case True{}: Word.and(width,left,right)
    case False{}: Word.or(width,left,right)

def mask(+all: Bool,columns: Nat,+height: Nat,grid: Grid.Grid(columns,height)) -> Word(height):
  match columns grid:
    case 0n Unit{}: fill(all,height)
    case 1n+k Grid.Line{head,rest}: merge(all,height,mask(all,k,height,rest),head)

def reduce(+all: Bool,width: Nat,row: Word(width)) -> Bool:
  match width row:
    case 0n WNil{}: all
    case 1n+k WCon{bit,rest}: combine(all,reduce(all,k,rest),bit)

def rows_mask(+all: Bool,rows: Nat,+width: Nat,grid: Grid.Grid(rows,width)) -> Word(rows):
  match rows grid:
    case 0n Unit{}: WNil{}
    case 1n+k Grid.Line{head,rest}: WCon{reduce(all,width,head),rows_mask(all,k,width,rest)}

def native_read(all: Bool,stats: Catalog.BoardStats) -> U32:
  Catalog.Stats{common,occupied,_,_} = stats
  Bool.pick(U32,all,common,occupied)

# Guarantees: for a nonempty column grid, the catalog stores exactly the native packing of the typed full-row or occupied-row mask.
# Why it matters: the raw column summary of the codec has an exact row-by-row interpretation without any high padding rows.
law codec_roof_catalog_row_mask:
  for +all: Bool
  for +others: Nat
  for +height: Nat
  for +grid: Grid.Grid(1n+others,height)
  {native_read(all,Catalog.measure(Grid.native_columns(1n+others,height,grid))) ==
    U32{Grid.fit(32n,height,mask(all,1n+others,height,grid))} : U32}

# Guarantees: the full-row and occupied-row masks calculated column-wise are the same reductions of the physical rows.
# Why it matters: the catalog and the lower-band sweep classify the same positioned rows.
law codec_roof_transposed_row_mask:
  for +all: Bool
  for +width: Nat
  for +height: Nat
  for +grid: Grid.Grid(width,height)
  {mask(all,width,height,grid) == rows_mask(all,height,width,Grid.transpose(width,height,grid)) : Word(height)}
