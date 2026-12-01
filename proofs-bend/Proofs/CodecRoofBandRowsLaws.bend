import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Solid.bend as Solid
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks

# 215. Structural row admission across the physical bands

def bit_matches(+wanted: Bool,actual: Bool) -> Bool:
  Bool.pick(Bool,actual,wanted,Bool.not(wanted))

def uniform(+wanted: Bool,height: Nat,word: Word(height)) -> Bool:
  match height word:
    case 0n WNil{}: True{}
    case 1n+k WCon{bit,rest}: Bool.and(bit_matches(wanted,bit),uniform(wanted,k,rest))

def last(height: Nat,word: Word(height)) -> Bool:
  match height word:
    case 0n WNil{}: False{}
    case 1n WCon{bit,WNil{}}: bit
    case 2n+k WCon{_,rest}: last(1n+k,rest)

def paired(+height: Nat,full: Word(height),occupied: Word(height)) -> Bool:
  Bool.and(uniform(False{},height,full),uniform(True{},height,occupied))

def columns(+width: Nat,+height: Nat,+grid: Grid.Grid(width,height)) -> Bool:
  paired(height,Masks.mask(True{},width,height,grid),Masks.mask(False{},width,height,grid))

def rows(+height: Nat,+width: Nat,+grid: Grid.Grid(height,width)) -> Bool:
  paired(height,Masks.rows_mask(True{},height,width,grid),Masks.rows_mask(False{},height,width,grid))

def catalog(stats: Catalog.BoardStats) -> Bool:
  Catalog.Stats{full,occupied,_,_} = stats
  Bool.and(U32.is_zero(full),Solid.column_prefix(occupied))

def budget(+width: Nat,+cap: Nat,stats: Catalog.BoardStats) -> Bool:
  Catalog.Stats{_,_,cells,holes} = stats
  Bool.and(Nat.is_le(holes,cap),Nat.is_eq(Nat.mod(cells,Catalog.cell_modulus(Nat.mod(width,4n))),0n))

# Guarantees: when the highest represented row is occupied, the actual catalog row gate requires both no full row and no empty row in the grid.
# Why it matters: the gapped top row supplies the premise that makes the two band row tests equivalent to the catalog rule.
law codec_roof_catalog_rows_exact:
  for +others: Nat
  for +height: Nat
  for +board: Grid.Grid(1n+others,height)
  for +inside: {Nat.is_le(height,32n) == True{} : Bool}
  for top: {last(height,Masks.mask(False{},1n+others,height,board)) == True{} : Bool}
  {catalog(Catalog.measure(Grid.native_columns(1n+others,height,board))) == columns(1n+others,height,board) : Bool}

def band_rows(+width: Nat,+low: Nat,+high: Nat,bands: Bands.Bands<width,low,high>) -> Bool:
  Bands.Bands{lower,upper} = bands
  Bool.and(rows(low,width,lower),columns(width,high,upper))

# Guarantees: all rows of a joined board are proper exactly when all rows of each separate band are proper.
# Why it matters: splitting at the cut neither drops the row just above it nor checks any row twice.
law codec_roof_joined_rows_exact:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +bands: Bands.Bands<width,low,high>
  {columns(width,Nat.add(low,high),Bands.join(width,low,high,bands)) ==
    band_rows(width,low,high,bands) : Bool}

# Guarantees: the actual catalog structural test on a joined board is the two band row tests followed by the catalog's numeric budget.
# Why it matters: under the top-row witness, all structural geometry is now stated directly in terms of the two layout domains.
law codec_roof_joined_catalog_structural:
  for +others: Nat
  for +low: Nat
  for +high: Nat
  for +cap: Nat
  for +bands: Bands.Bands<1n+others,low,high>
  for +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}
  for top: {last(Nat.add(low,high),Masks.mask(False{},1n+others,Nat.add(low,high),Bands.join(1n+others,low,high,bands))) == True{} : Bool}
  {Catalog.accepts_stats(1n+others,cap,Catalog.measure(Grid.native_columns(1n+others,Nat.add(low,high),Bands.join(1n+others,low,high,bands)))) ==
    Bool.and(band_rows(1n+others,low,high,bands),
      budget(1n+others,cap,Catalog.measure(Grid.native_columns(1n+others,Nat.add(low,high),Bands.join(1n+others,low,high,bands))))) : Bool}

def proper_rows(height: Nat,+width: Nat,rows: Grid.Grid(height,width)) -> Bool:
  match height rows:
    case 0n Unit{}: True{}
    case 1n+k Grid.Line{bits,rest}:
      +cells = Cells.count(width,bits)
      Bool.and(Bool.and(Nat.is_lt(0n,cells),Nat.is_lt(cells,width)),proper_rows(k,width,rest))

# Guarantees: the row flags equal the lower sweep's test that each physical row has a population strictly between zero and the width.
# Why it matters: the joined structural law can use the exact row eligibility gate counted by the lower assembly.
law codec_roof_rows_population_gate:
  for +height: Nat
  for +width: Nat
  for +grid: Grid.Grid(height,width)
  {rows(height,width,grid) == proper_rows(height,width,grid) : Bool}

def upper_gate(+stats: Catalog.BoardStats) -> Bool:
  Bool.and(U32.is_zero(Masks.native_read(True{},stats)),U32.is_eq(Masks.native_read(False{},stats),255))

# Guarantees: the eight-row terminal mask test agrees with the physical upper-band row predicate.
# Why it matters: the packed counter uses these exact zero-common and complete-occupancy conditions.
law codec_roof_eight_row_mask_gate:
  for +others: Nat
  for +upper: Grid.Grid(1n+others,8n)
  {upper_gate(Catalog.measure(Grid.native_columns(1n+others,8n,upper))) == columns(1n+others,8n,upper) : Bool}

# Guarantees: on a board with occupied top row, the catalog structural gate uses the lower sweep's population test and the native terminal upper mask test, followed by the full budget.
# Why it matters: the geometric gates used by native prefix counting admit exactly the rows allowed by the board codec.
law codec_roof_standard_catalog_band_gates:
  for +cap: Nat
  for +lower: Grid.Grid(12n,10n)
  for +upper: Grid.Grid(10n,8n)
  for top: {last(20n,Masks.mask(False{},10n,20n,Bands.join(10n,12n,8n,Bands.Bands{lower,upper}))) == True{} : Bool}
  {Catalog.accepts_stats(10n,cap,Catalog.measure(Grid.native_columns(10n,20n,Bands.join(10n,12n,8n,Bands.Bands{lower,upper})))) ==
    Bool.and(Bool.and(proper_rows(12n,10n,lower),upper_gate(Catalog.measure(Grid.native_columns(10n,8n,upper)))),
      budget(10n,cap,Catalog.measure(Grid.native_columns(10n,20n,Bands.join(10n,12n,8n,Bands.Bands{lower,upper}))))) : Bool}
