import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandRows.bend as RowsProof
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBands.bend as BandsProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofBinGateLaws.bend as Native
import ./CodecRoofBinRows.bend as UpperProof
import ./CodecRoofBinRowsLaws.bend as Gate
import ./CodecRoofCatalogStructureLaws.bend as Laws
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks

def second(-A: Type,-B: Type,pair: A & B) -> B:
  (_,right) = pair
  right

def upper_gate(+rows: Nat,+others: Nat,+board: Grid.Grid(1n+others,Nat.add(rows,8n)),
  inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool}) ->
  {Rows.columns(1n+others,8n,Bands.upper_columns(1n+others,rows,8n,board)) == Laws.upper_ok(rows,1n+others,board) : Bool}:
  +width : Nat = 1n+others
  +upper = Bands.upper_columns(width,rows,8n,board)
  +packed = Bands.native_upper(width,rows,8n,board)
  +raw = Upper.shifted_layout(rows,Grid.native_columns(width,Nat.add(rows,8n),board))
  +rows_ok = Rows.columns(width,8n,upper)
  +same = second({Native.rows(packed) == Rows.upper_gate(Catalog.measure(packed)) : Bool},
    {Native.rows(packed) == rows_ok : Bool},Gate.codec_roof_bin_rows_catalog_exact(others,upper))
  Equal.trans(Bool,rows_ok,Native.rows(packed),Native.rows(raw),Equal.sym(Bool,Native.rows(packed),rows_ok,same),
    Equal.cong(+List<U32>,Bool,Native.rows,packed,raw,Bands.codec_roof_bands_native_upper(width,rows,8n,board,inside)))

def observe(+height: Nat,+width: Nat,+cap: Nat,board: Grid.Grid(width,height)) -> Bool:
  Catalog.accepts_stats(width,cap,Catalog.measure(Grid.native_columns(width,height,board)))

def budget(+height: Nat,+width: Nat,+cap: Nat,board: Grid.Grid(width,height)) -> Bool:
  Rows.budget(width,cap,Catalog.measure(Grid.native_columns(width,height,board)))

def top(+height: Nat,+width: Nat,board: Grid.Grid(width,height)) -> Bool:
  Rows.last(height,Masks.mask(False{},width,height,board))

def replace_rows(+a: Bool,+b: Bool,+c: Bool,+d: Bool,+allowance: Bool,
  left: {a == c : Bool},right: {b == d : Bool}) ->
  {Bool.and(Bool.and(a,b),allowance) == Bool.and(Bool.and(c,d),allowance) : Bool}:
  Equal.trans(Bool,Bool.and(Bool.and(a,b),allowance),Bool.and(Bool.and(c,b),allowance),Bool.and(Bool.and(c,d),allowance),
    Equal.cong(Bool,Bool,ok => Bool.and(Bool.and(ok,b),allowance),a,c,left),
    Equal.cong(Bool,Bool,ok => Bool.and(Bool.and(c,ok),allowance),b,d,right))

def Laws.codec_roof_catalog_structure_from_bands(rows,others,cap,board,inside,occupied):
  +width : Nat = 1n+others
  +height = Nat.add(rows,8n)
  +bottom = Grid.transpose(width,rows,Bands.lower_columns(width,rows,8n,board))
  +upper = Bands.upper_columns(width,rows,8n,board)
  +low_rows = Rows.rows(rows,width,bottom)
  +high_rows = Rows.columns(width,8n,upper)
  +bands = Bands.split(width,rows,8n,board)
  +rebuilt = Bands.join(width,rows,8n,bands)
  +same = Bands.codec_roof_bands_join_split(width,rows,8n,board)
  +roof = Equal.trans(Bool,top(height,width,rebuilt),top(height,width,board),True{},
    Equal.cong(Grid.Grid(width,height),Bool,top(height,width),rebuilt,board,same),occupied)
  +actual = observe(height,width,cap,board)
  +from_split = observe(height,width,cap,rebuilt)
  +allowance = budget(height,width,cap,board)
  +split_budget = budget(height,width,cap,rebuilt)
  +same_budget = Equal.cong(Grid.Grid(width,height),Bool,budget(height,width,cap),rebuilt,board,same)
  +both = Bool.and(low_rows,high_rows)
  +before = Bool.and(both,split_budget)
  +mid = Bool.and(both,allowance)
  +wanted = Bool.and(Bool.and(Laws.lower_ok(rows,width,board),Laws.upper_ok(rows,width,board)),allowance)
  Equal.trans(Bool,actual,from_split,wanted,
    Equal.cong(Grid.Grid(width,height),Bool,observe(height,width,cap),board,rebuilt,Equal.sym(Grid.Grid(width,height),rebuilt,board,same)),
    Equal.trans(Bool,from_split,before,wanted,Rows.codec_roof_joined_catalog_structural(others,rows,8n,cap,bands,inside,roof),
      Equal.trans(Bool,before,mid,wanted,Equal.cong(Bool,Bool,q => Bool.and(both,q),split_budget,allowance,same_budget),
        replace_rows(low_rows,high_rows,Laws.lower_ok(rows,width,board),Laws.upper_ok(rows,width,board),allowance,
          Rows.codec_roof_rows_population_gate(rows,width,bottom),upper_gate(rows,others,board,inside)))))
