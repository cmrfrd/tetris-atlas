import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBandPrefix.bend as PrefixProof
import ./CodecRoofBandPrefixLaws.bend as BandPrefix
import ./CodecRoofBandRows.bend as RowProof
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBandStats.bend as StatsProof
import ./CodecRoofBandStatsLaws.bend as Stats
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofLowerCarrierLaws.bend as Lower
import ./CodecRoofLowerGate.bend as GateProof
import ./CodecRoofLowerGateLaws.bend as Gate
import ./CodecRoofNativeEligibilityLaws.bend as Native
import ./CodecRoofNativeProjection.bend as NativeProof
import ./CodecRoofNativeProjectionLaws.bend as Projection
import ./CodecRoofNativeRowsLaws.bend as Width
import ./CodecRoofPhysicalLowerLaws.bend as Laws
import ./CodecRoofPhysicalRowLaws.bend as PhysicalRow
import ./CodecRoofProjectedPair.bend as PairProof
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofStageBudget.bend as MaskWidth
import ./CodecRoofWeightedPolynomialLaws.bend as Join

type Summary is Data:
  Summary{cells: Nat,proper: Bool}

def sum(a: Summary,b: Summary) -> Summary:
  Summary{x,p} = a
  Summary{y,q} = b
  Summary{Nat.add(x,y),Bool.and(p,q)}

def swap_and(a: Bool,b: Bool,c: Bool) -> {Bool.and(a,Bool.and(b,c)) == Bool.and(b,Bool.and(a,c)) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def swap(a: Summary,b: Summary,c: Summary) -> {sum(a,sum(b,c)) == sum(b,sum(a,c)) : Summary}:
  Summary{+x,+p} = a
  Summary{+y,+q} = b
  Summary{+z,+r} = c
  +old_count = Nat.add(x,Nat.add(y,z))
  +new_count = Nat.add(y,Nat.add(x,z))
  +old_gate = Bool.and(p,Bool.and(q,r))
  +new_gate = Bool.and(q,Bool.and(p,r))
  Equal.trans(Summary,Summary{old_count,old_gate},Summary{new_count,old_gate},Summary{new_count,new_gate},
    Equal.cong(Nat,Summary,n => Summary{n,old_gate},old_count,new_count,A.add_swap(x,y,z)),
    Equal.cong(Bool,Summary,flag => Summary{new_count,flag},old_gate,new_gate,swap_and(p,q,r)))

def assoc_and(a: Bool,b: Bool,c: Bool) -> {Bool.and(a,Bool.and(b,c)) == Bool.and(Bool.and(a,b),c) : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def assoc(a: Summary,b: Summary,c: Summary) -> {sum(a,sum(b,c)) == sum(sum(a,b),c) : Summary}:
  Summary{+x,+p} = a
  Summary{+y,+q} = b
  Summary{+z,+r} = c
  +old_count = Nat.add(x,Nat.add(y,z))
  +new_count = Nat.add(Nat.add(x,y),z)
  +old_gate = Bool.and(p,Bool.and(q,r))
  +new_gate = Bool.and(Bool.and(p,q),r)
  Equal.trans(Summary,Summary{old_count,old_gate},Summary{new_count,old_gate},Summary{new_count,new_gate},
    Equal.cong(Nat,Summary,n => Summary{n,old_gate},old_count,new_count,Equal.sym(Nat,new_count,old_count,A.add_assoc(x,y,z))),
    Equal.cong(Bool,Summary,flag => Summary{new_count,flag},old_gate,new_gate,assoc_and(p,q,r)))

def bit_count(word: +List<Bool>) -> Nat:
  match word:
    case Nil{}: 0n
    case Con{bit,rest}: Nat.add(Cells.weight(bit),bit_count(rest))

def word_count(width: Nat,word: Word(width)) -> {bit_count(Assembly.bits(width,word)) == Cells.count(width,word) : Nat}:
  match width word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: word_count(k,tail)
    case 1n++k WCon{True{},+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,bit_count(Assembly.bits(k,tail)),Cells.count(k,tail),word_count(k,tail))

def summarize_row(+width: Nat,+cells: Nat) -> Summary:
  Summary{cells,Native.proper(width,cells)}

def measure(+width: Nat,raw: Assembly.Layout) -> Summary:
  match raw:
    case Assembly.Ground{}: Summary{0n,True{}}
    case Assembly.RowLayout{word,tail}: sum(summarize_row(width,bit_count(word)),measure(width,tail))

def both(+a: Summary,+b: Summary,+x: Summary,+y: Summary,left: {a == x : Summary},right: {b == y : Summary}) ->
  {sum(a,b) == sum(x,y) : Summary}:
  Equal.trans(Summary,sum(a,b),sum(x,b),sum(x,y),
    Equal.cong(Summary,Summary,head => sum(head,b),a,x,left),
    Equal.cong(Summary,Summary,tail => sum(x,tail),b,y,right))

def grid_measure(rows: Nat,+width: Nat,grid: Grid.Grid(rows,width)) ->
  {measure(width,Lower.erase(rows,width,grid)) == Summary{Stats.population(rows,width,grid),Rows.proper_rows(rows,width,grid)} : Summary}:
  match rows grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+word,+tail}:
      +raw = Assembly.bits(width,word)
      +value = Cells.count(width,word)
      +remaining : Summary = Summary{Stats.population(k,width,tail),Rows.proper_rows(k,width,tail)}
      both(summarize_row(width,bit_count(raw)),measure(width,Lower.erase(k,width,tail)),summarize_row(width,value),remaining,
        Equal.cong(Nat,Summary,n => summarize_row(width,n),bit_count(raw),value,word_count(width,word)),grid_measure(k,width,tail))

def native_summary(+rows: Nat,+width: Nat,+columns: +List<U32>) -> Summary:
  Summary{Gate.population(rows,columns),Gate.proper_rows(rows,width,columns)}

def native_row(+row: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+aligned: Native.SameWidth(fixed,columns)) ->
  {summarize_row(width,bit_count(Projection.native_bits(row,fixed,columns))) == summarize_row(width,Native.row_cells(row,columns)) : Summary}:
  +size = PhysicalRow.width(PhysicalRow.constraints(row,fixed))
  +word = Sweep.native_word(row,fixed,columns)
  +cells = Cells.count(size,word)
  +expected = Native.row_cells(row,columns)
  Equal.cong(Nat,Summary,n => summarize_row(width,n),bit_count(Projection.native_bits(row,fixed,columns)),expected,
    Equal.trans(Nat,bit_count(Projection.native_bits(row,fixed,columns)),cells,expected,
      word_count(size,word),Native.codec_roof_native_row_population_exact(row,fixed,columns,aligned)))

def finish_summary(+width: Nat,+word: +List<Bool>,+after: Assembly.Layout,+remaining: Summary,+addition: Summary,
  +raw: Summary,exact_row: {summarize_row(width,bit_count(word)) == addition : Summary},
  observed: {raw == sum(remaining,measure(width,Assembly.RowLayout{word,after})) : Summary}) ->
  {raw == sum(sum(addition,remaining),measure(width,after)) : Summary}:
  +a = summarize_row(width,bit_count(word))
  +prior = measure(width,after)
  +from = sum(remaining,sum(a,prior))
  +before = sum(remaining,sum(addition,prior))
  +next = sum(addition,sum(remaining,prior))
  +afterwards = sum(sum(addition,remaining),prior)
  Equal.trans(Summary,raw,from,afterwards,observed,
    Equal.trans(Summary,from,before,afterwards,
      Equal.cong(Summary,Summary,sum(remaining),sum(a,prior),sum(addition,prior),both(a,prior,addition,prior,exact_row,{==})),
      Equal.trans(Summary,before,next,afterwards,swap(remaining,addition,prior),assoc(addition,remaining,prior))))

def left_unit(value: Summary) -> {value == sum(Summary{0n,True{}},value) : Summary}:
  match value:
    case Summary{_,_}: {==}

def native_measure(rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+after: Assembly.Layout,
  +aligned: Native.SameWidth(fixed,columns)) ->
  {measure(width,Projection.physical_rows(rows,0n,fixed,columns,after)) ==
    sum(native_summary(rows,width,columns),measure(width,after)) : Summary}:
  match rows:
    case 0n: left_unit(measure(width,after))
    case 1n++k:
      +word = Projection.native_bits(k,fixed,columns)
      +next : Assembly.Layout = Assembly.RowLayout{word,after}
      +raw = Projection.physical_rows(k,0n,fixed,columns,next)
      +in_order = Projection.physical_rows(1n+k,0n,fixed,columns,after)
      +remaining = native_summary(k,width,columns)
      +addition = summarize_row(width,Native.row_cells(k,columns))
      +passed = NativeProof.last_zero(k,fixed,columns,after)
      Equal.trans(Summary,measure(width,in_order),measure(width,raw),sum(sum(addition,remaining),measure(width,after)),
        Equal.cong(Assembly.Layout,Summary,measure(width),in_order,raw,Equal.sym(Assembly.Layout,raw,in_order,passed)),
        finish_summary(width,word,after,remaining,addition,measure(width,raw),native_row(k,width,fixed,columns,aligned),
          native_measure(k,width,fixed,columns,next,aligned)))

def right_unit(ok: Bool) -> {Bool.and(ok,True{}) == ok : Bool}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def without_suffix(value: Summary) -> {sum(value,Summary{0n,True{}}) == value : Summary}:
  Summary{+cells,+ok} = value
  Equal.trans(Summary,Summary{Nat.add(cells,0n),Bool.and(ok,True{})},Summary{cells,Bool.and(ok,True{})},Summary{cells,ok},
    Equal.cong(Nat,Summary,n => Summary{n,Bool.and(ok,True{})},Nat.add(cells,0n),cells,A.add_zero(cells)),
    Equal.cong(Bool,Summary,flag => Summary{cells,flag},Bool.and(ok,True{}),ok,right_unit(ok)))

def native_without_suffix(+rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,
  aligned: Native.SameWidth(fixed,columns)) ->
  {native_summary(rows,width,columns) == measure(width,Projection.physical_rows(rows,0n,fixed,columns,Assembly.Ground{})) : Summary}:
  +source = native_summary(rows,width,columns)
  +raw = measure(width,Projection.physical_rows(rows,0n,fixed,columns,Assembly.Ground{}))
  +seen = sum(source,measure(width,Assembly.Ground{}))
  Equal.sym(Summary,raw,source,Equal.trans(Summary,raw,seen,source,
    native_measure(rows,width,fixed,columns,Assembly.Ground{},aligned),without_suffix(source)))

def packed_width(width: Nat,+height: Nat,board: Grid.Grid(width,height)) ->
  {List.length(&2,U32,Grid.native_columns(width,height,board)) == width : Nat}:
  match width board:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,U32,Grid.native_columns(k,height,tail)),k,packed_width(k,height,tail))

def finish(+mask: Bool,summary: Summary) -> Maybe<&2,Nat>:
  Summary{cells,proper} = summary
  Choices.keep(Bool.and(mask,proper),cells)

def Laws.codec_roof_physical_lower_gate_population(rows,width,fixed,board,inside,wide):
  +height = Nat.add(rows,8n)
  +cols = Grid.native_columns(width,height,board)
  +slots : Nat = 1n+Join.area(rows,width)
  +sized = packed_width(width,height,board)
  +aligned = Equal.trans(Nat,Width.fixed_width(fixed),width,List.length(&2,U32,cols),wide,
    Equal.sym(Nat,List.length(&2,U32,cols),width,sized))
  +lower = Laws.band(rows,width,board)
  +mask = Native.column_masks(rows,fixed,cols)
  +native = native_summary(rows,width,cols)
  +canonical : Summary = Summary{Stats.population(rows,width,lower),Rows.proper_rows(rows,width,lower)}
  +recipe = Sweep.native_rows(rows,fixed,cols)
  +assembled = Native.layout(Sweep.inspected(rows,slots,width,fixed,recipe))
  +erased = Lower.erase(rows,width,lower)
  +range = Projection.physical_rows(rows,0n,fixed,cols,Assembly.Ground{})
  +projected = PairProof.lower_projection(rows,width,slots,width,board,fixed,wide,inside)
  +raw = Equal.trans(Assembly.Layout,erased,assembled,range,projected,
    Projection.codec_roof_native_sweep_layout(rows,slots,width,fixed,cols))
  +middle = measure(width,range)
  +exact = Equal.trans(Summary,native,middle,canonical,native_without_suffix(rows,width,fixed,cols,aligned),
    Equal.trans(Summary,middle,measure(width,erased),canonical,
      Equal.cong(Assembly.Layout,Summary,measure(width),range,erased,Equal.sym(Assembly.Layout,erased,range,raw)),
      grid_measure(rows,width,lower)))
  +le_height = A.le_left(Nat.add(rows,0n),rows,height,A.add_zero(rows),A.add_left(rows,0n,8n,{==}))
  +limit = A.le_trans(rows,height,32n,le_height,inside)
  Equal.trans(Maybe<&2,Nat>,Native.total(Sweep.inspected(rows,slots,width,fixed,recipe)),finish(mask,native),Laws.expected(rows,width,fixed,board),
    Gate.codec_roof_lower_gate_population(rows,width,fixed,cols,limit,sized,aligned),
    Equal.cong(Summary,Maybe<&2,Nat>,finish(mask),native,canonical,exact))

def Laws.codec_roof_physical_lower_full_prefix(rows,width,prefix,board,inside,fits):
  +height = Nat.add(rows,8n)
  +cols = Grid.native_columns(width,height,board)
  +fixed = Upper.masks(width,prefix)
  +actual_up = Upper.shifted_layout(rows,cols)
  +grid_up = Bands.native_upper(width,rows,8n,board)
  +upper_gate = Upper.fits_masks(rows,fixed,grid_up)
  +lower_gate = Native.column_masks(rows,fixed,cols)
  +full_gate = Prefix.observed(width,prefix,cols)
  +lower = Laws.band(rows,width,board)
  +canonical : Summary = Summary{Stats.population(rows,width,lower),Rows.proper_rows(rows,width,lower)}
  +upper_exact = Equal.trans(Bool,upper_gate,Upper.fits_masks(rows,fixed,actual_up),True{},
    Equal.cong(+List<U32>,Bool,words => Upper.fits_masks(rows,fixed,words),grid_up,actual_up,
      Bands.codec_roof_bands_native_upper(width,rows,8n,board,inside)),fits)
  +both = Bool.and(lower_gate,upper_gate)
  +prefix_exact = Equal.trans(Bool,full_gate,both,lower_gate,BandPrefix.codec_roof_bands_prefix_exact(width,rows,8n,prefix,board,inside),
    Equal.trans(Bool,both,Bool.and(lower_gate,True{}),lower_gate,
      Equal.cong(Bool,Bool,upper => Bool.and(lower_gate,upper),upper_gate,True{},upper_exact),right_unit(lower_gate)))
  +source = Native.total(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,Sweep.native_rows(rows,fixed,cols)))
  Equal.trans(Maybe<&2,Nat>,source,Laws.expected(rows,width,fixed,board),Laws.with_full_prefix(rows,width,prefix,board),
    Laws.codec_roof_physical_lower_gate_population(rows,width,fixed,board,inside,MaskWidth.masks_length(width,prefix)),
    Equal.cong(Bool,Maybe<&2,Nat>,ok => finish(ok,canonical),lower_gate,full_gate,
      Equal.sym(Bool,full_gate,lower_gate,prefix_exact)))
