import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as WordPrefix
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBandBudgetLaws.bend as Budget
import ./CodecRoofBands.bend as BandProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofCount.bend as CountProof
import ./CodecRoofCountLaws.bend as Count
import ./CodecRoofGridLaws.bend as Grid
import ./CodecQuery.bend as Query
import ./FilterIndex.bend as Index
import ./Height.bend as Height
import ./CodecRoofBandStatsLaws.bend as Laws

def count_cons(+n: Nat,bit: Bool,+tail: Word(n)) ->
  {Cells.count(1n+n,WCon{bit,tail}) == Nat.add(Cells.weight(bit),Cells.count(n,tail)) : Nat}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def count_join(low: Nat,+high: Nat,+bottom: Word(low),+top: Word(high)) ->
  {Cells.count(Nat.add(low,high),WordPrefix.join(low,high,bottom,top)) ==
    Nat.add(Cells.count(low,bottom),Cells.count(high,top)) : Nat}:
  match low bottom:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},rest}: count_join(k,high,rest,top)
    case 1n++k WCon{True{},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Cells.count(Nat.add(k,high),WordPrefix.join(k,high,rest,top)),
        Nat.add(Cells.count(k,rest),Cells.count(high,top)),count_join(k,high,rest,top))

def count_fit(dst: Nat,src: Nat,+word: Word(src),room: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Cells.count(dst,Grid.fit(dst,src,word)) == Cells.count(src,word) : Nat}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({0n == Cells.count(1n+k,word) : Nat},A.false_true(room))
    case 1n+k 0n WNil{}: Index.count_zero(1n+k)
    case 1n+k 1n+j WCon{False{},rest}: count_fit(k,j,rest,room)
    case 1n++k 1n++j WCon{True{},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Cells.count(k,Grid.fit(k,j,rest)),Cells.count(j,rest),count_fit(k,j,rest,room))

def empty_grid(lines: Nat) -> {Laws.population(lines,0n,Grid.empty_lines(lines)) == 0n : Nat}:
  match lines:
    case 0n: {==}
    case 1n+k: empty_grid(k)

def population_push(width: Nat,+height: Nat,+row: Word(width),+columns: Grid.Grid(width,height)) ->
  {Laws.population(width,1n+height,Grid.push(width,height,row,columns)) ==
    Nat.add(Cells.count(width,row),Laws.population(width,height,columns)) : Nat}:
  match width row columns:
    case 0n WNil{} Unit{}: {==}
    case 1n++k WCon{+bit,+next} Grid.Line{+head,+rest}:
      +count = Cells.count(height,head)
      +partial = Laws.population(k,1n+height,Grid.push(k,height,next,rest))
      +row_count = Cells.count(k,next)
      +col_count = Laws.population(k,height,rest)
      +cell = Cells.weight(bit)
      +bit_row = Cells.count(1n+k,WCon{bit,next})
      +sum_head = Cells.count(1n+height,WCon{bit,head})
      Equal.trans(Nat,Nat.add(sum_head,partial),Nat.add(Nat.add(cell,count),Nat.add(row_count,col_count)),
        Nat.add(bit_row,Nat.add(count,col_count)),
        Query.sum_exact(sum_head,partial,Nat.add(cell,count),Nat.add(row_count,col_count),
          count_cons(height,bit,head),population_push(k,height,next,rest)),
        Equal.trans(Nat,Nat.add(Nat.add(cell,count),Nat.add(row_count,col_count)),
          Nat.add(Nat.add(cell,row_count),Nat.add(count,col_count)),Nat.add(bit_row,Nat.add(count,col_count)),A.regroup(cell,count,row_count,col_count),
          Equal.cong(Nat,Nat,n => Nat.add(n,Nat.add(count,col_count)),Nat.add(cell,row_count),bit_row,
            Equal.sym(Nat,bit_row,Nat.add(cell,row_count),count_cons(k,bit,next)))))

def Laws.codec_roof_grid_population_transpose(lines,width,grid):
  match lines grid:
    case 0n Unit{}: empty_grid(width)
    case 1n++k Grid.Line{+head,+rest}:
      +cols = Grid.transpose(k,width,rest)
      +cells = Laws.population(width,k,cols)
      +front = Cells.count(width,head)
      +remaining = Laws.population(k,width,rest)
      Equal.trans(Nat,Laws.population(width,1n+k,Grid.push(width,k,head,cols)),Nat.add(front,cells),Nat.add(front,remaining),
        population_push(width,k,head,cols),Equal.cong(Nat,Nat,n => Nat.add(front,n),cells,remaining,
          Laws.codec_roof_grid_population_transpose(k,width,rest)))

def population_zip(width: Nat,+low: Nat,+high: Nat,+bottom: Grid.Grid(width,low),+top: Grid.Grid(width,high)) ->
  {Laws.population(width,Nat.add(low,high),Bands.zip_columns(width,low,high,bottom,top)) ==
    Nat.add(Laws.population(width,low,bottom),Laws.population(width,high,top)) : Nat}:
  match width bottom top:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+a,+rest} Grid.Line{+b,+more}:
      +h = Nat.add(low,high)
      +head = Cells.count(h,WordPrefix.join(low,high,a,b))
      +tail = Laws.population(k,h,Bands.zip_columns(k,low,high,rest,more))
      +a0 = Cells.count(low,a)
      +b0 = Cells.count(high,b)
      +at = Laws.population(k,low,rest)
      +bt = Laws.population(k,high,more)
      Equal.trans(Nat,Nat.add(head,tail),Nat.add(Nat.add(a0,b0),Nat.add(at,bt)),Nat.add(Nat.add(a0,at),Nat.add(b0,bt)),
        Query.sum_exact(head,tail,Nat.add(a0,b0),Nat.add(at,bt),count_join(low,high,a,b),population_zip(k,low,high,rest,more)),
        A.regroup(a0,b0,at,bt))

def stats_add(+column: U32,stats: Catalog.BoardStats) ->
  {Count.cells(Catalog.add_column(column,Cells.column_count(column),stats)) ==
    Nat.add(Count.cells(stats),Cells.column_count(column)) : Nat}:
  match stats:
    case Catalog.Stats{_,_,_,_}: {==}

def catalog_cells(width: Nat,+height: Nat,+grid: Grid.Grid(width,height),+inside: {Nat.is_le(height,32n) == True{} : Bool}) ->
  {Count.cells(Catalog.measure(Grid.native_columns(width,height,grid))) == Laws.population(width,height,grid) : Nat}:
  match width grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+rest}:
      +column : U32 = U32{Grid.fit(32n,height,head)}
      +summary = Catalog.measure(Grid.native_columns(k,height,rest))
      +saved = Count.cells(summary)
      +cells = Cells.column_count(column)
      +c = Cells.count(height,head)
      +more = Laws.population(k,height,rest)
      Equal.trans(Nat,Count.cells(Catalog.add_column(column,cells,summary)),Nat.add(saved,cells),Nat.add(c,more),
        stats_add(column,summary),Equal.trans(Nat,Nat.add(saved,cells),Nat.add(cells,saved),Nat.add(c,more),
          A.add_comm(saved,cells),Query.sum_exact(cells,saved,c,more,count_fit(32n,height,head,inside),catalog_cells(k,height,rest,inside))))

def Laws.codec_roof_bands_catalog_cells(width,low,high,board,inside):
  +h = Nat.add(low,high)
  +bottom = Bands.lower_columns(width,low,high,board)
  +top = Bands.upper_columns(width,low,high,board)
  +back = Bands.zip_columns(width,low,high,bottom,top)
  +lo = Laws.population(width,low,bottom)
  +hi = Laws.population(width,high,top)
  +lo_rows = Laws.lower_cells(width,low,high,board)
  +top_cells = Count.cells(Catalog.measure(Bands.native_upper(width,low,high,board)))
  +result = Laws.population(width,h,board)
  +recovered = Laws.population(width,h,back)
  +hi_inside = A.le_trans(high,h,32n,A.add_right(0n,low,high,A.zero_le(low)),inside)
  Equal.trans(Nat,Count.cells(Catalog.measure(Grid.native_columns(width,h,board))),result,Nat.add(lo_rows,top_cells),catalog_cells(width,h,board,inside),
    Equal.trans(Nat,result,recovered,Nat.add(lo_rows,top_cells),
      Equal.cong(Grid.Grid(width,h),Nat,Laws.population(width,h),board,back,
        Equal.sym(Grid.Grid(width,h),back,board,BandProof.zip_split(width,low,high,board))),
      Equal.trans(Nat,recovered,Nat.add(lo,hi),Nat.add(lo_rows,top_cells),population_zip(width,low,high,bottom,top),
        Query.sum_exact(lo,hi,lo_rows,top_cells,Equal.sym(Nat,lo_rows,lo,Laws.codec_roof_grid_population_transpose(width,low,bottom)),
          Equal.sym(Nat,top_cells,hi,catalog_cells(width,high,top,hi_inside))))))

def word_area(width: Nat,word: Word(width)) -> {Nat.is_le(Cells.count(width,word),width) == True{} : Bool}:
  match width word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+rest}: A.le_step(Cells.count(k,rest),k,word_area(k,rest))
    case 1n+k WCon{True{},rest}: word_area(k,rest)

def grid_area(lines: Nat,+width: Nat,grid: Grid.Grid(lines,width)) ->
  {Nat.is_le(Laws.population(lines,width,grid),Nat.mul(lines,width)) == True{} : Bool}:
  match lines grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+rest}:
      +before = Laws.population(k,width,rest)
      +cells = Cells.count(width,head)
      +area = Nat.mul(k,width)
      A.le_trans(Nat.add(cells,before),Nat.add(width,before),Nat.add(width,area),
        A.add_right(cells,width,before,word_area(width,head)),A.add_left(width,before,area,grid_area(k,width,rest)))

def column_hull(+low: Nat,+column: U32,within: {Nat.is_le(low,Game.height(column)) == True{} : Bool}) ->
  {Game.height(column) == Nat.add(low,Game.height(U32.shrn(column,low))) : Nat}:
  +h = Game.height(column)
  +upper = Game.height(U32.shrn(column,low))
  +remaining = Nat.sub(h,low)
  Equal.trans(Nat,h,Nat.add(low,remaining),Nat.add(low,upper),Equal.sym(Nat,Nat.add(low,remaining),h,A.sub_partition(h,low,within)),
    Equal.cong(Nat,Nat,k => Nat.add(low,k),remaining,upper,Equal.sym(Nat,upper,remaining,Height.shrn(low,column))))

def shifted_hull(width: Nat,+low: Nat,+height: Nat,+board: Grid.Grid(width,height),
  tall: Roof.Tall(low,Grid.native_columns(width,height,board))) ->
  {Count.column_heights(Grid.native_columns(width,height,board)) ==
    Nat.add(Nat.mul(width,low),Count.column_heights(Upper.shifted_layout(low,Grid.native_columns(width,height,board)))) : Nat}:
  match width board:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+rest}:
      (first,more) = tall
      +column : U32 = U32{Grid.fit(32n,height,head)}
      +full = Game.height(column)
      +upper = Game.height(U32.shrn(column,low))
      +other = Count.column_heights(Grid.native_columns(k,height,rest))
      +high = Count.column_heights(Upper.shifted_layout(low,Grid.native_columns(k,height,rest)))
      +area = Nat.mul(k,low)
      Equal.trans(Nat,Nat.add(full,other),Nat.add(Nat.add(low,upper),Nat.add(area,high)),Nat.add(Nat.add(low,area),Nat.add(upper,high)),
        Query.sum_exact(full,other,Nat.add(low,upper),Nat.add(area,high),column_hull(low,column,first),shifted_hull(k,low,height,rest,more)),
        A.regroup(low,upper,area,high))

def hull(+width: Nat,+low: Nat,+high: Nat,+board: Grid.Grid(width,Nat.add(low,high)),
  inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool},
  tall: Roof.Tall(low,Grid.native_columns(width,Nat.add(low,high),board))) ->
  {Count.column_heights(Grid.native_columns(width,Nat.add(low,high),board)) ==
    Nat.add(Nat.mul(width,low),Count.column_heights(Bands.native_upper(width,low,high,board))) : Nat}:
  +full = Grid.native_columns(width,Nat.add(low,high),board)
  +upper = Bands.native_upper(width,low,high,board)
  +shifted = Upper.shifted_layout(low,full)
  +area = Nat.mul(width,low)
  Equal.trans(Nat,Count.column_heights(full),Nat.add(area,Count.column_heights(shifted)),Nat.add(area,Count.column_heights(upper)),
    shifted_hull(width,low,Nat.add(low,high),board,tall),
    Equal.cong(+List<U32>,Nat,words => Nat.add(area,Count.column_heights(words)),shifted,upper,
      Equal.sym(+List<U32>,upper,shifted,Bands.codec_roof_bands_native_upper(width,low,high,board,inside))))

def lower_fits(+width: Nat,+low: Nat,+high: Nat,+board: Grid.Grid(width,Nat.add(low,high))) ->
  {Nat.is_le(Laws.lower_cells(width,low,high,board),Nat.mul(width,low)) == True{} : Bool}:
  +bottom = Bands.lower_columns(width,low,high,board)
  +columns = Laws.population(width,low,bottom)
  +rows = Laws.lower_cells(width,low,high,board)
  A.le_left(columns,rows,Nat.mul(width,low),
    Equal.sym(Nat,rows,columns,Laws.codec_roof_grid_population_transpose(width,low,bottom)),grid_area(width,low,bottom))

def upper_fits(+columns: +List<U32>) ->
  {Nat.is_le(Count.cells(Catalog.measure(columns)),Count.column_heights(columns)) == True{} : Bool}:
  +summary = Catalog.measure(columns)
  +cells = Count.cells(summary)
  +holes = Count.holes(summary)
  +h = Count.column_heights(columns)
  +more = Nat.add(cells,holes)
  A.le_right(cells,more,h,CountProof.balance(columns),
    A.le_left(Nat.add(cells,0n),cells,more,A.add_zero(cells),A.add_left(cells,0n,holes,A.zero_le(holes))))

def Laws.codec_roof_bands_catalog_holes(width,low,high,board,inside,tall):
  +columns = Grid.native_columns(width,Nat.add(low,high),board)
  +whole = Catalog.measure(columns)
  +upper = Bands.native_upper(width,low,high,board)
  +summary = Catalog.measure(upper)
  +area = Nat.mul(width,low)
  +top = Count.column_heights(upper)
  +bottom = Laws.lower_cells(width,low,high,board)
  +pop = Count.cells(summary)
  +full_hull = Count.column_heights(columns)
  +full_pop = Count.cells(whole)
  +split_hull = Nat.add(area,top)
  +split_pop = Nat.add(bottom,pop)
  +vacant = Nat.sub(area,bottom)
  +high_gap = Nat.sub(top,pop)
  +expected = Nat.add(vacant,Count.holes(summary))
  Equal.trans(Nat,Count.holes(whole),Nat.sub(full_hull,full_pop),expected,Count.codec_roof_catalog_holes_exact(columns),
    Equal.trans(Nat,Nat.sub(full_hull,full_pop),Nat.sub(split_hull,split_pop),expected,
      Equal.trans(Nat,Nat.sub(full_hull,full_pop),Nat.sub(split_hull,full_pop),Nat.sub(split_hull,split_pop),
        Equal.cong(Nat,Nat,n => Nat.sub(n,full_pop),full_hull,split_hull,hull(width,low,high,board,inside,tall)),
        Equal.cong(Nat,Nat,n => Nat.sub(split_hull,n),full_pop,split_pop,Laws.codec_roof_bands_catalog_cells(width,low,high,board,inside))),
      Equal.trans(Nat,Nat.sub(split_hull,split_pop),Nat.add(vacant,high_gap),expected,
        Budget.codec_roof_band_holes_add(area,top,bottom,pop,lower_fits(width,low,high,board),upper_fits(upper)),
        Equal.cong(Nat,Nat,n => Nat.add(vacant,n),high_gap,Count.holes(summary),
          Equal.sym(Nat,Count.holes(summary),high_gap,Count.codec_roof_catalog_holes_exact(upper))))))
