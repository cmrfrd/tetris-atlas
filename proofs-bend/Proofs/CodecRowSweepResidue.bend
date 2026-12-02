import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecCatalogColumnOrder.bend as Order
import ./CodecFactorOrder.bend as Factor
import ./CodecRoofBandStats.bend as StatsProof
import ./CodecRoofBandStatsLaws.bend as Stats
import ./CodecRoofCountLaws.bend as Count
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepAcceptanceLaws.bend as Accept
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepWordPopulation.bend as PopulationProof
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecWide.bend as Math
import ./CodecRowSweepResidueLaws.bend as Laws

def rejoin_multiple(+quota: Nat,+q: Nat,+value: Nat,parts: Nat & Nat,
  exact: {Math.collapse(1n+quota,parts) == value : Nat},
  inside: {Nat.is_le(Nat.mod.go(parts),quota) == True{} : Bool}) ->
  {Nat.mod(Nat.add(Nat.mul(q,1n+quota),value),1n+quota) == Nat.mod.go(parts) : Nat}:
  (+extra,+rest) = parts
  +base = {1n+quota : Nat}
  +prefix = Nat.mul(q,base)
  +more = Nat.mul(extra,base)
  +new = Nat.add(q,extra)
  +index = Nat.add(prefix,value)
  Factor.packed_residue(quota,new,rest,index,inside,
    Equal.trans(Nat,Nat.add(Nat.mul(new,base),rest),Nat.add(Nat.add(prefix,more),rest),index,
      Equal.cong(Nat,Nat,k => Nat.add(k,rest),Nat.mul(new,base),Nat.add(prefix,more),Math.mul_left_sum(q,extra,base)),
      Equal.trans(Nat,Nat.add(Nat.add(prefix,more),rest),Nat.add(prefix,Nat.add(more,rest)),index,
        A.add_assoc(prefix,more,rest),Equal.cong(Nat,Nat,k => Nat.add(prefix,k),Nat.add(more,rest),value,exact))))

def plus_multiple(+quota: Nat,+q: Nat,+value: Nat) ->
  {Nat.mod(Nat.add(Nat.mul(q,1n+quota),value),1n+quota) == Nat.mod(value,1n+quota) : Nat}:
  rejoin_multiple(quota,q,value,Nat.divmod(value,1n+quota),Math.division_exact(quota,value),Math.division_remainder_fits(quota,value))

def remainder_from_parts(+quota: Nat,+a: Nat,+b: Nat,parts: Nat & Nat,
  exact: {Math.collapse(1n+quota,parts) == a : Nat}) ->
  {Nat.mod(Nat.add(a,b),1n+quota) == Nat.mod(Nat.add(Nat.mod.go(parts),b),1n+quota) : Nat}:
  (+q,+rem) = parts
  +base = {1n+quota : Nat}
  +high = Nat.mul(q,base)
  +rejoined = Nat.add(high,rem)
  +small = Nat.add(rem,b)
  +total = Nat.add(a,b)
  +wide = Nat.add(high,small)
  +same = Equal.trans(Nat,total,Nat.add(rejoined,b),wide,
    Equal.cong(Nat,Nat,k => Nat.add(k,b),a,rejoined,Equal.sym(Nat,rejoined,a,exact)),A.add_assoc(high,rem,b))
  Equal.trans(Nat,Nat.mod(total,base),Nat.mod(wide,base),Nat.mod(small,base),
    Equal.cong(Nat,Nat,k => Nat.mod(k,base),total,wide,same),plus_multiple(quota,q,small))

def remainder_add(+quota: Nat,+a: Nat,+b: Nat) ->
  {Nat.mod(Nat.add(a,b),1n+quota) == Nat.mod(Nat.add(Nat.mod(a,1n+quota),b),1n+quota) : Nat}:
  remainder_from_parts(quota,a,b,Nat.divmod(a,1n+quota),Math.division_exact(quota,a))

def admit_records(+n: Nat,passes: Bool,+mask: Word(n),+first: Bool,+holes: Nat,+residue: Nat) ->
  Laws.Records(n,residue,History.admit(n,passes,History.Partial{mask,first,holes,residue})):
  match passes:
    case False{}: Unit{}
    case True{}: {==}

def history_records(+n: Nat,+cap: Nat,+quota: Nat,+partial: History.Partial<n>,+cells: Word(n),+fill: Bool,
  +r: Free.Row,+allowed: Bool) ->
  Laws.Records(n,Nat.mod(Nat.add(Accept.residue(n,partial),Nat.add(Cells.count(n,cells),Free.flag(fill))),1n+quota),
    History.place(n,cap,quota,partial,cells,fill,r,allowed)):
  match partial r allowed:
    case _ _ False{}: Unit{}
    case History.Partial{+started,+first,+holes,+residue} Free.Row{_,_,full,here,above} True{}:
      +occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),Free.flag(Bool.and(first,Bool.not(fill))))
      previous = Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))
      passes = Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+n,occupied,full,here,previous))
      admit_records(n,passes,Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,occupied),1n+quota))

def row_cells_one(+n: Nat,+cells: Word(n),exact: {Nat.add(Cells.count(n,cells),1n) == 1n+Nat.add(Cells.count(n,cells),0n) : Nat}) ->
  {Nat.add(Cells.count(n,cells),1n) == 1n+Cells.count(n,cells) : Nat}:
  +count = Cells.count(n,cells)
  Equal.trans(Nat,Nat.add(count,1n),1n+Nat.add(count,0n),1n+count,exact,
    Equal.cong(Nat,Nat,k => 1n+k,Nat.add(count,0n),count,A.add_zero(count)))

def row_cells(+n: Nat,fill: Bool,+cells: Word(n)) ->
  {Nat.add(Cells.count(n,cells),Free.flag(fill)) == Cells.count(1n+n,WCon{fill,cells}) : Nat}:
  match fill:
    case False{}: A.add_zero(Cells.count(n,cells))
    case True{}: row_cells_one(n,cells,A.add_succ(Cells.count(n,cells),0n))

def step_records(+n: Nat,+context: Trace.Context,+r: Free.Row,+fill: Bool,+suffix: Word(n),
  +prior_cells: Nat,+prior: Maybe<&2,History.Partial<n>>,
  known: Laws.Records(n,Nat.mod(prior_cells,Laws.modulus(context)),prior)) ->
  Laws.Records(n,Nat.mod(Nat.add(prior_cells,Cells.count(1n+n,WCon{fill,suffix})),Laws.modulus(context)),Replay.place(n,context,r,suffix,fill,prior)):
  match context prior:
    case _ None{}: Unit{}
    case Trace.Context{+cap,+quota,_,_,_,_} Some{+partial}:
      +base = {1n+quota : Nat}
      +value = Accept.residue(n,partial)
      +old = Nat.mod(prior_cells,base)
      +cells = Cells.count(1n+n,WCon{fill,suffix})
      +physical = Nat.add(Cells.count(n,suffix),Free.flag(fill))
      +today = Nat.mod(Nat.add(value,physical),base)
      +actual = Nat.mod(Nat.add(prior_cells,cells),base)
      +result = History.place(n,cap,quota,partial,suffix,fill,r,Replay.allowed(r,fill))
      +receipt = Equal.trans(Nat,today,Nat.mod(Nat.add(old,physical),base),actual,
        Equal.cong(Nat,Nat,k => Nat.mod(Nat.add(k,physical),base),value,old,known),
        Equal.trans(Nat,Nat.mod(Nat.add(old,physical),base),Nat.mod(Nat.add(old,cells),base),actual,
          Equal.cong(Nat,Nat,k => Nat.mod(Nat.add(old,k),base),physical,cells,row_cells(n,fill,suffix)),
          Equal.sym(Nat,actual,Nat.mod(Nat.add(old,cells),base),remainder_add(quota,prior_cells,cells))))
      %receipt : Laws.Records(n,_,result)
      history_records(n,cap,quota,partial,suffix,fill,r,Replay.allowed(r,fill))

def empty_records(+n: Nat,context: Trace.Context) ->
  Laws.Records(n,Nat.mod(0n,Laws.modulus(context)),Some{History.Partial{Word.zero(n),False{},0n,0n}}):
  match context:
    case Trace.Context{_,_,_,_,_,_}: {==}

def Laws.codec_row_sweep_replay_cell_residue(n,context,reverse,at):
  match reverse:
    case Nil{}: empty_records(n,context)
    case Con{WCon{+fill,+suffix},+prior}:
      step_records(n,context,Trace.row(context,at),fill,suffix,Laws.cells(1n+n,prior),Replay.replay(n,context,prior,1n+at),
        Laws.codec_row_sweep_replay_cell_residue(n,context,prior,1n+at))

def rows_population(+rows: Nat,+width: Nat,+reverse: +List<Word(width)>,
  sized: {List.length(&2,Word(width),reverse) == rows : Nat}) ->
  {Stats.population(rows,width,Layout.to_grid(rows,width,reverse)) == Laws.cells(width,reverse) : Nat}:
  match rows reverse:
    case 0n Nil{}: {==}
    case 0n Con{_,+prior}:
      +count = List.length(&2,Word(width),prior)
      Empty.absurd({0n == Laws.cells(width,reverse) : Nat},Factor.impossible_zero(count,Equal.sym(Nat,1n+count,0n,sized)))
    case 1n+k Nil{}:
      Empty.absurd({Stats.population(1n+k,width,Layout.to_grid(1n+k,width,[])) == 0n : Nat},Factor.impossible_zero(k,sized))
    case 1n++k Con{+row,+prior}:
      +chosen = Cells.count(width,row)
      +actual = Stats.population(k,width,Layout.to_grid(k,width,prior))
      +wanted = Laws.cells(width,prior)
      Equal.trans(Nat,Nat.add(chosen,actual),Nat.add(chosen,wanted),Nat.add(wanted,chosen),
        Equal.cong(Nat,Nat,k => Nat.add(chosen,k),actual,wanted,rows_population(k,width,prior,
          Equal.cong(Nat,Nat,A.predecessor,1n+List.length(&2,Word(width),prior),1n+k,sized))),A.add_comm(chosen,wanted))

def encoded_population(+rows: Nat,+width: Nat,+reverse: +List<Word(width)>,
  sized: {List.length(&2,Word(width),reverse) == rows : Nat},inside: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Laws.catalog_cells(rows,width,Layout.encode(rows,width,reverse)) == Laws.cells(width,reverse) : Nat}:
  +row_grid = Layout.to_grid(rows,width,reverse)
  +col_grid = Grid.transpose(rows,width,row_grid)
  +columns = Grid.native_columns(width,rows,col_grid)
  +reversed = List.reverse(&2,U32,columns)
  +word = Layout.encode(rows,width,reverse)
  +observed = Catalog.columns(width,rows,Board.collect(Nat.mul(width,rows),[],word))
  +read = Count.cells(Catalog.measure(observed))
  +native = Count.cells(Catalog.measure(columns))
  +by_columns = Stats.population(width,rows,col_grid)
  +by_rows = Stats.population(rows,width,row_grid)
  +actual = Laws.cells(width,reverse)
  Equal.trans(Nat,read,native,actual,
    Equal.trans(Nat,read,Count.cells(Catalog.measure(reversed)),native,
      Equal.cong(+List<U32>,Nat,cols => Count.cells(Catalog.measure(cols)),observed,reversed,
        Layout.codec_row_sweep_catalog_columns(rows,width,reverse)),
      Equal.cong(Catalog.BoardStats,Nat,Count.cells,Catalog.measure(reversed),Catalog.measure(columns),Order.measure_reverse(columns))),
    Equal.trans(Nat,native,by_columns,actual,StatsProof.catalog_cells(width,rows,col_grid,inside),
      Equal.trans(Nat,by_columns,by_rows,actual,Stats.codec_roof_grid_population_transpose(rows,width,row_grid),
        rows_population(rows,width,reverse,sized))))

def Laws.codec_row_sweep_catalog_cell_count(rows,width,word,inside):
  +reverse = Layout.decode(rows,width,word)
  +encoded = Layout.encode(rows,width,reverse)
  Equal.trans(Nat,Laws.catalog_cells(rows,width,word),Laws.catalog_cells(rows,width,encoded),Laws.cells(width,reverse),
    Equal.cong(Word(Nat.mul(width,rows)),Nat,w => Laws.catalog_cells(rows,width,w),word,encoded,
      Equal.sym(Word(Nat.mul(width,rows)),encoded,word,Layout.codec_row_sweep_encode_decode(rows,width,word))),
    encoded_population(rows,width,reverse,Layout.codec_row_sweep_decoded_height(rows,width,word),inside))

def residue_gate(+n: Nat,+need: Nat,+want: Nat,result: Maybe<&2,History.Partial<n>>,record: Laws.Records(n,want,result)) ->
  {Population.admits(n,need,result) == Bool.and(Laws.succeeded(n,result),Nat.is_eq(want,need)) : Bool}:
  match result:
    case None{}: {==}
    case Some{+partial}: Equal.cong(Nat,Bool,r => Nat.is_eq(r,need),Accept.residue(n,partial),want,record)

def Laws.codec_row_sweep_catalog_residue_gate(rows,n,context,need,word,inside):
  +width = {1n+n : Nat}
  +reverse = Layout.decode(rows,width,word)
  +result = Replay.replay(n,context,reverse,0n)
  +recorded = Laws.cells(width,reverse)
  +catalog = Laws.catalog_cells(rows,width,word)
  +base = Laws.modulus(context)
  +read = Nat.mod(recorded,base)
  +expected = Nat.mod(catalog,base)
  +succeeded = Laws.succeeded(n,result)
  Equal.trans(Bool,Population.accepted(rows,n,context,need,word),Bool.and(succeeded,Nat.is_eq(read,need)),
    Bool.and(succeeded,Nat.is_eq(expected,need)),
    residue_gate(n,need,read,result,Laws.codec_row_sweep_replay_cell_residue(n,context,reverse,0n)),
    Equal.cong(Nat,Bool,k => Bool.and(succeeded,Nat.is_eq(Nat.mod(k,base),need)),recorded,catalog,
      Equal.sym(Nat,catalog,recorded,Laws.codec_row_sweep_catalog_cell_count(rows,width,word,inside))))
