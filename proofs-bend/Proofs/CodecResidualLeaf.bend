import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Solid.bend as Solid
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecMaskLayoutLaws.bend as Mask
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualBudgetLaws.bend as Budget
import ./CodecResidualCatalog.bend as LayoutProof
import ./CodecResidualCatalogLaws.bend as Layout
import ./CodecResidualColumns.bend as ColumnsProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualNatural.bend as NaturalProof
import ./CodecResidualNaturalLaws.bend as Natural
import ./CodecResidualResidueLaws.bend as Observe
import ./Collapse.bend as Collapse
import ./Equality.bend as E
import ./Reflection.bend as Reflect
import ./WordEquality.bend as W
import ./CodecResidualLeafLaws.bend as Laws

def cells_before_tail(+n: Nat,+left: Nat,+word: Word(n),+tail: +List<Bool>) ->
  {Observe.cells(Nat.add(n,left),List.append(&2,Bool,Columns.bits(n,word),tail)) ==
    Nat.add(Cells.count(n,word),Observe.cells(left,tail)) : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},+rest}: cells_before_tail(k,left,rest,tail)
    case 1n+k WCon{True{},+rest}:
      Equal.cong(Nat,Nat,total => 1n+total,
        Observe.cells(Nat.add(k,left),List.append(&2,Bool,Columns.bits(k,rest),tail)),
        Nat.add(Cells.count(k,rest),Observe.cells(left,tail)),cells_before_tail(k,left,rest,tail))

def cells_in_word(+rows: Nat,+word: Word(rows),room: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Cells.column_count(Prefix.pack_prefix(rows,0,word)) == Cells.count(rows,word) : Nat}:
  %LayoutProof.mask_front(rows,[],word) : {Cells.column_count(_) == Cells.count(rows,word) : Nat}
  Mask.codec_catalog_mask_population_exact(rows,word,room)

def holes_in_word(+rows: Nat,+word: Word(rows),room: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Bound.packed_holes(Prefix.pack_prefix(rows,0,word)) == Prefix.prefix_debit(rows,False{},word) : Nat}:
  +charge = Prefix.prefix_debit(rows,False{},word)
  Equal.trans(Nat,Bound.packed_holes(Prefix.pack_prefix(rows,0,word)),Nat.add(charge,0n),charge,
    Prefix.codec_residual_prefix_charge_history(rows,0,word,room),A.add_zero(charge))

def holes_before_tail(+rows: Nat,+left: Nat,+word: Word(rows),+tail: +List<Bool>) ->
  {Budget.prefix_holes(1n+left,rows,List.append(&2,Bool,Columns.bits(rows,word),tail)) ==
    Nat.add(Prefix.prefix_debit(rows,False{},word),Budget.prefix_holes(left,rows,tail)) : Nat}:
  %Equal.sym(Columns.Cut<rows>,Columns.take(rows,List.append(&2,Bool,Columns.bits(rows,word),tail)),
    Columns.Complete{word,tail},ColumnsProof.take_complete(rows,word,tail)) :
    {Budget.sliced_holes(rows,_,more => Budget.prefix_holes(left,rows,more)) ==
      Nat.add(Prefix.prefix_debit(rows,False{},word),Budget.prefix_holes(left,rows,tail)) : Nat}
  {==}

def rearrange_totals(+packed: Prefix.PackedColumns,+old_cells: Nat,+old_holes: Nat,+first_cells: Nat,+first_holes: Nat,+later_cells: Nat,+later_holes: Nat) ->
  {Laws.with_totals(packed,Nat.add(Nat.add(old_cells,first_cells),later_cells),Nat.add(Nat.add(old_holes,first_holes),later_holes)) ==
    Laws.with_totals(packed,Nat.add(old_cells,Nat.add(first_cells,later_cells)),Nat.add(old_holes,Nat.add(first_holes,later_holes))) : Catalog.BoardStats}:
  %Equal.sym(Nat,Nat.add(Nat.add(old_cells,first_cells),later_cells),Nat.add(old_cells,Nat.add(first_cells,later_cells)),
    A.add_assoc(old_cells,first_cells,later_cells)) :
    {Laws.with_totals(packed,_,Nat.add(Nat.add(old_holes,first_holes),later_holes)) ==
      Laws.with_totals(packed,Nat.add(old_cells,Nat.add(first_cells,later_cells)),Nat.add(old_holes,Nat.add(first_holes,later_holes))) : Catalog.BoardStats}
  %Equal.sym(Nat,Nat.add(Nat.add(old_holes,first_holes),later_holes),Nat.add(old_holes,Nat.add(first_holes,later_holes)),
    A.add_assoc(old_holes,first_holes,later_holes)) :
    {Laws.with_totals(packed,Nat.add(old_cells,Nat.add(first_cells,later_cells)),_) ==
      Laws.with_totals(packed,Nat.add(old_cells,Nat.add(first_cells,later_cells)),Nat.add(old_holes,Nat.add(first_holes,later_holes))) : Catalog.BoardStats}
  {==}

def align_head(+rows: Nat,+word: Word(rows),+tail: +List<Word(rows)>,initial: Catalog.BoardStats,
  +room: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Laws.observed_stats(rows,tail,Layout.add_word(rows,word,initial)) == Laws.observed_stats(rows,Con{word,tail},initial) : Catalog.BoardStats}:
  match initial:
    case Catalog.Stats{+common,+occupied,+cells,+holes}:
      +mask = Prefix.pack_prefix(rows,0,word)
      +packed = Columns.masks(rows,tail,U32.and(common,mask),U32.or(occupied,mask))
      +rest = List.length(&2,Word(rows),tail)
      +left = Nat.mul(rest,rows)
      +bits = Columns.flatten(rows,tail)
      +whole = List.append(&2,Bool,Columns.bits(rows,word),bits)
      +remaining_cells = Observe.cells(left,bits)
      +remaining_holes = Budget.prefix_holes(rest,rows,bits)
      +old = Cells.column_count(mask)
      +debit = Bound.packed_holes(mask)
      +first = Cells.count(rows,word)
      +spent = Prefix.prefix_debit(rows,False{},word)
      +all_cells = Observe.cells(Nat.add(rows,left),whole)
      +all_holes = Budget.prefix_holes(1n+rest,rows,whole)
      %Equal.sym(Nat,old,first,cells_in_word(rows,word,room)) :
        {Laws.with_totals(packed,Nat.add(Nat.add(cells,_),remaining_cells),Nat.add(Nat.add(holes,debit),remaining_holes)) ==
          Laws.with_totals(packed,Nat.add(cells,all_cells),Nat.add(holes,all_holes)) : Catalog.BoardStats}
      %Equal.sym(Nat,debit,spent,holes_in_word(rows,word,room)) :
        {Laws.with_totals(packed,Nat.add(Nat.add(cells,first),remaining_cells),Nat.add(Nat.add(holes,_),remaining_holes)) ==
          Laws.with_totals(packed,Nat.add(cells,all_cells),Nat.add(holes,all_holes)) : Catalog.BoardStats}
      %Equal.sym(Nat,all_cells,Nat.add(first,remaining_cells),cells_before_tail(rows,left,word,bits)) :
        {Laws.with_totals(packed,Nat.add(Nat.add(cells,first),remaining_cells),Nat.add(Nat.add(holes,spent),remaining_holes)) ==
          Laws.with_totals(packed,Nat.add(cells,_),Nat.add(holes,all_holes)) : Catalog.BoardStats}
      %Equal.sym(Nat,all_holes,Nat.add(spent,remaining_holes),holes_before_tail(rows,rest,word,bits)) :
        {Laws.with_totals(packed,Nat.add(Nat.add(cells,first),remaining_cells),Nat.add(Nat.add(holes,spent),remaining_holes)) ==
          Laws.with_totals(packed,Nat.add(cells,Nat.add(first,remaining_cells)),Nat.add(holes,_)) : Catalog.BoardStats}
      rearrange_totals(packed,cells,holes,first,spent,remaining_cells,remaining_holes)

def empty_summary(+rows: Nat,+stats: Catalog.BoardStats) ->
  {stats == Laws.observed_stats(rows,[],stats) : Catalog.BoardStats}:
  match stats:
    case Catalog.Stats{+common,+occupied,+cells,+holes}:
      %Equal.sym(Nat,Nat.add(cells,0n),cells,A.add_zero(cells)) :
        {Catalog.Stats{common,occupied,cells,holes} == Catalog.Stats{common,occupied,_,Nat.add(holes,0n)} : Catalog.BoardStats}
      %Equal.sym(Nat,Nat.add(holes,0n),holes,A.add_zero(holes)) :
        {Catalog.Stats{common,occupied,cells,holes} == Catalog.Stats{common,occupied,cells,_} : Catalog.BoardStats}
      {==}

def align_summary(+rows: Nat,+words: +List<Word(rows)>,+initial: Catalog.BoardStats,
  +room: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Layout.summarize(rows,words,initial) == Laws.observed_stats(rows,words,initial) : Catalog.BoardStats}:
  match words:
    case Nil{}:
      empty_summary(rows,initial)
    case Con{+word,+tail}:
      +updated = Layout.add_word(rows,word,initial)
      Equal.trans(Catalog.BoardStats,Layout.summarize(rows,tail,updated),Laws.observed_stats(rows,tail,updated),
        Laws.observed_stats(rows,words,initial),align_summary(rows,tail,updated,room),
        align_head(rows,word,tail,initial,room))

def within_low_mask(+n: Nat,+rows: Nat,+bits: +List<Bool>) ->
  {Word.and(n,Cells.low_mask(n,rows),Mask.physical_bits(n,rows,bits)) ==
    Mask.physical_bits(n,rows,bits) : Word(n)}:
  match n rows bits:
    case 0n _ _: {==}
    case 1n+k 0n _: Bits.and_zero_right(1n+k,Cells.low_mask(1n+k,0n))
    case 1n+k 1n+r Nil{}: Bits.and_zero_right(1n+k,Cells.low_mask(1n+k,1n+r))
    case 1n+k 1n+r Con{+bit,+tail}:
      W.cons(k,bit,Word.and(k,Cells.low_mask(k,r),Mask.physical_bits(k,r,tail)),Mask.physical_bits(k,r,tail),
        within_low_mask(k,r,tail))

def keeps_mask(+rows: Nat,+bits: +List<Bool>) ->
  {U32.and(Columns.seed(rows),Catalog.mask(rows,bits)) == Catalog.mask(rows,bits) : U32}:
  +raw = Catalog.mask(rows,bits)
  +low = Cells.low_mask(32n,rows)
  +physical = Mask.physical_bits(32n,rows,bits)
  +as_mask : U32 = U32{low}
  +as_word : U32 = U32{physical}
  %Equal.sym(U32,Columns.seed(rows),as_mask,Collapse.mask_exact(rows)) : {U32.and(_,raw) == raw : U32}
  %Equal.sym(U32,raw,as_word,Mask.codec_catalog_mask_layout_exact(rows,bits)) : {U32.and(as_mask,_) == _ : U32}
  W.u32(Word.and(32n,low,physical),physical,within_low_mask(32n,rows,bits))

def all_ones_keeps(+column: U32) -> {U32.and(4294967295,column) == column : U32}:
  match column:
    case U32{+word}:
      +ones = Word.not(32n,Word.zero(32n))
      Equal.trans(U32,U32.and(4294967295,column),U32.and(column,4294967295),column,
        Reflect.u32_and_comm(4294967295,column),W.u32(Word.and(32n,word,ones),word,Bits.and_ones(32n,word)))

def same_seed_word(+rows: Nat,+word: Word(rows)) ->
  {Layout.add_word(rows,word,Catalog.Stats{4294967295,0,0n,0n}) ==
    Layout.add_word(rows,word,Catalog.Stats{Columns.seed(rows),0,0n,0n}) : Catalog.BoardStats}:
  +column = Prefix.pack_prefix(rows,0,word)
  +seen = Codec.collect(rows,[],word)
  +native = U32.and(Columns.seed(rows),column)
  +legacy = U32.and(4294967295,column)
  +rest = U32.or(0,column)
  +pop = Cells.column_count(column)
  +holes = Bound.packed_holes(column)
  Equal.cong(U32,Catalog.BoardStats,common => Catalog.Stats{common,rest,pop,holes},legacy,native,
    Equal.trans(U32,legacy,column,native,all_ones_keeps(column),
      Equal.sym(U32,native,column,
        (%LayoutProof.mask_front(rows,[],word) : {U32.and(Columns.seed(rows),_) == _ : U32}
         keeps_mask(rows,seen)))))

def seed_summary(+rows: Nat,+words: +List<Word(rows)>,
  nonempty: {Nat.is_le(1n,List.length(&2,Word(rows),words)) == True{} : Bool}) ->
  {Layout.summarize(rows,words,Catalog.measure([])) ==
    Layout.summarize(rows,words,Catalog.Stats{Columns.seed(rows),0,0n,0n}) : Catalog.BoardStats}:
  match words:
    case Nil{}:
      Empty.absurd({Catalog.measure([]) == Catalog.Stats{Columns.seed(rows),0,0n,0n} : Catalog.BoardStats},
        A.false_true(nonempty))
    case Con{+word,+tail}:
      Equal.cong(Catalog.BoardStats,Catalog.BoardStats,stats => Layout.summarize(rows,tail,stats),
        Layout.add_word(rows,word,Catalog.measure([])),Layout.add_word(rows,word,Catalog.Stats{Columns.seed(rows),0,0n,0n}),
        same_seed_word(rows,word))

def gate_stats(mask: Prefix.PackedColumns,+cells: Nat,+holes: Nat,+columns: Nat,+cap: Nat) ->
  {Natural.allows(mask,Nat.is_le(holes,cap),Nat.is_eq(Nat.mod(cells,Catalog.cell_modulus(Nat.mod(columns,4n))),0n)) ==
    Catalog.accepts_stats(columns,cap,Laws.with_totals(mask,cells,holes)) : Bool}:
  match mask:
    case Prefix.PackedColumns{_,_,_}: {==}

def layout_gate_at_size(+rows: Nat,+words: +List<Word(rows)>,+playable: Nat,+cap: Nat) ->
  {Natural.natural(Catalog.CodecKey{Catalog.Dimensions{List.length(&2,Word(rows),words),playable},rows,cap},
    Columns.flatten(rows,words)) ==
    Catalog.accepts_stats(List.length(&2,Word(rows),words),cap,
      Laws.observed_stats(rows,words,Catalog.Stats{Columns.seed(rows),0,0n,0n})) : Bool}:
  +seed = Columns.seed(rows)
  +size = List.length(&2,Word(rows),words)
  +bits = Columns.flatten(rows,words)
  +cells = Observe.cells(Nat.mul(size,rows),bits)
  +holes = Budget.prefix_holes(size,rows,bits)
  +common = Columns.observe(size,rows,bits,seed,0)
  +packed = Columns.masks(rows,words,seed,0)
  +quota = Nat.is_le(holes,cap)
  +residue = Nat.is_eq(Nat.mod(cells,Catalog.cell_modulus(Nat.mod(size,4n))),0n)
  %Equal.sym(Prefix.PackedColumns,common,packed,Columns.codec_residual_flattened_masks(rows,words,seed,0)) :
    {Natural.allows(_,quota,residue) == Catalog.accepts_stats(size,cap,Laws.with_totals(packed,cells,holes)) : Bool}
  gate_stats(packed,cells,holes,size,cap)

def layout_gate(+rows: Nat,+words: +List<Word(rows)>,+columns: Nat,+playable: Nat,+cap: Nat,
  size: {List.length(&2,Word(rows),words) == columns : Nat}) ->
  {Natural.natural(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},Columns.flatten(rows,words)) ==
    Catalog.accepts_stats(columns,cap,Laws.observed_stats(rows,words,Catalog.Stats{Columns.seed(rows),0,0n,0n})) : Bool}:
  %size :
    {Natural.natural(Catalog.CodecKey{Catalog.Dimensions{_,playable},rows,cap},Columns.flatten(rows,words)) ==
      Catalog.accepts_stats(_,cap,Laws.observed_stats(rows,words,Catalog.Stats{Columns.seed(rows),0,0n,0n})) : Bool}
  layout_gate_at_size(rows,words,playable,cap)

def original_summary(+rows: Nat,+columns: Nat,+word: Word(Nat.mul(columns,rows))) ->
  {Catalog.measure(Catalog.columns(columns,rows,Codec.collect(Nat.mul(columns,rows),[],word))) ==
    Layout.summarize(rows,Layout.layout(rows,columns,word),Catalog.measure([])) : Catalog.BoardStats}:
  %A.add_zero(columns) :
    {Catalog.measure(Catalog.columns(_,rows,Codec.collect(Nat.mul(columns,rows),[],word))) ==
      Layout.summarize(rows,Layout.layout(rows,columns,word),Catalog.measure([])) : Catalog.BoardStats}
  Layout.codec_catalog_layout_measures(rows,columns,word,0n,[])

def consumed_leaf(+n: Nat,+rules: Residual.Rules,+state: Residual.State,+word: Word(n)) ->
  {Residual.evaluate(n,rules,state,word) ==
    Residual.accepts(Columns.fields(Dense.restrict(n,Sweep.Cursor{rules,state},Columns.bits(n,word)))) : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit,tail}:
      consumed_leaf(k,rules,Residual.step(rules,k,state,bit),tail)

def Laws.codec_residual_catalog_structural_exact(key,word,valid):
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{+columns,+playable},+rows,+cap}:
      +n = Nat.mul(columns,rows)
      +bits = Columns.bits(n,word)
      +words = Layout.layout(rows,columns,word)
      +start : Catalog.BoardStats = Catalog.Stats{Columns.seed(rows),0,0n,0n}
      +observed = Laws.observed_stats(rows,words,start)
      +measured = Layout.summarize(rows,words,start)
      +legacy = Layout.summarize(rows,words,Catalog.measure([]))
      +actual_stats = Catalog.measure(Catalog.columns(columns,rows,Codec.collect(n,[],word)))
      +actual = Catalog.accepts_stats(columns,cap,actual_stats)
      +native = Residual.accepts(Observe.reached(key,bits))
      +view = Natural.natural(key,bits)
      +by_columns = Natural.natural(key,Columns.flatten(rows,words))
      +count = Layout.codec_catalog_layout_length(rows,columns,word)
      +positive_width = E.and_left(Nat.is_le(1n,columns),
        Bool.and(Nat.is_le(columns,14n),Bool.and(Nat.is_le(2n,rows),Bool.and(Nat.is_le(rows,playable),Nat.is_le(playable,28n)))),valid)
      +room = A.le_trans(rows,28n,32n,NaturalProof.row_bound(columns,playable,rows,cap,valid),{==})
      +nonempty = A.le_right(1n,columns,List.length(&2,Word(rows),words),
        Equal.sym(Nat,List.length(&2,Word(rows),words),columns,count),positive_width)
      +stats_agree = Equal.trans(Catalog.BoardStats,actual_stats,legacy,observed,original_summary(rows,columns,word),
        Equal.trans(Catalog.BoardStats,legacy,measured,observed,seed_summary(rows,words,nonempty),align_summary(rows,words,start,room)))
      Equal.trans(Bool,Residual.evaluate(n,Residual.rules(key),Residual.initial(key),word),native,actual,
        consumed_leaf(n,Residual.rules(key),Residual.initial(key),word),
        Equal.trans(Bool,native,view,actual,Natural.codec_residual_catalog_natural_acceptance(key,bits,valid),
          Equal.trans(Bool,view,by_columns,actual,
            Equal.cong(+List<Bool>,Bool,prefix => Natural.natural(key,prefix),bits,Columns.flatten(rows,words),
              Equal.sym(+List<Bool>,Columns.flatten(rows,words),bits,Layout.codec_catalog_layout_flattens(rows,columns,word))),
            Equal.trans(Bool,by_columns,Catalog.accepts_stats(columns,cap,observed),actual,
              layout_gate(rows,words,columns,playable,cap,count),
              Equal.cong(Catalog.BoardStats,Bool,Catalog.accepts_stats(columns,cap),observed,actual_stats,
                Equal.sym(Catalog.BoardStats,actual_stats,observed,stats_agree))))))
