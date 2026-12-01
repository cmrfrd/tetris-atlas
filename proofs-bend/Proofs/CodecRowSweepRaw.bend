import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Eq
import ./CodecFiniteSum.bend as FiniteProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepQuotaGrid.bend as GridProof
import ./CodecRowSweepQuotaGridLaws.bend as Grid
import ./CodecRowSweepEnumeration.bend as EnumProof
import ./CodecRowSweepEnumerationLaws.bend as Enum
import ./CodecRowSweepPhysical.bend as PhysicalProof
import ./CodecRowSweepPhysicalLaws.bend as Physical
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepLabelStats.bend as StatsProof
import ./CodecRowSweepLabelStatsLaws.bend as Stats
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepDepositLaws.bend as Deposit
import ./CodecRowSweepLabelMatrixLaws.bend as Matrix
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepMatrixLaws.bend as Weights
import ./CodecRowSweepRawLaws.bend as Laws

def open_range_sum(+left: Nat,+first: Nat,+dropped: Nat,+row: Enum.Row) ->
  {Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,Grid.open_range(left,first,dropped),row) ==
    Matrix.open_groups(Enum.width(row),left,first,dropped,Laws.fiber(row)) : Nat}:
  match left row:
    case 0n Enum.Row{n,mask,first_bit,holes,residue,cap,modulus_tail,constraints,target}: A.add_zero(Laws.group_score(row,Grid.Quota{dropped,first}))
    case 1n++k Enum.Row{+n,+mask,+first_bit,+holes,+residue,+cap,+modulus_tail,+constraints,+target}:
      Equal.cong(Nat,Nat,n => Nat.add(Laws.group_score(row,Grid.Quota{dropped,first}),n),
        Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,Grid.open_range(k,1n+first,dropped),row),
        Matrix.open_groups(Enum.width(row),k,1n+first,dropped,Laws.fiber(row)),open_range_sum(k,1n+first,dropped,row))

def rectangle_sum(+left: Nat,+first: Nat,+row: Enum.Row) ->
  {Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,Grid.rectangle(left,first,Laws.unopened(row)),row) ==
    Matrix.drop_groups(Enum.width(row),left,first,Laws.fiber(row)) : Nat}:
  match left row:
    case 0n Enum.Row{n,mask,first_bit,holes,residue,cap,modulus_tail,constraints,target}: open_range_sum(Laws.unopened(row),0n,first,row)
    case 1n++k Enum.Row{+n,+mask,+first_bit,+holes,+residue,+cap,+modulus_tail,+constraints,+target}:
      +max = Laws.unopened(row)
      +head = Grid.open_range(max,0n,first)
      +tail = Grid.rectangle(k,1n+first,max)
      +a = Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,head,row)
      +b = Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,tail,row)
      +x = Matrix.open_groups(Enum.width(row),max,0n,first,Laws.fiber(row))
      +y = Matrix.drop_groups(Enum.width(row),k,1n+first,Laws.fiber(row))
      Equal.trans(Nat,Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,List.append(&2,Grid.Quota,head,tail),row),Nat.add(a,b),Nat.add(x,y),
        Finite.codec_finite_sum_append(~Grid.Quota,~Enum.Row,~Laws.group_score,head,tail,row),
        Eq.sum_exact(a,b,x,y,open_range_sum(max,0n,first,row),rectangle_sum(k,1n+first,row)))

def one_group_reads(+bits: +List<Words.Bits()>,+q: Grid.Quota,+row: Enum.Row) ->
  {Finite.row(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,bits,q,row) ==
    Finite.sum(~Words.Bits(),~Enum.Group,~g => word => Enum.restrict(g,word),bits,Laws.group(row,q)) : Nat}:
  match bits:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +here = Laws.pair_score(row,q,head)
      Equal.cong(Nat,Nat,n => Nat.add(here,n),Finite.row(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,tail,q,row),
        Finite.sum(~Words.Bits(),~Enum.Group,~g => word => Enum.restrict(g,word),tail,Laws.group(row,q)),one_group_reads(tail,q,row))

def whole_group_reads(q: Grid.Quota,+row: Enum.Row) ->
  {Finite.row(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,Words.words(Enum.width(row)),q,row) ==
    Laws.group_score(row,q) : Nat}:
  Grid.Quota{+dropped,+opened} = q
  +bits = Words.words(Enum.width(row))
  +sum = Finite.row(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,bits,q,row)
  +listed = Finite.sum(~Words.Bits(),~Enum.Group,~g => word => Enum.restrict(g,word),bits,Laws.group(row,q))
  Equal.trans(Nat,sum,listed,Laws.group_score(row,q),one_group_reads(bits,q,row),Enum.codec_row_sweep_group_enumerated_exact(row,dropped,opened))

def counts_to_grid(+quotas: +List<Grid.Quota>,+row: Enum.Row) ->
  {Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,quotas,row) ==
    Finite.rows(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,quotas,Words.words(Enum.width(row)),row) : Nat}:
  match quotas:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +bits = Words.words(Enum.width(row))
      +left = Laws.group_score(row,head)
      +right = Finite.row(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,bits,head,row)
      Eq.sum_exact(left,Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,tail,row),
        right,Finite.rows(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,tail,bits,row),
        Equal.sym(Nat,right,left,whole_group_reads(head,row)),counts_to_grid(tail,row))

type WordCase is Data:
  WordCase{row: Enum.Row,bits: Words.Bits()}

def word_group(query: WordCase,q: Grid.Quota) -> Nat:
  WordCase{row,bits} = query
  Laws.pair_score(row,q,bits)

def word_target(query: WordCase) -> Grid.Target:
  WordCase{Enum.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,+constraints,+target},+bits} = query
  +cells = Words.read(n,bits)
  Grid.Target{Labels.dropped(n,mask,cells),Labels.opened(n,mask,cells),
    Enum.word_score(Enum.Row{n,mask,first,holes,residue,cap,modulus_tail,constraints,target},bits)}

def quota_factor(query: WordCase,q: Grid.Quota) -> Nat:
  Grid.select(word_target(query),q)

def group_is_selector(+query: WordCase,+q: Grid.Quota) -> {word_group(query,q) == quota_factor(query,q) : Nat}:
  WordCase{Enum.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,+constraints,+target},+bits} = query
  Grid.Quota{+dropped,+opened} = q
  +cells = Words.read(n,bits)
  +value = Enum.word_score(Enum.Row{n,mask,first,holes,residue,cap,modulus_tail,constraints,target},bits)
  Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,value,0n),Board.accepted(n,Labels.fills(n,mask,dropped,opened),cells),
    Bool.and(Nat.is_eq(dropped,Labels.dropped(n,mask,cells)),Nat.is_eq(opened,Labels.opened(n,mask,cells))),
    Labels.codec_row_sweep_labelled_fills_exact(n,mask,cells,dropped,opened))

def range_has_paid(+n: Nat,+cap: Nat,+mask: Word(n),+cells: Word(n),+first: Bool,+holes: Nat,+residue: Nat,+fill: Bool,+test: Bool,
  known: {Nat.is_le(Nat.add(Nat.add(holes,Labels.dropped(n,mask,cells)),Free.flag(Bool.and(first,Bool.not(fill)))),cap) == test : Bool},
  outside: {Nat.is_le(Labels.dropped(n,mask,cells),Sweep.room(cap,Sweep.State{Cells.count(n,mask),first,holes,residue})) == False{} : Bool}) ->
  {Nat.is_le(Nat.add(Nat.add(holes,Labels.dropped(n,mask,cells)),Free.flag(Bool.and(first,Bool.not(fill)))),cap) == False{} : Bool}:
  match test:
    case False{}: known
    case True{}:
      +drop = Labels.dropped(n,mask,cells)
      +active = Cells.count(n,mask)
      +extra = Free.flag(Bool.and(first,Bool.not(fill)))
      +range = Nat.is_le(drop,Sweep.room(cap,Sweep.State{active,first,holes,residue}))
      Empty.absurd({Nat.is_le(Nat.add(Nat.add(holes,drop),extra),cap) == False{} : Bool},
        A.false_true(Equal.trans(Bool,False{},range,True{},Equal.sym(Bool,range,False{},outside),
          PhysicalProof.budget_range(cap,active,first,holes,residue,drop,extra,StatsProof.drops_fit(n,mask,cells),known))))

def outside_credit(+n: Nat,+cap: Nat,+modulus_tail: Nat,+constraints: Free.Row,+allowed: Bool,+mask: Word(n),+cells: Word(n),
  +first: Bool,+holes: Nat,+residue: Nat,+fill: Bool,+at: U32,
  outside: {Nat.is_le(Labels.dropped(n,mask,cells),Sweep.room(cap,Sweep.State{Cells.count(n,mask),first,holes,residue})) == False{} : Bool}) ->
  {Physical.physical_credit(n,cap,modulus_tail,constraints,allowed,mask,cells,first,holes,residue,fill,1n,at) == 0n : Nat}:
  match constraints allowed:
    case _ False{}: {==}
    case Free.Row{_,_,+full,+here,+above} True{}:
      +spent = Nat.add(Nat.add(holes,Labels.dropped(n,mask,cells)),Free.flag(Bool.and(first,Bool.not(fill))))
      +paid = Nat.is_le(spent,cap)
      +occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +prior = Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,mask))))
      +limits : Sweep.Bounds = Sweep.Limits{n,cap,1n+modulus_tail}
      +state = Deposit.destination(modulus_tail,Cells.count(n,Word.or(n,mask,cells)),first,fill,spent,occupied,residue)
      %Equal.sym(Bool,paid,False{},range_has_paid(n,cap,mask,cells,first,holes,residue,fill,paid,{==},outside)) :
        {Transfer.credit(Bool.and(_,Free.allows_row(1n+n,occupied,full,here,prior)),limits,state,at,1n) == 0n : Nat}
      {==}

def drop_fits(+row: Enum.Row,bits: Words.Bits()) -> Bool:
  Enum.Row{+n,mask,_,_,_,_,_,_,_} = row
  Nat.is_le(Labels.dropped(n,mask,Words.read(n,bits)),Laws.room(row))

def open_fits(+row: Enum.Row,bits: Words.Bits()) -> Bool:
  Enum.Row{+n,mask,_,_,_,_,_,_,_} = row
  Nat.is_le(Labels.opened(n,mask,Words.read(n,bits)),Laws.unopened(row))

def opened_bound(+n: Nat,+mask: Word(n),+cells: Word(n),
  counts: {Nat.is_le(Labels.dropped(n,mask,cells),Cells.count(n,mask)) == True{} : Bool}
    & {Nat.is_le(Labels.opened(n,mask,cells),Nat.sub(n,Cells.count(n,mask))) == True{} : Bool}) ->
  {Nat.is_le(Labels.opened(n,mask,cells),Nat.sub(n,Cells.count(n,mask))) == True{} : Bool}:
  (_,bound) = counts
  bound

def keep_weight(+row: Enum.Row,+bits: Words.Bits(),+fits: Bool,
  +known: {drop_fits(row,bits) == fits : Bool}) ->
  {Bool.pick(Nat,Bool.and(drop_fits(row,bits),open_fits(row,bits)),Enum.word_score(row,bits),0n) ==
    Enum.word_score(row,bits) : Nat}:
  match row fits:
    case Enum.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,+constraints,+target} True{}:
      +cells = Words.read(n,bits)
      +filled_ok = opened_bound(n,mask,cells,Stats.codec_row_sweep_labelled_bounds(n,mask,cells))
      +value = Enum.word_score(row,bits)
      %Equal.sym(Bool,drop_fits(row,bits),True{},known) : {Bool.pick(Nat,Bool.and(_,open_fits(row,bits)),value,0n) == value : Nat}
      %Equal.sym(Bool,open_fits(row,bits),True{},filled_ok) : {Bool.pick(Nat,_,value,0n) == value : Nat}
      {==}
    case Enum.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,Free.Row{+zero,+one,+full,+here,+above},+target} False{}:
      +cells = Words.read(n,bits)
      +constraints : Free.Row = Free.Row{zero,one,full,here,above}
      +value = Enum.word_score(row,bits)
      +no = Physical.physical_credit(n,cap,modulus_tail,constraints,zero,mask,cells,first,holes,residue,False{},1n,target)
      +yes = Physical.physical_credit(n,cap,modulus_tail,constraints,one,mask,cells,first,holes,residue,True{},1n,target)
      %Equal.sym(Bool,drop_fits(row,bits),False{},known) : {Bool.pick(Nat,Bool.and(_,open_fits(row,bits)),value,0n) == value : Nat}
      Equal.sym(Nat,value,0n,Eq.sum_exact(no,yes,0n,0n,
        outside_credit(n,cap,modulus_tail,constraints,zero,mask,cells,first,holes,residue,False{},target,known),
        outside_credit(n,cap,modulus_tail,constraints,one,mask,cells,first,holes,residue,True{},target,known)))

def column_to_list(+quotas: +List<Grid.Quota>,+bits: Words.Bits(),+row: Enum.Row) ->
  {Finite.row(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),quotas,bits,row) ==
    Finite.sum(~Grid.Quota,~WordCase,~word_group,quotas,WordCase{row,bits}) : Nat}:
  match quotas:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Equal.cong(Nat,Nat,n => Nat.add(Laws.pair_score(row,head,bits),n),
        Finite.row(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),tail,bits,row),
        Finite.sum(~Grid.Quota,~WordCase,~word_group,tail,WordCase{row,bits}),column_to_list(tail,bits,row))

def matching_quota(+row: Enum.Row,+bits: Words.Bits()) ->
  {Finite.row(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),
    Grid.rectangle(Laws.room(row),0n,Laws.unopened(row)),bits,row) == Enum.word_score(row,bits) : Nat}:
  Enum.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,+constraints,+target} = row
  +ctx : WordCase = WordCase{row,bits}
  +quotas = Grid.rectangle(Laws.room(row),0n,Laws.unopened(row))
  +entries = Finite.sum(~Grid.Quota,~WordCase,~word_group,quotas,ctx)
  +selected = Finite.sum(~Grid.Quota,~WordCase,~quota_factor,quotas,ctx)
  +count = Finite.sum(~Grid.Quota,~Grid.Target,~Grid.select,quotas,word_target(ctx))
  +value = Enum.word_score(row,bits)
  +allowed = Bool.pick(Nat,Bool.and(drop_fits(row,bits),open_fits(row,bits)),value,0n)
  +initial = Finite.row(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),quotas,bits,row)
  Equal.trans(Nat,initial,entries,value,column_to_list(quotas,bits,row),
    Equal.trans(Nat,entries,selected,value,Finite.codec_finite_sum_cong(~Grid.Quota,~WordCase,~word_group,~quota_factor,~group_is_selector,quotas,ctx),
      Equal.trans(Nat,selected,count,value,
        Finite.codec_finite_sum_context(~Grid.Quota,~WordCase,~Grid.Target,~word_target,~Grid.select,quotas,ctx),
        Equal.trans(Nat,count,allowed,value,
          Grid.codec_row_sweep_quota_grid_select(Laws.room(row),Laws.unopened(row),Labels.dropped(n,mask,Words.read(n,bits)),
            Labels.opened(n,mask,Words.read(n,bits)),value),
          keep_weight(row,bits,drop_fits(row,bits),{==})))))

def grid_to_words(+bits: +List<Words.Bits()>,+row: Enum.Row) ->
  {Finite.rows(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),
    bits,Grid.rectangle(Laws.room(row),0n,Laws.unopened(row)),row) ==
    Finite.sum(~Words.Bits(),~Enum.Row,~Enum.word_score,bits,row) : Nat}:
  match bits:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +quotas = Grid.rectangle(Laws.room(row),0n,Laws.unopened(row))
      Eq.sum_exact(Finite.row(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),quotas,head,row),
        Finite.rows(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),tail,quotas,row),
        Enum.word_score(row,head),Finite.sum(~Words.Bits(),~Enum.Row,~Enum.word_score,tail,row),
        matching_quota(row,head),grid_to_words(tail,row))

def Laws.codec_row_sweep_groups_raw_exact(row):
  +words = Words.words(Enum.width(row))
  +quotas = Grid.rectangle(Laws.room(row),0n,Laws.unopened(row))
  +groups = Matrix.drop_groups(Enum.width(row),Laws.room(row),0n,Laws.fiber(row))
  +sum = Finite.sum(~Grid.Quota,~Enum.Row,~Laws.group_score,quotas,row)
  +group_first = Finite.rows(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,quotas,words,row)
  +word_first = Finite.rows(~Words.Bits(),~Grid.Quota,~Enum.Row,~c => word => q => Laws.pair_score(c,q,word),words,quotas,row)
  +expected = Laws.raw_count(row)
  Equal.trans(Nat,groups,sum,expected,Equal.sym(Nat,sum,groups,rectangle_sum(Laws.room(row),0n,row)),
    Equal.trans(Nat,sum,group_first,expected,counts_to_grid(quotas,row),
      Equal.trans(Nat,group_first,word_first,expected,Finite.codec_finite_sum_swap(~Grid.Quota,~Words.Bits(),~Enum.Row,~Laws.pair_score,quotas,words,row),
        grid_to_words(words,row))))

def group_by_source(+n: Nat,+mask: Word(n),+source: Sweep.State,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,
  matched: {Groups.active(source) == Cells.count(n,mask) : Nat}) ->
  {Matrix.drop_groups(n,Sweep.room(cap,source),0n,Matrix.Fiber{mask,source,cap,modulus_tail,row,at}) ==
    Laws.raw_count(Laws.observe(n,mask,source,cap,modulus_tail,row,at)) : Nat}:
  Sweep.State{+active,+first,+holes,+residue} = source
  +expected : Enum.Row = Enum.Row{n,mask,first,holes,residue,cap,modulus_tail,row,at}
  %Equal.sym(Nat,active,Cells.count(n,mask),matched) :
    {Matrix.drop_groups(n,Sweep.room(cap,Sweep.State{_,first,holes,residue}),0n,
      Matrix.Fiber{mask,Sweep.State{_,first,holes,residue},cap,modulus_tail,row,at}) ==
      Laws.raw_count(expected) : Nat}
  Laws.codec_row_sweep_groups_raw_exact(expected)

def Laws.codec_row_sweep_matrix_raw_exact(n,mask,index,cap,modulus_tail,row,at,active):
  +source = Groups.source_state(cap,modulus_tail,index)
  +groups = Matrix.drop_groups(n,Sweep.room(cap,source),0n,Matrix.Fiber{mask,source,cap,modulus_tail,row,at})
  +expected = Laws.raw_count(Laws.observe(n,mask,source,cap,modulus_tail,row,at))
  Equal.trans(Nat,Weights.weight(index,n,cap,modulus_tail,row,at),groups,expected,
    Matrix.codec_row_sweep_labelled_matrix_exact(n,mask,index,cap,modulus_tail,row,at,active),
    group_by_source(n,mask,source,cap,modulus_tail,row,at,active))
