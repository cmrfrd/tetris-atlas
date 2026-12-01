import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweep.bend as BoundsProof
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepLabelStats.bend as Stats
import ./CodecWide.bend as Wide
import ./CodecRowSweepPhysical.bend as PhysicalProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecQuery.bend as Sum
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepEnumerationLaws.bend as Enum
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepRaw.bend as RawProof
import ./CodecRowSweepRawLaws.bend as Raw
import ./CodecRowSweepPhysicalLaws.bend as Physical
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepHistoryLaws.bend as Laws

def flag_exact(+bit: Bool) -> {Free.flag(bit) == Bool.pick(Nat,bit,1n,0n) : Nat}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def admit_credit(+n: Nat,+cap: Nat,+modulus_tail: Nat,+at: U32,+passes: Bool,
  +state: Laws.Partial<n>,+rest: +List<Laws.Partial<n>>) ->
  {Laws.histogram(n,cap,modulus_tail,at,Laws.push(n,Laws.admit(n,passes,state),rest)) ==
    Nat.add(Transfer.credit(passes,Sweep.Limits{n,cap,1n+modulus_tail},Laws.project(n,state),at,1n),
      Laws.histogram(n,cap,modulus_tail,at,rest)) : Nat}:
  match passes:
    case False{}: {==}
    case True{}:
      +hit = Laws.at_slot(n,cap,modulus_tail,at,state)
      Equal.cong(Nat,Nat,k => Nat.add(k,Laws.histogram(n,cap,modulus_tail,at,rest)),
        Free.flag(hit),Bool.pick(Nat,hit,1n,0n),flag_exact(hit))

def physical(+n: Nat,cap: Nat,modulus_tail: Nat,at: U32,state: Laws.Partial<n>,
  cells: Word(n),fill: Bool,row: Free.Row,allowed: Bool) -> Nat:
  Laws.Partial{started,first,holes,residue} = state
  Physical.physical_credit(n,cap,modulus_tail,row,allowed,started,cells,first,holes,residue,fill,1n,at)

def place_credit(+n: Nat,+cap: Nat,+modulus_tail: Nat,+at: U32,+state: Laws.Partial<n>,
  +cells: Word(n),+fill: Bool,+constraints: Free.Row,+allowed: Bool,+rest: +List<Laws.Partial<n>>) ->
  {Laws.histogram(n,cap,modulus_tail,at,Laws.push(n,Laws.place(n,cap,modulus_tail,state,cells,fill,constraints,allowed),rest)) ==
    Nat.add(physical(n,cap,modulus_tail,at,state,cells,fill,constraints,allowed),
      Laws.histogram(n,cap,modulus_tail,at,rest)) : Nat}:
  match state constraints allowed:
    case _ _ False{}: {==}
    case Laws.Partial{+started,+first,holes,residue} Free.Row{_,_,full,here,above} True{}:
      +occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),Free.flag(Bool.and(first,Bool.not(fill))))
      previous = Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))
      passes = Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+n,occupied,full,here,previous))
      admit_credit(n,cap,modulus_tail,at,passes,
        Laws.Partial{Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,occupied),1n+modulus_tail)},rest)

def collapse(+n: Nat,+cap: Nat,+modulus_tail: Nat,+at: U32,+state: Laws.Partial<n>,+cells: Word(n),
  +constraints: Free.Row,+zero: Bool,+one: Bool,+rest: +List<Laws.Partial<n>>) ->
  {Laws.histogram(n,cap,modulus_tail,at,Laws.push(n,Laws.place(n,cap,modulus_tail,state,cells,False{},constraints,zero),
    Laws.push(n,Laws.place(n,cap,modulus_tail,state,cells,True{},constraints,one),rest))) ==
    Nat.add(Nat.add(physical(n,cap,modulus_tail,at,state,cells,False{},constraints,zero),
      physical(n,cap,modulus_tail,at,state,cells,True{},constraints,one)),
      Laws.histogram(n,cap,modulus_tail,at,rest)) : Nat}:
  +one_more = Laws.push(n,Laws.place(n,cap,modulus_tail,state,cells,True{},constraints,one),rest)
  +first = physical(n,cap,modulus_tail,at,state,cells,False{},constraints,zero)
  +second = physical(n,cap,modulus_tail,at,state,cells,True{},constraints,one)
  +tail = Laws.histogram(n,cap,modulus_tail,at,rest)
  +single = Laws.histogram(n,cap,modulus_tail,at,one_more)
  +both = Laws.histogram(n,cap,modulus_tail,at,
    Laws.push(n,Laws.place(n,cap,modulus_tail,state,cells,False{},constraints,zero),one_more))
  Equal.trans(Nat,both,Nat.add(first,single),Nat.add(Nat.add(first,second),tail),
    place_credit(n,cap,modulus_tail,at,state,cells,False{},constraints,zero,one_more),
    Equal.trans(Nat,Nat.add(first,single),Nat.add(first,Nat.add(second,tail)),Nat.add(Nat.add(first,second),tail),
      Equal.cong(Nat,Nat,k => Nat.add(first,k),single,Nat.add(second,tail),
        place_credit(n,cap,modulus_tail,at,state,cells,True{},constraints,one,rest)),
      Equal.sym(Nat,Nat.add(Nat.add(first,second),tail),Nat.add(first,Nat.add(second,tail)),A.add_assoc(first,second,tail))))

def observed(+row: Enum.Row,words: +List<Words.Bits()>) -> Nat:
  Enum.Row{+n,mask,first,holes,residue,+cap,+modulus_tail,+constraints,+at} = row
  Free.Row{zero,one,_,_,_} = constraints
  Laws.histogram(n,cap,modulus_tail,at,Laws.extend(n,cap,modulus_tail,constraints,Laws.Partial{mask,first,holes,residue},zero,one,words))

def summed(words: +List<Words.Bits()>,row: Enum.Row) -> Nat:
  Finite.sum(~Words.Bits(),~Enum.Row,~Enum.word_score,words,row)

def word_collapse(+row: Enum.Row,+bits: Words.Bits(),+tail: +List<Words.Bits()>) ->
  {observed(row,Con{bits,tail}) == Nat.add(Enum.word_score(row,bits),observed(row,tail)) : Nat}:
  match row:
    case Enum.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,Free.Row{+zero,+one,+full,+here,+above},+at}:
      +constraints : Free.Row = Free.Row{zero,one,full,here,above}
      +state : Laws.Partial<n> = Laws.Partial{mask,first,holes,residue}
      collapse(n,cap,modulus_tail,at,state,Words.read(n,bits),constraints,zero,one,
        Laws.extend(n,cap,modulus_tail,constraints,state,zero,one,tail))

def empty_exact(row: Enum.Row) -> {observed(row,[]) == 0n : Nat}:
  match row:
    case Enum.Row{_,_,_,_,_,_,_,Free.Row{_,_,_,_,_},_}: {==}

def observed_exact(+row: Enum.Row,words: +List<Words.Bits()>) ->
  {observed(row,words) == summed(words,row) : Nat}:
  match words:
    case Nil{}: empty_exact(row)
    case Con{+head,+tail}:
      +first = Enum.word_score(row,head)
      Equal.trans(Nat,observed(row,Con{head,tail}),Nat.add(first,observed(row,tail)),Nat.add(first,summed(tail,row)),
        word_collapse(row,head,tail),
        Equal.cong(Nat,Nat,k => Nat.add(first,k),observed(row,tail),summed(tail,row),observed_exact(row,tail)))

def successor_observation(+n: Nat,+started: Word(n),+source: Sweep.State,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32) ->
  {observed(Raw.observe(n,started,source,cap,modulus_tail,row,at),Words.words(Enum.width(Raw.observe(n,started,source,cap,modulus_tail,row,at)))) ==
    Laws.histogram(n,cap,modulus_tail,at,Laws.successors(n,cap,modulus_tail,row,Laws.from_source(n,started,source))) : Nat}:
  match source row:
    case Sweep.State{_,_,_,_} Free.Row{_,_,_,_,_}: {==}

def decoded_histogram(+n: Nat,+started: Word(n),+index: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,
  active: {Groups.active(Groups.source_state(cap,modulus_tail,index)) == Cells.count(n,started) : Nat}) ->
  {Matrix.weight(index,n,cap,modulus_tail,row,at) == Laws.histogram(n,cap,modulus_tail,at,
    Laws.successors(n,cap,modulus_tail,row,Laws.from_source(n,started,Groups.source_state(cap,modulus_tail,index)))) : Nat}:
  +source = Groups.source_state(cap,modulus_tail,index)
  +view = Raw.observe(n,started,source,cap,modulus_tail,row,at)
  +words = Words.words(Enum.width(view))
  +exact = observed_exact(view,words)
  +physical_count = Laws.histogram(n,cap,modulus_tail,at,Laws.successors(n,cap,modulus_tail,row,Laws.from_source(n,started,source)))
  +raw_count = Raw.raw_count(view)
  Equal.trans(Nat,Matrix.weight(index,n,cap,modulus_tail,row,at),raw_count,physical_count,
    Raw.codec_row_sweep_matrix_raw_exact(n,started,index,cap,modulus_tail,row,at,active),
    Equal.trans(Nat,raw_count,observed(view,words),physical_count,
      Equal.sym(Nat,observed(view,words),raw_count,exact),
      successor_observation(n,started,source,cap,modulus_tail,row,at)))

def decoded_population(+n: Nat,started: Word(n),source: Sweep.State,+cap: Nat,+modulus_tail: Nat,row: Free.Row,at: U32) -> Nat:
  Laws.histogram(n,cap,modulus_tail,at,Laws.successors(n,cap,modulus_tail,row,Laws.from_source(n,started,source)))

def Laws.codec_row_sweep_successor_histogram(n,partial,index,cap,modulus_tail,row,at,same):
  match partial:
    case Laws.Partial{+started,+first,+holes,+residue}:
      +source = Groups.source_state(cap,modulus_tail,index)
      +actual = Laws.project(n,partial)
      +weight = Matrix.weight(index,n,cap,modulus_tail,row,at)
      +active = Equal.cong(Sweep.State,Nat,Groups.active,source,actual,same)
      Equal.trans(Nat,weight,decoded_population(n,started,source,cap,modulus_tail,row,at),decoded_population(n,started,actual,cap,modulus_tail,row,at),decoded_histogram(n,started,index,cap,modulus_tail,row,at,active),
        Equal.cong(Sweep.State,Nat,state => decoded_population(n,started,state,cap,modulus_tail,row,at),source,actual,same))

def active_fits(+n: Nat,+mask: Word(n)) -> {Nat.is_le(Cells.count(n,mask),n) == True{} : Bool}:
  +active = Cells.count(n,mask)
  +inactive = Binomial.holes_in(n,mask)
  A.le_right(active,Nat.add(active,inactive),n,Stats.inventory(n,mask),PhysicalProof.leading_sum_le(active,inactive))

def bounded(+n: Nat,+cap: Nat,+modulus_tail: Nat,+mask: Word(n),+first: Bool,+holes: Nat,+residue: Nat,
  +paid: {Nat.is_le(holes,cap) == True{} : Bool},+modular: {Nat.is_le(residue,modulus_tail) == True{} : Bool}) ->
  Laws.Fits(n,cap,modulus_tail,Laws.Partial{mask,first,holes,residue}):
  +active = Cells.count(n,mask)
  (Bounds.codec_row_sweep_slot_roundtrip(n,cap,modulus_tail,active,first,holes,residue,paid,modular),
    Bounds.codec_row_sweep_slot_bounded(n,cap,modulus_tail,active,first,holes,residue,active_fits(n,mask),paid,modular))

def admitted_fits(+n: Nat,+cap: Nat,+modulus_tail: Nat,+mask: Word(n),+first: Bool,+spent: Nat,+total: Nat,
  +paid: Bool,geometry: Bool,receipt: {paid == Nat.is_le(spent,cap) : Bool}) ->
  Laws.Accepted(n,cap,modulus_tail,Laws.admit(n,Bool.and(paid,geometry),
    Laws.Partial{mask,first,spent,Nat.mod(total,1n+modulus_tail)})):
  match paid geometry:
    case False{} _: Unit{}
    case True{} False{}: Unit{}
    case True{} True{}:
      bounded(n,cap,modulus_tail,mask,first,spent,Nat.mod(total,1n+modulus_tail),
        Equal.sym(Bool,True{},Nat.is_le(spent,cap),receipt),Wide.division_remainder_fits(modulus_tail,total))

def Laws.codec_row_sweep_successor_fits(n,cap,modulus_tail,state,cells,fill,constraints,allowed):
  match state constraints allowed:
    case _ _ False{}: Unit{}
    case Laws.Partial{+started,+first,holes,residue} Free.Row{_,_,full,here,above} True{}:
      +occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),Free.flag(Bool.and(first,Bool.not(fill))))
      previous = Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))
      admitted_fits(n,cap,modulus_tail,Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.add(residue,occupied),
        Nat.is_le(spent,cap),Free.allows_row(1n+n,occupied,full,here,previous),{==})

def push_fits(+n: Nat,+cap: Nat,+modulus_tail: Nat,+result: Maybe<&2,Laws.Partial<n>>,
  +tail: +List<Laws.Partial<n>>,valid: Laws.Accepted(n,cap,modulus_tail,result),rest: Laws.AllFit(n,cap,modulus_tail,tail)) ->
  Laws.AllFit(n,cap,modulus_tail,Laws.push(n,result,tail)):
  match result:
    case None{}: rest
    case Some{_}: (valid,rest)

def extend_fits(+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+partial: Laws.Partial<n>,
  +zero: Bool,+one: Bool,+words: +List<Words.Bits()>) ->
  Laws.AllFit(n,cap,modulus_tail,Laws.extend(n,cap,modulus_tail,row,partial,zero,one,words)):
  match words:
    case Nil{}: Unit{}
    case Con{head,+tail}:
      +cells = Words.read(n,head)
      +a = Laws.place(n,cap,modulus_tail,partial,cells,False{},row,zero)
      +b = Laws.place(n,cap,modulus_tail,partial,cells,True{},row,one)
      +rest = Laws.extend(n,cap,modulus_tail,row,partial,zero,one,tail)
      push_fits(n,cap,modulus_tail,a,Laws.push(n,b,rest),
        Laws.codec_row_sweep_successor_fits(n,cap,modulus_tail,partial,cells,False{},row,zero),
        push_fits(n,cap,modulus_tail,b,rest,Laws.codec_row_sweep_successor_fits(n,cap,modulus_tail,partial,cells,True{},row,one),
          extend_fits(n,cap,modulus_tail,row,partial,zero,one,tail)))

def successors_fit(+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,partial: Laws.Partial<n>) ->
  Laws.AllFit(n,cap,modulus_tail,Laws.successors(n,cap,modulus_tail,row,partial)):
  match row:
    case Free.Row{+zero,+one,_,_,_}:
      extend_fits(n,cap,modulus_tail,row,partial,zero,one,Words.words(n))

def append_fits(+n: Nat,+cap: Nat,+modulus_tail: Nat,+left: +List<Laws.Partial<n>>,+right: +List<Laws.Partial<n>>,
  a: Laws.AllFit(n,cap,modulus_tail,left),b: Laws.AllFit(n,cap,modulus_tail,right)) ->
  Laws.AllFit(n,cap,modulus_tail,List.append(&2,Laws.Partial<n>,left,right)):
  match left:
    case Nil{}: b
    case Con{_,+tail}:
      (head,rest) = a
      (head,append_fits(n,cap,modulus_tail,tail,right,rest,b))

def advance_fits(+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+items: +List<Laws.Partial<n>>) ->
  Laws.AllFit(n,cap,modulus_tail,Laws.advance(n,cap,modulus_tail,row,items)):
  match items:
    case Nil{}: Unit{}
    case Con{+head,+tail}:
      append_fits(n,cap,modulus_tail,Laws.successors(n,cap,modulus_tail,row,head),Laws.advance(n,cap,modulus_tail,row,tail),
        successors_fit(n,cap,modulus_tail,row,head),advance_fits(n,cap,modulus_tail,row,tail))

def run_fits(+rows: Nat,+n: Nat,+cap: Nat,+modulus_tail: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  +items: +List<Laws.Partial<n>>,fit: Laws.AllFit(n,cap,modulus_tail,items)) ->
  Laws.AllFit(n,cap,modulus_tail,Laws.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,items)):
  match rows:
    case 0n: fit
    case 1n++k:
      +row = Free.row_masks(k,ones,zeros,common,occupied)
      run_fits(k,n,cap,modulus_tail,ones,zeros,common,occupied,Laws.advance(n,cap,modulus_tail,row,items),
        advance_fits(n,cap,modulus_tail,row,items))

def Laws.codec_row_sweep_history_run_fits(rows,n,cap,modulus_tail,ones,zeros,common,occupied):
  run_fits(rows,n,cap,modulus_tail,ones,zeros,common,occupied,Laws.seed(n),
    (bounded(n,cap,modulus_tail,Word.zero(n),False{},0n,0n,A.zero_le(cap),A.zero_le(modulus_tail)),Unit{}))

def append_histogram(+n: Nat,+cap: Nat,+modulus_tail: Nat,+at: U32,+left: +List<Laws.Partial<n>>,+right: +List<Laws.Partial<n>>) ->
  {Nat.add(Laws.histogram(n,cap,modulus_tail,at,left),Laws.histogram(n,cap,modulus_tail,at,right)) ==
    Laws.histogram(n,cap,modulus_tail,at,List.append(&2,Laws.Partial<n>,left,right)) : Nat}:
  match left:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +hit = Free.flag(Laws.at_slot(n,cap,modulus_tail,at,head))
      +a = Laws.histogram(n,cap,modulus_tail,at,tail)
      +b = Laws.histogram(n,cap,modulus_tail,at,right)
      +joined = Laws.histogram(n,cap,modulus_tail,at,List.append(&2,Laws.Partial<n>,tail,right))
      Equal.trans(Nat,Nat.add(Nat.add(hit,a),b),Nat.add(hit,Nat.add(a,b)),Nat.add(hit,joined),
        A.add_assoc(hit,a,b),Equal.cong(Nat,Nat,k => Nat.add(hit,k),Nat.add(a,b),joined,
          append_histogram(n,cap,modulus_tail,at,tail,right)))

def Laws.codec_row_sweep_history_layer_exact(n,cap,modulus_tail,row,at,items,fit):
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      ((same,_),rest) = fit
      +index = Laws.index(n,cap,modulus_tail,head)
      +first = Laws.successors(n,cap,modulus_tail,row,head)
      +later = Laws.advance(n,cap,modulus_tail,row,tail)
      +weight = Matrix.weight(index,n,cap,modulus_tail,row,at)
      +others = Laws.weighted(n,cap,modulus_tail,row,at,tail)
      +left = Laws.histogram(n,cap,modulus_tail,at,first)
      +right = Laws.histogram(n,cap,modulus_tail,at,later)
      Equal.trans(Nat,Nat.add(weight,others),Nat.add(left,right),
        Laws.histogram(n,cap,modulus_tail,at,List.append(&2,Laws.Partial<n>,first,later)),
        Sum.sum_exact(weight,others,left,right,Laws.codec_row_sweep_successor_histogram(n,head,index,cap,modulus_tail,row,at,same),
          Laws.codec_row_sweep_history_layer_exact(n,cap,modulus_tail,row,at,tail,rest)),
        append_histogram(n,cap,modulus_tail,at,first,later))
