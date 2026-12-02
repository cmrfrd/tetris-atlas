import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecBinomial.bend as Choice
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweepLabels.bend as LabelProof
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepLabelStatsLaws.bend as Laws

def row_count(+n: Nat,fill: Bool,+cells: Word(n)) ->
  {Nat.add(Cells.count(n,cells),Free.flag(fill)) == Cells.count(1n+n,WCon{fill,cells}) : Nat}:
  match fill:
    case False{}: A.add_zero(Cells.count(n,cells))
    case True{}:
      +count = Cells.count(n,cells)
      Equal.trans(Nat,Nat.add(count,1n),1n+Nat.add(count,0n),1n+count,A.add_succ(count,0n),
        Equal.cong(Nat,Nat,k => 1n+k,Nat.add(count,0n),count,A.add_zero(count)))

def successor_equal(+left: Nat,+right: Nat,same: {left == right : Nat}) -> {1n+left == 1n+right : Nat}:
  Equal.cong(Nat,Nat,n => 1n+n,left,right,same)

def inventory(+n: Nat,+mask: Word(n)) -> {Nat.add(Cells.count(n,mask),Binomial.holes_in(n,mask)) == n : Nat}:
  match n mask:
    case 0n WNil{}: {==}
    case 1n++k WCon{True{},+rest}:
      successor_equal(Nat.add(Cells.count(k,rest),Binomial.holes_in(k,rest)),k,inventory(k,rest))
    case 1n++k WCon{False{},+rest}:
      +active = Cells.count(k,rest)
      +inactive = Binomial.holes_in(k,rest)
      Equal.trans(Nat,Nat.add(active,1n+inactive),1n+Nat.add(active,inactive),1n+k,A.add_succ(active,inactive),
        successor_equal(Nat.add(active,inactive),k,inventory(k,rest)))

def Laws.codec_row_sweep_labelled_inactive(n,mask):
  +active = Cells.count(n,mask)
  +inactive = Binomial.holes_in(n,mask)
  +total = Nat.add(active,inactive)
  Equal.trans(Nat,Nat.sub(n,active),Nat.sub(total,active),inactive,
    Equal.cong(Nat,Nat,w => Nat.sub(w,active),n,total,Equal.sym(Nat,total,n,inventory(n,mask))),
    Choice.sub_shared_left(active,inactive))

def drops_fit(+n: Nat,+mask: Word(n),+row: Word(n)) ->
  {Nat.is_le(Labels.dropped(n,mask,row),Cells.count(n,mask)) == True{} : Bool}:
  match n mask row:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{},rest} WCon{_,tail}: drops_fit(k,rest,tail)
    case 1n+k WCon{True{},rest} WCon{False{},tail}: drops_fit(k,rest,tail)
    case 1n++k WCon{True{},+rest} WCon{True{},+tail}:
      A.le_step(Labels.dropped(k,rest,tail),Cells.count(k,rest),drops_fit(k,rest,tail))

def opens_fit(+n: Nat,+mask: Word(n),+row: Word(n)) ->
  {Nat.is_le(Labels.opened(n,mask,row),Binomial.holes_in(n,mask)) == True{} : Bool}:
  match n mask row:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{True{},rest} WCon{_,tail}: opens_fit(k,rest,tail)
    case 1n+k WCon{False{},rest} WCon{True{},tail}: opens_fit(k,rest,tail)
    case 1n++k WCon{False{},+rest} WCon{False{},+tail}:
      A.le_step(Labels.opened(k,rest,tail),Binomial.holes_in(k,rest),opens_fit(k,rest,tail))

def Laws.codec_row_sweep_labelled_bounds(n,mask,row):
  +available = Nat.sub(n,Cells.count(n,mask))
  +inactive = Binomial.holes_in(n,mask)
  (drops_fit(n,mask,row),A.le_right(Labels.opened(n,mask,row),inactive,available,
    Equal.sym(Nat,available,inactive,Laws.codec_row_sweep_labelled_inactive(n,mask)),opens_fit(n,mask,row)))

def Laws.codec_row_sweep_labelled_next(n,mask,row):
  match n mask row:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{},rest} WCon{False{},tail}: Laws.codec_row_sweep_labelled_next(k,rest,tail)
    case 1n++k WCon{False{},+rest} WCon{True{},+tail}:
      +count = Cells.count(k,Word.or(k,rest,tail))
      +active = Cells.count(k,rest)
      +new = Labels.opened(k,rest,tail)
      Equal.trans(Nat,1n+count,1n+Nat.add(active,new),Nat.add(active,1n+new),
        successor_equal(count,Nat.add(active,new),Laws.codec_row_sweep_labelled_next(k,rest,tail)),
        Equal.sym(Nat,Nat.add(active,1n+new),1n+Nat.add(active,new),A.add_succ(active,new)))
    case 1n++k WCon{True{},+rest} WCon{+bit,+tail}:
      successor_equal(Cells.count(k,Word.or(k,rest,tail)),Nat.add(Cells.count(k,rest),Labels.opened(k,rest,tail)),
        Laws.codec_row_sweep_labelled_next(k,rest,tail))

def row_balance(+n: Nat,+mask: Word(n),+row: Word(n)) ->
  {Nat.add(Cells.count(n,row),Labels.dropped(n,mask,row)) == Nat.add(Cells.count(n,mask),Labels.opened(n,mask,row)) : Nat}:
  match n mask row:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{},rest} WCon{False{},tail}: row_balance(k,rest,tail)
    case 1n++k WCon{False{},+rest} WCon{True{},+tail}:
      +active = Cells.count(k,rest)
      +new = Labels.opened(k,rest,tail)
      +row_plus_drop = Nat.add(Cells.count(k,tail),Labels.dropped(k,rest,tail))
      Equal.trans(Nat,1n+row_plus_drop,1n+Nat.add(active,new),Nat.add(active,1n+new),
        successor_equal(row_plus_drop,Nat.add(active,new),row_balance(k,rest,tail)),
        Equal.sym(Nat,Nat.add(active,1n+new),1n+Nat.add(active,new),A.add_succ(active,new)))
    case 1n++k WCon{True{},+rest} WCon{False{},+tail}:
      +pop = Cells.count(k,tail)
      +drop = Labels.dropped(k,rest,tail)
      +next = Nat.add(Cells.count(k,rest),Labels.opened(k,rest,tail))
      Equal.trans(Nat,Nat.add(pop,1n+drop),1n+Nat.add(pop,drop),1n+next,A.add_succ(pop,drop),
        successor_equal(Nat.add(pop,drop),next,row_balance(k,rest,tail)))
    case 1n++k WCon{True{},+rest} WCon{True{},+tail}:
      successor_equal(Nat.add(Cells.count(k,tail),Labels.dropped(k,rest,tail)),Nat.add(Cells.count(k,rest),Labels.opened(k,rest,tail)),
        row_balance(k,rest,tail))

def Laws.codec_row_sweep_labelled_population(n,mask,row):
  +active = Cells.count(n,mask)
  +pop = Cells.count(n,row)
  +drop = Labels.dropped(n,mask,row)
  +new = Labels.opened(n,mask,row)
  +kept = Nat.sub(active,drop)
  +started = Nat.add(drop,kept)
  +adjusted = Nat.add(kept,new)
  +split = A.sub_partition(active,drop,drops_fit(n,mask,row))
  +physical = Nat.add(pop,drop)
  +combined = Nat.add(active,new)
  A.cancel_left(drop,pop,adjusted,
    Equal.trans(Nat,Nat.add(drop,pop),physical,Nat.add(drop,adjusted),A.add_comm(drop,pop),
      Equal.trans(Nat,physical,combined,Nat.add(drop,adjusted),row_balance(n,mask,row),
        Equal.trans(Nat,combined,Nat.add(started,new),Nat.add(drop,adjusted),
          Equal.cong(Nat,Nat,n => Nat.add(n,new),active,started,Equal.sym(Nat,started,active,split)),A.add_assoc(drop,kept,new)))))
