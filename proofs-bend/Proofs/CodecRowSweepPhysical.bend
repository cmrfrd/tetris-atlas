import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecQuery.bend as Sum
import ./Arithmetic.bend as A
import ./Policy.bend as Logic
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweep.bend as BoundsProof
import ./CodecRowSweepDepositLaws.bend as Deposit
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepLabelStats.bend as StatsProof
import ./CodecRowSweepLabelStatsLaws.bend as Stats
import ./CodecRowSweepTransfer.bend as TransferProof
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepPhysicalLaws.bend as Laws

def Laws.codec_row_sweep_physical_credit_exact(n,cap,modulus_tail,constraints,allowed,started,cells,first,holes,residue,fill,value,at):
  match constraints allowed:
    case _ False{}: {==}
    case Free.Row{_,_,+full,+here,+above} True{}:
      +active = Cells.count(n,started)
      +next = Cells.count(n,Word.or(n,started,cells))
      +rows = Cells.count(n,cells)
      +drop = Labels.dropped(n,started,cells)
      +open = Labels.opened(n,started,cells)
      +group_next = Nat.add(active,open)
      +group_rows = Nat.add(Nat.sub(active,drop),open)
      +spent = Nat.add(Nat.add(holes,drop),Free.flag(Bool.and(first,Bool.not(fill))))
      +previous = Bool.or(above,Bool.or(first,Nat.is_lt(0n,active)))
      +bound : Sweep.Bounds = Sweep.Limits{n,cap,1n+modulus_tail}
      +model = Transfer.contribution(True{},n,cap,modulus_tail,constraints,Sweep.State{active,first,holes,residue},
        Sweep.Change{group_next,group_rows,drop,value},fill,at)
      %Equal.sym(Nat,next,group_next,Stats.codec_row_sweep_labelled_next(n,started,cells)) :
        {Transfer.credit(Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+n,Nat.add(rows,Free.flag(fill)),full,here,previous)),bound,
          Deposit.destination(modulus_tail,_,first,fill,spent,Nat.add(rows,Free.flag(fill)),residue),at,value) == model : Nat}
      %Equal.sym(Nat,rows,group_rows,Stats.codec_row_sweep_labelled_population(n,started,cells)) :
        {Transfer.credit(Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+n,Nat.add(_,Free.flag(fill)),full,here,previous)),bound,
          Deposit.destination(modulus_tail,group_next,first,fill,spent,Nat.add(_,Free.flag(fill)),residue),at,value) == model : Nat}
      {==}

def Laws.codec_row_sweep_physical_choices_exact(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,value,at):
  Free.Row{+zero,+one,_,_,_} = constraints
  +active = Cells.count(n,started)
  +drop = Labels.dropped(n,started,cells)
  +open = Labels.opened(n,started,cells)
  +source : Sweep.State = Sweep.State{active,first,holes,residue}
  +change : Sweep.Change<Nat> = Sweep.Change{Nat.add(active,open),Nat.add(Nat.sub(active,drop),open),drop,value}
  Sum.sum_exact(Laws.physical_credit(n,cap,modulus_tail,constraints,zero,started,cells,first,holes,residue,False{},value,at),
    Laws.physical_credit(n,cap,modulus_tail,constraints,one,started,cells,first,holes,residue,True{},value,at),
    Transfer.contribution(zero,n,cap,modulus_tail,constraints,source,change,False{},at),
    Transfer.contribution(one,n,cap,modulus_tail,constraints,source,change,True{},at),
    Laws.codec_row_sweep_physical_credit_exact(n,cap,modulus_tail,constraints,zero,started,cells,first,holes,residue,False{},value,at),
    Laws.codec_row_sweep_physical_credit_exact(n,cap,modulus_tail,constraints,one,started,cells,first,holes,residue,True{},value,at))

def realize_quotas(+n: Nat,+cap: Nat,+modulus_tail: Nat,+constraints: Free.Row,+started: Word(n),+cells: Word(n),
  +first: Bool,+holes: Nat,+residue: Nat,+dropped: Nat,+opened: Nat,+value: Nat,+at: U32,
  exact: {dropped == Labels.dropped(n,started,cells) : Nat} & {opened == Labels.opened(n,started,cells) : Nat}) ->
  {Laws.physical_choices(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,value,at) ==
    Transfer.choices(n,cap,modulus_tail,constraints,Sweep.State{Cells.count(n,started),first,holes,residue},
      Sweep.Change{Nat.add(Cells.count(n,started),opened),Nat.add(Nat.sub(Cells.count(n,started),dropped),opened),dropped,value},at) : Nat}:
  (drop,open) = exact
  +active = Cells.count(n,started)
  +before : Sweep.State = Sweep.State{active,first,holes,residue}
  +physical = Laws.physical_choices(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,value,at)
  +physical_drop = Labels.dropped(n,started,cells)
  +physical_open = Labels.opened(n,started,cells)
  %Equal.sym(Nat,dropped,physical_drop,drop) :
    {physical == Transfer.choices(n,cap,modulus_tail,constraints,before,
      Sweep.Change{Nat.add(active,opened),Nat.add(Nat.sub(active,_),opened),_,value},at) : Nat}
  %Equal.sym(Nat,opened,physical_open,open) :
    {physical == Transfer.choices(n,cap,modulus_tail,constraints,before,
      Sweep.Change{Nat.add(active,_),Nat.add(Nat.sub(active,physical_drop),_),physical_drop,value},at) : Nat}
  Laws.codec_row_sweep_physical_choices_exact(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,value,at)

def Laws.codec_row_sweep_physical_group_exact(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,dropped,opened,value,at,admitted):
  realize_quotas(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,dropped,opened,value,at,
    Labels.codec_row_sweep_labelled_unique_group(n,started,cells,dropped,opened,admitted))

def leading_sum_le(+left: Nat,+right: Nat) -> {Nat.is_le(left,Nat.add(left,right)) == True{} : Bool}:
  A.le_left(Nat.add(left,0n),left,Nat.add(left,right),A.add_zero(left),A.add_left(left,0n,right,A.zero_le(right)))

def budget_range(+cap: Nat,+active: Nat,+first: Bool,+holes: Nat,+residue: Nat,+drop: Nat,+extra: Nat,
  counted: {Nat.is_le(drop,active) == True{} : Bool},paid: {Nat.is_le(Nat.add(Nat.add(holes,drop),extra),cap) == True{} : Bool}) ->
  {Nat.is_le(drop,Sweep.room(cap,Sweep.State{active,first,holes,residue})) == True{} : Bool}:
  +suffix_bill = Nat.add(holes,drop)
  +full_bill = Nat.add(suffix_bill,extra)
  +suffix_ok = A.le_trans(suffix_bill,full_bill,cap,leading_sum_le(suffix_bill,extra),paid)
  +initial_ok = A.le_trans(holes,suffix_bill,cap,leading_sum_le(holes,drop),suffix_ok)
  +room = Nat.is_le(drop,Sweep.room(cap,Sweep.State{active,first,holes,residue}))
  +affordable = Bool.and(Nat.is_le(drop,active),Nat.is_le(suffix_bill,cap))
  Equal.trans(Bool,room,affordable,True{},Bounds.codec_row_sweep_room_exact(cap,active,first,holes,residue,drop,initial_ok),
    Logic.and_intro(Nat.is_le(drop,active),Nat.is_le(suffix_bill,cap),counted,suffix_ok))

def range_from_counts(+n: Nat,+cap: Nat,+started: Word(n),+cells: Word(n),+first: Bool,+holes: Nat,+residue: Nat,+fill: Bool,
  paid: {Nat.is_le(Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),Free.flag(Bool.and(first,Bool.not(fill)))),cap) == True{} : Bool},
  counts: {Nat.is_le(Labels.dropped(n,started,cells),Cells.count(n,started)) == True{} : Bool}
    & {Nat.is_le(Labels.opened(n,started,cells),Nat.sub(n,Cells.count(n,started))) == True{} : Bool}) ->
  {Nat.is_le(Labels.dropped(n,started,cells),Sweep.room(cap,Sweep.State{Cells.count(n,started),first,holes,residue})) == True{} : Bool}
    & {Nat.is_le(Labels.opened(n,started,cells),Nat.sub(n,Cells.count(n,started))) == True{} : Bool}:
  (drop_ok,open_ok) = counts
  (budget_range(cap,Cells.count(n,started),first,holes,residue,Labels.dropped(n,started,cells),Free.flag(Bool.and(first,Bool.not(fill))),
    drop_ok,paid),open_ok)

def Laws.codec_row_sweep_physical_in_group_range(n,cap,started,cells,first,holes,residue,fill,paid):
  range_from_counts(n,cap,started,cells,first,holes,residue,fill,paid,Stats.codec_row_sweep_labelled_bounds(n,started,cells))
