import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRowSweepDepositLaws.bend as Deposit
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepTransferLaws.bend as Transfer

# 327. One physical row projects to the tracked row decision

def physical_credit(+n: Nat,+cap: Nat,+modulus_tail: Nat,+constraints: Free.Row,allowed: Bool,
  +started: Word(n),+cells: Word(n),+first: Bool,+holes: Nat,+residue: Nat,+fill: Bool,+value: Nat,+at: U32) -> Nat:
  match constraints allowed:
    case _ False{}: 0n
    case Free.Row{_,_,full,here,above} True{}:
      +active = Cells.count(n,started)
      +next = Cells.count(n,Word.or(n,started,cells))
      +occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),Free.flag(Bool.and(first,Bool.not(fill))))
      +previous = Bool.or(above,Bool.or(first,Nat.is_lt(0n,active)))
      passes = Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+n,occupied,full,here,previous))
      Transfer.credit(passes,Sweep.Limits{n,cap,1n+modulus_tail},
        Deposit.destination(modulus_tail,next,first,fill,spent,occupied,residue),at,value)

# Guarantees: processing a physical suffix row gives the same guarded contribution and destination as its projected group.
# Why it matters: the matrix can replace concrete rows by quotas while preserving legality, hole payment, active count and residue.
law codec_row_sweep_physical_credit_exact:
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +constraints: Free.Row
  for +allowed: Bool
  for +started: Word(n)
  for +cells: Word(n)
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for +fill: Bool
  for +value: Nat
  for +at: U32
  -active = Cells.count(n,started)
  -drop = Labels.dropped(n,started,cells)
  -open = Labels.opened(n,started,cells)
  {physical_credit(n,cap,modulus_tail,constraints,allowed,started,cells,first,holes,residue,fill,value,at) ==
    Transfer.contribution(allowed,n,cap,modulus_tail,constraints,Sweep.State{active,first,holes,residue},
      Sweep.Change{Nat.add(active,open),Nat.add(Nat.sub(active,drop),open),drop,value},fill,at) : Nat}

def physical_choices(+n: Nat,+cap: Nat,+modulus_tail: Nat,+constraints: Free.Row,
  +started: Word(n),+cells: Word(n),+first: Bool,+holes: Nat,+residue: Nat,+value: Nat,+at: U32) -> Nat:
  Free.Row{zero,one,_,_,_} = constraints
  Nat.add(physical_credit(n,cap,modulus_tail,constraints,zero,started,cells,first,holes,residue,False{},value,at),
    physical_credit(n,cap,modulus_tail,constraints,one,started,cells,first,holes,residue,True{},value,at))

# Guarantees: the two enabled first-column choices of a physical suffix word sum to the grouped transfer's contributions.
# Why it matters: counting a labelled suffix group can reuse one scalar weight for each choice of distinguished cell.
law codec_row_sweep_physical_choices_exact:
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +constraints: Free.Row
  for +started: Word(n)
  for +cells: Word(n)
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for +value: Nat
  for +at: U32
  -active = Cells.count(n,started)
  -drop = Labels.dropped(n,started,cells)
  -open = Labels.opened(n,started,cells)
  {physical_choices(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,value,at) ==
    Transfer.choices(n,cap,modulus_tail,constraints,Sweep.State{active,first,holes,residue},
      Sweep.Change{Nat.add(active,open),Nat.add(Nat.sub(active,drop),open),drop,value},at) : Nat}

# Guarantees: every physical suffix admitted by a group has the same contribution at each destination as the group's projected transition.
# Why it matters: multiplying that contribution by the exact group size counts all its labelled suffix rows at the same destination.
law codec_row_sweep_physical_group_exact:
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +constraints: Free.Row
  for +started: Word(n)
  for +cells: Word(n)
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for +dropped: Nat
  for +opened: Nat
  for +value: Nat
  for +at: U32
  for admitted: {Board.accepted(n,Labels.fills(n,started,dropped,opened),cells) == True{} : Bool}
  -active = Cells.count(n,started)
  {physical_choices(n,cap,modulus_tail,constraints,started,cells,first,holes,residue,value,at) ==
    Transfer.choices(n,cap,modulus_tail,constraints,Sweep.State{active,first,holes,residue},
      Sweep.Change{Nat.add(active,opened),Nat.add(Nat.sub(active,dropped),opened),dropped,value},at) : Nat}

# Guarantees: any physical row that passes the complete hole budget lies inside both group enumeration ranges.
# Why it matters: the early dropped-cell cutoff cannot omit a legal suffix row, including when the first column takes a hole.
law codec_row_sweep_physical_in_group_range:
  for +n: Nat
  for +cap: Nat
  for +started: Word(n)
  for +cells: Word(n)
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for +fill: Bool
  for paid: {Nat.is_le(Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),
    Free.flag(Bool.and(first,Bool.not(fill)))),cap) == True{} : Bool}
  {Nat.is_le(Labels.dropped(n,started,cells),Sweep.room(cap,Sweep.State{Cells.count(n,started),first,holes,residue})) == True{} : Bool}
  & {Nat.is_le(Labels.opened(n,started,cells),Nat.sub(n,Cells.count(n,started))) == True{} : Bool}
