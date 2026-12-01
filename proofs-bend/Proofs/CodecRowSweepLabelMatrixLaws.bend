import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepPhysicalLaws.bend as Physical
import ./CodecRowSweepTransferLaws.bend as Transfer

# 328. Exact labelled group masses in each matrix entry

type Fiber<-n: Nat> is Data:
  Fiber{started: Word(n), source: Sweep.State, cap: Nat, modulus_tail: Nat, row: Free.Row, target: U32}

def concrete_group(+n: Nat,+dropped: Nat,+opened: Nat,fiber: Fiber<n>) -> Nat:
  Fiber{started,+source,cap,modulus_tail,row,target} = fiber
  +count = Board.count(n,Labels.fills(n,started,dropped,opened))
  Transfer.choices(n,cap,modulus_tail,row,source,
    Groups.opened_group(~Nat,opened,Groups.keep(dropped,source),dropped,count,source),target)

def open_groups(+n: Nat,left: Nat,+opened: Nat,+dropped: Nat,+fiber: Fiber<n>) -> Nat:
  match left:
    case 0n: concrete_group(n,dropped,opened,fiber)
    case 1n+k: Nat.add(concrete_group(n,dropped,opened,fiber),open_groups(n,k,1n+opened,dropped,fiber))

def unopened(+n: Nat,fiber: Fiber<n>) -> Nat:
  Fiber{_,source,_,_,_,_} = fiber
  Nat.sub(n,Groups.active(source))

def drop_groups(+n: Nat,left: Nat,+dropped: Nat,+fiber: Fiber<n>) -> Nat:
  match left:
    case 0n: open_groups(n,unopened(n,fiber),0n,dropped,fiber)
    case 1n+k: Nat.add(open_groups(n,unopened(n,fiber),0n,dropped,fiber),drop_groups(n,k,1n+dropped,fiber))

# Guarantees: each row matrix entry sums the exact counted populations of the physical suffix row groups that contribute to its destination.
# Why it matters: the result works for every started mask projecting to the source count, so no labelled columns disappear when the sweep groups its states.
law codec_row_sweep_labelled_matrix_exact:
  for +n: Nat
  for +mask: Word(n)
  for +index: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +at: U32
  for active: {Groups.active(Groups.source_state(cap,modulus_tail,index)) == Cells.count(n,mask) : Nat}
  -source = Groups.source_state(cap,modulus_tail,index)
  {Matrix.weight(index,n,cap,modulus_tail,row,at) ==
    drop_groups(n,Sweep.room(cap,source),0n,Fiber{mask,source,cap,modulus_tail,row,at}) : Nat}

# Guarantees: a matrix term is the one-row physical contribution times the number of labelled rows in that group.
# Why it matters: a concrete row and its group give the same guarded destination and exact multiplicity.
law codec_row_sweep_labelled_group_contribution:
  for +n: Nat
  for +mask: Word(n)
  for +cells: Word(n)
  for +dropped: Nat
  for +opened: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +first: Bool
  for +holes: Nat
  for +residue: Nat
  for +at: U32
  for admitted: {Board.accepted(n,Labels.fills(n,mask,dropped,opened),cells) == True{} : Bool}
  -source : Sweep.State = Sweep.State{Cells.count(n,mask),first,holes,residue}
  {concrete_group(n,dropped,opened,Fiber{mask,source,cap,modulus_tail,row,at}) ==
    Nat.mul(Physical.physical_choices(n,cap,modulus_tail,row,mask,cells,first,holes,residue,1n,at),
      Board.count(n,Labels.fills(n,mask,dropped,opened))) : Nat}
