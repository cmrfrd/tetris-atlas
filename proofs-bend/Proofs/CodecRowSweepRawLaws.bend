import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepMatrixLaws.bend as Weights
import ./CodecRowSweepLabelMatrixLaws.bend as Matrix
import ./CodecRowSweepEnumerationLaws.bend as Enum
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepQuotaGridLaws.bend as Grid

# 334. Direct physical enumeration of a tracked transition

def source(row: Enum.Row) -> Sweep.State:
  Enum.Row{n,mask,first,holes,residue,_,_,_,_} = row
  Sweep.State{Cells.count(n,mask),first,holes,residue}

def room(+row: Enum.Row) -> Nat:
  Enum.Row{_,_,_,_,_,cap,_,_,_} = row
  Sweep.room(cap,source(row))

def unopened(+row: Enum.Row) -> Nat:
  Nat.sub(Enum.width(row),Groups.active(source(row)))

def fiber(+row: Enum.Row) -> Matrix.Fiber<Enum.width(row)>:
  Enum.Row{n,mask,first,holes,residue,cap,modulus_tail,constraints,target} = row
  Matrix.Fiber{mask,Sweep.State{Cells.count(n,mask),first,holes,residue},cap,modulus_tail,constraints,target}

def raw_count(+row: Enum.Row) -> Nat:
  Finite.sum(~Words.Bits(),~Enum.Row,~Enum.word_score,Words.words(Enum.width(row)),row)

def group(row: Enum.Row,quota: Grid.Quota) -> Enum.Group:
  Grid.Quota{dropped,opened} = quota
  Enum.Group{row,dropped,opened}

def group_score(row: Enum.Row,quota: Grid.Quota) -> Nat:
  Enum.group_count(group(row,quota))

def pair_score(row: Enum.Row,quota: Grid.Quota,bits: Words.Bits()) -> Nat:
  Enum.restrict(group(row,quota),bits)

# Guarantees: summing the labelled matrix terms gives exactly the independent enumeration of concrete row words.
# Why it matters: the proof establishes one complete row update without assuming that its quota partition preserves counts.
law codec_row_sweep_groups_raw_exact:
  for +row: Enum.Row
  {Matrix.drop_groups(Enum.width(row),room(row),0n,fiber(row)) == raw_count(row) : Nat}

def observe(+n: Nat,+mask: Word(n),source: Sweep.State,cap: Nat,modulus_tail: Nat,row: Free.Row,at: U32) -> Enum.Row:
  Sweep.State{_,first,holes,residue} = source
  Enum.Row{n,mask,first,holes,residue,cap,modulus_tail,row,at}

# Guarantees: the actual tracked row matrix entry equals a direct traversal of all physically positioned row words.
# Why it matters: every source history can use its own started mask while still sharing the projected matrix coefficient.
law codec_row_sweep_matrix_raw_exact:
  for +n: Nat
  for +mask: Word(n)
  for +index: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +at: U32
  for +active: {Groups.active(Groups.source_state(cap,modulus_tail,index)) == Cells.count(n,mask) : Nat}
  {Weights.weight(index,n,cap,modulus_tail,row,at) ==
    raw_count(observe(n,mask,Groups.source_state(cap,modulus_tail,index),cap,modulus_tail,row,at)) : Nat}
