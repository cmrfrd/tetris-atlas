import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRowSweepLabelMatrixLaws.bend as Matrix
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepPhysicalLaws.bend as Physical
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecRowWordListLaws.bend as Words

# 331. Physical enumeration of a weighted suffix group

type Row is Data:
  Row{n: Nat,mask: Word(n),first: Bool,holes: Nat,residue: Nat,cap: Nat,modulus_tail: Nat,constraints: Free.Row,target: U32}

type Group is Data:
  Group{row: Row,dropped: Nat,opened: Nat}

def width(row: Row) -> Nat:
  Row{n,_,_,_,_,_,_,_,_} = row
  n

def filter(group: Group) -> Words.Filter:
  Group{Row{+n,mask,_,_,_,_,_,_,_},dropped,opened} = group
  Words.Filter{n,Labels.fills(n,mask,dropped,opened)}

def one(group: Group) -> Nat:
  Group{Row{+n,+mask,first,holes,residue,cap,modulus_tail,constraints,target},+dropped,+opened} = group
  +active = Cells.count(n,mask)
  Transfer.choices(n,cap,modulus_tail,constraints,Sweep.State{active,first,holes,residue},
    Sweep.Change{Nat.add(active,opened),Nat.add(Nat.sub(active,dropped),opened),dropped,1n},target)

def word_score(row: Row,bits: Words.Bits()) -> Nat:
  Row{+n,mask,first,holes,residue,cap,modulus_tail,constraints,target} = row
  Physical.physical_choices(n,cap,modulus_tail,constraints,mask,Words.read(n,bits),first,holes,residue,1n,target)

def accept(group: Group,bits: Words.Bits()) -> Bool:
  Words.member(filter(group),bits)

def restrict(group: Group,+bits: Words.Bits()) -> Nat:
  Group{+row,+dropped,+opened} = group
  Bool.pick(Nat,accept(group,bits),word_score(row,bits),0n)

def group_count(group: Group) -> Nat:
  Group{Row{+n,+mask,first,holes,residue,cap,modulus_tail,constraints,target},dropped,opened} = group
  Matrix.concrete_group(n,dropped,opened,Matrix.Fiber{mask,Sweep.State{Cells.count(n,mask),first,holes,residue},
    cap,modulus_tail,constraints,target})

def indicator(group: Group,bits: Words.Bits()) -> Nat:
  Words.score(filter(group),bits)

# Guarantees: summing the independently evaluated physical destinations of every word in a group equals its matrix term.
# Why it matters: the matrix weight for a group is checked against direct word enumeration and applies even to an empty group.
law codec_row_sweep_group_enumerated_exact:
  for +row: Row
  for +dropped: Nat
  for +opened: Nat
  -group : Group = Group{row,dropped,opened}
  {Finite.sum(~Words.Bits(),~Group,~g => bits => restrict(g,bits),Words.words(width(row)),group) == group_count(group) : Nat}
