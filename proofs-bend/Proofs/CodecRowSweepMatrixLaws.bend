import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecArrayUpdate.bend as View
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepAdvanceLaws.bend as Advance

# 320. Representation-independent tracked row weights

def weight(index: Nat,suffix: Nat,cap: Nat,modulus_tail: Nat,row: Free.Row,at: U32) -> Nat:
  Groups.source_count(False{},1n,index,suffix,cap,modulus_tail,row,at)

def SoundZero(~D: Data,~is_zero: D -> Bool,~mass: D -> Nat) -> Type:
  @+value: D -> {is_zero(value) == True{} : Bool} -> {mass(value) == 0n : Nat}

def dot(~C: Data,~coefficient: C -> Nat -> Nat,left: Nat,+index: Nat,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: C,+at: U32) -> Nat:
  match left:
    case 0n: 0n
    case 1n+k:
      Nat.add(Nat.mul(weight(index,suffix,cap,modulus_tail,row,at),coefficient(source,index)),
        dot(~C,~coefficient,k,1n+index,suffix,cap,modulus_tail,row,source,at))

def numeric_coefficient(~D: Data,~mass: D -> Nat,source: View.Tree<D>,index: Nat) -> Nat:
  mass(Advance.coefficient(~D,source,index))

# Guarantees: each native source contributes a fixed row weight times its numeric coefficient.
# Why it matters: the zero shortcut and the coefficient representation disappear from the recurrence.
law codec_row_sweep_source_linear:
  for +empty: Bool
  for +amount: Nat
  for +index: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +at: U32
  for sound: {empty == True{} : Bool} -> {amount == 0n : Nat}
  {Groups.source_count(empty,amount,index,suffix,cap,modulus_tail,row,at) ==
    Nat.mul(weight(index,suffix,cap,modulus_tail,row,at),amount) : Nat}

# Guarantees: the whole source scan computes a natural-number matrix row applied to the numeric source coefficients.
# Why it matters: a separate labelled-board recurrence only has to match the unit weights and the previous layer's numeric observations.
law codec_row_sweep_scan_matrix:
  for ~D: Data
  for ~is_zero: D -> Bool
  for ~mass: D -> Nat
  for ~sound: SoundZero(~D,~is_zero,~mass)
  for +left: Nat
  for +index: Nat
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +source: View.Tree<D>
  for +at: U32
  {Advance.scan_count(~D,~is_zero,~mass,left,index,suffix,cap,modulus_tail,row,source,at) ==
    dot(~View.Tree<D>,~numeric_coefficient(~D,~mass),left,index,suffix,cap,modulus_tail,row,source,at) : Nat}
