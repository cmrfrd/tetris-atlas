import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecArrayUpdate.bend as View
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepAdvanceLaws.bend as Advance

# 319. Numeric total of the selected residue lane

def lane_sum(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,left: Nat,+stride: Nat,+index: Nat,+source: View.Tree<D>) -> Nat:
  match left:
    case 0n: mass(env,Advance.coefficient(~D,source,index))
    case 1n+k:
      Nat.add(mass(env,Advance.coefficient(~D,source,index)),lane_sum(~D,~E,~mass,env,k,stride,Nat.add(index,stride),source))

# Guarantees: the native running total adds exactly the observed coefficients along its arithmetic progression.
# Why it matters: the residue-lane proof can reason about simple natural sums rather than native digit accumulation.
law codec_row_sweep_total_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for +env: E
  for +left: Nat
  for +stride: Nat
  for +index: Nat
  for +source: View.Tree<D>
  for +prior: D
  {mass(env,Sweep.total(~D,~add,left,stride,index,Array.get(D,View.build(D,source),U32.from_nat(index)),prior)) ==
    Nat.add(mass(env,prior),lane_sum(~D,~E,~mass,env,left,stride,index,source)) : Nat}

# Guarantees: finishing the tracked table produces the numeric sum of the selected residue lane under the additive law.
# Why it matters: the known lane index bounds identify this sum with the terminal bins of the row-count recurrence.
law codec_row_sweep_finish_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for ~E: Data
  for ~mass: E -> D -> Nat
  for ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass)
  for +env: E
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +source: View.Tree<D>
  for +zero_value: D
  for zero: {mass(env,zero_value) == 0n : Nat}
  {mass(env,Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,1n+modulus_tail},need,View.build(D,source),zero_value)) ==
    lane_sum(~D,~E,~mass,env,Bounds.finish_last(suffix,cap),1n+modulus_tail,need,source) : Nat}
