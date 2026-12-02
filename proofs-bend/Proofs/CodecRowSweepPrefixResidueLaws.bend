import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepWordsLaws.bend as Layout

# 345. Residue correction for a restored column prefix

def need(prefix: Factored.Prefix) -> Nat:
  Factored.TailFactors{_,_,_,required,_,_,_,_,_} = prefix
  required

# Guarantees: the required residue computed for the restored rectangle agrees with the complete-board cell test.
# Why it matters: the current column's fixed occupied cells are already in the prefix residue and must be counted exactly once.
law codec_row_sweep_prefix_residue_exact:
  for +rows: Nat
  for +suffix: Nat
  for +quota: Nat
  for +open: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for +consumed: Nat
  for +unread: Nat
  for known: {U32.to_nat(residue) == Nat.mod(consumed,1n+quota) : Nat}
  -prefix = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
  {Nat.is_eq(Nat.mod(Nat.add(Cells.column_count(current),unread),1n+quota),need(prefix)) ==
    Nat.is_eq(Nat.mod(Nat.add(consumed,unread),1n+quota),0n) : Bool}

def context(quota: Nat,prefix: Factored.Prefix) -> Trace.Context:
  Factored.TailFactors{_,_,cap,_,ones,zeros,common,occupied,_} = prefix
  Trace.Context{cap,quota,ones,zeros,common,occupied}

# Guarantees: for a restored word with the stated cell split, the filtered sweep uses exactly the whole-board residue condition.
# Why it matters: the remaining acceptance proof can concentrate on the replay gates and on identifying the restored cells of a live prefix.
law codec_row_sweep_prefix_word_residue_gate:
  for +rows: Nat
  for +suffix: Nat
  for +quota: Nat
  for +open: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for +consumed: Nat
  for +unread: Nat
  for +word: Word(Nat.mul(1n+suffix,rows))
  for inside: {Nat.is_le(rows,32n) == True{} : Bool}
  for known: {U32.to_nat(residue) == Nat.mod(consumed,1n+quota) : Nat}
  for split: {Residue.catalog_cells(rows,1n+suffix,word) == Nat.add(Cells.column_count(current),unread) : Nat}
  -prefix = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
  -ctx = context(quota,prefix)
  -result = Replay.replay(suffix,ctx,Layout.decode(rows,1n+suffix,word),0n)
  {Population.accepted(rows,suffix,ctx,need(prefix),word) ==
    Bool.and(Residue.succeeded(suffix,result),Nat.is_eq(Nat.mod(Nat.add(consumed,unread),1n+quota),0n)) : Bool}
