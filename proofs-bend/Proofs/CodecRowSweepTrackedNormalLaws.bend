import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecArrayAllLaws.bend as All

# 408. Pointwise invariants of the tracked row sweep

def ScaleClosed(~D: Data,~P: @+limit: Nat -> @+value: D -> Data,~scale: Nat -> D -> D,+limit: Nat) -> Type:
  @+factor: Nat -> @+value: D -> {Nat.is_le(factor,1716n) == True{} : Bool} -> P(limit,value) -> P(limit,scale(factor,value))

# Guarantees: the tracked count preserves a coefficient invariant closed under addition and the catalog's bounded factors.
# Why it matters: each seed, array update and final tally can preserve normalization without fixing the radix in the scan proof.
law codec_row_sweep_tracked_closed:
  for ~D: Data
  for ~P: @+limit: Nat -> @+value: D -> Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~free_scale: Nat -> D -> D
  for ~zero: D -> Bool
  for ~lift: Nat -> D
  for ~C: @+limit: Nat -> Data
  for ~closed: @+limit: Nat -> @+env: C(limit) -> All.Closed(~D,~P,~add,limit)
  for ~scaled: @+limit: Nat -> @+env: C(limit) -> ScaleClosed(~D,~P,~scale,limit)
  for +limit: Nat
  for +env: C(limit)
  for +rows: Nat
  for +suffix: Nat
  for +cap: Nat
  for +quota: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +zero_ok: P(limit,lift(0n))
  for one_ok: P(limit,lift(1n))
  for width: {Nat.is_le(suffix,13n) == True{} : Bool}
  P(limit,Sweep.count_rows(~D,~add,~scale,~free_scale,~zero,~lift,True{},rows,
    Sweep.Limits{suffix,cap,1n+quota},need,ones,zeros,common,occupied))
