import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRowSweepLiveResidueLaws.bend as Residue

# 375. Actual nonempty row-sweep call at a typed prefix

def remaining(+rows: Nat,bottom: Nat,suffix: Nat) -> Nat:
  Nat.add(1n+bottom,Nat.mul(suffix,rows))

def factors(+rows: Nat,+bottom: Nat,+suffix: Nat,key: Catalog.Key,common: U32,occupied: U32,current: U32,left: U32,residue: U32) -> Factored.Prefix:
  Factored.prefix_factors(rows,1n+Residue.quota(key),suffix,1n+bottom,common,occupied,current,left,residue,Factors.OnDemand{})

def tracks(+rows: Nat,+bottom: Nat,+current: U32,+left: U32,prefix: Factored.Prefix) -> Bool:
  Factored.TailFactors{_,+suffix,cap,_,_,_,_,_,_} = prefix
  Bool.and(Sweep.tracks_holes(rows,suffix,cap),Sweep.tracks_pending_holes(rows,suffix,1n+bottom,U32.is_ne(current,0),U32.to_nat(left)))

# Guarantees: the production call splits the typed remaining word at the stated column boundary and builds exactly its restored factors.
# Why it matters: both dispatch branches use the same row, mask, budget and modulus arguments as the reference proof.
law codec_row_sweep_typed_count_call:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~free_scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +columns: Nat
  for +playable: Nat
  for +cap: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  -rows = Nat.add(seen,1n+bottom)
  -key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  {Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),remaining(rows,bottom,suffix),
      Residual.Live{common,occupied,current,left,residue}) ==
    Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),
      factors(rows,bottom,suffix,key,common,occupied,current,left,residue)) : D}

def untracked(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~lift: Nat -> D,+rows: Nat,prefix: Factored.Prefix) -> D:
  Factored.TailFactors{modulus,suffix,_,need,ones,zeros,common,occupied,_} = prefix
  Free.count(~D,~add,~scale,~lift,rows,suffix,modulus,need,ones,zeros,common,occupied)

# Guarantees: when dispatch skips hole tracking, the prefix call returns the actual unrestricted scan on the supplied factors.
# Why it matters: numerical and digit-shape evidence can both be transported through the same dispatch equation.
law codec_row_sweep_untracked_prefix_call:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~free_scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for +rows: Nat
  for +bottom: Nat
  for +current: U32
  for +left: U32
  for +prefix: Factored.Prefix
  for disabled: {tracks(rows,bottom,current,left,prefix) == False{} : Bool}
  {Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),prefix) ==
    untracked(~D,~add,~free_scale,~lift,rows,prefix) : D}

# Guarantees: a typed live count that omits hole tracking is the unrestricted scan on its actual restored factors.
# Why it matters: the two arithmetic backends can use the same executable count boundary.
law codec_row_sweep_untracked_live_call:
  for ~D: Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~free_scale: Nat -> D -> D
  for ~is_zero: D -> Bool
  for ~lift: Nat -> D
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +columns: Nat
  for +playable: Nat
  for +cap: Nat
  for +common: U32
  for +occupied: U32
  for +current: U32
  for +left: U32
  for +residue: U32
  for disabled: {tracks(Nat.add(seen,1n+bottom),bottom,current,left,
    factors(Nat.add(seen,1n+bottom),bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},
      common,occupied,current,left,residue)) == False{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  -prefix = factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
  {Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),remaining(rows,bottom,suffix),
    Residual.Live{common,occupied,current,left,residue}) == untracked(~D,~add,~free_scale,~lift,rows,prefix) : D}
