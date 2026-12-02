import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepWholeBudgetLaws.bend as Budget

# 377. Hole budget when the production sweep omits tracking

def Allowed(+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+holes: Nat,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        {Nat.is_le(holes,Bound.restored_cap(factors)) == True{} : Bool}

# Guarantees: when the actual live dispatch omits hole tracking, every restoration of its fixed top slice satisfies the restored cap.
# Why it matters: both shortcuts preserve the original hole gate on the same physical words counted by the sweep.
law codec_row_sweep_native_untracked_budget:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +lower: Word(1n+bottom)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom)))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -pending = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  Allowed(rows,bottom,suffix,key,Budget.word_holes(rows,1n+suffix,pending),
    Native.reached(key,Live.prefix_bits(rows,seen,done,upper)))

def CatalogAllowed(+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,
  +holes: Nat,+cap: Nat,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        {Nat.is_le(holes,cap) == True{} : Bool}

# Guarantees: every restoration at an untracked live dispatch satisfies the original whole-board catalog cap.
# Why it matters: a proof for the geometry and residue of the untracked counter can omit hole rejection at that prefix.
law codec_row_sweep_native_untracked_catalog_budget:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +lower: Word(1n+bottom)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom)))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -whole = Live.prepend_columns(rows,suffix,done,Restored.word(seen,1n+bottom,suffix,upper,lower,rest))
  CatalogAllowed(rows,bottom,suffix,key,Budget.word_holes(rows,Live.columns(rows,suffix,done),whole),cap,
    Native.reached(key,Live.prefix_bits(rows,seen,done,upper)))
