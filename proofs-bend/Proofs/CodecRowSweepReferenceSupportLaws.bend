import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepReferenceOccurrencesLaws.bend as Occurs
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix

# 373. Fixed-slice support of the live replay population

def Support(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,open)
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      Suffix.Supported(seen,open,Nat.mul(suffix,rows),upper,Occurs.encoded(rows,suffix,quota,factors))

# Guarantees: every word emitted by the live replay contains the supplied fixed top slice.
# Why it matters: stripping the fixed cells preserves the whole encoded population's length.
law codec_row_sweep_reference_support:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  Support(seen,1n+bottom,suffix,key,upper,Native.reached(key,Live.prefix_bits(rows,seen,done,upper)))

def StripLength(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,open)
      +tail = Nat.mul(suffix,rows)
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +items = Occurs.encoded(rows,suffix,quota,factors)
      +stripped = Suffix.strip(seen,open,tail,upper,items)
      {List.length(&2,Word(Nat.mul(1n+suffix,rows)),items) == List.length(&2,Word(Nat.add(open,tail)),stripped) : Nat}

# Guarantees: the live encoded population and its stripped unread suffix population have exactly the same length.
# Why it matters: the reference subtree can count the unread words with no lost or additional replay occurrence.
law codec_row_sweep_reference_strip_length:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  StripLength(seen,1n+bottom,suffix,key,upper,Native.reached(key,Live.prefix_bits(rows,seen,done,upper)))
