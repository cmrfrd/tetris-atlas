import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ./CodecFreeNativeWeightLaws.bend as Public
import ./CodecPrefixFrameLaws.bend as Frame
import ./CodecPublicPrefixLaws.bend as Raw
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call

# 407. Exact unrestricted wide catalog counts

# Guarantees: when a valid typed live prefix selects the unrestricted wide scan, the public count gives its exact canonical catalog weight at any supported width.
# Why it matters: the count law uses the catalog dimensions to discharge the public eleven-digit limit.
law codec_row_sweep_public_untracked_full_wide_weight:
  for +base: Nat
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  for long: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == False{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  Public.PublicAt(base,seen,bottom,suffix,key,prefix,Native.reached(key,prefix))

def track_split(+rows: Nat,+key: Catalog.Key,+common: U32,+occupied: U32,+current: U32,+left: U32,+residue: U32,
  split: Nat & Nat) -> Bool:
  (suffix,+bottom) = split
  Call.tracks(rows,bottom,current,left,Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue))

def tracks(+key: Catalog.Key,+n: Nat,state: Residual.State) -> Bool:
  match key n state:
    case _ 0n _: False{}
    case _ 1n+k Residual.Rejected{}: False{}
    case Catalog.CodecKey{_,+rows,_} 1n++k Residual.Live{common,occupied,current,left,residue}:
      track_split(rows,key,common,occupied,current,left,residue,Residual.split_remaining(rows,k))

# Guarantees: at every fitting raw prefix that skips hole tracking, the executable count yields the exact canonical catalog weight.
# Why it matters: the caller can use the original chronological bits throughout the wide walk.
law codec_row_sweep_public_untracked_prefix_weight:
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +n: Nat
  for +valid: {Catalog.valid(key) == True{} : Bool}
  for +fits: {Nat.add(Frame.length(prefix),n) == Catalog.width(key) : Nat}
  for disabled: {tracks(key,n,Native.reached(key,prefix)) == False{} : Bool}
  Raw.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),key,prefix,n)
