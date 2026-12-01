import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofBandDigitsLaws.bend as Normal

# 270. Normalized digits in upper hole and parity bins

def Bin(+base: Nat,item: Weights.Bin) -> Data:
  Weights.Bin{_,+even,+odd} = item
  Sigma<&2,&2,Normal.Normal(base,even),_ => Normal.Normal(base,odd)>

def Bins(+base: Nat,bins: +List<Weights.Bin>) -> Data:
  match bins:
    case Nil{}: Unit
    case Con{item,rest}: Sigma<&2,&2,Bin(base,item),_ => Bins(base,rest)>

def Each(~base: Nat,~add: Nat -> Digits.Number -> Digits.Number -> Digits.Number) -> Type:
  @+tag: Nat -> @+left: Digits.Number -> @+right: Digits.Number ->
    Normal.Normal(base,left) -> Normal.Normal(base,right) -> Normal.Normal(base,add(tag,left,right))

# Guarantees: shifting upper bins preserves normalization through label changes, parity swaps, and hole-cap filtering.
# Why it matters: advancing a physical byte changes the bin address while preserving its represented count.
law codec_roof_shifted_digits_normal:
  for +base: Nat
  for +bins: +List<Weights.Bin>
  for +extra: Nat
  for +odd: Bool
  for +cap: Nat
  for before: Bins(base,bins)
  Bins(base,Weights.shift(bins,extra,odd,cap))

# Guarantees: merging sparse bins with a normalization-preserving adder preserves both parity counts in every output bin.
# Why it matters: a join combines digits only where two bins share the same hole label.
law codec_roof_merged_digits_normal:
  for ~base: Nat
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~add: Each(~base,~each)
  for +left: +List<Weights.Bin>
  for +right: +List<Weights.Bin>
  for +tag: Nat
  for +left_ok: Bins(base,left)
  for +right_ok: Bins(base,right)
  Bins(base,Weights.merge_with(~each,left,right,tag))

# Guarantees: the configured native merge preserves normalized digit counts if native addition preserves normalization.
# Why it matters: normalization then survives the actual merge called when two scheduler slots agree.
law codec_roof_native_bins_normal:
  for ~base: Nat
  for ~add: Each(~base,~Weights.native_add)
  for +left: +List<Weights.Bin>
  for +right: +List<Weights.Bin>
  for left_ok: Bins(base,left)
  for right_ok: Bins(base,right)
  Bins(base,Weights.add(left,right))
