import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecArrayAllLaws.bend as All
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofBandDigitsLaws.bend as Normal
import ./CodecRoofBinDigitsLaws.bend as Bins
import ./CodecRoofGroupsLaws.bend as Groups
import ./CodecRoofLayerSupportLaws.bend as Layer
import ./CodecRoofLowerDigitsLaws.bend as Lower
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix

# 271. Digit normalization through native roof spectra

def histogram_digits(+base: Nat,histogram: Array<Digits.Number>) -> Data:
  All.All(~Digits.Number,~Normal.Normal,base,histogram)

def LayerNormal(+base: Nat,layer: Merge.Layer) -> Data:
  Layer.LayerChecked(~Bins.Bins,base,layer)

def TargetNormal(+base: Nat,target: Merge.Target) -> Data:
  Layer.TargetChecked(~Bins.Bins,~histogram_digits,base,target)

def MeteredNormal(+base: Nat,result: Merge.Metered) -> Data:
  Layer.MeteredChecked(~Bins.Bins,~histogram_digits,base,result)

# Guarantees: the native scheduler seed contains normalized zero and one at any radix of at least two.
# Why it matters: the initial occupied slot supplies the emission invariant without an arithmetic premise.
law codec_roof_seeded_digits_normal:
  for ~tail: Nat
  for +plan: Merge.Layout
  for +key: Merge.Key
  TargetNormal(2n+tail,Merge.More{Merge.seeded_layer(plan,key)})

# Guarantees: native emission preserves normalized coefficients in both the next layer and the terminal histogram, given normalized native addition.
# Why it matters: the actual emission step handles shifts, rejected writes, and terminal acceptance through one invariant.
law codec_roof_emit_digits_normal:
  for ~base: Nat
  for ~merge: Bins.Each(~base,~Weights.native_add)
  for ~add: Lower.Added(~base,~Digits.add)
  for target: Merge.Target
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +key: Merge.Key
  for +bins: +List<Weights.Bin>
  for +extra: Nat
  for +odd: Bool
  for +fuel: Nat
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for before: TargetNormal(base,target)
  for digits: Bins.Bins(base,bins)
  MeteredNormal(base,Merge.emit(~Weights.add,target,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,extra,odd,fuel))

# Guarantees: a native grouped layer scan preserves digit normalization under the native addition closure laws.
# Why it matters: repeated slot reads, skipped groups, and fuel exits cannot bypass the emission invariant.
law codec_roof_grouped_scan_digits_normal:
  for ~base: Nat
  for ~merge: Bins.Each(~base,~Weights.native_add)
  for ~add: Lower.Added(~base,~Digits.add)
  for ~project: Upper.Cursor -> Merge.Key
  for source: Merge.Layer
  for +options: +List<Upper.Byte>
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +fuel: Nat
  for target: Merge.Target
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for byte_bounds: Groups.BytesFit(7n,options)
  for prior: LayerNormal(base,source)
  for checked: TargetNormal(base,target)
  MeteredNormal(base,Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    options,shapes,cap,border,source,fuel,target))

# Guarantees: depositing normalized sparse bins into a normalized histogram preserves the invariant under closed addition.
# Why it matters: both parity buckets inherit the same property even when they share a physical address.
law codec_roof_histogram_emit_normal:
  for ~base: Nat
  for ~plus: Digits.Number -> Digits.Number -> Digits.Number
  for ~add: Lower.Added(~base,~plus)
  for +bins: +List<Weights.Bin>
  for histogram: Array<Digits.Number>
  for valid: Bins.Bins(base,bins)
  for before: Lower.Table(~base,histogram)
  Lower.Table(~base,Weights.emit_with(~plus,bins,histogram))

# Guarantees: the native terminal operation preserves the histogram invariant through its accept guard and parity shift.
# Why it matters: every physical byte can contribute to either one of the two parity counts without breaking digit normalization.
law codec_roof_terminal_digits_normal:
  for ~base: Nat
  for ~plus: Digits.Number -> Digits.Number -> Digits.Number
  for ~add: Lower.Added(~base,~plus)
  for accept: Bool
  for +bins: +List<Weights.Bin>
  for +holes: Nat
  for +odd: Bool
  for +cap: Nat
  for histogram: Array<Digits.Number>
  for valid: Bins.Bins(base,bins)
  for before: Lower.Table(~base,histogram)
  Lower.Table(~base,Merge.terminal(~plus,accept,bins,holes,odd,cap,histogram))

# Guarantees: the finished spectrum reads only normalized digits when its terminal histogram is normalized.
# Why it matters: the native weighted join can use the actual emitted terms as its normalized upper counts.
law codec_roof_finished_histogram_normal:
  for ~base: Nat
  for +remaining: Nat
  for +cap: Nat
  for +peak: Merge.Sizes
  for histogram: Array<Digits.Number>
  for ready: Lower.Table(~base,histogram)
  Fold.Ready(base,Merge.finish(Merge.Running{remaining,Merge.Last{histogram}},cap,peak))

# Guarantees: every term of the actual forced-row spectrum has normalized digits under the native addition closure laws.
# Why it matters: the weighted join can consume its own scheduler output without a separate normalization assumption on upper terms.
law codec_roof_native_masked_spectrum_normal:
  for ~base: Nat
  for ~merge: Bins.Each(~base,~Weights.native_add)
  for ~add: Lower.Added(~base,~Digits.add)
  for +fixed: +List<Count.Fixed>
  for +ones: U32
  for +zeros: U32
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +fuel: Nat
  for +plans: +List<+List<Game.Shape>>
  for +border: Frontier.Border
  for +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for one: Normal.Normal(base,Digits.single(1n))
  Fold.Ready(base,Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,Bound.columns(fixed,ones,zeros),
    Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border}))

# Guarantees: every exact receipt of the production masked measure has normalized digits under the native addition closure laws.
# Why it matters: the row correction can consume the actual weighted join or the empty-option zero with the same digit invariant.
law codec_roof_masked_measure_normal:
  for ~merge: Bins.Each(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Weights.native_add)
  for ~add: Lower.Added(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Digits.add)
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +depth: Nat
  for +cap: Nat
  for +fuel: Nat
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Bound.result(Bound.measure(Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel)))

# Guarantees: exact receipts of the full-height masked count have normalized digits with the configured native arithmetic.
# Why it matters: the row-correction proof can use the production scan without normalization premises for addition.
law codec_roof_native_masked_measure_normal:
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +depth: Nat
  for +cap: Nat
  for +fuel: Nat
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Bound.result(Bound.measure(Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel)))
