import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofBinDigitsLaws.bend as Bins
import ./CodecRoofLayerSupportLaws.bend as Layer
import ./CodecRoofLowerDigitsLaws.bend as Lower

# 271. Normalized digits in terminal emission and readout

def digit_bins(~base: Nat,+limit: Nat,bins: +List<Weights.Bin>) -> Data:
  Bins.Bins(base,bins)

def digit_histogram(~base: Nat,+limit: Nat,histogram: Array<Digits.Number>) -> Data:
  Lower.Table(~base,histogram)

def TargetNormal(~base: Nat,target: Merge.Target) -> Data:
  Layer.TargetChecked(~digit_bins(~base),~digit_histogram(~base),0n,target)

def MeteredNormal(~base: Nat,result: Merge.Metered) -> Data:
  Layer.MeteredChecked(~digit_bins(~base),~digit_histogram(~base),0n,result)

# Guarantees: the native scheduler seed contains normalized zero and one at any radix of at least two.
# Why it matters: the initial occupied slot supplies the emission invariant without an arithmetic premise.
law codec_roof_seeded_digits_normal:
  for ~tail: Nat
  for +plan: Merge.Layout
  for +key: Merge.Key
  TargetNormal(~2n+tail,Merge.More{Merge.seeded_layer(plan,key)})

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
  for before: TargetNormal(~base,target)
  for digits: Bins.Bins(base,bins)
  MeteredNormal(~base,Merge.emit(~Weights.add,target,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,extra,odd,fuel))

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
