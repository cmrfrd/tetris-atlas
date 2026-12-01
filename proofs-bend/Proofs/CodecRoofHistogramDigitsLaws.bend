import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofBinDigitsLaws.bend as Bins
import ./CodecRoofLowerDigitsLaws.bend as Lower

# 271. Normalized digits in terminal emission and readout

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
