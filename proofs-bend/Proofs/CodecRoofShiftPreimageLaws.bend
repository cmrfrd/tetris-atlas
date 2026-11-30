import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofWeightsLaws.bend as Weight

# 148. Exact source label of a shifted roof coefficient

def total(~mass: Digits.Number -> Nat,+holes: Nat,+odd: Bool,bins: +List<Weights.Bin>) -> Nat:
  Weight.total_mass(~(_ => mass),0n,holes,odd,bins)

def source(~mass: Digits.Number -> Nat,+extra: Nat,+wanted: Nat,+cap: Nat,+flip: Bool,+odd: Bool,bins: +List<Weights.Bin>) -> Nat:
  Bool.pick(Nat,Bool.and(Nat.is_le(extra,wanted),Nat.is_le(wanted,cap)),
    total(~mass,Nat.sub(wanted,extra),Bool.xor(flip,odd),bins),0n)

# Guarantees: a retained shifted coefficient comes from one source label, with the hole charge subtracted and the parity shift reversed.
# Why it matters: a native byte transfer depends only on one prior coefficient per destination label, even when multiple histories contribute to that coefficient.
law codec_roof_weight_shift_preimage:
  for ~mass: Digits.Number -> Nat
  for +extra: Nat
  for +wanted: Nat
  for +cap: Nat
  for +flip: Bool
  for +odd: Bool
  for +bins: +List<Weights.Bin>
  {total(~mass,wanted,odd,Weights.shift(bins,extra,flip,cap)) == source(~mass,extra,wanted,cap,flip,odd,bins) : Nat}
