import Base
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackwardModel.bend as Backward
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofForwardProjectionLaws.bend as Projection
import ./CodecRoofLabelReadLaws.bend as Read
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofTerminalBin.bend as Bin

# 172. Exact-label reads from the production reference histogram

def depth(cap: Nat) -> Nat:
  Packed.slot_depth(Upper.spectrum_slots(cap))

def bin(+cap: Nat,+holes: Nat,+odd: Bool) -> Bin.Bin:
  Bin.Bin{cap,Rep.border(Frontier.compile()),holes,odd}

def query(+cap: Nat,+holes: Nat,+odd: Bool) -> Raw.Query:
  Read.query(bin(cap,holes,odd),depth(cap),U32.from_nat(Bucket.slot(holes,odd)))

def table(+prefix: +List<Bool>,+cap: Nat) -> Array<Nat>:
  +stages = Projection.prefix_stages(prefix)
  Upper.count_words(stages,Upper.head_options(stages),Upper.initial(),cap,Rep.border(Frontier.compile()),Array.new(Nat,depth(cap),0n))

def count(+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool) -> Nat:
  Backward.score(~Forward.Columns,~Merge.key,~Forward.column,Forward.Representatives{33n},Projection.prefix_stages(prefix))(
    bin(cap,holes,odd),Merge.key(Upper.initial()),0n,False{})

# Guarantees: at the production depth every reserved label's read of the direct histogram equals the representative backward count for the prefix.
# Why it matters: this aligns the backward score with actual raw enumeration at every prefix and reserved coefficient label.
law codec_roof_prefix_reference_label_exact:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for +capped: {Nat.is_le(holes,cap) == True{} : Bool}
  Raw.Ready(query(cap,holes,odd),count(prefix,cap,holes,odd),table(prefix,cap))
