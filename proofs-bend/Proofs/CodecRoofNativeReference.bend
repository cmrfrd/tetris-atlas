import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofDirectSelector.bend as AgreeProof
import ./CodecRoofDirectSelectorLaws.bend as Agree
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofForwardProjectionLaws.bend as Projection
import ./CodecRoofNativePrefix.bend as Native
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofReferenceLabel.bend as ReferenceProof
import ./CodecRoofReferenceLabelLaws.bend as Reference
import ./CodecRoofNativeReferenceLaws.bend as Laws

def counts_match(~same: @+byte: Upper.Byte -> {Groups.representative(byte) == Forward.column(Forward.Representatives{33n},byte) : U32},+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool) ->
  {Native.count(prefix,cap,holes,odd,Frontier.compile()) == Reference.count(prefix,cap,holes,odd) : Nat}:
  Agree.codec_roof_direct_selectors_agree(~Forward.Columns,~Merge.key,~Forward.column,~Forward.Representatives{33n},~Groups.representative,
    ~same,Projection.prefix_stages(prefix),Reference.bin(cap,holes,odd),Merge.key(Upper.initial()),0n,False{})

def transport(+query: Raw.Query,-table: Array<Nat>,-before: Nat,-after: Nat,
  equal: {before == after : Nat},checked: Raw.Ready(query,before,table)) -> Raw.Ready(query,after,table):
  %equal : Raw.Ready(query,_,table)
  checked

def Laws.codec_roof_prefix_reference_native_score(same,prefix,cap,holes,odd,geometric,capped):
  -old = Reference.count(prefix,cap,holes,odd)
  -native = Native.count(prefix,cap,holes,odd,Frontier.compile())
  transport(Reference.query(cap,holes,odd),Reference.table(prefix,cap),old,native,
    Equal.sym(Nat,native,old,counts_match(~same,prefix,cap,holes,odd)),
    Reference.codec_roof_prefix_reference_label_exact(prefix,cap,holes,odd,geometric,capped))
