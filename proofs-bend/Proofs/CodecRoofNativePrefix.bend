import Base
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofBackwardModel.bend as Count
import ./CodecRoofTerminalBin.bend as Bin

def count(+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool,compiled: Frontier.Plan) -> Nat:
  Frontier.Plan{plans,border} = compiled
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)
  Count.fixed_score(~Merge.key,~Groups.representative,stages)(Bin.Bin{cap,border,holes,odd},Merge.key(Upper.initial()),0n,False{})

def spectrum(+prefix: +List<Bool>,+depth: Nat,+allowance: Nat,+cap: Nat,+fuel: Nat) -> Merge.Spectrum:
  Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.key),~Merge.key,Upper.columns(Upper.masks(10n,prefix)),
    Merge.layout_limited(depth,allowance),cap,fuel,Frontier.compile())

def reference_on(+prefix: +List<Bool>,+cap: Nat,compiled: Frontier.Plan) -> Array<Nat>:
  Frontier.Plan{plans,border} = compiled
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)
  Upper.count_words(stages,Upper.head_options(stages),Upper.initial(),cap,border,
    Array.new(Nat,Packed.slot_depth(Upper.spectrum_slots(cap)),0n))

def reference(+prefix: +List<Bool>,+cap: Nat) -> Array<Nat>:
  reference_on(prefix,cap,Frontier.compile())
