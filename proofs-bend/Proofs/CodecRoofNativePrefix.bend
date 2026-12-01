import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ./CodecRoofBackwardModel.bend as Count
import ./CodecRoofTerminalBin.bend as Bin

def count(+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool,compiled: Frontier.Plan) -> Nat:
  Frontier.Plan{plans,border} = compiled
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)
  Count.fixed_score(~Merge.key,~Groups.representative,stages)(Bin.Bin{cap,border,holes,odd},Merge.key(Upper.initial()),0n,False{})
