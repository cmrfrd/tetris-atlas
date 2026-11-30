import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./CodecRoofInsertMassLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofGroupMassLaws.bend as Group

# Shared source-slot and span observations for the scan and scheduler proofs.

type Pass is Data:
  Pass{depth: Nat, allowance: Nat, cap: Nat,
    shapes: +List<Game.Shape>, border: Frontier.Border, options: +List<Groups.Choice>}

def step(pass: Pass) -> Merge.ScanStep:
  Pass{depth,allowance,cap,shapes,border,_} = pass
  Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}

def options(pass: Pass) -> +List<Groups.Choice>:
  Pass{_,_,_,_,_,options} = pass
  options

def depth(pass: Pass) -> Nat:
  Pass{depth,_,_,_,_,_} = pass
  depth

def observed_slot(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,+context: C,+pass: Pass,slot: Merge.Slot) -> Nat:
  match pass slot:
    case _ Merge.Open{}: 0n
    case Pass{_,_,cap,shapes,_,options} Merge.Used{stored,bins,_}:
      Group.observed_groups(~C,~measure,~project,context,cap,Merge.cursor(stored),shapes,options,bins)

def observed_walk(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,+context: C,+pass: Pass,
  left: Nat,+at: U32,take: Array<Merge.Slot> & Merge.Slot) -> Nat:
  match left take:
    case 0n Tuple{_,slot}: observed_slot(~C,~measure,~project,context,pass,slot)
    case 1n+k Tuple{array,slot}:
      +next = U32.add(at,1)
      Nat.add(observed_slot(~C,~measure,~project,context,pass,slot),observed_walk(~C,~measure,~project,context,pass,k,next,Array.get(Merge.Slot,array,next)))

def observed_span(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,+context: C,+pass: Pass,
  span: Merge.Span,array: Array<Merge.Slot>) -> Nat:
  match span:
    case Merge.NoneUsed{}: 0n
    case Merge.Covered{+first,last}:
      +at = U32.from_nat(first)
      observed_walk(~C,~measure,~project,context,pass,Nat.sub(last,first),at,Array.get(Merge.Slot,array,at))

def observed_layer(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Pass,source: Merge.Layer) -> Nat:
  Merge.Layer{table,_,bounds} = source
  observed_span(~C,~measure,~project,context,pass,bounds,table)

def layer_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+pass: Pass,source: Merge.Layer) -> Nat:
  observed_layer(~Label.Label,~Label.selected(~mass),~project,Label.Label{wanted,holes,odd},pass,source)
