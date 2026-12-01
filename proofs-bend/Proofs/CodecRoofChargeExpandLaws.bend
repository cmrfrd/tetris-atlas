import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofChargeEmitLaws.bend as Emit
import ./CodecRoofGroupMassLaws.bend as Plain
import ./CodecRoofLayerObservationLaws.bend as Observe

# 294. Exact observations through native grouped expansions

type Pass is Data:
  Pass{depth: Nat, allowance: Nat, cap: Nat, shapes: +List<Game.Shape>, border: Frontier.Border}

def depth(pass: Pass) -> Nat:
  Pass{depth,_,_,_,_} = pass
  depth

def step(pass: Pass) -> Merge.ScanStep:
  Pass{depth,allowance,cap,shapes,border} = pass
  Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}

def amount(~C: Data,~measure: Observe.Measure(~C),+context: C,pass: Pass,+source: Upper.Cursor,+column: U32,ways: Nat,
  charge: Groups.Charge,bins: +List<Weights.Bin>) -> Nat:
  Pass{_,_,cap,_,_} = pass
  Emit.charged_amount(~C,~measure,context,cap,source,column,ways,charge,bins)

def charges_amount(~C: Data,~measure: Observe.Measure(~C),+context: C,+pass: Pass,+source: Upper.Cursor,+column: U32,
  +bins: +List<Weights.Bin>,charges: +List<Groups.Counted>) -> Nat:
  match charges:
    case Nil{}: 0n
    case Con{Groups.Counted{charge,ways},rest}:
      Nat.add(amount(~C,~measure,context,pass,source,column,ways,charge,bins),charges_amount(~C,~measure,context,pass,source,column,bins,rest))

def denied(pass: Pass,source: Upper.Cursor,column: U32) -> Bool:
  Pass{_,_,_,shapes,_} = pass
  Frontier.possible(Upper.with_window(source,column),shapes)

def choice_amount(~C: Data,~measure: Observe.Measure(~C),blocked: Bool,+context: C,+pass: Pass,+source: Upper.Cursor,
  +column: U32,+bins: +List<Weights.Bin>,charges: +List<Groups.Counted>) -> Nat:
  match blocked:
    case True{}: 0n
    case False{}: charges_amount(~C,~measure,context,pass,source,column,bins,charges)

def groups_amount(~C: Data,~measure: Observe.Measure(~C),+context: C,+pass: Pass,+source: Upper.Cursor,
  +bins: +List<Weights.Bin>,options: +List<Groups.ChargedChoice>) -> Nat:
  match options:
    case Nil{}: 0n
    case Con{Groups.ChargedChoice{+column,_,charges},rest}:
      Nat.add(choice_amount(~C,~measure,denied(pass,source,column),context,pass,source,column,bins,charges),
        groups_amount(~C,~measure,context,pass,source,bins,rest))

# Guarantees: a completed native expansion adds the sum of all admitted scaled emissions for that source slot.
# Why it matters: the same observation covers every inserted key and coefficient label, including repeated keys.
law codec_roof_charged_expansion_observation:
  for ~C: Data
  for ~measure: Observe.Measure(~C)
  for ~merge_add: Observe.JoinAdds(~C,~Weights.add,~measure)
  for ~empty: Observe.EmptyZero(~C,~measure)
  for +context: C
  for +pass: Pass
  for +source: Upper.Cursor
  for +bins: +List<Weights.Bin>
  for +options: +List<Groups.ChargedChoice>
  for +initial: Nat
  for run: Merge.Metered
  for +scope: {Nat.is_le(depth(pass),31n) == True{} : Bool}
  for known: Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),initial,run)
  Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,groups_amount(~C,~measure,context,pass,source,bins,options)),
    Merge.expand_charged(options,step(pass),source,bins,run))
