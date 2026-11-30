import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofGroupsLaws.bend as G

# 143. Ungrouped reference for the native choice sums

type Source<-C: Data> is Data:
  Source{context: C,cap: Nat,cursor: Upper.Cursor,shapes: +List<Game.Shape>}

type View<-C: Data> is Data:
  View{source: Source<C>,bins: +List<Weights.Bin>}

def blocked(~C: Data,+source: Source<C>,+column: U32) -> Bool:
  Source{_,_,cursor,shapes} = source
  Frontier.possible(Upper.with_window(cursor,column),shapes)

def shifted(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +view: View<C>,+column: U32,+byte: Upper.Byte) -> Nat:
  View{Source{context,cap,cursor,_},bins} = view
  Observe.shifted_amount(~C,~measure,~project,context,cap,cursor,column,byte,bins)

def denied(~C: Data,+view: View<C>,+column: U32) -> Bool:
  View{source,_} = view
  blocked(~C,source,column)

def guarded(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +view: View<C>,+column: U32,+byte: Upper.Byte) -> Nat:
  Bool.pick(Nat,denied(~C,view,column),0n,shifted(~C,~measure,~project,view,column,byte))

def choice(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  block: Bool,+view: View<C>,+column: U32,raw: +List<Upper.Byte>) -> Nat:
  View{Source{context,cap,cursor,_},bins} = view
  Group.observed_choice(~C,~measure,~project,block,context,cap,cursor,column,raw,bins)

def grouped(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +view: View<C>,options: +List<Groups.Choice>) -> Nat:
  View{Source{context,cap,cursor,shapes},bins} = view
  Group.observed_groups(~C,~measure,~project,context,cap,cursor,shapes,options,bins)

# Guarantees: every additive grouped observation equals the guarded sum over original bytes, with their compiled representatives.
# Why it matters: source continuation scores can be proved on the reference byte list despite native grouping.
law codec_roof_group_amount_from_bytes:
  for ~C: Data
  for ~measure: Observe.Measure(~C)
  for ~project: Upper.Cursor -> Merge.Key
  for ~column: Upper.Byte -> U32
  for +view: View<C>
  for +raw: +List<Upper.Byte>
  {grouped(~C,~measure,~project,view,Groups.choices(~column,raw)) ==
    G.original(~View<C>,~column,~guarded(~C,~measure,~project),view,raw) : Nat}
