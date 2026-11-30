import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofAdvanceMassLaws.bend as Mass
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofGroupsLaws.bend as G

# 143. Ungrouped reference for the native choice sums

type View is Data:
  View{wanted: Merge.Key, holes: Nat, odd: Bool, cap: Nat, cursor: Upper.Cursor,
    shapes: +List<Game.Shape>, bins: +List<Weights.Bin>}

def shift(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,+view: View,+column: U32,byte: Upper.Byte) -> Nat:
  View{wanted,holes,odd,cap,cursor,_,bins} = view
  Mass.shifted_amount(~mass,~project,wanted,holes,odd,cap,cursor,column,byte,bins)

def blocked(+view: View,+column: U32) -> Bool:
  View{_,_,_,_,cursor,shapes,_} = view
  Frontier.possible(Upper.with_window(cursor,column),shapes)

def score(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,+view: View,+column: U32,+byte: Upper.Byte) -> Nat:
  Bool.pick(Nat,blocked(view,column),0n,shift(~mass,~project,view,column,byte))

def choice_view(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  denied: Bool,+view: View,+column: U32,raw: +List<Upper.Byte>) -> Nat:
  View{wanted,holes,odd,cap,cursor,_,bins} = view
  Group.choice_amount(~mass,~project,denied,wanted,holes,odd,cap,cursor,column,raw,bins)

def grouped_view(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +view: View,options: +List<Groups.Choice>) -> Nat:
  View{wanted,holes,odd,cap,cursor,shapes,bins} = view
  Group.groups_amount(~mass,~project,wanted,holes,odd,cap,cursor,shapes,options,bins)

# Guarantees: the grouped coefficient sum equals one guarded contribution per original byte.
# Why it matters: geometry grouping can reuse an eligibility check without losing any byte's mass.
law codec_roof_group_amount_from_bytes:
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for +view: View
  for +raw: +List<Upper.Byte>
  {grouped_view(~mass,~project,view,Groups.choices(~Groups.representative,raw)) ==
    G.original(~View,~Groups.representative,~score(~mass,~project),view,raw) : Nat}
