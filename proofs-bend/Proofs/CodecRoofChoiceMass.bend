import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofAdvanceMassLaws.bend as Mass
import ./CodecRoofGroupMass.bend as Proof
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofGroups.bend as Grouping
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofChoiceMassLaws.bend as Laws

def sum_head(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  denied: Bool,+view: Laws.View,+column: U32,+byte: Upper.Byte,+rest: +List<Upper.Byte>) ->
  {Nat.add(Bool.pick(Nat,denied,0n,Laws.shift(~mass,~project,view,column,byte)),Laws.choice_view(~mass,~project,denied,view,column,rest)) ==
   Laws.choice_view(~mass,~project,denied,view,column,Con{byte,rest}) : Nat}:
  match denied view:
    case True{} Laws.View{_,_,_,_,_,_,_}: {==}
    case False{} Laws.View{_,_,_,_,_,_,_}: {==}

def choice_empty(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  denied: Bool,+view: Laws.View,+column: U32) -> {0n == Laws.choice_view(~mass,~project,denied,view,column,[]) : Nat}:
  match denied view:
    case True{} Laws.View{_,_,_,_,_,_,_}: {==}
    case False{} Laws.View{_,_,_,_,_,_,_}: {==}

def byte_sum(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +denied: Bool,+view: Laws.View,+column: U32,+raw: +List<Upper.Byte>,+known: {Laws.blocked(view,column) == denied : Bool}) ->
  {G.byte_sum(~Laws.View,~Laws.score(~mass,~project),view,column,raw) == Laws.choice_view(~mass,~project,denied,view,column,raw) : Nat}:
  match raw:
    case Nil{}: choice_empty(~mass,~project,denied,view,column)
    case Con{+byte,+rest}:
      +original = Laws.score(~mass,~project,view,column,byte)
      +expected = Bool.pick(Nat,denied,0n,Laws.shift(~mass,~project,view,column,byte))
      +tail = G.byte_sum(~Laws.View,~Laws.score(~mass,~project),view,column,rest)
      +target = Laws.choice_view(~mass,~project,denied,view,column,rest)
      Equal.trans(Nat,Nat.add(original,tail),Nat.add(expected,tail),Laws.choice_view(~mass,~project,denied,view,column,raw),
        Equal.cong(Bool,Nat,allow => Nat.add(Bool.pick(Nat,allow,0n,Laws.shift(~mass,~project,view,column,byte)),tail),Laws.blocked(view,column),denied,known),
        Equal.trans(Nat,Nat.add(expected,tail),Nat.add(expected,target),Laws.choice_view(~mass,~project,denied,view,column,raw),
          Equal.cong(Nat,Nat,more => Nat.add(expected,more),tail,target,byte_sum(~mass,~project,denied,view,column,rest,known)),
          sum_head(~mass,~project,denied,view,column,byte,rest)))

def same_groups(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +view: Laws.View,+options: +List<Groups.Choice>) ->
  {G.grouped(~Laws.View,~Laws.score(~mass,~project),view,options) == Laws.grouped_view(~mass,~project,view,options) : Nat}:
  match view options:
    case Laws.View{_,_,_,_,_,_,_} Nil{}: {==}
    case Laws.View{+wanted,+holes,+odd,+cap,+cursor,+shapes,+bins} Con{Groups.Choice{+column,_,+raw},+rest}:
      +before = G.byte_sum(~Laws.View,~Laws.score(~mass,~project),view,column,raw)
      +head = Laws.choice_view(~mass,~project,Laws.blocked(view,column),view,column,raw)
      +tail = G.grouped(~Laws.View,~Laws.score(~mass,~project),view,rest)
      +expected = Laws.grouped_view(~mass,~project,view,rest)
      Equal.trans(Nat,Nat.add(before,tail),Nat.add(head,tail),Nat.add(head,expected),
        Equal.cong(Nat,Nat,n => Nat.add(n,tail),before,head,byte_sum(~mass,~project,Laws.blocked(view,column),view,column,raw,{==})),
        Equal.cong(Nat,Nat,n => Nat.add(head,n),tail,expected,same_groups(~mass,~project,view,rest)))

def Laws.codec_roof_group_amount_from_bytes(mass,project,view,raw):
  +grouped = Groups.choices(~Groups.representative,raw)
  +left = Laws.grouped_view(~mass,~project,view,grouped)
  +middle = G.grouped(~Laws.View,~Laws.score(~mass,~project),view,grouped)
  +right = G.original(~Laws.View,~Groups.representative,~Laws.score(~mass,~project),view,raw)
  Equal.trans(Nat,left,middle,right,Equal.sym(Nat,middle,left,same_groups(~mass,~project,view,grouped)),
    G.codec_roof_groups_exact(~Laws.View,~Groups.representative,~Laws.score(~mass,~project),view,raw))
